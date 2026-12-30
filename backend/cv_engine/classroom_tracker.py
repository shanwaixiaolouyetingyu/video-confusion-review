"""单摄像头教室多人远景接入模块（ByteTrack-Lite 多目标追踪 + 分辨率自适应宏观姿态分类）。

设计要点：
1. 解决“整间教室共用一个摄像头”与“一人一终端近景摄像头”的本质差异：
   - 近/中景人脸（bbox_w >= 72px 且检出 3D 网格）：使用头姿 + 眉眼/嘴部微表情融合；
   - 后排远景小人脸（bbox_w < 72px 或仅检出人脸框）：自动降级为宏观姿态特征
     （相对基线的低头/趴桌下沉、频繁侧头交头接耳、群体同步僵直共振），不强行测不可靠的眉眼微光流。
2. ByteTrack 风格两阶段匹配（Hungarian + 速度预测 + 遮挡记忆）：前排短暂遮挡后排时保持 track_id 稳定。
3. 零人脸落盘隐私保护：所有画面仅在本地内存解码推理，对外仅输出匿名 track 状态与 5 秒匿名聚合桶。
"""
from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:
    _scipy_lsa = None


def _solve_assignment(cost: np.ndarray) -> Tuple[List[int], List[int]]:
    """优先使用 SciPy Hungarian 算法；无 SciPy 时回退至纯 NumPy 最小代价匹配（零额外依赖）。"""
    if _scipy_lsa is not None:
        r, c = _scipy_lsa(cost)
        return [int(x) for x in r], [int(x) for x in c]
    n_rows, n_cols = cost.shape
    pairs = [(float(cost[r, c]), r, c) for r in range(n_rows) for c in range(n_cols)]
    pairs.sort(key=lambda x: x[0])
    used_r: set[int] = set()
    used_c: set[int] = set()
    out_r: List[int] = []
    out_c: List[int] = []
    for _, r, c in pairs:
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        out_r.append(r)
        out_c.append(c)
    return out_r, out_c

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
FACE_LANDMARKER_MODEL = PROJECT_ROOT / "backend" / "models" / "face_landmarker.task"
YOLO_POSE_CANDIDATES = (
    PROJECT_ROOT / "backend" / "checkpoints" / "yolo11n-pose.onnx",
    PROJECT_ROOT / "backend" / "checkpoints" / "yolov8n-pose.onnx",
)


def _clip01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / max(1e-6, area_a + area_b - inter)


@dataclass
class ClassroomDetection:
    """单帧中检出的单个学生头部目标（纯内存结构，不含像素图）。"""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels
    score: float
    source: str = "mediapipe"  # "mediapipe" | "haar" | "synthetic"
    yaw_deg: Optional[float] = None
    pitch_deg: Optional[float] = None
    roll_deg: Optional[float] = None
    brow_down: Optional[float] = None
    mouth_press: Optional[float] = None
    eye_blink: Optional[float] = None

    @property
    def width(self) -> float:
        return max(1.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3]))


@dataclass
class StudentTrack:
    """单个被追踪学生的跨帧时序状态（仅保存几何与匿名状态标量）。"""

    track_id: int
    bbox: Tuple[float, float, float, float]
    score: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    lost_frames: int = 0
    # 个人座位基线（前若干帧 EMA 建立）
    baseline_cy: float = 0.0
    baseline_w: float = 0.0
    baseline_ready: bool = False
    # 近期运动与姿态历史
    motion_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=24))
    blink_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=36))
    conf_hist: Deque[float] = field(default_factory=lambda: deque(maxlen=6))
    # 最新解算结果
    mode: str = "macro_pose"  # "micro_plus_pose" | "macro_pose"
    state: str = "engaged"  # "engaged" | "confused" | "zoning_out"
    confusion_score: float = 0.0
    zoning_score: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    reason: str = "姿态稳定"
    # 5 秒匿名桶累加器
    bucket_frames: int = 0
    bucket_engaged: int = 0
    bucket_confused: int = 0
    bucket_zoning: int = 0

    def predicted_bbox(self) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = self.bbox
        decay = 0.85 ** self.lost_frames
        dx = self.vx * decay
        dy = self.vy * decay
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    def to_public_dict(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        return {
            "track_id": self.track_id,
            "state": self.state,
            "mode": self.mode,
            "bbox_w_px": round(max(1.0, x2 - x1), 1),
            "yaw_deg": round(self.yaw_deg, 1),
            "pitch_deg": round(self.pitch_deg, 1),
            "confusion_score": round(self.confusion_score, 3),
            "zoning_score": round(self.zoning_score, 3),
            "reason": self.reason,
            "lost_frames": self.lost_frames,
        }


class ByteTrackLite:
    """轻量级 ByteTrack 两阶段多目标追踪器（Hungarian + 恒速预测 + 遮挡恢复）。"""

    def __init__(
        self,
        high_thresh: float = 0.55,
        low_thresh: float = 0.25,
        iou_stage1: float = 0.25,
        iou_stage2: float = 0.16,
        max_lost_frames: int = 20,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_stage1 = iou_stage1
        self.iou_stage2 = iou_stage2
        self.max_lost_frames = max_lost_frames
        self._next_id = 1
        self.tracks: Dict[int, StudentTrack] = {}

    def _associate(
        self,
        track_ids: List[int],
        detections: List[ClassroomDetection],
        iou_thresh: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_ids or not detections:
            return [], list(track_ids), list(range(len(detections)))

        cost = np.ones((len(track_ids), len(detections)), dtype=np.float32)
        for ti, tid in enumerate(track_ids):
            pb = self.tracks[tid].predicted_bbox()
            for di, det in enumerate(detections):
                cost[ti, di] = 1.0 - _bbox_iou(pb, det.bbox)

        row_ind, col_ind = _solve_assignment(cost)
        matched: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_ind, col_ind):
            iou = 1.0 - float(cost[r, c])
            if iou >= iou_thresh:
                matched.append((track_ids[r], int(c)))
                matched_t.add(track_ids[r])
                matched_d.add(int(c))

        unmatched_t = [tid for tid in track_ids if tid not in matched_t]
        unmatched_d = [i for i in range(len(detections)) if i not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _update_track(self, track: StudentTrack, det: ClassroomDetection) -> None:
        old_cx, old_cy = (
            0.5 * (track.bbox[0] + track.bbox[2]),
            0.5 * (track.bbox[1] + track.bbox[3]),
        )
        new_cx, new_cy = det.center
        dx = new_cx - old_cx
        dy = new_cy - old_cy
        track.vx = 0.6 * track.vx + 0.4 * dx
        track.vy = 0.6 * track.vy + 0.4 * dy
        track.bbox = det.bbox
        track.score = det.score
        track.hits += 1
        track.lost_frames = 0

        motion_norm = math.hypot(dx, dy) / max(12.0, det.width)
        track.motion_hist.append(motion_norm)

        # 建立个人座位垂直基线（前 10 帧收敛，后续极慢自适应）
        if not track.baseline_ready:
            alpha = 1.0 / max(1, min(track.hits, 10))
            track.baseline_cy = (1.0 - alpha) * track.baseline_cy + alpha * new_cy if track.hits > 1 else new_cy
            track.baseline_w = (1.0 - alpha) * track.baseline_w + alpha * det.width if track.hits > 1 else det.width
            if track.hits >= 6:
                track.baseline_ready = True
        else:
            track.baseline_cy = 0.992 * track.baseline_cy + 0.008 * new_cy
            track.baseline_w = 0.992 * track.baseline_w + 0.008 * det.width

    def update(self, detections: Sequence[ClassroomDetection]) -> List[Tuple[StudentTrack, Optional[ClassroomDetection]]]:
        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        active_ids = sorted(self.tracks.keys())
        matched1, unmatched_t1, unmatched_h = self._associate(active_ids, high_dets, self.iou_stage1)
        matched2, unmatched_t2, _ = self._associate(unmatched_t1, low_dets, self.iou_stage2)

        det_by_tid: Dict[int, Optional[ClassroomDetection]] = {}
        for tid, di in matched1:
            self._update_track(self.tracks[tid], high_dets[di])
            det_by_tid[tid] = high_dets[di]
        for tid, di in matched2:
            self._update_track(self.tracks[tid], low_dets[di])
            det_by_tid[tid] = low_dets[di]

        # 未匹配轨迹进入遮挡记忆，超时才移除
        for tid in unmatched_t2:
            tr = self.tracks[tid]
            tr.lost_frames += 1
            if tr.lost_frames > self.max_lost_frames:
                del self.tracks[tid]
            else:
                det_by_tid[tid] = None

        # 为剩余高置信度检测新建轨迹
        for di in unmatched_h:
            det = high_dets[di]
            tid = self._next_id
            self._next_id += 1
            cx, cy = det.center
            tr = StudentTrack(
                track_id=tid,
                bbox=det.bbox,
                score=det.score,
                baseline_cy=cy,
                baseline_w=det.width,
            )
            self.tracks[tid] = tr
            det_by_tid[tid] = det

        return [(self.tracks[tid], det_by_tid.get(tid)) for tid in sorted(self.tracks.keys())]


def classify_classroom_tracks(
    tracked: Sequence[Tuple[StudentTrack, Optional[ClassroomDetection]]],
    near_px_threshold: float = 72.0,
) -> dict:
    """
    分辨率自适应群体状态分类：
    - 近/中景（>=72px 且具备 3D 网格）：头姿 + 眉眼/嘴部阻力 + PERCLOS 发呆解耦；
    - 远景小人脸（<72px 或仅检出人脸框）：自动切换为宏观姿态（低头下沉 / 侧头交头接耳 / 群体同步僵直）。
    """
    raw_flags: Dict[int, Tuple[float, float, str, str]] = {}
    candidate_confused = 0
    active_visible = 0

    for tr, det in tracked:
        if det is None:
            # 短暂遮挡保持上一状态，不误报
            continue
        active_visible += 1
        cx, cy = det.center
        ref_w = max(16.0, tr.baseline_w or det.width)
        dy_drop = (cy - tr.baseline_cy) / ref_w if tr.baseline_ready else 0.0
        recent_m = list(tr.motion_hist)[-5:]
        motion_recent = (sum(recent_m) / len(recent_m)) if recent_m else 0.02

        has_mesh = (
            det.brow_down is not None
            and det.yaw_deg is not None
            and det.width >= near_px_threshold
        )

        if has_mesh:
            tr.mode = "micro_plus_pose"
            yaw = float(det.yaw_deg or 0.0)
            pitch = float(det.pitch_deg or 0.0)
            brow = float(det.brow_down or 0.0)
            mouth = float(det.mouth_press or 0.0)
            blink = float(det.eye_blink or 0.0)
            tr.yaw_deg = yaw
            tr.pitch_deg = pitch
            tr.blink_hist.append(1.0 if blink > 0.58 else 0.0)
            perclos = sum(tr.blink_hist) / max(1, len(tr.blink_hist))

            # 低唤醒发呆：持续低头/闭眼且无眉眼认知阻力
            zoning = 0.0
            if perclos >= 0.36 and brow < 0.22:
                zoning = _clip01(0.55 + (perclos - 0.36) * 1.4)
            elif pitch > 22.0 and motion_recent < 0.015 and brow < 0.22:
                zoning = 0.72
            elif abs(yaw) > 34.0:
                zoning = 0.65

            # 真困惑：注意力在场（未大幅偏头或低头）+ 眉眼/嘴部认知阻力
            effort = 0.65 * brow + 0.35 * mouth
            pose_tension = 0.18 if (8.0 <= abs(yaw) <= 26.0 and brow >= 0.22) else 0.0
            conf = _clip01(effort * 1.25 + pose_tension)
            if zoning >= 0.55:
                conf *= 0.32
                reason = "低唤醒闭眼/偏头（已解耦）"
            elif conf >= 0.42:
                reason = "近景皱眉/抿嘴阻力"
            else:
                reason = "近景专注听讲"
            raw_flags[tr.track_id] = (conf, zoning, reason, tr.mode)
        else:
            tr.mode = "macro_pose"
            yaw = float(det.yaw_deg or 0.0)
            pitch = float(det.pitch_deg or 0.0)
            tr.yaw_deg = yaw
            tr.pitch_deg = pitch

            # 远景宏观姿态：
            # 1) 头部较座位基线明显下沉且几乎不动 -> 趴桌/低头发呆
            # 2) 频繁侧头或水平抖动 -> 交头接耳/疑惑环顾
            # 3) 抬头极低运动僵直（将在群体同步阶段加权）
            zoning = 0.0
            if dy_drop > 0.32 and motion_recent < 0.03:
                zoning = _clip01(0.62 + (dy_drop - 0.32) * 0.9)
            elif pitch > 24.0 and motion_recent < 0.025:
                zoning = 0.68

            lateral_turn = _clip01((abs(yaw) - 16.0) / 20.0) if det.yaw_deg is not None else 0.0
            agitation = _clip01((motion_recent - 0.045) / 0.10)
            freeze_up = 0.34 if (dy_drop < 0.10 and motion_recent < 0.012 and len(tr.motion_hist) >= 6) else 0.0
            conf = _clip01(max(0.65 * lateral_turn + 0.35 * agitation, freeze_up))
            if zoning >= 0.55:
                conf *= 0.30
                reason = "远景低头/趴桌（发呆解耦）"
            elif conf >= 0.42:
                reason = "远景侧头/宏观停滞"
            else:
                reason = "远景抬头听讲"
            raw_flags[tr.track_id] = (conf, zoning, reason, tr.mode)

        if raw_flags[tr.track_id][0] >= 0.40 and raw_flags[tr.track_id][1] < 0.55:
            candidate_confused += 1

    # 群体同步共振加成：当全班 >= 25% 且至少 2 人同时出现宏观阻力/僵直时，提升共振置信度
    sync_ratio = candidate_confused / max(1, active_visible)
    sync_bonus = 0.12 if (active_visible >= 2 and sync_ratio >= 0.25) else 0.0

    engaged_cnt = 0
    confused_cnt = 0
    zoning_cnt = 0

    for tr, det in tracked:
        if tr.track_id in raw_flags:
            conf, zoning, reason, _ = raw_flags[tr.track_id]
            if sync_bonus > 0.0 and zoning < 0.55 and conf >= 0.30:
                conf = _clip01(conf + sync_bonus)
                if "共振" not in reason:
                    reason = f"{reason}·群体同步"
            tr.conf_hist.append(conf)
            smooth_conf = sum(tr.conf_hist) / len(tr.conf_hist)
            tr.confusion_score = smooth_conf
            tr.zoning_score = zoning
            tr.reason = reason

            if zoning >= 0.55:
                tr.state = "zoning_out"
            elif smooth_conf >= 0.42:
                tr.state = "confused"
            else:
                tr.state = "engaged"

        # 计入 5 秒匿名统计桶
        tr.bucket_frames += 1
        if tr.state == "zoning_out":
            tr.bucket_zoning += 1
            zoning_cnt += 1
        elif tr.state == "confused":
            tr.bucket_engaged += 1
            tr.bucket_confused += 1
            engaged_cnt += 1
            confused_cnt += 1
        else:
            tr.bucket_engaged += 1
            engaged_cnt += 1

    return {
        "active_tracks": len(tracked),
        "visible_tracks": active_visible,
        "engaged_count": engaged_cnt,
        "confused_count": confused_cnt,
        "zoning_count": zoning_cnt,
        "group_synchrony_ratio": round(sync_ratio, 3),
    }


def _rotation_matrix_to_euler(mat4: np.ndarray) -> Tuple[float, float, float]:
    """从 MediaPipe 4x4 变换矩阵提取 (yaw, pitch, roll) 角度。"""
    r = mat4[:3, :3]
    sy = math.sqrt(float(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0]))
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(float(r[2, 1]), float(r[2, 2])))
        yaw = math.degrees(math.atan2(float(-r[2, 0]), sy))
        roll = math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    else:
        pitch = math.degrees(math.atan2(float(-r[1, 2]), float(r[1, 1])))
        yaw = math.degrees(math.atan2(float(-r[2, 0]), sy))
        roll = 0.0
    return yaw, pitch, roll


class ClassroomDetector:
    """多目标教室人脸/头姿检测器（MediaPipe 多人脸优先 + Haar 远景小目标补漏）。"""

    def __init__(self, max_faces: int = 12) -> None:
        self.max_faces = max_faces
        self._landmarker = None
        self._haar = None
        self.backend_name = "haar_fallback"
        self.yolo_onnx_ready = any(p.is_file() for p in YOLO_POSE_CANDIDATES)
        self._init_detectors()

    def _init_detectors(self) -> None:
        if FACE_LANDMARKER_MODEL.is_file():
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_faces=self.max_faces,
                    min_face_detection_confidence=0.35,
                    min_face_presence_confidence=0.35,
                    min_tracking_confidence=0.35,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                )
                self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
                self._mp = mp
                self.backend_name = f"mediapipe_multiface({self.max_faces})+haar_booster"
            except Exception:
                self._landmarker = None

        haar_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
        if haar_path.is_file():
            clf = cv2.CascadeClassifier(str(haar_path))
            if not clf.empty():
                self._haar = clf

    def detect(self, frame_bgr: np.ndarray) -> List[ClassroomDetection]:
        h, w = frame_bgr.shape[:2]
        dets: List[ClassroomDetection] = []

        if self._landmarker is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._landmarker.detect(mp_img)
            for idx, lms in enumerate(res.face_landmarks or []):
                xs = [pt.x * w for pt in lms]
                ys = [pt.y * h for pt in lms]
                x1, y1, x2, y2 = max(0.0, min(xs)), max(0.0, min(ys)), min(float(w), max(xs)), min(float(h), max(ys))
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue
                yaw = pitch = roll = 0.0
                if res.facial_transformation_matrixes and idx < len(res.facial_transformation_matrixes):
                    mat = np.asarray(res.facial_transformation_matrixes[idx], dtype=np.float32)
                    if mat.shape == (4, 4):
                        yaw, pitch, roll = _rotation_matrix_to_euler(mat)
                brow = mouth = blink = 0.0
                if res.face_blendshapes and idx < len(res.face_blendshapes):
                    bs = {c.category_name: float(c.score) for c in res.face_blendshapes[idx]}
                    brow = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))
                    mouth = 0.5 * (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0))
                    blink = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
                dets.append(
                    ClassroomDetection(
                        bbox=(x1, y1, x2, y2),
                        score=0.88,
                        source="mediapipe",
                        yaw_deg=yaw,
                        pitch_deg=pitch,
                        roll_deg=roll,
                        brow_down=brow,
                        mouth_press=mouth,
                        eye_blink=blink,
                    )
                )

        # 后排远景小人脸补漏（Haar 多尺度检测，按 IoU 去重避免重复计数）
        if self._haar is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = self._haar.detectMultiScale(
                gray, scaleFactor=1.12, minNeighbors=5, minSize=(24, 24)
            )
            for fx, fy, fw, fh in faces:
                box = (float(fx), float(fy), float(fx + fw), float(fy + fh))
                if any(_bbox_iou(box, d.bbox) >= 0.30 for d in dets):
                    continue
                dets.append(ClassroomDetection(bbox=box, score=0.62, source="haar"))

        return dets

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


class ClassroomTrackerService:
    """单摄像头教室多人后台推理服务（严格零落盘，每 5 秒向群体聚合引擎上报匿名桶）。"""

    WINDOW_SEC = 5.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._course_id = "cv101_lecture"
        self._backend_name = "idle"
        self._fps = 0.0
        self._elapsed_sec = 0.0
        self._flushed_windows = 0
        self._last_error: Optional[str] = None
        self._tracks_snapshot: List[dict] = []
        self._summary: dict = {
            "active_tracks": 0,
            "visible_tracks": 0,
            "engaged_count": 0,
            "confused_count": 0,
            "zoning_count": 0,
            "group_synchrony_ratio": 0.0,
        }

    def start(
        self,
        course_id: str,
        on_window_flush: Callable[[str, float, float, List[dict]], None],
        camera_index: int = 0,
        video_path: Optional[str] = None,
        max_faces: int = 12,
    ) -> dict:
        self.stop()
        self._stop_evt.clear()
        with self._lock:
            self._course_id = course_id
            self._running = True
            self._last_error = None
            self._elapsed_sec = 0.0
            self._flushed_windows = 0
            self._tracks_snapshot = []

        self._thread = threading.Thread(
            target=self._loop,
            args=(course_id, on_window_flush, camera_index, video_path, max_faces),
            daemon=True,
            name="ClassroomMOTWorker",
        )
        self._thread.start()
        return self.get_status()

    def stop(self) -> dict:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self._running = False
        return self.get_status()

    def get_status(self) -> dict:
        with self._lock:
            return {
                "running": self._running,
                "course_id": self._course_id,
                "backend": self._backend_name,
                "fps": round(self._fps, 1),
                "elapsed_sec": round(self._elapsed_sec, 1),
                "flushed_windows": self._flushed_windows,
                "last_error": self._last_error,
                "summary": dict(self._summary),
                "tracks": list(self._tracks_snapshot),
                "privacy_note": "单摄像头画面仅在本地内存解码推理，零人脸帧落盘，每 5 秒仅输出匿名桶。",
            }

    def _loop(
        self,
        course_id: str,
        on_window_flush: Callable[[str, float, float, List[dict]], None],
        camera_index: int,
        video_path: Optional[str],
        max_faces: int,
    ) -> None:
        detector = ClassroomDetector(max_faces=max_faces)
        tracker = ByteTrackLite()
        with self._lock:
            self._backend_name = detector.backend_name

        cap = cv2.VideoCapture(video_path if video_path else camera_index)
        if not cap.isOpened():
            with self._lock:
                self._running = False
                self._last_error = f"无法打开教室视频源 ({video_path or f'camera={camera_index}'})"
            detector.close()
            return

        t_start = time.monotonic()
        last_flush = t_start
        window_idx = 0
        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if video_path:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.05)
                    continue

                dets = detector.detect(frame)
                tracked = tracker.update(dets)
                summary = classify_classroom_tracks(tracked)

                now = time.monotonic()
                dt = max(1e-3, now - t0)
                with self._lock:
                    self._fps = 0.8 * self._fps + 0.2 * (1.0 / dt) if self._fps > 0 else (1.0 / dt)
                    self._elapsed_sec = now - t_start
                    self._summary = summary
                    self._tracks_snapshot = [tr.to_public_dict() for tr, _ in tracked]

                if now - last_flush >= self.WINDOW_SEC:
                    w_start = window_idx * self.WINDOW_SEC
                    w_end = w_start + self.WINDOW_SEC
                    per_student_buckets: List[dict] = []
                    for tr in tracker.tracks.values():
                        if tr.bucket_frames <= 0:
                            continue
                        eng = tr.bucket_engaged >= (tr.bucket_frames * 0.5)
                        conf = eng and (tr.bucket_confused >= max(1, int(tr.bucket_frames * 0.35)))
                        zone = (not eng) or (tr.bucket_zoning >= (tr.bucket_frames * 0.5))
                        per_student_buckets.append(
                            {
                                "start_sec": w_start,
                                "end_sec": w_end,
                                "engaged": eng,
                                "confused": conf and not zone,
                                "zoning_out": zone,
                                "cv_hit": conf and not zone,
                                "beh_hit": False,
                            }
                        )
                        tr.bucket_frames = 0
                        tr.bucket_engaged = 0
                        tr.bucket_confused = 0
                        tr.bucket_zoning = 0

                    if per_student_buckets:
                        try:
                            on_window_flush(course_id, w_start, w_end, per_student_buckets)
                        except Exception:
                            pass
                        with self._lock:
                            self._flushed_windows += 1
                    window_idx += 1
                    last_flush = now

                # 控制在 ~10 FPS，留足 CPU 预算给浏览器与大屏渲染
                sleep_s = max(0.0, 0.10 - (time.monotonic() - t0))
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            cap.release()
            detector.close()
            with self._lock:
                self._running = False
