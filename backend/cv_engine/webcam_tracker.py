from __future__ import annotations

import argparse
import math
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# 支持在 PyCharm 中直接右键运行当前脚本
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv_engine.optical_flow import (
    FarnebackMicroFlowAnalyzer,
    OpticalFlowResult,
    extract_aligned_brow_eye_roi,
)
from backend.schemas import CVMetricPoint, CVStatusResponse

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "face_landmarker.task"

# 与相机坐标系对齐的标准三维人脸 6 关键点模型（单位：mm）
# 相机坐标系：+X 向右，+Y 向下，+Z 沿视线向前远离相机
# 正脸平视时旋转矩阵 R ≈ I，Pitch/Yaw/Roll ≈ 0°
CANONICAL_FACE_3D = np.array(
    [
        [0.0, 0.0, -30.0],       # 1: 鼻尖 (离镜头最近)
        [0.0, 65.0, -5.0],       # 152: 下巴尖 (+Y 向下)
        [-43.3, -32.7, -5.0],    # 33: 画面左侧外眼角 (-X, -Y)
        [43.3, -32.7, -5.0],     # 263: 画面右侧外眼角 (+X, -Y)
        [-28.9, 28.9, -10.0],    # 61: 画面左侧嘴角
        [28.9, 28.9, -10.0],     # 291: 画面右侧嘴角
    ],
    dtype=np.float64,
)
PNP_LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


def calibrated_sigmoid(z: float, slope: float = 0.85) -> float:
    """
    将非负校准 Z 分数 z >= 0 经 Sigmoid 平滑映射至 [0, 1]：
      z = 0 -> 0.0（中性静息基线）
      z = 1.5 -> ~0.56
      z = 3.0 -> ~0.85
    """
    z_clamped = min(max(0.0, float(z)), 12.0)
    return float(2.0 / (1.0 + math.exp(-slope * z_clamped)) - 1.0)


@dataclass
class FrameDebugInfo:
    """单帧实时调试可视化信息（仅驻留内存，绝不保存原始图像）"""

    calibrating: bool
    calibration_progress: float
    calibration_remaining_sec: float
    face_detected: bool
    is_micro_pulse: bool
    is_apex_frame: bool
    posture_boost: float
    fps: float
    point: CVMetricPoint
    roi_gray: Optional[np.ndarray] = None
    landmarks_px: Optional[np.ndarray] = None


class PersonalBaselineCalibrator:
    """前 15 秒个人中性基线校准器（Spec 4.1.4）"""

    def __init__(self, duration_sec: float = 15.0) -> None:
        self.duration_sec = duration_sec
        self.reset()

    def reset(self) -> None:
        self._start_ts: Optional[float] = None
        self._au_samples: List[float] = []
        self._flow_samples: List[float] = []
        self._iod_samples: List[float] = []
        self._finalized: bool = False

        # 温和的默认先验基线（在校准完成前或样本不足时平滑过渡）
        self.mu_au: float = 0.12
        self.sigma_au: float = 0.05
        self.mu_flow: float = 0.08
        self.sigma_flow: float = 0.04
        self.baseline_iod: float = 70.0

    def update(
        self,
        wall_ts: float,
        au_raw: float,
        flow_raw: float,
        iod: float,
        valid_neutral_frame: bool,
    ) -> Tuple[bool, float, float]:
        """返回 (is_calibrating, progress_[0,1], remaining_sec)"""
        if self._start_ts is None:
            self._start_ts = wall_ts

        elapsed = max(0.0, wall_ts - self._start_ts)
        progress = float(np.clip(elapsed / max(1e-3, self.duration_sec), 0.0, 1.0))
        remaining = max(0.0, self.duration_sec - elapsed)

        if elapsed <= self.duration_sec:
            if valid_neutral_frame:
                self._au_samples.append(au_raw)
                self._flow_samples.append(flow_raw)
                if iod > 15.0:
                    self._iod_samples.append(iod)
                self._recompute_stats()
            return True, progress, remaining

        if not self._finalized:
            self._recompute_stats()
            self._finalized = True

        return False, 1.0, 0.0

    def _recompute_stats(self) -> None:
        if len(self._au_samples) >= 5:
            arr_au = np.array(self._au_samples, dtype=np.float32)
            # 采用去极值稳健均值/标准差，防止校准期偶发眨眼污染基线
            p85 = float(np.percentile(arr_au, 85))
            trimmed_au = arr_au[arr_au <= p85] if len(arr_au) >= 10 else arr_au
            self.mu_au = float(np.mean(trimmed_au))
            self.sigma_au = float(np.std(trimmed_au))

        if len(self._flow_samples) >= 5:
            arr_fl = np.array(self._flow_samples, dtype=np.float32)
            p85_f = float(np.percentile(arr_fl, 85))
            trimmed_fl = arr_fl[arr_fl <= p85_f] if len(arr_fl) >= 10 else arr_fl
            self.mu_flow = float(np.mean(trimmed_fl))
            self.sigma_flow = float(np.std(trimmed_fl))

        if len(self._iod_samples) >= 5:
            self.baseline_iod = float(np.median(np.array(self._iod_samples, dtype=np.float32)))

    def calibrate_scores(self, au_raw: float, flow_raw: float) -> Tuple[float, float]:
        z_au = max(0.0, (au_raw - self.mu_au) / (self.sigma_au + 0.05))
        z_flow = max(0.0, (flow_raw - self.mu_flow) / (self.sigma_flow + 0.05))
        return calibrated_sigmoid(z_au), calibrated_sigmoid(z_flow)


class WebcamConfusionEngine:
    """
    端侧单帧/序列视觉困惑推理核心（纯内存计算，严禁保存或上传原始帧）
    支持：
      - MediaPipe Face Landmarker (478 3D 关键点 + 52 Blendshapes)
      - 眉眼 ROI 对齐与 Farneback 30 FPS 微表情光流脉冲 (0.04–0.50s)
      - solvePnP 三维头姿解算 + 3s 偏头/低头与无人脸离席过滤
      - 前 15s 个人中性基线校准 + 5s 滑动窗口中值/均值混合去噪
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        calibration_sec: float = 15.0,
        smooth_window_sec: float = 5.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.calibration_sec = calibration_sec
        self.smooth_window_sec = smooth_window_sec

        self._landmarker = self._init_face_landmarker()
        self._flow_analyzer = FarnebackMicroFlowAnalyzer(target_size=(128, 64))
        self._calibrator = PersonalBaselineCalibrator(duration_sec=calibration_sec)

        self._last_mp_ts_ms: int = 0
        self._prev_wall_ts: Optional[float] = None
        self._pose_extreme_dur: float = 0.0
        self._no_face_dur: float = 0.0

        # 5 秒滑动窗口缓冲：(wall_ts, raw_s_cv)
        self._smooth_buf: Deque[Tuple[float, float]] = deque(maxlen=300)
        self._fps_timestamps: Deque[float] = deque(maxlen=45)

    def _ensure_model_file(self) -> Path:
        if self.model_path.exists() and self.model_path.stat().st_size > 100_000:
            return self.model_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, str(self.model_path))
        return self.model_path

    def _init_face_landmarker(self):
        model_file = self._ensure_model_file()
        model_bytes = model_file.read_bytes()

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        return FaceLandmarker.create_from_options(options)

    def reset_session(self) -> None:
        self._flow_analyzer.reset()
        self._calibrator.reset()
        self._prev_wall_ts = None
        self._pose_extreme_dur = 0.0
        self._no_face_dur = 0.0
        self._smooth_buf.clear()
        self._fps_timestamps.clear()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    @staticmethod
    def estimate_head_pose(landmarks_px: np.ndarray, img_w: int, img_h: int) -> Tuple[float, float, float]:
        """
        基于 cv2.solvePnP 解算三维头姿欧拉角 (Yaw, Pitch, Roll)，单位：度。
        约定：
          - 正脸平视：Yaw ≈ 0°, Pitch ≈ 0°, Roll ≈ 0°
          - 左右偏头：|Yaw| 增大（>30° 持续 >3s 判定离席）
          - 低头看手机/桌面：Pitch < 0°（<-25° 持续 >3s 判定离席）
          - 歪头思考：8° <= |Roll| <= 22°
        """
        pts_2d = landmarks_px[PNP_LANDMARK_INDICES].astype(np.float64)
        # 确保左右外眼角顺序与 CANONICAL_FACE_3D 画面左右一致
        if pts_2d[2, 0] > pts_2d[3, 0]:
            pts_2d[[2, 3]] = pts_2d[[3, 2]]
        if pts_2d[4, 0] > pts_2d[5, 0]:
            pts_2d[[4, 5]] = pts_2d[[5, 4]]

        focal_length = float(img_w)
        cam_matrix = np.array(
            [
                [focal_length, 0.0, img_w * 0.5],
                [0.0, focal_length, img_h * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        rvec_init = np.zeros((3, 1), dtype=np.float64)
        tvec_init = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            CANONICAL_FACE_3D,
            pts_2d,
            cam_matrix,
            dist_coeffs,
            rvec_init,
            tvec_init,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or float(tvec[2, 0]) <= 0.0:
            return 0.0, 0.0, 0.0

        rot_mat, _ = cv2.Rodrigues(rvec)
        sy = math.hypot(rot_mat[0, 0], rot_mat[1, 0])

        # X 轴旋转 -> Pitch（低头时 R[2,1] > 0，取负后低头对应负向 Pitch < 0°）
        pitch_rad = -math.atan2(rot_mat[2, 1], rot_mat[2, 2])
        yaw_rad = math.atan2(-rot_mat[2, 0], max(1e-6, sy))
        roll_rad = math.atan2(rot_mat[1, 0], rot_mat[0, 0])

        pitch = float(np.clip(math.degrees(pitch_rad), -89.0, 89.0))
        yaw = float(np.clip(math.degrees(yaw_rad), -89.0, 89.0))
        roll = float(np.clip(math.degrees(roll_rad), -89.0, 89.0))
        return yaw, pitch, roll

    @staticmethod
    def extract_au_features(blendshapes_map: Dict[str, float]) -> Tuple[float, bool]:
        """
        聚合困惑相关面部动作单元 AU（Spec 4.1.1）：
          - AU4 (皱眉): browDownLeft / browDownRight
          - AU1 (内眉上扬): browInnerUp
          - AU7 (眯眼聚焦): eyeSquintLeft / eyeSquintRight
          - 嘴部紧抿: mouthPressLeft / mouthPressRight / mouthPucker / mouthRollLower
        同时检测眨眼 / 张嘴说话咳嗽伪影用于瞬时抑制。
        """
        au4 = 0.5 * (
            blendshapes_map.get("browDownLeft", 0.0) + blendshapes_map.get("browDownRight", 0.0)
        )
        au1 = blendshapes_map.get("browInnerUp", 0.0)
        au7 = 0.5 * (
            blendshapes_map.get("eyeSquintLeft", 0.0) + blendshapes_map.get("eyeSquintRight", 0.0)
        )
        mouth_press = 0.5 * (
            blendshapes_map.get("mouthPressLeft", 0.0) + blendshapes_map.get("mouthPressRight", 0.0)
        )
        mouth_tight = 0.65 * mouth_press + 0.35 * (
            0.5 * (blendshapes_map.get("mouthPucker", 0.0) + blendshapes_map.get("mouthRollLower", 0.0))
        )

        blink = 0.5 * (
            blendshapes_map.get("eyeBlinkLeft", 0.0) + blendshapes_map.get("eyeBlinkRight", 0.0)
        )
        jaw_open = blendshapes_map.get("jawOpen", 0.0)
        suppress_artifact = (blink > 0.52) or (jaw_open > 0.32)

        au_raw = 0.44 * au4 + 0.16 * au1 + 0.25 * au7 + 0.15 * mouth_tight
        if jaw_open > 0.32:
            # 说话或咳嗽时降低面部拉伸对困惑 AU 的误触发
            au_raw *= 0.45

        return float(au_raw), suppress_artifact

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        video_time: float = 0.0,
        wall_ts: Optional[float] = None,
    ) -> Tuple[CVMetricPoint, FrameDebugInfo]:
        """处理单帧 BGR 内存矩阵，输出校准并平滑后的 CVMetricPoint。"""
        now = time.monotonic() if wall_ts is None else float(wall_ts)
        dt = 1.0 / 30.0 if self._prev_wall_ts is None else float(np.clip(now - self._prev_wall_ts, 1e-3, 0.5))
        self._prev_wall_ts = now

        self._fps_timestamps.append(now)
        if len(self._fps_timestamps) >= 2:
            span = max(1e-3, self._fps_timestamps[-1] - self._fps_timestamps[0])
            fps = (len(self._fps_timestamps) - 1) / span
        else:
            fps = 30.0

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = max(self._last_mp_ts_ms + 1, int(round(now * 1000.0)))
        self._last_mp_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            # 未检测到人脸 → 累积离席计时，连续 >= 0.3s 视为离席，困惑分归零
            self._no_face_dur += dt
            self._flow_analyzer.reset()
            calibrating, cal_prog, cal_rem = self._calibrator.update(
                now, 0.0, 0.0, 0.0, valid_neutral_frame=False
            )
            is_away = self._no_face_dur >= 0.30 or len(self._smooth_buf) == 0
            point = CVMetricPoint(
                video_time=round(max(0.0, video_time), 3),
                flow_micro_score=0.0,
                au_confusion_score=0.0,
                yaw=0.0,
                pitch=0.0,
                roll=0.0,
                is_away=True if is_away else False,
                s_cv_calibrated=0.0,
            )
            debug = FrameDebugInfo(
                calibrating=calibrating,
                calibration_progress=cal_prog,
                calibration_remaining_sec=cal_rem,
                face_detected=False,
                is_micro_pulse=False,
                is_apex_frame=False,
                posture_boost=0.0,
                fps=round(fps, 1),
                point=point,
            )
            return point, debug

        self._no_face_dur = 0.0
        lm_list = result.face_landmarks[0]
        landmarks_px = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)

        blendshapes_map: Dict[str, float] = {}
        if result.face_blendshapes:
            for cat in result.face_blendshapes[0]:
                blendshapes_map[cat.category_name] = float(cat.score)

        # 1. AU 困惑特征与伪影门控
        au_raw, suppress_artifact = self.extract_au_features(blendshapes_map)

        # 2. 眉眼对齐 ROI (128x64) 与 Farneback 光流微表情分析
        roi_gray = extract_aligned_brow_eye_roi(frame_bgr, landmarks_px, target_size=(128, 64))
        flow_res: OpticalFlowResult = self._flow_analyzer.update(
            roi_gray, timestamp_sec=now, suppress_blink_or_speech=suppress_artifact
        )

        # 3. 三维头姿解算与离席过滤（|Yaw|>30° 或 Pitch<-25° 持续超过 3 秒 → is_away=True）
        yaw, pitch, roll = self.estimate_head_pose(landmarks_px, w, h)
        if abs(yaw) > 30.0 or pitch < -25.0:
            self._pose_extreme_dur += dt
        else:
            self._pose_extreme_dur = max(0.0, self._pose_extreme_dur - 2.0 * dt)

        is_away = self._pose_extreme_dur > 3.0

        # 双眼外眼角像素间距用于检测身体前倾靠近屏幕
        iod = float(np.linalg.norm(landmarks_px[33] - landmarks_px[263]))

        # 4. 前 15 秒个人中性基线校准
        valid_for_baseline = (not is_away) and (not suppress_artifact) and (abs(yaw) <= 22.0)
        calibrating, cal_prog, cal_rem = self._calibrator.update(
            now, au_raw, flow_res.raw_score, iod, valid_neutral_frame=valid_for_baseline
        )
        au_cal, flow_cal = self._calibrator.calibrate_scores(au_raw, flow_res.raw_score)

        # 正向困惑姿态辅助权重：轻微歪头 (8° <= |Roll| <= 22°) 或前倾靠近屏幕
        posture_boost = 0.0
        if not is_away:
            if 8.0 <= abs(roll) <= 22.0:
                posture_boost += 0.08
            if self._calibrator.baseline_iod > 15.0 and (iod / self._calibrator.baseline_iod) >= 1.12:
                posture_boost += 0.07

        if is_away:
            s_cv_final = 0.0
        else:
            inst_score = float(np.clip(0.55 * au_cal + 0.45 * flow_cal + posture_boost, 0.0, 1.0))
            if not suppress_artifact:
                self._smooth_buf.append((now, inst_score))

            # 剔除超出 5 秒滑窗的历史点
            cutoff = now - self.smooth_window_sec
            while self._smooth_buf and self._smooth_buf[0][0] < cutoff:
                self._smooth_buf.popleft()

            if self._smooth_buf:
                vals = np.array([v for _, v in self._smooth_buf], dtype=np.float32)
                # 中值 + 均值混合平滑，消除眨眼、说话与咳嗽瞬态尖峰
                s_cv_final = float(np.clip(0.60 * float(np.median(vals)) + 0.40 * float(np.mean(vals)), 0.0, 1.0))
            else:
                s_cv_final = inst_score

        point = CVMetricPoint(
            video_time=round(max(0.0, video_time), 3),
            flow_micro_score=round(flow_cal, 4),
            au_confusion_score=round(au_cal, 4),
            yaw=round(yaw, 2),
            pitch=round(pitch, 2),
            roll=round(roll, 2),
            is_away=is_away,
            s_cv_calibrated=round(s_cv_final, 4),
        )
        debug = FrameDebugInfo(
            calibrating=calibrating,
            calibration_progress=round(cal_prog, 3),
            calibration_remaining_sec=round(cal_rem, 1),
            face_detected=True,
            is_micro_pulse=flow_res.is_micro_pulse,
            is_apex_frame=flow_res.is_apex_frame,
            posture_boost=round(posture_boost, 3),
            fps=round(fps, 1),
            point=point,
            roi_gray=flow_res.roi_gray,
            landmarks_px=landmarks_px,
        )
        return point, debug


class WebcamTrackerService:
    """
    后台 30 FPS 端侧视觉采集线程服务（供 FastAPI /api/cv/start 与 /api/cv/stop 调用）
    按约 5 Hz 采样写入会话时序（内部保持 30 FPS 连续光流计算），内存占用极低且绝不存图。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._running: bool = False
        self._session_id: Optional[str] = None
        self._calibrating: bool = False
        self._calibration_progress: float = 0.0
        self._fps: float = 0.0
        self._latest_point: Optional[CVMetricPoint] = None
        self._points_count: int = 0
        self._error: Optional[str] = None

        # 与前端播放器时钟同步状态
        self._base_video_time: float = 0.0
        self._base_wall_ts: float = 0.0
        self._is_playing: bool = True
        self._playback_rate: float = 1.0

    def sync_video_clock(
        self, video_time: float, is_playing: bool = True, playback_rate: float = 1.0
    ) -> None:
        with self._lock:
            self._base_video_time = max(0.0, float(video_time))
            self._base_wall_ts = time.monotonic()
            self._is_playing = bool(is_playing)
            self._playback_rate = max(0.25, float(playback_rate))

    def _current_video_time(self) -> float:
        with self._lock:
            if not self._is_playing:
                return self._base_video_time
            elapsed = max(0.0, time.monotonic() - self._base_wall_ts)
            return self._base_video_time + elapsed * self._playback_rate

    def start(
        self,
        session_id: str,
        on_metric: Callable[[str, CVMetricPoint], None],
        camera_index: int = 0,
        video_path: Optional[str] = None,
        initial_video_time: float = 0.0,
    ) -> CVStatusResponse:
        self.stop()
        self._stop_event.clear()
        with self._lock:
            self._session_id = session_id
            self._running = True
            self._calibrating = True
            self._calibration_progress = 0.0
            self._latest_point = None
            self._points_count = 0
            self._error = None
            self._base_video_time = max(0.0, float(initial_video_time))
            self._base_wall_ts = time.monotonic()
            self._is_playing = True
            self._playback_rate = 1.0

        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(session_id, on_metric, camera_index, video_path),
            daemon=True,
            name="WebcamTracker30FPS",
        )
        self._thread.start()
        # 短暂等待确认设备打开状态
        time.sleep(0.15)
        return self.get_status()

    def stop(self) -> CVStatusResponse:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._running = False
            self._calibrating = False
        return self.get_status()

    def get_status(self) -> CVStatusResponse:
        with self._lock:
            return CVStatusResponse(
                running=self._running,
                session_id=self._session_id,
                calibrating=self._calibrating,
                calibration_progress=self._calibration_progress,
                fps=self._fps,
                latest_point=self._latest_point,
                points_count=self._points_count,
                error=self._error,
            )

    def _capture_loop(
        self,
        session_id: str,
        on_metric: Callable[[str, CVMetricPoint], None],
        camera_index: int,
        video_path: Optional[str],
    ) -> None:
        cap = None
        engine: Optional[WebcamConfusionEngine] = None
        try:
            if video_path:
                cap = cv2.VideoCapture(video_path)
            else:
                cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(camera_index)

            if cap is None or not cap.isOpened():
                with self._lock:
                    self._running = False
                    self._calibrating = False
                    self._error = "无法打开摄像头或测试视频源，已自动退化为交互行为感知模式"
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            engine = WebcamConfusionEngine()
            target_dt = 1.0 / 30.0
            last_emit_ts = 0.0

            while not self._stop_event.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if video_path:
                        # 离线测试视频循环播放
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    with self._lock:
                        self._error = "摄像头视频流中断"
                        self._running = False
                    break

                v_time = self._current_video_time()
                point, debug = engine.process_frame(frame, video_time=v_time, wall_ts=t0)
                # 显式释放当前帧引用，确保原始人脸帧不在任何集合中驻留
                del frame

                emit_now = (t0 - last_emit_ts) >= 0.20  # 每 0.2s 记录一个时序点（内部保持 30FPS 光流）
                with self._lock:
                    self._calibrating = debug.calibrating
                    self._calibration_progress = debug.calibration_progress
                    self._fps = debug.fps
                    self._latest_point = point
                    if emit_now:
                        self._points_count += 1

                if emit_now:
                    last_emit_ts = t0
                    on_metric(session_id, point)

                elapsed = time.monotonic() - t0
                sleep_sec = target_dt - elapsed
                if sleep_sec > 0.001:
                    time.sleep(sleep_sec)
        except Exception as exc:  # pragma: no cover
            with self._lock:
                self._error = f"端侧视觉推理异常: {exc}"
                self._running = False
                self._calibrating = False
        finally:
            if cap is not None:
                cap.release()
            if engine is not None:
                engine.close()


def draw_demo_hud(frame_bgr: np.ndarray, debug: FrameDebugInfo) -> np.ndarray:
    """在本地 --demo 预览窗口绘制实时指标叠加面板（仅显示在屏幕窗口，绝不落盘）。"""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    pt = debug.point

    # 绘制眉眼特征点连线提示
    if debug.landmarks_px is not None:
        for idx in [33, 133, 263, 362, 70, 105, 107, 300, 334, 336]:
            if idx < len(debug.landmarks_px):
                px, py = int(debug.landmarks_px[idx, 0]), int(debug.landmarks_px[idx, 1])
                cv2.circle(vis, (px, py), 2, (0, 255, 180), -1)

    # 左上角半透明仪表盘背景
    overlay = vis.copy()
    cv2.rectangle(overlay, (12, 12), (390, 232), (20, 24, 32), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

    # 1. Calibration(15s) 状态
    if debug.calibrating:
        cal_text = f"Calibration(15s): {int(debug.calibration_progress * 100)}% ({debug.calibration_remaining_sec:.1f}s)"
        cal_color = (0, 210, 255)
    else:
        cal_text = "Calibration(15s): LOCKED (Personal Neutral)"
        cal_color = (100, 245, 140)
    cv2.putText(vis, cal_text, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, cal_color, 1, cv2.LINE_AA)

    # 2. Flow / AU 实时读数与 Apex 微表情脉冲提示
    pulse_tag = " [APEX!]" if debug.is_apex_frame else (" [PULSE]" if debug.is_micro_pulse else "")
    cv2.putText(
        vis,
        f"Flow(Micro): {pt.flow_micro_score:.2f}{pulse_tag}   FPS: {debug.fps:.1f}",
        (24, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"AU(AU1/4/7): {pt.au_confusion_score:.2f}   Posture+: {debug.posture_boost:.2f}",
        (24, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    # 3. HeadPose 与 Away 状态
    cv2.putText(
        vis,
        f"HeadPose Y/P/R: {pt.yaw:+.1f} / {pt.pitch:+.1f} / {pt.roll:+.1f} deg",
        (24, 124),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (210, 220, 255),
        1,
        cv2.LINE_AA,
    )
    away_color = (70, 90, 255) if pt.is_away else (120, 235, 130)
    away_str = "YES (Filtered -> 0.0)" if pt.is_away else ("NO (Tracking)" if debug.face_detected else "NO FACE")
    cv2.putText(
        vis,
        f"Away: {away_str}",
        (24, 152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        away_color,
        2 if pt.is_away else 1,
        cv2.LINE_AA,
    )

    # 4. S_cv 进度条
    bar_color = (80, 220, 120) if pt.s_cv_calibrated < 0.45 else ((0, 190, 255) if pt.s_cv_calibrated < 0.70 else (70, 80, 255))
    cv2.putText(
        vis,
        f"S_cv(Calibrated): {pt.s_cv_calibrated:.2f}",
        (24, 184),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        bar_color,
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(vis, (24, 196), (370, 214), (65, 70, 80), -1)
    fill_w = int(round(346 * float(np.clip(pt.s_cv_calibrated, 0.0, 1.0))))
    if fill_w > 0:
        cv2.rectangle(vis, (24, 196), (24 + fill_w, 214), bar_color, -1)

    # 右上角嵌入 128x64 对齐后的眉眼 ROI 灰度预览窗
    if debug.roi_gray is not None:
        roi_bgr = cv2.cvtColor(debug.roi_gray, cv2.COLOR_GRAY2BGR)
        rh, rw = roi_bgr.shape[:2]
        if w > rw + 24 and h > rh + 36:
            x0, y0 = w - rw - 16, 28
            vis[y0 : y0 + rh, x0 : x0 + rw] = roi_bgr
            cv2.rectangle(vis, (x0 - 1, y0 - 1), (x0 + rw + 1, y0 + rh + 1), (0, 220, 180), 1)
            cv2.putText(
                vis,
                "Aligned Brow-Eye ROI",
                (x0 - 8, y0 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (0, 220, 180),
                1,
                cv2.LINE_AA,
            )

    cv2.putText(
        vis,
        "Press 'q' or ESC to quit | Privacy: In-Memory Only (Zero Frame Saved)",
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return vis


def run_cli_demo(
    video_path: Optional[str] = None,
    camera_index: int = 0,
    max_frames: int = 0,
    headless: bool = False,
) -> int:
    """运行端侧 CV 独立演示（支持本地摄像头 --demo 或离线视频 --video <test.mp4>）。"""
    if video_path:
        cap = cv2.VideoCapture(video_path)
        source_desc = f"video={video_path}"
    else:
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
        source_desc = f"camera_index={camera_index}"

    if not cap.isOpened():
        print(
            f"[ERROR] 无法打开视频源 ({source_desc})。"
            f"若当前机器未连接摄像头，请使用 --video <test.mp4> 运行离线测试模式。",
            file=sys.stderr,
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    engine = WebcamConfusionEngine()
    print(f"[INFO] 端侧 CV 引擎已启动 ({source_desc}) | 目标帧率: 30 FPS | 内存零落盘隐私保护已开启")

    frame_idx = 0
    start_wall = time.monotonic()
    try:
        while True:
            t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                if video_path and max_frames > 0 and frame_idx < max_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            video_sec = time.monotonic() - start_wall
            point, debug = engine.process_frame(frame, video_time=video_sec, wall_ts=t0)
            frame_idx += 1

            if frame_idx == 1 or frame_idx % 30 == 0:
                print(
                    f"[Frame {frame_idx:04d} | t={point.video_time:5.1f}s] "
                    f"Calib={'YES' if debug.calibrating else 'NO '}({int(debug.calibration_progress*100):3d}%) | "
                    f"Flow={point.flow_micro_score:.2f} | AU={point.au_confusion_score:.2f} | "
                    f"Pose=({point.yaw:+.1f},{point.pitch:+.1f},{point.roll:+.1f}) | "
                    f"Away={point.is_away} | S_cv={point.s_cv_calibrated:.2f} | FPS={debug.fps:.1f}"
                )

            if not headless:
                hud = draw_demo_hud(frame, debug)
                cv2.imshow("End-Side CV Confusion Demo (30 FPS)", hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                # 模拟 30 FPS 节拍或全速离线验证
                elapsed = time.monotonic() - t0
                if elapsed < (1.0 / 30.0):
                    time.sleep(max(0.0, (1.0 / 30.0) - elapsed))

            del frame

            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        engine.close()
        if not headless:
            cv2.destroyAllWindows()

    print(f"[OK] 演示结束，共处理 {frame_idx} 帧，零原始图像落盘。")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="30 FPS 端侧视觉困惑感知引擎独立验证工具")
    parser.add_argument("--demo", action="store_true", help="打开本地摄像头实时叠加显示困惑感知面板")
    parser.add_argument("--video", type=str, default=None, help="离线视频测试路径（无摄像头环境下验证）")
    parser.add_argument("--camera", type=int, default=0, help="摄像头设备索引，默认 0")
    parser.add_argument("--max-frames", type=int, default=0, help="处理指定帧数后自动退出（用于自动化自测）")
    parser.add_argument("--headless", action="store_true", help="无 GUI 窗口模式（用于命令行与 CI 验证）")
    args = parser.parse_args()

    if not args.demo and not args.video:
        parser.print_help()
        sys.exit(0)

    code = run_cli_demo(
        video_path=args.video,
        camera_index=args.camera,
        max_frames=args.max_frames,
        headless=args.headless,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
