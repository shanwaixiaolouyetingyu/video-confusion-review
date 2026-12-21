from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from backend.cv_engine.signal_enhancer import TemporalBandpassAmplifier

NODE_NAMES = [
    "brow_glabella",        # 0: 眉心印堂挤压 (AU4/AU1)
    "left_periocular",      # 1: 左眼睑眯眼与眨眼节律 (AU7 + EAR)
    "right_periocular",     # 2: 右眼睑眯眼与眨眼节律 (AU7 + EAR)
    "midface_nasolabial",   # 3: 鼻翼与面中牵拉 (AU6/AU9)
    "mouth_jaw",            # 4: 口唇紧抿咬唇与微张 (AU23/24/26，不受眼镜遮挡)
    "head_pose_freeze",     # 5: 三维头姿前倾/歪头与 2-4s 认知冻结定格
    "hand_over_face",       # 6: 手脸接触交互（托腮沉思 / 挠头 / 扶镜框）
]
NUM_ANATOMICAL_NODES = 7
NODE_FEAT_DIM = 16


@dataclass
class HolisticCueSummary:
    node_features: np.ndarray          # shape (7, 16), float32 -> 送入 4层多头 ST-GAT
    brow_squeeze: float
    mouth_press: float
    cognitive_freeze: float
    blink_burst: float
    forward_lean: float
    hand_on_face: float
    speech_artifact: bool
    zoning_out_score: float = 0.0
    is_zoning_out: bool = False


class AnatomicalNodeExtractor:
    """
    提取全脸 + 眼动节律 + 头姿定格 + 手脸交互的 7 节点解剖分区拓扑特征 (7 × 16)，
    彻底突破“单看眉毛”在面无表情或戴眼镜人群上的局限。
    """

    def __init__(self, fps: float = 30.0) -> None:
        self._bandpass = TemporalBandpassAmplifier(num_channels=12, fs=fps, low_hz=0.4, high_hz=4.0, gain=1.8)
        self.reset()

    def reset(self) -> None:
        self._bandpass.reset()
        self._motion_hist: Deque[Tuple[float, float, float, float]] = deque(maxlen=120)  # (ts, yaw, pitch, ear)
        self._droopy_hist: Deque[Tuple[float, float]] = deque(maxlen=360)  # (ts, droopy_flag)
        self._blink_timestamps: Deque[float] = deque(maxlen=30)
        self._prev_blinking: bool = False
        self._last_blink_ts: float = 0.0
        self._baseline_iod: float = 72.0
        self._iod_buf: Deque[float] = deque(maxlen=150)

    def set_baseline_iod(self, iod: float) -> None:
        if iod > 15.0:
            self._baseline_iod = float(iod)

    @staticmethod
    def _eye_aspect_ratio(lms: np.ndarray, outer_idx: int, inner_idx: int, top_idx: int, bot_idx: int) -> float:
        horiz = float(np.linalg.norm(lms[outer_idx] - lms[inner_idx])) + 1e-6
        vert = float(np.linalg.norm(lms[top_idx] - lms[bot_idx]))
        return float(np.clip(vert / horiz, 0.0, 0.65))

    @staticmethod
    def _detect_hand_over_face_heuristic(
        frame_bgr: Optional[np.ndarray],
        lms: np.ndarray,
        blendshapes: Dict[str, float],
    ) -> Tuple[float, float, float]:
        """
        检测下颌托腮 (chin_rest)、额角挠头/扶镜 (temple_touch) 信号：
          结合下颌/脸颊区域肤色连通面积突增与嘴部/面颊非对称受压特征（零额外模型开销，实时稳健）。
        """
        chin_push = blendshapes.get("mouthShrugLower", 0.0) * 0.7 + blendshapes.get("cheekPuff", 0.0) * 0.3
        asym_cheek = abs(blendshapes.get("cheekSquintLeft", 0.0) - blendshapes.get("cheekSquintRight", 0.0))

        skin_chin_ratio = 0.0
        if frame_bgr is not None and frame_bgr.size > 0 and len(lms) >= 300:
            h, w = frame_bgr.shape[:2]
            chin_pt = lms[152]
            iod = float(np.linalg.norm(lms[33] - lms[263]))
            x1 = max(0, int(chin_pt[0] - 0.55 * iod))
            x2 = min(w, int(chin_pt[0] + 0.55 * iod))
            y1 = max(0, int(chin_pt[1] - 0.10 * iod))
            y2 = min(h, int(chin_pt[1] + 0.55 * iod))
            if (x2 - x1) > 12 and (y2 - y1) > 12:
                patch = frame_bgr[y1:y2, x1:x2]
                ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
                # YCrCb 典型皮肤色域 (下巴下方原本是衣服/背景，托腮时出现大面积手部皮肤)
                skin_mask = (
                    (ycrcb[:, :, 1] >= 133)
                    & (ycrcb[:, :, 1] <= 175)
                    & (ycrcb[:, :, 2] >= 77)
                    & (ycrcb[:, :, 2] <= 128)
                )
                skin_chin_ratio = float(np.mean(skin_mask))

        # 下巴下方出现高比例手部皮肤 + 下唇上推/单侧脸颊受挤压 → 托腮沉思高响应
        chin_rest = float(np.clip(0.55 * max(0.0, (skin_chin_ratio - 0.35) / 0.45) + 0.45 * chin_push, 0.0, 1.0))
        temple_touch = float(np.clip(asym_cheek * 1.8, 0.0, 1.0))
        combined = float(np.clip(max(chin_rest, 0.8 * temple_touch), 0.0, 1.0))
        return combined, chin_rest, temple_touch

    def extract(
        self,
        landmarks_px: np.ndarray,
        blendshapes: Dict[str, float],
        yaw: float,
        pitch: float,
        roll: float,
        wall_ts: float,
        frame_bgr: Optional[np.ndarray] = None,
        regressive_saccade: float = 0.0,
        pupil_residual: float = 0.0,
    ) -> HolisticCueSummary:
        iod = float(np.linalg.norm(landmarks_px[33] - landmarks_px[263])) + 1e-5
        if len(self._iod_buf) < 90 and abs(yaw) < 20.0:
            self._iod_buf.append(iod)
            self._baseline_iod = float(np.median(self._iod_buf))

        # 原始核心面部动作系数 (12维送入 0.4-4Hz 带通微动放大器)
        raw_12 = np.array(
            [
                blendshapes.get("browDownLeft", 0.0),
                blendshapes.get("browDownRight", 0.0),
                blendshapes.get("browInnerUp", 0.0),
                blendshapes.get("eyeSquintLeft", 0.0),
                blendshapes.get("eyeSquintRight", 0.0),
                blendshapes.get("cheekSquintLeft", 0.0),
                blendshapes.get("cheekSquintRight", 0.0),
                blendshapes.get("noseSneerLeft", 0.0) + blendshapes.get("noseSneerRight", 0.0),
                blendshapes.get("mouthPressLeft", 0.0),
                blendshapes.get("mouthPressRight", 0.0),
                blendshapes.get("mouthRollLower", 0.0) + blendshapes.get("mouthPucker", 0.0),
                blendshapes.get("mouthShrugLower", 0.0),
            ],
            dtype=np.float32,
        )
        amp_12 = np.clip(self._bandpass.update(raw_12), 0.0, 1.2)

        # 眼睑开合度与眨眼动力学（凝视眨眼抑制 → 爆发连眨）
        ear_l = self._eye_aspect_ratio(landmarks_px, 33, 133, 159, 145)
        ear_r = self._eye_aspect_ratio(landmarks_px, 263, 362, 386, 374)
        ear_mean = 0.5 * (ear_l + ear_r)
        blink_bs = 0.5 * (blendshapes.get("eyeBlinkLeft", 0.0) + blendshapes.get("eyeBlinkRight", 0.0))
        is_blinking = (blink_bs > 0.48) or (ear_mean < 0.16)

        if is_blinking and not self._prev_blinking:
            self._blink_timestamps.append(wall_ts)
            self._last_blink_ts = wall_ts
        self._prev_blinking = is_blinking

        # 最近 3.5 秒内的连环快眨次数 (Blink Burst)
        recent_blinks = sum(1 for t in self._blink_timestamps if wall_ts - t <= 3.5)
        blink_burst = float(np.clip((recent_blinks - 1) / 3.0, 0.0, 1.0))
        stare_no_blink_sec = wall_ts - self._last_blink_ts if self._last_blink_ts > 0 else 0.0

        # 认知冻结定格检测 (Cognitive Freezing): 3s 窗口内头姿与眼裂方差极小且紧盯屏幕
        self._motion_hist.append((wall_ts, yaw, pitch, ear_mean))
        while self._motion_hist and (wall_ts - self._motion_hist[0][0]) > 3.2:
            self._motion_hist.popleft()

        if len(self._motion_hist) >= 15 and abs(yaw) < 22.0 and pitch > -18.0:
            arr_m = np.array([[ y, p, e * 100.0 ] for _, y, p, e in self._motion_hist], dtype=np.float32)
            motion_std = float(np.mean(np.std(arr_m, axis=0)))
            freeze_raw = math.exp(-motion_std / 0.65)
            if stare_no_blink_sec >= 2.0:
                freeze_raw = min(1.0, freeze_raw + 0.25)
            cognitive_freeze = float(np.clip(freeze_raw, 0.0, 1.0))
        else:
            cognitive_freeze = 0.0

        # 身体前倾距离比 & 歪头思考
        lean_ratio = float(iod / max(20.0, self._baseline_iod))
        forward_lean = float(np.clip((lean_ratio - 1.05) / 0.22, 0.0, 1.0))
        head_tilt_think = 1.0 if (8.0 <= abs(roll) <= 22.0) else max(0.0, 1.0 - abs(abs(roll) - 15.0) / 15.0)

        # 口唇紧抿、咬唇、不对称抽动 vs 说话/打哈欠伪影区分
        jaw_open = blendshapes.get("jawOpen", 0.0)
        mouth_funnel = blendshapes.get("mouthFunnel", 0.0)
        speech_or_yawn = (jaw_open > 0.30) or (jaw_open > 0.18 and mouth_funnel > 0.25)

        mouth_press = float(
            np.clip(
                0.45 * (0.5 * (amp_12[8] + amp_12[9]))
                + 0.35 * (0.5 * amp_12[10])
                + 0.20 * amp_12[11],
                0.0,
                1.0,
            )
        )
        # PERCLOS 低唤醒眼睑下垂/慢眨眼比例 (12 秒滑窗)
        is_droopy = 1.0 if (ear_mean < 0.19 or blink_bs > 0.42) else 0.0
        self._droopy_hist.append((wall_ts, is_droopy))
        while self._droopy_hist and (wall_ts - self._droopy_hist[0][0]) > 12.0:
            self._droopy_hist.popleft()
        perclos = float(np.mean([v for _, v in self._droopy_hist])) if len(self._droopy_hist) >= 8 else 0.0

        # 微张发愣 (呆滞微张 0.08~0.20 且无说话韵律)
        dazed_gape = 1.0 if (0.08 <= jaw_open <= 0.22 and cognitive_freeze > 0.4) else 0.0
        asym_mouth = abs(blendshapes.get("mouthSmileLeft", 0.0) - blendshapes.get("mouthSmileRight", 0.0)) + abs(
            blendshapes.get("mouthDimpleLeft", 0.0) - blendshapes.get("mouthDimpleRight", 0.0)
        )

        # 眉心几何间距收缩比
        brow_dist_norm = float(np.linalg.norm(landmarks_px[107] - landmarks_px[336])) / iod
        brow_squeeze = float(np.clip(0.50 * (amp_12[0] + amp_12[1]) * 0.5 + 0.30 * amp_12[2] + 0.20 * max(0.0, 0.42 - brow_dist_norm) * 3.0, 0.0, 1.0))

        # 放空发呆解耦评分（仅在眉口努力低且无视线回扫时触发）
        low_facial_effort = (brow_squeeze < 0.20) and (mouth_press < 0.20) and (regressive_saccade < 0.08)
        blank_stare = 1.0 if (cognitive_freeze > 0.72 and low_facial_effort) else 0.0
        zoning_out_score = float(
            np.clip(
                0.55 * min(1.0, perclos / 0.35)
                + 0.25 * dazed_gape
                + 0.20 * blank_stare,
                0.0,
                1.0,
            )
        )
        is_zoning_out = (zoning_out_score >= 0.58) and low_facial_effort

        # 手脸交互（托腮 / 挠头）
        hand_score, chin_rest, temple_touch = self._detect_hand_over_face_heuristic(frame_bgr, landmarks_px, blendshapes)

        # 组装 (7, 16) 节点特征矩阵供 ST-GAT 使用
        nodes = np.zeros((NUM_ANATOMICAL_NODES, NODE_FEAT_DIM), dtype=np.float32)

        # Node 0: Brow / Glabella
        nodes[0, :6] = [amp_12[0], amp_12[1], amp_12[2], brow_squeeze, brow_dist_norm, abs(amp_12[0] - amp_12[1])]
        # Node 1: Left Periocular
        nodes[1, :7] = [amp_12[3], ear_l, blink_bs, blink_burst, min(1.0, stare_no_blink_sec / 5.0), regressive_saccade, pupil_residual]
        # Node 2: Right Periocular
        nodes[2, :7] = [amp_12[4], ear_r, blink_bs, blink_burst, min(1.0, stare_no_blink_sec / 5.0), regressive_saccade, pupil_residual]
        # Node 3: Midface / Nasolabial
        nodes[3, :5] = [amp_12[5], amp_12[6], 0.5 * amp_12[7], abs(amp_12[5] - amp_12[6]), float(speech_or_yawn)]
        # Node 4: Mouth / Jaw (抗眼镜遮挡主力)
        nodes[4, :8] = [amp_12[8], amp_12[9], 0.5 * amp_12[10], amp_12[11], mouth_press, asym_mouth, dazed_gape, jaw_open]
        # Node 5: 3D Head Pose & Cognitive Freezing
        nodes[5, :8] = [
            yaw / 45.0,
            pitch / 45.0,
            roll / 45.0,
            forward_lean,
            lean_ratio - 1.0,
            head_tilt_think,
            cognitive_freeze,
            float(abs(yaw) > 30.0 or pitch < -25.0),
        ]
        # Node 6: Hand-Over-Face Gesture
        nodes[6, :5] = [hand_score, chin_rest, temple_touch, forward_lean * hand_score, float(hand_score > 0.45)]

        return HolisticCueSummary(
            node_features=nodes,
            brow_squeeze=round(brow_squeeze, 4),
            mouth_press=round(mouth_press, 4),
            cognitive_freeze=round(cognitive_freeze, 4),
            blink_burst=round(blink_burst, 4),
            forward_lean=round(forward_lean, 4),
            hand_on_face=round(hand_score, 4),
            speech_artifact=speech_or_yawn,
            zoning_out_score=round(zoning_out_score, 4),
            is_zoning_out=bool(is_zoning_out),
        )
