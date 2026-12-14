from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

import numpy as np


class PupilLuminanceDeconfounder:
    """
    耦合 <video> 画面实时亮度的『认知瞳孔残差』解耦器：
      1. 用恒定虹膜外径 (~11.7mm) 做无量纲归一化标尺 r(t) = D_pupil / D_iris，消除身体前后移动影响；
      2. 在前 15 秒校准期在线拟合屏幕亮度 L_screen(t-τ) 与面部照度 L_face(t) 的对光反射线性基线；
      3. 输出剔除 PPT 翻页亮暗干扰后的纯净认知瞳孔正残差 Δr_cog(t) ∈ [0, 1]。
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._calib_samples: Deque[Tuple[Optional[float], float, float]] = deque(maxlen=600)
        self._weights: Optional[np.ndarray] = None
        self._face_weights: Optional[np.ndarray] = None
        self._screen_luma_buf: Deque[Tuple[float, float]] = deque(maxlen=30)

    def update_screen_luma(self, wall_ts: float, screen_luma: float) -> None:
        if np.isfinite(screen_luma) and 0.0 <= screen_luma <= 1.0:
            self._screen_luma_buf.append((wall_ts, screen_luma))

    def _delayed_screen_luma(self, wall_ts: float, delay_sec: float = 0.30) -> Optional[float]:
        if not self._screen_luma_buf:
            return None
        target_ts = wall_ts - delay_sec
        best = min(self._screen_luma_buf, key=lambda item: abs(item[0] - target_ts))
        return best[1] if abs(best[0] - target_ts) <= 3.0 else None

    @staticmethod
    def _ridge(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
        design = np.column_stack([features, np.ones(len(targets))])
        reg = 0.05 * np.eye(design.shape[1])
        reg[-1, -1] = 1e-4
        return np.linalg.solve(design.T @ design + reg, design.T @ targets)

    def _fit_baseline(self) -> None:
        # 校准结束时只拟合一次。无屏幕数据、恒定亮度或数据中断时只用实测面部照度。
        samples = np.asarray(self._calib_samples, dtype=np.float64)
        self._calib_samples.clear()
        if len(samples) < 12:
            return
        self._face_weights = self._ridge(samples[:, 1], samples[:, 2])
        self._weights = self._face_weights
        observed = samples[np.isfinite(samples[:, 0])]
        if len(observed) >= 12 and np.ptp(observed[:, 0]) > 1e-3:
            self._weights = self._ridge(observed[:, :2], observed[:, 2])

    @staticmethod
    def estimate_pupil_iris_ratio(
        gray_face_or_eye: Optional[np.ndarray],
        landmarks_px: np.ndarray,
        glare_ratio: float = 0.0,
    ) -> Tuple[float, float]:
        """
        基于 MediaPipe Iris 关键点 (左眼 468..472, 右眼 473..477) 测量虹膜像素外径，
        并在虹膜圆内估计暗瞳孔像素比例（若镜片高反光则返回低置信度 0）。
        """
        if glare_ratio > 0.12 or gray_face_or_eye is None or len(landmarks_px) < 478:
            return 0.38, 0.0

        h, w = gray_face_or_eye.shape[:2]
        ratios: List[float] = []
        confs: List[float] = []

        for center_idx, rim_indices in [(468, [469, 470, 471, 472]), (473, [474, 475, 476, 477])]:
            cx, cy = landmarks_px[center_idx]
            rim_pts = landmarks_px[rim_indices]
            iris_rad = float(np.mean(np.linalg.norm(rim_pts - np.array([cx, cy]), axis=1)))
            if iris_rad < 3.5:
                continue

            x1 = max(0, int(round(cx - iris_rad)))
            x2 = min(w, int(round(cx + iris_rad)))
            y1 = max(0, int(round(cy - iris_rad)))
            y2 = min(h, int(round(cy + iris_rad)))
            if (x2 - x1) < 6 or (y2 - y1) < 6:
                continue

            patch = gray_face_or_eye[y1:y2, x1:x2].astype(np.float32)
            p_low = float(np.percentile(patch, 15))
            p_high = float(np.percentile(patch, 85))
            contrast = (p_high - p_low) / 255.0
            if contrast < 0.08:
                continue

            thresh = p_low + 0.38 * (p_high - p_low)
            dark_frac = float(np.mean(patch <= thresh))
            est_ratio = float(np.clip(np.sqrt(max(0.04, dark_frac)), 0.22, 0.72))
            ratios.append(est_ratio)
            confs.append(min(1.0, contrast * 3.5))

        if not ratios:
            return 0.38, 0.0
        return float(np.mean(ratios)), float(np.mean(confs))

    def compute_residual(
        self,
        pupil_iris_ratio: float,
        measurement_conf: float,
        face_luma_norm: float,
        wall_ts: float,
        calibrating: bool,
    ) -> float:
        if measurement_conf < 0.20:
            return 0.0

        l_scr = self._delayed_screen_luma(wall_ts)
        l_face = float(np.clip(face_luma_norm, 0.0, 1.0))

        if calibrating:
            self._calib_samples.append((l_scr, l_face, pupil_iris_ratio))
            return 0.0

        if self._calib_samples:
            self._fit_baseline()
        if self._weights is not None and len(self._weights) == 3 and l_scr is not None:
            expected_r = float(self._weights @ [l_scr, l_face, 1.0])
        elif self._face_weights is not None:
            expected_r = float(self._face_weights @ [l_face, 1.0])
        else:
            expected_r = 0.39 - 0.05 * l_face

        raw_res = max(0.0, pupil_iris_ratio - expected_r)
        scaled = float(np.clip((raw_res / 0.08) * measurement_conf, 0.0, 1.0))
        return round(scaled, 4)


class GazeScreenMapper:
    """根据头姿和虹膜相对位置估计屏幕视线、水平回扫率和持续离屏状态。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._gaze_trace: Deque[Tuple[float, float, float]] = deque(maxlen=60)  # (ts, sx, sy)
        self._ema_sx: Optional[float] = None
        self._ema_sy: Optional[float] = None
        self._out_screen_dur: float = 0.0
        self._prev_ts: Optional[float] = None

    @staticmethod
    def extract_eye_head_vector(landmarks_px: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
        """提取 4D 虹膜-头姿耦合视线特征 [iris_dx, iris_dy, yaw_norm, pitch_norm]。"""
        if len(landmarks_px) >= 478:
            # 左眼角 [33, 133] 中心与左虹膜 468；右眼角 [362, 263] 中心与右虹膜 473
            l_mid = 0.5 * (landmarks_px[33] + landmarks_px[133])
            l_w = float(np.linalg.norm(landmarks_px[133] - landmarks_px[33])) + 1e-5
            l_off = (landmarks_px[468] - l_mid) / l_w

            r_mid = 0.5 * (landmarks_px[362] + landmarks_px[263])
            r_w = float(np.linalg.norm(landmarks_px[263] - landmarks_px[362])) + 1e-5
            r_off = (landmarks_px[473] - r_mid) / r_w

            iris_dx = float(0.5 * (l_off[0] + r_off[0]))
            iris_dy = float(0.5 * (l_off[1] + r_off[1]))
        else:
            iris_dx, iris_dy = 0.0, 0.0

        return np.array([iris_dx, iris_dy, yaw / 35.0, pitch / 30.0], dtype=np.float64)

    def map_gaze(
        self,
        landmarks_px: np.ndarray,
        yaw: float,
        pitch: float,
        wall_ts: float,
    ) -> Tuple[float, float, bool, float]:
        iris_dx, iris_dy, yaw_norm, pitch_norm = self.extract_eye_head_vector(landmarks_px, yaw, pitch)
        sx = 0.5 - 0.65 * yaw_norm - 1.35 * iris_dx
        sy = 0.5 - 0.70 * pitch_norm + 1.50 * iris_dy

        dt = 1.0 / 30.0 if self._prev_ts is None else max(1e-3, min(0.5, wall_ts - self._prev_ts))
        self._prev_ts = wall_ts

        is_outside = (sx < -0.18) or (sx > 1.18) or (sy < -0.18) or (sy > 1.22)
        if is_outside:
            self._out_screen_dur += dt
        else:
            self._out_screen_dur = max(0.0, self._out_screen_dur - 2.0 * dt)
        out_of_screen_away = self._out_screen_dur > 3.0

        sx_raw = float(np.clip(sx, 0.0, 1.0))
        sy_raw = float(np.clip(sy, 0.0, 1.0))
        if self._ema_sx is None or self._ema_sy is None:
            self._ema_sx, self._ema_sy = sx_raw, sy_raw
        else:
            self._ema_sx = 0.65 * self._ema_sx + 0.35 * sx_raw
            self._ema_sy = 0.65 * self._ema_sy + 0.35 * sy_raw
        sx_clamped = float(self._ema_sx)
        sy_clamped = float(self._ema_sy)
        self._gaze_trace.append((wall_ts, sx_clamped, sy_clamped))
        while self._gaze_trace and (wall_ts - self._gaze_trace[0][0]) > 4.0:
            self._gaze_trace.popleft()

        # 计算水平反复回扫率 (Regressive Saccades): 滤除关键点微抖动后检测显著水平回跳 (Δx < -0.075)
        regressions = 0
        pts = list(self._gaze_trace)
        for i in range(3, len(pts)):
            dx = pts[i][1] - pts[i - 3][1]
            dy = abs(pts[i][2] - pts[i - 3][2])
            if dx < -0.075 and dy < 0.065:
                regressions += 1
        reg_rate = float(np.clip(regressions / max(5.0, len(pts) * 0.25), 0.0, 1.0))

        return round(sx_clamped, 3), round(sy_clamped, 3), out_of_screen_away, round(reg_rate, 4)
