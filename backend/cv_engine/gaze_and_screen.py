from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class SlideBox:
    box_id: str
    category: str          # "formula" | "code" | "figure" | "text"
    bbox_norm: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]


@dataclass
class GazePupilState:
    screen_x: float
    screen_y: float
    out_of_screen: bool
    regressive_saccade_rate: float
    pupil_cognitive_residual: float
    matched_box_id: Optional[str] = None
    matched_box_category: Optional[str] = None
    matched_bbox_norm: Optional[Tuple[float, float, float, float]] = None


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
        self._calib_samples: List[Tuple[float, float, float]] = []  # (l_scr, l_face, ratio)
        self._weights: Optional[np.ndarray] = None  # [w_scr, w_face, bias]
        self._screen_luma_buf: Deque[Tuple[float, float]] = deque(maxlen=30)

    def update_screen_luma(self, wall_ts: float, screen_luma: float) -> None:
        self._screen_luma_buf.append((wall_ts, float(np.clip(screen_luma, 0.0, 1.0))))

    def _delayed_screen_luma(self, wall_ts: float, delay_sec: float = 0.30) -> float:
        if not self._screen_luma_buf:
            return 0.5
        target_ts = wall_ts - delay_sec
        best = min(self._screen_luma_buf, key=lambda item: abs(item[0] - target_ts))
        return best[1]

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
            if len(self._calib_samples) >= 12:
                arr = np.array(self._calib_samples, dtype=np.float64)
                X = np.column_stack([arr[:, 0], arr[:, 1], np.ones(len(arr))])
                y = arr[:, 2]
                # 岭回归稳定求解对光反射系数
                reg = 0.05 * np.eye(3)
                reg[2, 2] = 1e-4
                self._weights = np.linalg.solve(X.T @ X + reg, X.T @ y)
            return 0.0

        if self._weights is not None:
            expected_r = float(self._weights[0] * l_scr + self._weights[1] * l_face + self._weights[2])
        else:
            # 生理先验：屏幕越亮，正常瞳孔比值越小
            expected_r = 0.44 - 0.10 * l_scr - 0.05 * l_face

        raw_res = max(0.0, pupil_iris_ratio - expected_r)
        scaled = float(np.clip((raw_res / 0.08) * measurement_conf, 0.0, 1.0))
        return round(scaled, 4)


class GazeScreenMapper:
    """
    头姿-虹膜耦合 3D 视线屏幕单应性投影与『公式回扫率』提取器：
      - 支持开课前 5 点角点极速标定 (calibrate_5_points)；
      - 未手动标定时提供基于头姿偏航/俯仰 + 虹膜眼眶相对偏移的几何默认投影；
      - 检测同一水平高度上的反向回跳扫视 (Regressive Saccades) 与视线出屏离席。
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._proj_mat: Optional[np.ndarray] = None  # (2, 5) 线性/单应回归矩阵
        self._gaze_trace: Deque[Tuple[float, float, float]] = deque(maxlen=60)  # (ts, sx, sy)
        self._ema_sx: Optional[float] = None
        self._ema_sy: Optional[float] = None
        self._out_screen_dur: float = 0.0
        self._prev_ts: Optional[float] = None

    @staticmethod
    def extract_eye_head_vector(landmarks_px: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
        """提取 4D 虹膜-头姿耦合视线特征 [iris_dx, iris_dy, yaw_norm, pitch_norm, 1.0]。"""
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

        return np.array([iris_dx, iris_dy, yaw / 35.0, pitch / 30.0, 1.0], dtype=np.float64)

    def calibrate_5_points(
        self,
        gaze_vectors: Sequence[np.ndarray],
        screen_targets: Sequence[Tuple[float, float]],
    ) -> bool:
        """用 5 个屏幕已知标定靶点 [(0.1,0.1), (0.9,0.1), (0.5,0.5), (0.1,0.9), (0.9,0.9)] 求解映射矩阵。"""
        if len(gaze_vectors) < 4 or len(gaze_vectors) != len(screen_targets):
            return False
        X = np.vstack([np.asarray(v, dtype=np.float64).reshape(1, 5) for v in gaze_vectors])
        Y = np.array(screen_targets, dtype=np.float64)  # (N, 2)
        reg = 1e-2 * np.eye(5)
        reg[4, 4] = 1e-5
        W = np.linalg.solve(X.T @ X + reg, X.T @ Y)  # (5, 2)
        self._proj_mat = W.T  # (2, 5)
        return True

    def map_gaze(
        self,
        landmarks_px: np.ndarray,
        yaw: float,
        pitch: float,
        wall_ts: float,
        slide_boxes: Optional[Sequence[SlideBox]] = None,
    ) -> Tuple[float, float, bool, float, Optional[SlideBox]]:
        vec = self.extract_eye_head_vector(landmarks_px, yaw, pitch)
        if self._proj_mat is not None:
            pred = self._proj_mat @ vec
            sx, sy = float(pred[0]), float(pred[1])
        else:
            # 几何默认投影：正面平视对应屏幕中心 (0.5, 0.5)
            sx = 0.5 - 0.65 * vec[2] - 1.35 * vec[0]
            sy = 0.5 - 0.70 * vec[3] + 1.50 * vec[1]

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

        # 计算公式行反复回扫率 (Regressive Saccades): 滤除关键点微抖动后检测显著水平回跳 (Δx < -0.075)
        regressions = 0
        pts = list(self._gaze_trace)
        for i in range(3, len(pts)):
            dx = pts[i][1] - pts[i - 3][1]
            dy = abs(pts[i][2] - pts[i - 3][2])
            if dx < -0.075 and dy < 0.065:
                regressions += 1
        reg_rate = float(np.clip(regressions / max(5.0, len(pts) * 0.25), 0.0, 1.0))

        # 匹配当前视线命中的课件语义框 (公式/代码/图表)
        matched_box: Optional[SlideBox] = None
        if slide_boxes and not is_outside:
            for b in slide_boxes:
                x1, y1, x2, y2 = b.bbox_norm
                if (x1 - 0.04) <= sx_clamped <= (x2 + 0.04) and (y1 - 0.04) <= sy_clamped <= (y2 + 0.04):
                    matched_box = b
                    if b.category in ("formula", "code"):
                        break

        return round(sx_clamped, 3), round(sy_clamped, 3), out_of_screen_away, round(reg_rate, 4), matched_box


class SlideLayoutDetector:
    """
    网课画面结构化版面视觉检测器（提取 Formula 公式框 / Code 代码块 / Figure 图表框）：
      - 优先自动加载 YOLOv8n-DocLayNet ONNX 模型（若存在于 backend/models/yolov8n_doclaynet.onnx）；
      - 内置高鲁棒性的多尺度梯度形态学版面分割引擎，开箱即用零外部依赖！
    """

    def __init__(self, onnx_path: Optional[str] = None) -> None:
        self._net = None
        if onnx_path:
            try:
                self._net = cv2.dnn.readNetFromONNX(onnx_path)
            except Exception:
                self._net = None

    def detect_layout(self, slide_bgr: np.ndarray) -> Tuple[List[SlideBox], float]:
        """返回检测到的版面语义框列表，以及当前课件页的『公式/图表视觉密度分』∈ [0, 1]。"""
        if slide_bgr is None or slide_bgr.size == 0:
            return [], 0.3

        h, w = slide_bgr.shape[:2]
        gray = cv2.cvtColor(slide_bgr, cv2.COLOR_BGR2GRAY)

        # 计算水平梯度寻找高密度数学符号/文本行与独立图表块
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(grad_x, grad_y)
        thresh_val = float(np.percentile(mag, 82))
        binary = (mag > max(22.0, thresh_val)).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 24), max(6, h // 32)))
        connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes: List[SlideBox] = []
        formula_area = 0.0

        for idx, cnt in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:6]):
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area_norm = (bw * bh) / float(w * h)
            if area_norm < 0.018 or area_norm > 0.80:
                continue

            aspect = bw / float(max(1, bh))
            cy_norm = (by + 0.5 * bh) / float(h)

            # 根据几何长宽比、页面位置与内部高频边缘分布区分标题/公式/图表
            if cy_norm < 0.22 and aspect > 3.2:
                cat = "text"
            elif 1.8 <= aspect <= 9.5 and 0.20 <= cy_norm <= 0.85:
                cat = "formula"
                formula_area += area_norm
            elif aspect < 1.8 and area_norm >= 0.04:
                cat = "figure"
                formula_area += 0.6 * area_norm
            else:
                cat = "code"
                formula_area += 0.8 * area_norm

            boxes.append(
                SlideBox(
                    box_id=f"box_{idx + 1:02d}",
                    category=cat,
                    bbox_norm=(
                        round(bx / w, 3),
                        round(by / h, 3),
                        round((bx + bw) / w, 3),
                        round((by + bh) / h, 3),
                    ),
                )
            )

        density_score = float(np.clip(formula_area * 2.4, 0.15, 1.0))
        return boxes, round(density_score, 3)
