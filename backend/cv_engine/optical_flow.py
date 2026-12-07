from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class OpticalFlowResult:
    """眉眼 ROI 稠密光流与微表情脉冲分析结果"""

    raw_score: float = 0.0
    mag_mean: float = 0.0
    mag_peak: float = 0.0
    strain_mean: float = 0.0
    is_micro_pulse: bool = False
    is_apex_frame: bool = False
    roi_gray: Optional[np.ndarray] = None


def extract_aligned_brow_eye_roi(
    frame_bgr: np.ndarray,
    landmarks_px: np.ndarray,
    target_size: Tuple[int, int] = (128, 64),
) -> Optional[np.ndarray]:
    """
    根据人脸关键点对齐双眼水平线，裁剪眉心与眼周 ROI 并统一缩放至 128x64 灰度图。
    注意：严格在内存中处理，绝不落盘。

    landmarks_px: shape (N, 2) 像素坐标，遵循 MediaPipe 468/478 拓扑：
      - 33: 左眼外眼角（画面右侧/受试者左眼）或受试者右眼外角
      - 263: 对侧外眼角
      - 70, 105, 107: 一侧眉弓
      - 300, 334, 336: 另一侧眉弓
    """
    if frame_bgr is None or frame_bgr.size == 0 or landmarks_px is None or len(landmarks_px) < 340:
        return None

    h, w = frame_bgr.shape[:2]
    p_left = landmarks_px[33].astype(np.float32)
    p_right = landmarks_px[263].astype(np.float32)

    # 确保从画面左到右计算水平倾角，避免 180 度翻转
    if p_left[0] > p_right[0]:
        p_left, p_right = p_right, p_left

    dx = float(p_right[0] - p_left[0])
    dy = float(p_right[1] - p_left[1])
    iod = float(np.hypot(dx, dy))
    if iod < 20.0:
        return None

    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    eye_center = ((p_left[0] + p_right[0]) * 0.5, (p_left[1] + p_right[1]) * 0.5)

    # 旋转整幅图或局部包围盒对齐人脸水平线
    rot_mat = cv2.getRotationMatrix2D(eye_center, angle_deg, 1.0)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    aligned_gray = cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # 将眉眼关键点同步映射到对齐后的坐标系，确定眉心+眼周裁剪框
    roi_indices = [33, 133, 263, 362, 70, 105, 107, 300, 334, 336, 159, 145, 386, 374]
    pts = landmarks_px[roi_indices].astype(np.float32)
    ones = np.ones(( len(pts), 1 ), dtype=np.float32)
    pts_homo = np.hstack([pts, ones])
    aligned_pts = (rot_mat @ pts_homo.T).T  # (K, 2)

    x_min = float(np.min(aligned_pts[:, 0])) - 0.14 * iod
    x_max = float(np.max(aligned_pts[:, 0])) + 0.14 * iod
    y_min = float(np.min(aligned_pts[:, 1])) - 0.22 * iod
    y_max = float(np.max(aligned_pts[:, 1])) + 0.14 * iod

    x1 = max(0, int(round(x_min)))
    y1 = max(0, int(round(y_min)))
    x2 = min(w, int(round(x_max)))
    y2 = min(h, int(round(y_max)))

    if (x2 - x1) < 24 or (y2 - y1) < 12:
        return None

    crop = aligned_gray[y1:y2, x1:x2]
    roi_resized = cv2.resize(crop, target_size, interpolation=cv2.INTER_AREA)
    roi_denoised = cv2.GaussianBlur(roi_resized, (3, 3), 0)
    return roi_denoised


def compute_local_strain(flow: np.ndarray) -> np.ndarray:
    """
    计算二维光流场的局部空间应变张量范数（Optical Strain）：
      eps = sqrt( (du/dx)^2 + (dv/dy)^2 + 0.5 * (du/dy + dv/dx)^2 )
    能够有效区分“刚体平移残差”与“皱眉/眯眼引起的非刚性皮肤挤压形变”。
    """
    u = flow[..., 0]
    v = flow[..., 1]

    du_dx = cv2.Sobel(u, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    du_dy = cv2.Sobel(u, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    dv_dx = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dv_dy = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    shear = 0.5 * (du_dy + dv_dx)
    strain = np.sqrt(du_dx * du_dx + dv_dy * dv_dy + 2.0 * shear * shear + 1e-8)
    return strain


class FarnebackMicroFlowAnalyzer:
    """
    30 FPS 眉眼 ROI Farneback 稠密光流与 0.04s–0.50s 微表情脉冲 / 顶点帧 (Apex) 检测器
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (128, 64),
        min_pulse_sec: float = 0.04,
        max_pulse_sec: float = 0.50,
    ) -> None:
        self.target_size = target_size
        self.min_pulse_sec = min_pulse_sec
        self.max_pulse_sec = max_pulse_sec

        self._prev_roi: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None

        # 维护最近 2 秒的能量序列用于自适应脉冲起止与 Apex 顶点定位
        self._energy_history: Deque[Tuple[float, float]] = deque(maxlen=60)
        self._in_pulse: bool = False
        self._pulse_start_ts: float = 0.0
        self._pulse_peak_energy: float = 0.0
        self._pulse_apex_reported: bool = False
        self._recent_pulse_boost: float = 0.0

        # 预构建眉心与眼内角高权重空间掩码 (64x128)，抑制边缘背景干扰
        w, h = target_size
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * 0.5, h * 0.42
        nx = (xx - cx) / (w * 0.42)
        ny = (yy - cy) / (h * 0.45)
        weights = np.exp(-0.5 * (nx * nx + ny * ny))
        self._spatial_weights = (weights / np.mean(weights)).astype(np.float32)

    def reset(self) -> None:
        self._prev_roi = None
        self._prev_ts = None
        self._energy_history.clear()
        self._in_pulse = False
        self._pulse_start_ts = 0.0
        self._pulse_peak_energy = 0.0
        self._pulse_apex_reported = False
        self._recent_pulse_boost = 0.0

    def update(
        self,
        roi_gray: Optional[np.ndarray],
        timestamp_sec: float,
        suppress_blink_or_speech: bool = False,
    ) -> OpticalFlowResult:
        """输入对齐后的 128x64 眉眼灰度 ROI，返回当前帧光流微表情特征。"""
        if roi_gray is None:
            self._prev_roi = None
            self._prev_ts = None
            return OpticalFlowResult()

        if roi_gray.shape[::-1] != self.target_size:
            roi_gray = cv2.resize(roi_gray, self.target_size, interpolation=cv2.INTER_AREA)

        if self._prev_roi is None or self._prev_ts is None:
            self._prev_roi = roi_gray
            self._prev_ts = timestamp_sec
            return OpticalFlowResult(roi_gray=roi_gray)

        dt = max(1e-3, timestamp_sec - self._prev_ts)
        # 若帧间隔过长（>0.4s，例如恢复采集），重置参考帧
        if dt > 0.40:
            self._prev_roi = roi_gray
            self._prev_ts = timestamp_sec
            return OpticalFlowResult(roi_gray=roi_gray)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_roi,
            roi_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=11,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )

        self._prev_roi = roi_gray
        self._prev_ts = timestamp_sec

        # 扣除全局刚体平移中值残差
        u = flow[..., 0] - float(np.median(flow[..., 0]))
        v = flow[..., 1] - float(np.median(flow[..., 1]))
        residual_flow = np.dstack([u, v])

        mag = np.hypot(u, v) * self._spatial_weights
        strain = compute_local_strain(residual_flow) * self._spatial_weights

        # 按标准 30 FPS 时间尺度做轻微帧率归一化，使 15~30 FPS 下幅值可比
        fps_scale = float(np.clip((1.0 / 30.0) / dt, 0.5, 1.8))
        mag_mean = float(np.mean(mag)) * fps_scale
        mag_peak = float(np.percentile(mag, 95)) * fps_scale
        strain_mean = float(np.mean(strain)) * fps_scale
        strain_peak = float(np.percentile(strain, 95)) * fps_scale

        # 若检测到眨眼或张嘴说话瞬间，大幅抑制眼睑开合引发的光流伪影
        artifact_factor = 0.20 if suppress_blink_or_speech else 1.0
        energy = artifact_factor * (0.35 * mag_mean + 0.25 * mag_peak + 1.40 * strain_mean + 0.60 * strain_peak)

        # 计算局部静息基线
        if len(self._energy_history) >= 8:
            hist_vals = np.array([e for _, e in self._energy_history], dtype=np.float32)
            base_med = float(np.median(hist_vals))
            base_mad = float(np.median(np.abs(hist_vals - base_med))) + 0.03
        else:
            base_med = 0.08
            base_mad = 0.05

        onset_thresh = base_med + 2.2 * base_mad + 0.06
        offset_thresh = base_med + 1.0 * base_mad + 0.03

        is_micro_pulse = False
        is_apex_frame = False

        if not self._in_pulse:
            if energy > onset_thresh and not suppress_blink_or_speech:
                self._in_pulse = True
                # 运动发生在上一帧到当前帧区间 [timestamp_sec - dt, timestamp_sec]
                self._pulse_start_ts = timestamp_sec - dt
                self._pulse_peak_energy = energy
                self._pulse_apex_reported = False
        else:
            pulse_dur = timestamp_sec - self._pulse_start_ts
            if energy >= self._pulse_peak_energy:
                self._pulse_peak_energy = energy
            elif (
                not self._pulse_apex_reported
                and self.min_pulse_sec <= pulse_dur <= self.max_pulse_sec
            ):
                # 能量从局部顶点开始回落，且持续时间落在 0.04s–0.50s 微表情窗口内 → 定位为 Apex 帧
                is_apex_frame = True
                self._pulse_apex_reported = True
                self._recent_pulse_boost = min(0.45, 0.22 * (self._pulse_peak_energy - base_med))

            if self.min_pulse_sec <= pulse_dur <= self.max_pulse_sec:
                is_micro_pulse = True

            if energy < offset_thresh or pulse_dur > self.max_pulse_sec:
                self._in_pulse = False

        # 脉冲余晖指数衰减（方便滑窗捕获瞬态微表情能量）
        self._recent_pulse_boost *= 0.84
        self._energy_history.append((timestamp_sec, energy))

        # 扣除当前摄像头实时 CMOS 底噪中位数 base_med，避免室内暗光噪点在静坐时产生虚高常驻光流分
        net_energy = max(0.0, energy - 1.08 * base_med - 0.025)
        raw_score = float(np.clip(1.15 * net_energy + self._recent_pulse_boost, 0.0, 2.5))
        return OpticalFlowResult(
            raw_score=raw_score,
            mag_mean=mag_mean,
            mag_peak=mag_peak,
            strain_mean=strain_mean,
            is_micro_pulse=is_micro_pulse,
            is_apex_frame=is_apex_frame,
            roi_gray=roi_gray,
        )
