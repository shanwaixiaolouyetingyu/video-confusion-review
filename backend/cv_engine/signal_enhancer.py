from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GlareCleanResult:
    cleaned_gray: np.ndarray
    cleaned_bgr: np.ndarray
    glare_ratio: float
    illumination_score: float
    face_luma_norm: float = 0.0


def remove_specular_glare_and_clahe(
    roi_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> GlareCleanResult:
    """
    针对戴眼镜看网课实测痛点：
      1. 利用高亮度 + 低饱和度阈值检测镜片上的屏幕白光反射块 (Specular Highlight Mask)；
      2. 使用 cv2.inpaint 快速行进算法修复反光斑，消除反光滑动造成的虚假大光流；
      3. 使用 CLAHE 限制对比度自适应直方图均衡增强印堂皱纹、下眼睑与口唇边缘细节；
      4. 返回反光面积占比 glare_ratio 与面部照度质量分 illumination_score 供视觉门控使用。
    """
    if roi_bgr is None or roi_bgr.size == 0:
        empty = np.zeros((64, 128), dtype=np.uint8)
        return GlareCleanResult(empty, np.zeros((64, 128, 3), dtype=np.uint8), 0.0, 0.0)

    if roi_bgr.ndim == 2:
        bgr = cv2.cvtColor(roi_bgr, cv2.COLOR_GRAY2BGR)
    else:
        bgr = roi_bgr

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # 高亮度且低饱和度区域对应屏幕在镜片上的镜面反射白斑
    raw_mask = ((v_ch >= 226) & (s_ch <= 42)).astype(np.uint8) * 255
    glare_pixels = int(np.count_nonzero(raw_mask))
    total_pixels = max(1, raw_mask.shape[0] * raw_mask.shape[1])
    glare_ratio = float(np.clip(glare_pixels / total_pixels, 0.0, 1.0))

    if 0 < glare_pixels < int(0.45 * total_pixels):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dilated_mask = cv2.dilate(raw_mask, kernel, iterations=1)
        repaired_bgr = cv2.inpaint(bgr, dilated_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    else:
        repaired_bgr = bgr.copy()

    gray = cv2.cvtColor(repaired_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    # 照度过暗(<40)或过曝(>235)时降低照度置信度
    luma_quality = 1.0 - min(1.0, abs(mean_luma - 128.0) / 115.0)
    contrast_quality = min(1.0, std_luma / 32.0)
    illumination_score = float(np.clip(0.55 * luma_quality + 0.45 * contrast_quality, 0.05, 1.0))

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_gray = clahe.apply(gray)
    enhanced_gray = cv2.GaussianBlur(enhanced_gray, (3, 3), 0)

    return GlareCleanResult(
        cleaned_gray=enhanced_gray,
        cleaned_bgr=repaired_bgr,
        glare_ratio=round(glare_ratio, 4),
        illumination_score=round(illumination_score, 4),
        face_luma_norm=mean_luma / 255.0,
    )


class TemporalBandpassAmplifier:
    """
    0.4–4.0 Hz 时域巴特沃斯二阶带通微动作放大器（纯 NumPy 在线因果滤波器）：
      - 滤除 <0.4 Hz 的缓慢呼吸/身体慢漂移；
      - 滤除 >4.0 Hz 的摄像头传感器高频雪花噪点；
      - 精准保留并放大人类微表情与面部动作单元 (AU) 的生理主频段信号。
    """

    def __init__(
        self,
        num_channels: int,
        fs: float = 30.0,
        low_hz: float = 0.4,
        high_hz: float = 4.0,
        gain: float = 2.0,
    ) -> None:
        self.num_channels = num_channels
        self.gain = gain
        self._b, self._a = self._design_biquad_bandpass(fs, low_hz, high_hz)
        self.reset()

    @staticmethod
    def _design_biquad_bandpass(fs: float, f_low: float, f_high: float) -> Tuple[np.ndarray, np.ndarray]:
        f0 = math.sqrt(f_low * f_high)
        bw = max(0.2, f_high - f_low)
        q = f0 / bw
        w0 = 2.0 * math.pi * f0 / max(8.0, fs)
        alpha = math.sin(w0) / (2.0 * q)

        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha

        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float32)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float32)
        return b, a

    def reset(self) -> None:
        c = self.num_channels
        self._x1 = np.zeros(c, dtype=np.float32)
        self._x2 = np.zeros(c, dtype=np.float32)
        self._y1 = np.zeros(c, dtype=np.float32)
        self._y2 = np.zeros(c, dtype=np.float32)
        self._initialized = False

    def update(self, x: np.ndarray) -> np.ndarray:
        vec = np.asarray(x, dtype=np.float32).reshape(self.num_channels)
        if not self._initialized:
            self._x1[:] = vec
            self._x2[:] = vec
            self._initialized = True
            return vec

        b0, b1, b2 = self._b
        _, a1, a2 = self._a
        y = b0 * vec + b1 * self._x1 + b2 * self._x2 - a1 * self._y1 - a2 * self._y2

        self._x2[:] = self._x1
        self._x1[:] = vec
        self._y2[:] = self._y1
        self._y1[:] = y

        # 将原始稳态幅值与带通放大后的微动分量叠加
        amplified = vec + self.gain * np.clip(y, -0.35, 0.35)
        return amplified.astype(np.float32)


def compute_optical_strain_rgb(
    prev_gray: Optional[np.ndarray],
    curr_gray: np.ndarray,
    out_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, float]:
    """
    计算二维有限光学应变张量 E = 0.5 * (∇u + ∇u^T)，编码为三通道图像 (H, W, 3) 供 ConvNeXt-Tiny 骨干输入：
      - Channel 0 (R): 水平挤压应变 max(0, -ε_xx) + |ε_xx|（捕捉双眉内聚与双唇紧抿）
      - Channel 1 (G): 垂直牵拉/收紧应变 |ε_yy|（捕捉下眼睑上提眯眼与鼻唇沟牵拉）
      - Channel 2 (B): 总局部剪切与非刚性应变范数 ε_mag = sqrt(ε_xx^2 + ε_yy^2 + 2*ε_xy^2)
    返回: (strain_rgb_uint8 [224,224,3], mean_strain_energy)
    """
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        gray_resized = cv2.resize(curr_gray, out_size, interpolation=cv2.INTER_LINEAR)
        neutral_rgb = np.stack([gray_resized * 0, gray_resized * 0, gray_resized // 4], axis=-1).astype(np.uint8)
        return neutral_rgb, 0.0

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=13,
        iterations=3,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )

    # 扣除全局刚体平移中值残差
    u = flow[..., 0] - float(np.median(flow[..., 0]))
    v = flow[..., 1] - float(np.median(flow[..., 1]))

    eps_xx = cv2.Sobel(u, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    eps_yy = cv2.Sobel(v, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    du_dy = cv2.Sobel(u, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    dv_dx = cv2.Sobel(v, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    eps_xy = 0.5 * (du_dy + dv_dx)

    eps_mag = np.sqrt(eps_xx * eps_xx + eps_yy * eps_yy + 2.0 * eps_xy * eps_xy + 1e-8)
    mean_energy = float(np.percentile(eps_mag, 90))

    # 归一化映射至 [0, 255] 三通道张量图（同时在 B 通道融入微弱纹理先验方便空间注意力定位解剖结构）
    scale = 180.0
    ch_r = np.clip((np.maximum(0.0, -eps_xx) * 1.4 + np.abs(eps_xx) * 0.6) * scale, 0, 255)
    ch_g = np.clip(np.abs(eps_yy) * scale, 0, 255)
    ch_b = np.clip(eps_mag * scale * 0.85 + curr_gray.astype(np.float32) * 0.15, 0, 255)

    strain_img = np.stack([ch_r, ch_g, ch_b], axis=-1).astype(np.uint8)
    if (strain_img.shape[1], strain_img.shape[0]) != out_size:
        strain_img = cv2.resize(strain_img, out_size, interpolation=cv2.INTER_LINEAR)

    return strain_img, mean_energy
