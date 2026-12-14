from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


class OnlinePersonalAdapter:
    """
    基于课后点击卡片隐式反馈 (click_rec) 的轻量级在线个性化校准器：
      每次用户点击推荐卡片回看时，以学习率 lr 在本地微调个人习惯偏好权重（如偏爱皱眉 vs 偏爱回拖），
      越用越贴合该学习者的表达习惯。
    """

    def __init__(self, lr: float = 0.06) -> None:
        self.lr = lr
        # 去掉公式框后保留三个有效特征的相对权重。
        self.weights = np.array([0.46, 0.36, 0.08], dtype=np.float64)
        self.weights /= self.weights.sum()
        self.bias = 0.0

    def parameters(self) -> Dict[str, float]:
        return {
            "w_cv": round(float(self.weights[0]), 4),
            "w_beh": round(float(self.weights[1]), 4),
            "w_prior": round(float(self.weights[2]), 4),
            "bias": round(self.bias, 4),
        }

    def score(
        self,
        s_cv: float,
        s_beh: float,
        prior_diff: float,
        vis_confidence: float = 1.0,
    ) -> Tuple[float, float]:
        """计算经视觉质量置信度动态调节的自适应融合分与实时视觉门控权重 alpha。"""
        # 动态门控逻辑：高视觉置信度且静默困惑时放大视觉；反光/暗光遮挡且有回拖时自动切换行为主导
        if vis_confidence < 0.05:
            alpha = 0.0
        else:
            silent_boost = 0.22 if (s_cv > 0.40 and s_beh < 0.10) else 0.0
            glare_shift = -0.32 * (1.0 - vis_confidence) if s_beh > 0.20 else 0.0
            base_ratio = self.weights[0] / max(1e-5, self.weights[0] + self.weights[1])
            alpha = float(np.clip(base_ratio * vis_confidence + silent_boost + glare_shift, 0.08, 0.88))

        active_total = self.weights[0] + self.weights[1]
        eff_w_cv = active_total * alpha
        eff_w_beh = active_total * (1.0 - alpha)

        final = eff_w_cv * s_cv + eff_w_beh * s_beh + self.weights[2] * prior_diff + self.bias
        return float(np.clip(final, 0.0, 1.0)), round(alpha, 4)

    def update_from_feedback(
        self,
        feat_vec: np.ndarray,
        clicked: bool,
        vis_confidence: float = 1.0,
        step_scale: float = 1.0,
    ) -> Dict[str, float]:
        """根据用户点击/未点击推荐卡片做一步带约束的在线梯度更新，与动态门控打分公式保持一致。"""
        x = np.asarray(feat_vec, dtype=np.float64)  # [s_cv, s_beh, prior_difficulty]
        pred, _ = self.score(
            s_cv=float(x[0]),
            s_beh=float(x[1]),
            prior_diff=float(x[2]),
            vis_confidence=vis_confidence,
        )
        pred = float(np.clip(pred, 0.01, 0.99))
        target = 1.0 if clicked else 0.0
        err = target - pred
        eff_lr = self.lr * max(0.0, float(step_scale))
        self.weights = np.clip(self.weights + eff_lr * err * x, 0.05, 0.75)
        self.weights /= self.weights.sum()
        self.bias = float(np.clip(self.bias + 0.02 * max(0.0, float(step_scale)) * err, -0.10, 0.10))
        return self.parameters()
