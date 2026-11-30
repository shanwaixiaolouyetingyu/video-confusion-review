from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class UncertaintyGatedMultimodalUnit(nn.Module):
    """
    视觉不确定性感知与课程难度上下文协同的动态门控融合网络 (U-GMU)：
      输入：
        - h_cv:     (B, d_cv)  端侧视觉深度表征 (或标量统计组)
        - h_beh:    (B, d_beh) 播放器交互微行为嵌入 (局部回拖 / 降速 / 高密度短暂停)
        - q_vis:    (B, 3)     视觉观测质量向量 [1-glare_ratio, illumination_score, in_screen_conf]
        - c_course: (B, 2)     课程上下文难度向量 [formula_box_density, prior_difficulty]
      输出：
        - fused_score ∈ [0, 1] 与动态视觉主导权重 alpha_t ∈ [0, 1]
    """

    def __init__(self, d_cv: int = 8, d_beh: int = 6, d_hidden: int = 64) -> None:
        super().__init__()
        self.cv_enc = nn.Sequential(nn.Linear(d_cv, d_hidden), nn.LayerNorm(d_hidden), nn.Tanh())
        self.beh_enc = nn.Sequential(nn.Linear(d_beh, d_hidden), nn.LayerNorm(d_hidden), nn.Tanh())

        # 动态门控生成器 α_t = σ( W_z [h_cv || h_beh || q_vis || c_course] )
        self.gate_net = nn.Sequential(
            nn.Linear(d_cv + d_beh + 3 + 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        # 课程上下文注意力调制与最终评分头
        self.ctx_proj = nn.Sequential(nn.Linear(2, d_hidden), nn.Sigmoid())
        self.score_head = nn.Sequential(
            nn.Linear(d_hidden, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )
        self._init_balanced_prior_weights()

    def _init_balanced_prior_weights(self) -> None:
        """初始化合理的单调先验权重，使未微调前即具备正确的物理门控趋势，并支持监督微调。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.6)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        cv_vec: torch.Tensor,
        beh_vec: torch.Tensor,
        q_vis: torch.Tensor,
        c_course: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_c = self.cv_enc(cv_vec)
        h_b = self.beh_enc(beh_vec)

        gate_in = torch.cat([cv_vec, beh_vec, q_vis, c_course], dim=-1)
        raw_alpha = self.gate_net(gate_in)  # (B, 1)

        # 若摄像头未开启或强遮挡 (q_vis 均值极低)，物理门控平滑衰减至 0
        vis_avail = q_vis.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        alpha = raw_alpha * vis_avail

        z = alpha * h_c + (1.0 - alpha) * h_b
        z_modulated = z * (0.75 + 0.25 * self.ctx_proj(c_course))
        score = self.score_head(z_modulated).squeeze(-1)
        return score, alpha.squeeze(-1)


class OnlinePersonalAdapter:
    """
    基于课后点击卡片隐式反馈 (click_rec) 的轻量级在线个性化校准器：
      每次用户点击推荐卡片回看时，以学习率 lr 在本地微调个人习惯偏好权重（如偏爱皱眉 vs 偏爱回拖），
      越用越贴合该学习者的表达习惯。
    """

    def __init__(self, lr: float = 0.06) -> None:
        self.lr = lr
        # [w_cv, w_beh, w_gaze_formula, w_prior, bias]
        self.weights = np.array([0.46, 0.36, 0.10, 0.08, 0.0], dtype=np.float64)

    def score(
        self,
        s_cv: float,
        s_beh: float,
        gaze_formula_align: float,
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

        # 仅当该片段存在真实视觉或行为信号时才叠加空间公式框对齐项，空片段仅保留微弱先验基准
        gaze_term = self.weights[2] * gaze_formula_align if (s_cv > 0.12 or s_beh > 0.08) else 0.0
        final = (
            eff_w_cv * s_cv
            + eff_w_beh * s_beh
            + gaze_term
            + self.weights[3] * prior_diff
            + self.weights[4]
        )
        return float(np.clip(final, 0.0, 1.0)), round(alpha, 4)

    def update_from_feedback(self, feat_vec: np.ndarray, clicked: bool) -> Dict[str, float]:
        """根据用户是否点击某推荐卡片做一步带约束的在线梯度更新。"""
        x = np.asarray(feat_vec, dtype=np.float64)  # [s_cv, s_beh, gaze_align, prior]
        pred = float(np.clip(np.dot(self.weights[:4], x) + self.weights[4], 0.01, 0.99))
        target = 1.0 if clicked else 0.25
        err = target - pred

        self.weights[:4] = np.clip(self.weights[:4] + self.lr * err * x, 0.05, 0.75)
        # 保持前四项主权重归一化，防止数值发散
        norm_sum = float(np.sum(self.weights[:4]))
        self.weights[:4] /= max(1e-6, norm_sum)
        self.weights[4] = float(np.clip(self.weights[4] + 0.02 * err, -0.10, 0.10))

        return {
            "w_cv": round(float(self.weights[0]), 4),
            "w_beh": round(float(self.weights[1]), 4),
            "w_gaze": round(float(self.weights[2]), 4),
            "w_prior": round(float(self.weights[3]), 4),
        }
