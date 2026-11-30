from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalFocalLoss(nn.Module):
    """
    针对 DAiSEE 0~3 四级有序困惑标签的有序回归焦点损失 (Ordinal Regression Focal Loss)：
      - 将类别 y ∈ {0, 1, 2, 3} 编码为 3 个累积二元阈值 [y>=1, y>=2, y>=3]；
      - 既保留困惑程度的序数单调性（误判 3->0 的惩罚远大于 3->2），又通过 Focal 项 (1-p_t)^γ 聚焦稀疏高困惑难例。
    """

    def __init__(self, gamma: float = 2.0, pos_weight: float = 2.2) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, ordinal_logits: torch.Tensor, targets_0_to_3: torch.Tensor) -> torch.Tensor:
        # targets_0_to_3: (B,) int64 in {0,1,2,3}
        thresholds = torch.arange(1, 4, device=ordinal_logits.device).unsqueeze(0)  # (1, 3)
        bin_targets = (targets_0_to_3.unsqueeze(1) >= thresholds).float()           # (B, 3)

        probs = torch.sigmoid(ordinal_logits)
        pt = probs * bin_targets + (1.0 - probs) * (1.0 - bin_targets)
        focal_weight = (1.0 - pt).pow(self.gamma)

        alpha = bin_targets * self.pos_weight + (1.0 - bin_targets) * 1.0
        bce = F.binary_cross_entropy_with_logits(ordinal_logits, bin_targets, reduction="none")
        loss = alpha * focal_weight * bce
        return loss.mean()


class SupervisedContrastiveLoss(nn.Module):
    """
    四态监督对比解耦损失 (SupCon Loss, Khosla et al. NeurIPS 2020)：
      - 在特征超球面上拉近所有『真困惑』(皱眉型/抿嘴型/托腮型/定格型) 样本表征；
      - 强行推开『认真专注』、『无聊走神』与『说话/反光伪影』三类极易混淆负样本簇！
    """

    def __init__(self, temperature: float = 0.10) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, state_labels: torch.Tensor) -> torch.Tensor:
        """
        features: (B, 128) L2-normalized embeddings
        state_labels: (B,) int64 in {0:Confused, 1:Engaged, 2:Bored, 3:Artifact}
        """
        b = features.size(0)
        if b <= 2:
            return features.sum() * 0.0

        sim_matrix = torch.matmul(features, features.T) / self.temperature  # (B, B)
        # 数值稳定化
        sim_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        logits = sim_matrix - sim_max.detach()

        self_mask = torch.ones((b, b), device=features.device) - torch.eye(b, device=features.device)
        pos_mask = (state_labels.unsqueeze(0) == state_labels.unsqueeze(1)).float() * self_mask

        exp_logits = torch.exp(logits) * self_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        pos_per_row = pos_mask.sum(dim=1)
        valid_rows = pos_per_row > 0
        if not valid_rows.any():
            return features.sum() * 0.0

        mean_log_prob_pos = (pos_mask[valid_rows] * log_prob[valid_rows]).sum(dim=1) / pos_per_row[valid_rows]
        return -mean_log_prob_pos.mean()


class SpatioTemporalDistillationLoss(nn.Module):
    """
    师生跨尺度知识蒸馏损失 (42M Teacher -> 3.8M Student)：
      联合蒸馏 512-d 时空隐层表征余弦相似度 + 有序困惑阈值软分布 + 四态解耦软分布。
    """

    def __init__(self, temp: float = 2.5) -> None:
        super().__init__()
        self.temp = temp

    def forward(self, student_out: dict, teacher_out: dict) -> torch.Tensor:
        # 1. 隐空间余弦对齐
        s_feat = F.normalize(student_out["clip_feat"], dim=-1)
        t_feat = F.normalize(teacher_out["clip_feat"].detach(), dim=-1)
        feat_loss = (1.0 - (s_feat * t_feat).sum(dim=-1)).mean()

        # 2. 有序概率蒸馏
        s_ord = torch.sigmoid(student_out["ordinal_logits"] / self.temp)
        t_ord = torch.sigmoid(teacher_out["ordinal_logits"].detach() / self.temp)
        ord_kd = F.mse_loss(s_ord, t_ord) * (self.temp ** 2)

        # 3. 四态分类 KL 散度蒸馏
        s_logp = F.log_softmax(student_out["four_state_logits"] / self.temp, dim=-1)
        t_p = F.softmax(teacher_out["four_state_logits"].detach() / self.temp, dim=-1)
        cls_kd = F.kl_div(s_logp, t_p, reduction="batchmean") * (self.temp ** 2)

        return 1.5 * feat_loss + 1.0 * ord_kd + 0.8 * cls_kd
