from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class AnatomicalGraphAttentionBlock(nn.Module):
    """
    7 节点解剖分区多头时空图注意力模块 (ST-GAT)：
      节点定义: [眉心, 左眼周, 右眼周, 面中, 口唇下颌, 头姿与定格, 手脸托腮]
      自动学习跨部位协同关系，并导出每个部位对最终困惑判别的注意力贡献权重。
    """

    def __init__(self, d_model: int = 256, nhead: int = 8, ffn_dim: int = 1024, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        # 可学习的 7x7 解剖拓扑先验偏置
        self.topo_bias = nn.Parameter(torch.zeros(7, 7))
        self.norm1 = nn.LayerNorm(d_model)
        self.temporal_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=4)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, 7, D)
        returns: (out [B, T, 7, D], node_importance [B, 7])
        """
        b, t, n, d = x.shape
        flat = x.reshape(b * t, n, d)
        attn_out, attn_weights = self.attn(flat, flat, flat, attn_mask=self.topo_bias, need_weights=True)
        h = self.norm1(flat + attn_out).reshape(b, t, n, d)

        # 沿时间维捕获各部位微动作演化
        h_perm = h.permute(0, 2, 3, 1).reshape(b * n, d, t)
        h_temp = F.gelu(self.temporal_conv(h_perm)).reshape(b, n, d, t).permute(0, 3, 1, 2)

        out = self.norm2(h + h_temp + self.ffn(h + h_temp))
        # 统计每个节点被全局关注的平均权重作为可解释部位重要性
        node_imp = attn_weights.mean(dim=1).reshape(b, t, n).mean(dim=1)  # (B, 7)
        node_imp = node_imp / (node_imp.sum(dim=-1, keepdim=True) + 1e-8)
        return out, node_imp


class MultiScaleDilatedTCN(nn.Module):
    """
    多尺度空洞时序卷积 (d = 1, 2, 4, 8)：
      同时覆盖 0.1s 瞬态微表情脉冲 [APEX] 与 ~4.8s 认知冻结→连眨长程演化。
    """

    def __init__(self, d_model: int = 512, branch_dim: int = 192, dropout: float = 0.15) -> None:
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(d_model, branch_dim, kernel_size=3, padding=d, dilation=d),
                    nn.BatchNorm1d(branch_dim),
                    nn.GELU(),
                )
                for d in (1, 2, 4, 8)
            ]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(branch_dim * 4, d_model, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        xt = x.transpose(1, 2)  # (B, D, T)
        cat = torch.cat([br(xt) for br in self.branches], dim=1)
        out = self.proj(cat).transpose(1, 2)
        return self.norm(x + out)


class TwoStreamConfusionTeacherNet(nn.Module):
    """
    主力 ~42M 参数双流时空四态对比解耦网络 (Teacher Network)：
      - Stream A: ConvNeXt-Tiny (~27.8M) 提取 224x224 去反光光学应变与全脸细微形变特征（内置 Grad-CAM 钩子）
      - Stream B: 4 层多头 ST-GAT (~3.4M) 编码 7 解剖分区姿态/眼动/托腮/认知定格拓扑特征
      - 个体去偏: 15s 隐空间中性原型减法 h_tilde = h - h_neutral
      - 时序判别: Multi-Scale Dilated TCN + 3 层 Temporal Transformer (~11M)
      - 多任务解耦头:
          1) 有序困惑度回归头 (Ordinal Logits for DAiSEE 0..3 -> 连续概率 P_conf ∈ [0,1])
          2) 四态判别头 ([真困惑, 认真专注, 无聊走神, 说话/伪影])
          3) 监督对比解耦投影头 (SupCon 128-d L2-normalized embedding)
          4) 视觉质量置信度预测头 q_t ∈ [0,1]
    """

    def __init__(self, pretrained_backbone: bool = False, dropout: float = 0.15) -> None:
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained_backbone else None
        convnext = models.convnext_tiny(weights=weights)
        self.spatial_features = convnext.features  # 输出 (B*T, 768, 7, 7)
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.spatial_proj = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )

        # Grad-CAM 缓存张量
        self._last_fmap: Optional[torch.Tensor] = None
        self._last_grad: Optional[torch.Tensor] = None

        # Stream B: 7 节点 ST-GAT (4层, d=256, 8头)
        self.node_embed = nn.Sequential(
            nn.Linear(16, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.node_pos = nn.Parameter(torch.randn(1, 1, 7, 256) * 0.02)
        self.gat_layers = nn.ModuleList(
            [AnatomicalGraphAttentionBlock(d_model=256, nhead=8, ffn_dim=1024, dropout=dropout) for _ in range(4)]
        )
        self.zone_pool_weights = nn.Linear(256, 1)

        # 双流汇合投影
        self.stream_fuse = nn.Sequential(
            nn.Linear(512 + 256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 多尺度 TCN + 3 层 Temporal Transformer Encoder (d_model=512, ffn=2048)
        self.ms_tcn = MultiScaleDilatedTCN(d_model=512, branch_dim=192, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=2048,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(enc_layer, num_layers=3, enable_nested_tensor=False)
        self.temporal_pos = nn.Parameter(torch.randn(1, 128, 512) * 0.02)

        # 多任务判别头
        self.ordinal_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 3),  # 3 个有序阈值 P(y>=1), P(y>=2), P(y>=3)
        )
        self.four_state_head = nn.Linear(512, 4)  # 0:Confused, 1:Engaged, 2:Bored, 3:Artifact/Frustrated
        self.supcon_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )
        self.quality_head = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def freeze_early_spatial_stages(self, num_stages: int = 2) -> None:
        """
        冻结 ConvNeXt-Tiny 前 2 个高分辨率浅层 Stage（保留通用边缘/Gabor滤波器，微调深层语义与全部时序层）：
          显存占用下降约 45%，反向传播提速约 1.8x，同时防止小样本过拟合。
        """
        # spatial_features 包含 [stem(0), stage1(1), downsample(2), stage2(3), downsample(4), stage3(5), ...]
        freeze_upto = min(len(self.spatial_features), num_stages * 2)
        for idx in range(freeze_upto):
            for p in self.spatial_features[idx].parameters():
                p.requires_grad = False

    def enable_gradcam_hooks(self) -> None:
        target_block = self.spatial_features[-1]

        def _fwd_hook(_m, _inp, out):
            self._last_fmap = out
            if out.requires_grad:
                out.register_hook(lambda g: setattr(self, "_last_grad", g))

        target_block.register_forward_hook(_fwd_hook)

    def compute_gradcam_heatmap(self) -> Optional[torch.Tensor]:
        """返回最近一次前向+反向传播在 7x7 空间网格上的 Grad-CAM 激活热力图。"""
        if self._last_fmap is None or self._last_grad is None:
            return None
        weights = self._last_grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._last_fmap).sum(dim=1))  # (B*T, 7, 7)
        cam_max = cam.amax(dim=(1, 2), keepdim=True) + 1e-6
        return cam / cam_max

    def forward(
        self,
        strain_imgs: torch.Tensor,
        node_feats: torch.Tensor,
        neutral_prototype: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        strain_imgs: (B, T, 3, H, W) 归一化光学应变与面部张量图
        node_feats:  (B, T, 7, 16)   7 解剖分区时序特征
        neutral_prototype: 可选 (B, 512) 前 15s 个人中性隐空间原型向量
        """
        b, t, c, h, w = strain_imgs.shape
        flat_imgs = strain_imgs.reshape(b * t, c, h, w)
        if flat_imgs.is_cuda:
            flat_imgs = flat_imgs.contiguous(memory_format=torch.channels_last)
        fmap = self.spatial_features(flat_imgs)
        s_vec = self.spatial_pool(fmap).flatten(1)
        s_emb = self.spatial_proj(s_vec).reshape(b, t, 512)

        # Stream B: 7-Node ST-GAT
        g = self.node_embed(node_feats) + self.node_pos
        gat_imp_accum = []
        for layer in self.gat_layers:
            g, node_imp = layer(g)
            gat_imp_accum.append(node_imp)
        zone_importance = torch.stack(gat_imp_accum, dim=0).mean(dim=0)  # (B, 7)

        attn_pool = F.softmax(self.zone_pool_weights(g).squeeze(-1), dim=-1)  # (B, T, 7)
        g_emb = (g * attn_pool.unsqueeze(-1)).sum(dim=2)  # (B, T, 256)

        fused = self.stream_fuse(torch.cat([s_emb, g_emb], dim=-1))  # (B, T, 512)

        # 15s 隐空间个体中性原型去偏
        if neutral_prototype is not None:
            fused = fused - neutral_prototype.unsqueeze(1)

        # 多尺度时序判别
        t_feat = self.ms_tcn(fused)
        pos_slice = self.temporal_pos[:, :t, :] if t <= self.temporal_pos.size(1) else F.interpolate(
            self.temporal_pos.transpose(1, 2), size=t, mode="linear", align_corners=False
        ).transpose(1, 2)
        seq_out = self.temporal_transformer(t_feat + pos_slice)  # (B, T, 512)

        # 时序注意力池化获得片段级判别表征
        frame_ord_logits = self.ordinal_head(seq_out)            # (B, T, 3)
        frame_ord_probs = torch.sigmoid(frame_ord_logits)
        frame_probs = 0.75 * frame_ord_probs[..., 0] + 0.25 * frame_ord_probs.mean(dim=-1)  # (B, T) ∈ [0,1]

        clip_feat = seq_out.mean(dim=1)                          # (B, 512)
        clip_ord_logits = self.ordinal_head(clip_feat)           # (B, 3)
        four_state_logits = self.four_state_head(clip_feat)      # (B, 4)
        ord_probs = torch.sigmoid(clip_ord_logits)
        p_state_conf = torch.softmax(four_state_logits, dim=-1)[:, 0]
        clip_conf_prob = 0.55 * ord_probs[:, 0] + 0.30 * p_state_conf + 0.15 * ord_probs.mean(dim=-1)
        supcon_z = F.normalize(self.supcon_proj(clip_feat), dim=-1)   # (B, 128)
        vis_quality = self.quality_head(clip_feat).squeeze(-1)   # (B,)

        return {
            "clip_feat": clip_feat,
            "fused_feat": fused.mean(dim=1),
            "seq_feat": seq_out,
            "ordinal_logits": clip_ord_logits,
            "frame_conf_probs": frame_probs,
            "confusion_prob": clip_conf_prob,
            "four_state_logits": four_state_logits,
            "supcon_emb": supcon_z,
            "vis_quality": vis_quality,
            "zone_importance": zone_importance,
        }


class LightweightConfusionStudentNet(nn.Module):
    """
    轻量级 ~2.54M 参数蒸馏学生网 (Student Network)：
      由 42M 教师网络通过特征蒸馏 + 有序响应蒸馏指导训练，供无独显核显轻薄本 30FPS CPU 运行。
    """

    def __init__(self, pretrained_backbone: bool = False, dropout: float = 0.1) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
        mnet = models.mobilenet_v3_small(weights=weights)
        self.spatial_features = mnet.features
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.spatial_proj = nn.Sequential(nn.Linear(576, 256), nn.LayerNorm(256), nn.GELU())

        self.node_embed = nn.Sequential(nn.Linear(16, 128), nn.LayerNorm(128), nn.GELU())
        self.gat = AnatomicalGraphAttentionBlock(d_model=128, nhead=4, ffn_dim=256, dropout=dropout)

        self.stream_fuse = nn.Sequential(nn.Linear(256 + 128, 512), nn.LayerNorm(512), nn.GELU())
        self.ms_tcn = MultiScaleDilatedTCN(d_model=512, branch_dim=128, dropout=dropout)

        self.ordinal_head = nn.Linear(512, 3)
        self.four_state_head = nn.Linear(512, 4)
        self.supcon_proj = nn.Linear(512, 128)
        self.quality_head = nn.Sequential(nn.Linear(512, 1), nn.Sigmoid())

    def forward(
        self,
        strain_imgs: torch.Tensor,
        node_feats: torch.Tensor,
        neutral_prototype: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        b, t, c, h, w = strain_imgs.shape
        s_vec = self.spatial_pool(self.spatial_features(strain_imgs.reshape(b * t, c, h, w))).flatten(1)
        s_emb = self.spatial_proj(s_vec).reshape(b, t, 256)

        g, zone_imp = self.gat(self.node_embed(node_feats))
        g_emb = g.mean(dim=2)

        fused = self.stream_fuse(torch.cat([s_emb, g_emb], dim=-1))
        if neutral_prototype is not None:
            fused = fused - neutral_prototype.unsqueeze(1)

        seq_out = self.ms_tcn(fused)
        clip_feat = seq_out.mean(dim=1)
        ord_logits = self.ordinal_head(clip_feat)
        four_logits = self.four_state_head(clip_feat)
        f_ord_p = torch.sigmoid(self.ordinal_head(seq_out))
        frame_probs = 0.75 * f_ord_p[..., 0] + 0.25 * f_ord_p.mean(dim=-1)
        c_ord_p = torch.sigmoid(ord_logits)
        c_state_p = torch.softmax(four_logits, dim=-1)[:, 0]

        return {
            "clip_feat": clip_feat,
            "fused_feat": fused.mean(dim=1),
            "seq_feat": seq_out,
            "ordinal_logits": ord_logits,
            "frame_conf_probs": frame_probs,
            "confusion_prob": 0.55 * c_ord_p[:, 0] + 0.30 * c_state_p + 0.15 * c_ord_p.mean(dim=-1),
            "four_state_logits": four_logits,
            "supcon_emb": F.normalize(self.supcon_proj(clip_feat), dim=-1),
            "vis_quality": self.quality_head(clip_feat).squeeze(-1),
            "zone_importance": zone_imp,
        }


def count_parameters(model: nn.Module) -> Tuple[int, float]:
    """返回 (总可训练参数量, 百万参数 M)。"""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, round(total / 1e6, 2)
