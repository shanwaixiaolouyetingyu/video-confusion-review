"""P1 视觉网络可控消融实验脚本（固定参与者独立划分与随机种子，不覆盖旧权重）。

在本地 DAiSEE 预处理缓存 (Train=5358 / 69人, Validation=1429 / 19人, 重叠=0) 上比较：
  1. node_ordinal_only: 轻量 7-节点时序基线（仅有序分类损失）
  2. student_ordinal_only: 2.54M 轻量双流学生网（仅有序分类损失，移除冲突四态头混合）
  3. student_ordinal_4state: 2.54M 学生网（有序分类 + 四态辅助头）
  4. student_ordinal_4state_supcon: 2.54M 学生网（有序分类 + 四态 + 监督对比损失）

每组均报告验证集 ROC-AUC (level>=1 / level>=2)、AP、0.48 固定阈值与验证集最佳 F1 阈值下的
F1 / Recall / Precision 与混淆矩阵，并将最佳实验权重与完整 JSON 报告保存至
backend/checkpoints/experiments/（严格保留原有权重）。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.dl_models.confusion_net import LightweightConfusionStudentNet
from backend.dl_models.losses import OrdinalFocalLoss, SupervisedContrastiveLoss
from backend.training.daisee_dataset import CachedDAiSEEDataset
from backend.training.train_confusion import _prepare_gpu_imgs


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NodeTemporalBaseline(nn.Module):
    """极轻量 7-节点解剖时序基线（~55K 参数，验证仅几何/眼动特征在 DAiSEE 上的上限）。"""

    def __init__(self, in_dim: int = 112, hidden: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        # nodes: (B, T, 7, 16)
        b, t, _, _ = nodes.shape
        x = nodes.reshape(b, t, -1).transpose(1, 2)  # (B, 112, T)
        h = self.net(x)
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(feat)


def compute_metrics(labels: np.ndarray, scores: np.ndarray, fixed_thresh: float = 0.48) -> Dict[str, object]:
    y_pos = (labels >= 1).astype(int)
    auc1 = float(roc_auc_score(y_pos, scores))
    ap1 = float(average_precision_score(y_pos, scores))
    auc2 = float(roc_auc_score((labels >= 2).astype(int), scores))

    def _at_thresh(th: float) -> Dict[str, object]:
        pred = (scores >= th).astype(int)
        cm = confusion_matrix(y_pos, pred, labels=[0, 1])
        return {
            "threshold": round(float(th), 3),
            "f1": round(float(f1_score(y_pos, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_pos, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_pos, pred, zero_division=0)), 4),
            "cm_01": cm.tolist(),  # [[TN, FP], [FN, TP]]
        }

    # 在验证集上扫描最佳 F1 阈值
    best_th = fixed_thresh
    best_f1 = -1.0
    for th in np.linspace(0.10, 0.85, 76):
        f1_val = float(f1_score(y_pos, (scores >= th).astype(int), zero_division=0))
        if f1_val > best_f1:
            best_f1 = f1_val
            best_th = float(th)

    return {
        "auc_ge1": round(auc1, 4),
        "ap_ge1": round(ap1, 4),
        "auc_ge2": round(auc2, 4),
        "at_048": _at_thresh(fixed_thresh),
        "at_best_val_f1": _at_thresh(best_th),
    }


def _load_node_tensors(cache_dir: Path, split: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ds = CachedDAiSEEDataset(cache_dir, split)
    nodes_list, conf_list, st_list = [], [], []
    for p in ds.files:
        s = torch.load(p, map_location="cpu", weights_only=False)
        nodes_list.append(s["node_feats"].float())
        conf_list.append(int(s["confusion"]))
        st_list.append(int(s["four_state"]))
    return (
        torch.stack(nodes_list, dim=0),
        torch.tensor(conf_list, dtype=torch.long),
        torch.tensor(st_list, dtype=torch.long),
    )


def run_node_baseline(cache_dir: Path, device: torch.device, epochs: int = 18, seed: int = 42) -> Dict[str, object]:
    seed_everything(seed)
    t0 = time.perf_counter()
    tr_x, tr_y, _ = _load_node_tensors(cache_dir, "Train")
    va_x, va_y, _ = _load_node_tensors(cache_dir, "Validation")

    # 按训练集做特征标准化（避免分布尺度失衡）
    mean = tr_x.mean(dim=(0, 1), keepdim=True)
    std = tr_x.std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
    tr_x = (tr_x - mean) / std
    va_x = (va_x - mean) / std

    tr_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=64, shuffle=True)
    model = NodeTemporalBaseline().to(device)
    crit = OrdinalFocalLoss(gamma=2.0, pos_weight=1.5)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)

    best_auc = -1.0
    best_res: Dict[str, object] = {}
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in tr_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

        model.eval()
        with torch.inference_mode():
            logits = model(va_x.to(device))
            probs = torch.sigmoid(logits)[:, 0].cpu().numpy()
        res = compute_metrics(va_y.numpy(), probs)
        if float(res["auc_ge1"]) > best_auc:
            best_auc = float(res["auc_ge1"])
            best_res = {**res, "best_epoch": ep}

    best_res["name"] = "node_ordinal_only"
    best_res["params_k"] = round(sum(p.numel() for p in model.parameters()) / 1e3, 1)
    best_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return best_res


def run_student_ablation(
    cache_dir: Path,
    device: torch.device,
    mode: str,
    epochs: int = 8,
    batch_size: int = 24,
    seed: int = 42,
    out_dir: Path | None = None,
) -> Dict[str, object]:
    seed_everything(seed)
    t0 = time.perf_counter()
    tr_ds = CachedDAiSEEDataset(cache_dir, "Train")
    va_ds = CachedDAiSEEDataset(cache_dir, "Validation")

    # Windows 下大张量多进程 DataLoader 易触发分页文件不足 (Error 1455)，固定 num_workers=0 稳态运行
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = LightweightConfusionStudentNet(pretrained_backbone=False).to(device)
    ord_crit = OrdinalFocalLoss(gamma=2.0, pos_weight=1.5)
    sup_crit = SupervisedContrastiveLoss(temperature=0.12)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auc = -1.0
    best_res: Dict[str, object] = {}
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            imgs = _prepare_gpu_imgs(batch["strain_imgs"], device)
            nodes = batch["node_feats"].to(device, non_blocking=True)
            conf_gt = batch["confusion_level"].to(device, non_blocking=True)
            st_gt = batch["four_state"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(imgs, nodes)
                loss = ord_crit(out["ordinal_logits"], conf_gt)
                if mode in ("student_ordinal_4state", "student_ordinal_4state_supcon"):
                    loss = loss + 0.35 * F.cross_entropy(out["four_state_logits"], st_gt)
                if mode == "student_ordinal_4state_supcon":
                    loss = loss + 0.25 * sup_crit(out["supcon_emb"], st_gt)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        # 验证集评估：纯 ordinal P(y>=1) 概率（避免被冲突四态头污染）
        model.eval()
        all_p, all_y = [], []
        with torch.inference_mode():
            for batch in va_loader:
                imgs = _prepare_gpu_imgs(batch["strain_imgs"], device)
                nodes = batch["node_feats"].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(imgs, nodes)
                p_ord = torch.sigmoid(out["ordinal_logits"])[:, 0].float().cpu().tolist()
                all_p.extend(p_ord)
                all_y.extend(batch["confusion_level"].tolist())

        res = compute_metrics(np.array(all_y), np.array(all_p))
        if float(res["auc_ge1"]) > best_auc:
            best_auc = float(res["auc_ge1"])
            best_res = {**res, "best_epoch": ep}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{mode} ep {ep:02d}/{epochs}] Val AUC(>=1)={res['auc_ge1']:.4f} | AP={res['ap_ge1']:.4f} | BestF1={res['at_best_val_f1']['f1']:.4f} (@{res['at_best_val_f1']['threshold']})")

    if out_dir is not None and best_state is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"mode": mode, "model_state": best_state, "metrics": best_res}, out_dir / f"{mode}_best.pt")

    best_res["name"] = mode
    best_res["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    best_res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return best_res


def main() -> None:
    parser = argparse.ArgumentParser(description="P1 视觉网络可控消融实验 (DAiSEE Cache)")
    parser.add_argument("--cache-dir", type=str, default=str(PROJECT_ROOT / "data" / "daisee_cache"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "backend" / "checkpoints" / "experiments"))
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P1-ABLATION] device={device} | cache={cache_dir} | seed={args.seed}")

    results: List[Dict[str, object]] = []
    print("\n--- [1/4] Node-Only Temporal Baseline (Ordinal-Only) ---")
    r_node = run_node_baseline(cache_dir, device, epochs=18, seed=args.seed)
    print("  Result:", json.dumps(r_node, ensure_ascii=False))
    results.append(r_node)

    for idx, mode in enumerate(
        ("student_ordinal_only", "student_ordinal_4state", "student_ordinal_4state_supcon"), start=2
    ):
        print(f"\n--- [{idx}/4] {mode} ---")
        r = run_student_ablation(cache_dir, device, mode=mode, epochs=args.epochs, seed=args.seed, out_dir=out_dir)
        results.append(r)

    report_path = out_dir / "p1_vision_ablation_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] P1 消融报告已保存至: {report_path}")


if __name__ == "__main__":
    main()
