from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.dl_models.confusion_net import (
    LightweightConfusionStudentNet,
    TwoStreamConfusionTeacherNet,
    count_parameters,
)
from backend.dl_models.losses import (
    OrdinalFocalLoss,
    SpatioTemporalDistillationLoss,
    SupervisedContrastiveLoss,
)
from backend.training.daisee_dataset import (
    CachedDAiSEEDataset,
    RawDAiSEEVideoDataset,
    SyntheticConfusionDataset,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CKPT_DIR = PROJECT_ROOT / "backend" / "checkpoints"
PLOT_DIR = CKPT_DIR / "plots"


def _prepare_gpu_imgs(imgs: torch.Tensor, device: torch.device) -> torch.Tensor:
    t = imgs.to(device, non_blocking=True)
    if t.dtype == torch.uint8:
        t = t.float().div_(255.0)
    return t


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    all_probs: List[float] = []
    all_bin_gt: List[int] = []
    all_pred_4: List[int] = []
    all_gt_4: List[int] = []
    zone_imp_sum = np.zeros(7, dtype=np.float64)
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            imgs = _prepare_gpu_imgs(batch["strain_imgs"], device)
            nodes = batch["node_feats"].to(device, non_blocking=True)
            conf_gt = batch["confusion_level"].numpy()
            state_gt = batch["four_state"].numpy()

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(imgs, nodes)

            probs = out["confusion_prob"].float().cpu().numpy()
            pred_4 = out["four_state_logits"].argmax(dim=-1).cpu().numpy()
            zone_imp_sum += out["zone_importance"].float().mean(dim=0).cpu().numpy()
            n_batches += 1

            all_probs.extend(probs.tolist())
            all_bin_gt.extend((conf_gt >= 1).astype(int).tolist())
            all_pred_4.extend(pred_4.tolist())
            all_gt_4.extend(state_gt.tolist())

    bin_preds = (np.array(all_probs) >= 0.48).astype(int)
    f1_conf = float(f1_score(all_bin_gt, bin_preds, zero_division=0))
    f1_4state = float(f1_score(all_gt_4, all_pred_4, average="macro", zero_division=0))
    try:
        auc_conf = float(roc_auc_score(all_bin_gt, all_probs)) if len(set(all_bin_gt)) > 1 else 0.5
    except ValueError:
        auc_conf = 0.5

    cm = confusion_matrix(all_gt_4, all_pred_4, labels=[0, 1, 2, 3])
    zone_weights = (zone_imp_sum / max(1, n_batches)).tolist()

    return {
        "confusion_f1": round(f1_conf, 4),
        "four_state_macro_f1": round(f1_4state, 4),
        "confusion_auc": round(auc_conf, 4),
        "confusion_matrix": cm.tolist(),
        "zone_weights": [round(w, 4) for w in zone_weights],
    }


def save_training_artifacts(
    history: List[Dict[str, float]],
    best_metrics: Dict[str, object],
) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=220)
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", lw=2, color="#0284C7", label="Total Loss (OrdinalFocal + SupCon)")
    ax1.set_title("42M 双流对比解耦网络训练损失曲线")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend()

    ax2.plot(epochs, [h["val_f1"] * 100 for h in history], marker="s", lw=2, color="#059669", label="四态 Macro-F1 (%)")
    ax2.plot(epochs, [h["val_auc"] * 100 for h in history], marker="^", lw=2, color="#7C3AED", label="困惑判别 ROC-AUC (%)")
    ax2.set_title("验证集困惑判别指标演化")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "training_curves.png", dpi=220)
    plt.close(fig)

    cm = np.array(best_metrics["confusion_matrix"], dtype=np.float64)
    cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)
    fig2, ax = plt.subplots(figsize=(5.4, 4.6), dpi=220)
    ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    labels = ["真困惑", "认真专注", "无聊走神", "说话/伪影"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_yticklabels(labels, fontweight="bold")
    ax.set_xlabel("模型预测类别")
    ax.set_ylabel("真实标注类别")
    ax.set_title("四态监督对比解耦验证混淆矩阵")
    for r in range(4):
        for c in range(4):
            v = cm_norm[r, c]
            ax.text(c, r, f"{v*100:.1f}%", ha="center", va="center",
                    color="white" if v > 0.5 else "#0F172A", fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "confusion_matrix_4state.png", dpi=220)
    plt.close(fig2)

    zw = np.array(best_metrics["zone_weights"], dtype=np.float64) * 100.0
    order = np.argsort(zw)
    zh_names = ["眉心印堂", "左眼周/眨眼", "右眼周/眨眼", "鼻唇面中", "口唇紧抿/下颌", "头姿前倾/定格", "手脸托腮/挠头"]
    fig3, ax3 = plt.subplots(figsize=(6.2, 4.0), dpi=220)
    ax3.barh(range(7), zw[order], color="#0284C7")
    ax3.set_yticks(range(7))
    ax3.set_yticklabels([zh_names[i] for i in order], fontweight="bold")
    ax3.set_xlabel("ST-GAT 注意力权重占比 (%)")
    ax3.set_title("7 解剖分区对困惑判别的定量贡献度")
    ax3.grid(True, axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "gat_7zone_importance.png", dpi=220)
    plt.close(fig3)


def build_dataloaders(args: argparse.Namespace) -> Tuple[DataLoader, DataLoader, str]:
    is_real_disk_data = False
    if args.smoke_test:
        train_ds = SyntheticConfusionDataset(num_samples=args.smoke_samples, seq_len=args.seq_len, img_size=args.img_size, seed=42)
        val_ds = SyntheticConfusionDataset(num_samples=max(40, args.smoke_samples // 3), seq_len=args.seq_len, img_size=args.img_size, seed=99)
        mode_tag = f"Synthetic-4State-SmokeTest ({len(train_ds)} train / {len(val_ds)} val)"
    elif args.cache_dir and (Path(args.cache_dir) / "Train").exists():
        cache_path = Path(args.cache_dir)
        val_dir = cache_path / "Validation"
        if not val_dir.exists() or not any(val_dir.glob("*.pt")):
            raise FileNotFoundError(
                f"正式训练要求存在独立验证集目录 {val_dir}（禁止静默回退到 Train 以免数据泄漏）。"
            )
        train_ds = CachedDAiSEEDataset(cache_path, split="Train")
        val_ds = CachedDAiSEEDataset(cache_path, split="Validation")
        tr_subjs = {p.stem[:6] for p in train_ds.files}
        va_subjs = {p.stem[:6] for p in val_ds.files}
        overlap = tr_subjs & va_subjs
        if overlap:
            raise ValueError(f"检测到 Train/Validation 参与者重叠 ({len(overlap)} 人)，拒绝训练以防数据泄漏。")
        mode_tag = f"DAiSEE-TensorCache ({args.cache_dir} | subj_overlap=0)"
        is_real_disk_data = True
    elif args.daisee_root and Path(args.daisee_root).exists():
        train_ds = RawDAiSEEVideoDataset(Path(args.daisee_root), split="Train", seq_len=args.seq_len, img_size=args.img_size)
        val_ds = RawDAiSEEVideoDataset(Path(args.daisee_root), split="Validation", seq_len=args.seq_len, img_size=args.img_size)
        mode_tag = f"DAiSEE-EndToEnd-RawVideo ({args.daisee_root})"
        is_real_disk_data = True
    else:
        print("[INFO] 本地尚未放入 DAiSEE 数据集，自动启用内置四态拟真基准集进行 GPU 训练验证！")
        train_ds = SyntheticConfusionDataset(num_samples=args.smoke_samples, seq_len=args.seq_len, img_size=args.img_size, seed=42)
        val_ds = SyntheticConfusionDataset(num_samples=max(40, args.smoke_samples // 3), seq_len=args.seq_len, img_size=args.img_size, seed=99)
        mode_tag = f"Auto-Synthetic-Benchmark ({len(train_ds)} train / {len(val_ds)} val)"

    # 真实磁盘数据集默认启用多进程预取 + persistent_workers，消除 GPU 等待读盘空转
    nw = args.workers if args.workers >= 0 else (min(4, os.cpu_count() or 2) if is_real_disk_data else 0)
    loader_kwargs = {
        "num_workers": nw,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": (nw > 0),
    }
    if nw > 0:
        loader_kwargs["prefetch_factor"] = 2

    # 针对真实 DAiSEE 严重的类别长尾分布（专注~70% / 困惑~10% / 挫败~4%），自动构造四态均衡采样器，确保每个 Batch 均含充足正负对比簇
    sampler = None
    if isinstance(train_ds, CachedDAiSEEDataset):
        st_labels = [int(torch.load(p, map_location="cpu", weights_only=False)["four_state"]) for p in train_ds.files]
    elif isinstance(train_ds, RawDAiSEEVideoDataset):
        st_labels = [rec[2] for rec in train_ds.records]
    else:
        st_labels = []

    if st_labels:
        counts = np.bincount(st_labels, minlength=4).astype(np.float64)
        inv_w = 1.0 / np.maximum(counts, 1.0)
        sample_weights = torch.tensor([inv_w[s] for s in st_labels], dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(st_labels), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=(len(train_ds) > args.batch_size),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader, f"{mode_tag} | num_workers={nw}"


def main() -> None:
    parser = argparse.ArgumentParser(description="~42M 双流时空四态对比解耦网络加速训练与师生蒸馏脚本")
    parser.add_argument("--daisee-root", type=str, default=str(PROJECT_ROOT / "data" / "DAiSEE"), help="官方 DAiSEE 数据集路径")
    parser.add_argument("--cache-dir", type=str, default=str(PROJECT_ROOT / "data" / "daisee_cache"), help="预提取张量缓存路径")
    parser.add_argument("--epochs", type=int, default=30, help="最大训练轮数（配合早停自动收敛结束）")
    parser.add_argument("--patience", type=int, default=6, help="Early Stopping 容忍轮数（验证集指标不升则提前结束）")
    parser.add_argument("--batch-size", type=int, default=16, help="批大小（冻结浅层 + channels_last 后 4080 可开 16~24）")
    parser.add_argument("--workers", type=int, default=-1, help="DataLoader 读盘线程数（-1 自动：真实集=4，内存集=0）")
    parser.add_argument("--seq-len", type=int, default=12, help="每段视频采样时序帧数")
    parser.add_argument("--img-size", type=int, default=224, help="光学应变空间分辨率")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="初始学习率")
    parser.add_argument("--pretrained", action="store_true", help="加载 ImageNet 预训练 ConvNeXt-Tiny 权重")
    parser.add_argument("--no-freeze-stem", action="store_true", help="关闭 ConvNeXt 前两层冻结（默认开启浅层冻结提速）")
    parser.add_argument("--distill-student", action="store_true", default=True, help="训练后自动蒸馏轻量学生网")
    parser.add_argument("--smoke-test", action="store_true", help="快速验证 GPU 训练管线（输出写入独立 smoke/ 目录，不覆盖正式权重）")
    parser.add_argument("--smoke-samples", type=int, default=128, help="快速验证训练样本数")
    parser.add_argument("--out-dir", type=str, default="", help="可选：将本次实验权重与摘要输出至独立目录，保留旧权重")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (CKPT_DIR / "smoke" if args.smoke_test else CKPT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # 开启 RTX 4080 cuDNN 卷积核自动寻优与 TF32 矩阵乘加速
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    gpu_desc = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    teacher = TwoStreamConfusionTeacherNet(pretrained_backbone=args.pretrained)
    total_all = sum(p.numel() for p in teacher.parameters()) / 1e6

    if not args.no_freeze_stem:
        teacher.freeze_early_spatial_stages(num_stages=2)

    if device.type == "cuda":
        teacher = teacher.to(device=device, memory_format=torch.channels_last)
    else:
        teacher = teacher.to(device)

    trainable_raw, trainable_m = count_parameters(teacher)

    print("=" * 80)
    print(f"[MODEL] 主力教师网络: TwoStreamConfusionTeacherNet (总容量: {total_all:.2f}M 参数)")
    print(f"[SPEED] 加速优化已启用: channels_last + cuDNN Benchmark + TF32 + 浅层Stage冻结 + 早停(patience={args.patience})")
    print(f"[PARAM] 当前活跃可训练参数: {trainable_raw:,} ({trainable_m:.2f}M) | 设备: {gpu_desc}")
    print("=" * 80)

    train_loader, val_loader, data_desc = build_dataloaders(args)
    print(f"[DATA ] {data_desc}")

    ord_criterion = OrdinalFocalLoss(gamma=2.0, pos_weight=2.0)
    supcon_criterion = SupervisedContrastiveLoss(temperature=0.12)
    trainable_params = [p for p in teacher.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history: List[Dict[str, float]] = []
    best_score = -1.0
    best_metrics: Dict[str, object] = {}
    no_improve_epochs = 0
    teacher_ckpt = out_dir / "best_teacher_42m.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        teacher.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            imgs = _prepare_gpu_imgs(batch["strain_imgs"], device)
            nodes = batch["node_feats"].to(device, non_blocking=True)
            conf_gt = batch["confusion_level"].to(device, non_blocking=True)
            state_gt = batch["four_state"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = teacher(imgs, nodes)
                loss_ord = ord_criterion(out["ordinal_logits"], conf_gt)
                loss_ce4 = F.cross_entropy(out["four_state_logits"], state_gt)
                loss_sup = supcon_criterion(out["supcon_emb"], state_gt)
                loss = loss_ord + 0.55 * loss_ce4 + 0.35 * loss_sup

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(1, steps)
        val_res = evaluate_model(teacher, val_loader, device)
        dt = time.perf_counter() - t0
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0

        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] "
            f"Loss={avg_loss:.4f} | 4State-F1={val_res['four_state_macro_f1']*100:5.1f}% | "
            f"Conf-F1={val_res['confusion_f1']*100:5.1f}% | AUC={val_res['confusion_auc']*100:5.1f}% | "
            f"VRAM={vram_mb:.0f}MB | {dt:.2f}s"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_f1": float(val_res["four_state_macro_f1"]),
                "val_auc": float(val_res["confusion_auc"]),
            }
        )

        combo = 0.5 * float(val_res["four_state_macro_f1"]) + 0.5 * float(val_res["confusion_auc"])
        if combo > best_score + 1e-4:
            best_score = combo
            best_metrics = val_res
            no_improve_epochs = 0
            torch.save(
                {
                    "arch": "TwoStreamConfusionTeacherNet_42M",
                    "params_total_m": round(total_all, 2),
                    "model_state": teacher.state_dict(),
                    "metrics": val_res,
                },
                teacher_ckpt,
            )
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= args.patience:
                print(f"[EARLY-STOP] 验证集综合指标连续 {args.patience} 轮未提升，提前完成收敛！")
                break

    if not args.smoke_test and not args.out_dir:
        save_training_artifacts(history, best_metrics)
    (out_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "smoke_test": bool(args.smoke_test),
                "data_desc": data_desc,
                "params_total_m": round(total_all, 2),
                "best_metrics": best_metrics,
                "history": history,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVED] 42M 教师网络最佳权重已保存至: {teacher_ckpt}")

    if args.distill_student:
        student = LightweightConfusionStudentNet(pretrained_backbone=False).to(device)
        _, stu_m = count_parameters(student)
        print(f"\n[DISTILL] 启动跨尺度师生知识蒸馏: Teacher({total_all:.1f}M) -> Student({stu_m:.2f}M)...")
        # 加载最优教师权重指导蒸馏
        best_ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
        teacher.load_state_dict(best_ckpt["model_state"])
        teacher.eval()

        kd_loss_fn = SpatioTemporalDistillationLoss(temp=2.5)
        stu_opt = torch.optim.AdamW(student.parameters(), lr=4e-4, weight_decay=1e-3)
        kd_epochs = min(10, max(3, len(history) // 2))
        best_stu_auc = -1.0
        best_stu_state = None
        best_stu_metrics: Dict[str, object] = {}

        for ep in range(1, kd_epochs + 1):
            student.train()
            kd_sum = 0.0
            for batch in train_loader:
                imgs = _prepare_gpu_imgs(batch["strain_imgs"], device)
                nodes = batch["node_feats"].to(device, non_blocking=True)
                conf_gt = batch["confusion_level"].to(device, non_blocking=True)

                stu_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        t_out = teacher(imgs, nodes)

                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    s_out = student(imgs, nodes)
                    loss_kd = 0.7 * kd_loss_fn(s_out, t_out) + 0.3 * ord_criterion(s_out["ordinal_logits"], conf_gt)

                scaler.scale(loss_kd).backward()
                scaler.step(stu_opt)
                scaler.update()
                kd_sum += float(loss_kd.item())

            stu_val = evaluate_model(student, val_loader, device)
            cur_auc = float(stu_val["confusion_auc"])
            print(
                f"  [Student KD {ep:02d}/{kd_epochs:02d}] Loss={kd_sum/max(1,len(train_loader)):.4f} | "
                f"4State-F1={stu_val['four_state_macro_f1']*100:5.1f}% | AUC={cur_auc*100:5.1f}%"
            )
            if cur_auc >= best_stu_auc:
                best_stu_auc = cur_auc
                best_stu_metrics = stu_val
                best_stu_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        stu_ckpt = out_dir / "best_student_distilled.pt"
        torch.save(
            {
                "arch": "LightweightConfusionStudentNet",
                "params_m": stu_m,
                "model_state": best_stu_state if best_stu_state is not None else student.state_dict(),
                "metrics": best_stu_metrics or stu_val,
            },
            stu_ckpt,
        )
        print(f"[SAVED] 蒸馏学生网络最佳权重 (Val AUC={best_stu_auc*100:.2f}%) 已保存至: {stu_ckpt}")


if __name__ == "__main__":
    main()
