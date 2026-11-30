from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.training.daisee_dataset import map_daisee_row_to_4state

DATASET_HANDLE = "olgaparfenova/daisee"
TARGET_DAISEE_DIR = PROJECT_ROOT / "data" / "DAiSEE"


def download_labels(target_root: Path) -> Dict[str, Path]:
    labels_dir = target_root / "Labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    out_paths: Dict[str, Path] = {}

    for split in ("Train", "Validation", "Test"):
        fname = f"{split}Labels.csv"
        cached = Path(kagglehub.dataset_download(DATASET_HANDLE, path=f"DAiSEE/Labels/{fname}"))
        dst = labels_dir / fname
        shutil.copy2(cached, dst)
        out_paths[split] = dst
        print(f"[LABELS] 已同步官方标签表: {dst}")
    return out_paths


def select_stratified_clips(csv_path: Path, per_class: int) -> List[str]:
    """从官方标签表中按四态 (真困惑/认真专注/无聊走神/挫败) 均衡抽样真人视频 ClipID。"""
    buckets: Dict[int, List[str]] = {0: [], 1: [], 2: [], 3: []}
    with csv_path.open("r", encoding="utf-8-sig") as f:
        for raw_row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in raw_row.items() if k}
            cid = row.get("ClipID", "")
            if not cid:
                continue
            b_v = int(row.get("Boredom") or 0)
            e_v = int(row.get("Engagement") or 2)
            c_v = int(row.get("Confusion") or 0)
            f_v = int(row.get("Frustration") or 0)
            st = map_daisee_row_to_4state(b_v, e_v, c_v, f_v)
            if len(buckets[st]) < per_class:
                buckets[st].append(cid)
            if all(len(v) >= per_class for v in buckets.values()):
                break

    selected: List[str] = []
    for st in (0, 1, 2, 3):
        selected.extend(buckets[st])
    return selected


def _fetch_single_clip(args: Tuple[str, str, Path]) -> bool:
    split, clip_id, target_root = args
    stem = Path(clip_id).stem
    subj = stem[:6]
    dst_file = target_root / "DataSet" / split / subj / stem / clip_id
    if dst_file.exists() and dst_file.stat().st_size > 10_000:
        return True

    remote_subpath = f"DAiSEE/DataSet/{split}/{subj}/{stem}/{clip_id}"
    for attempt in range(3):
        try:
            src = Path(kagglehub.dataset_download(DATASET_HANDLE, path=remote_subpath))
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst_file)
            return True
        except Exception as exc:
            if attempt == 2:
                print(f"  [WARN] 跳过 {clip_id}: {exc}")
                return False
            time.sleep(0.8 * (attempt + 1))
    return False


def download_quick_real_subset(target_root: Path, train_per_class: int = 20, val_per_class: int = 8, threads: int = 3) -> None:
    """
    快速真人子集模式 (~112 段真实 DAiSEE 学生视频, 约 145MB)：
      四态均衡抽样，1~2 分钟即可拉取完毕并立即体验真实人脸视频预处理与 42M GPU 训练！
    """
    label_files = download_labels(target_root)
    plan = [
        ("Train", select_stratified_clips(label_files["Train"], per_class=train_per_class)),
        ("Validation", select_stratified_clips(label_files["Validation"], per_class=val_per_class)),
    ]

    for split, clip_ids in plan:
        print(f"\n[DOWNLOAD] 正在并发拉取 {split} 四态均衡真人视频 ({len(clip_ids)} 段, threads={threads})...")
        tasks = [(split, cid, target_root) for cid in clip_ids]
        ok_cnt = 0
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futs = [pool.submit(_fetch_single_clip, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                if fut.result():
                    ok_cnt += 1
                if idx % 16 == 0 or idx == len(tasks):
                    print(f"  [{split}] 进度 {idx}/{len(tasks)} | 成功落盘: {ok_cnt}")


def download_full_dataset(target_root: Path) -> None:
    """
    全量模式 (全部 9,068 段官方 DAiSEE 视频, 约 11.8 GB)：
      单流高速下载完整压缩包并链接/同步至 data/DAiSEE。
    """
    print(f"[FULL-DOWNLOAD] 开始免登录高速下载完整 DAiSEE 数据集 ({DATASET_HANDLE}, 约 11.8 GB)...")
    downloaded_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
    src_daisee = downloaded_dir / "DAiSEE" if (downloaded_dir / "DAiSEE").exists() else downloaded_dir
    print(f"[CACHE-READY] KaggleHub 下载解压完成: {src_daisee}")

    target_root.parent.mkdir(parents=True, exist_ok=True)
    if target_root.exists() and not (target_root / "DataSet" / "Test").exists():
        shutil.rmtree(target_root)

    if not target_root.exists():
        # Windows 下使用目录联接 (Junction) 免除二次拷贝 12GB 文件，瞬间就绪！
        cmd = ["cmd", "/c", "mklink", "/J", str(target_root), str(src_daisee)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[LINKED] 已通过目录联接秒级挂载至: {target_root}")
            return
        shutil.copytree(src_daisee, target_root, dirs_exist_ok=True)
    print(f"[READY] 全量 DAiSEE 数据集已就绪: {target_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DAiSEE 真人数据集免登录自动拉取与可选一键训练管线")
    parser.add_argument(
        "--mode",
        choices=["quick-real", "full"],
        default="quick-real",
        help="quick-real: 1~2分钟拉取四态均衡真人精选集(~150MB); full: 拉取全量 9,068 段数据集(~11.8GB)",
    )
    parser.add_argument("--train-per-class", type=int, default=20, help="quick-real 模式下每类训练样本数")
    parser.add_argument("--val-per-class", type=int, default=8, help="quick-real 模式下每类验证样本数")
    parser.add_argument("--auto-train", action="store_true", help="下载完成后自动执行多进程特征提取与 42M GPU 训练")
    parser.add_argument("--epochs", type=int, default=25, help="自动训练最大轮数")
    args = parser.parse_args()

    if args.mode == "full":
        download_full_dataset(TARGET_DAISEE_DIR)
    else:
        download_quick_real_subset(
            TARGET_DAISEE_DIR,
            train_per_class=args.train_per_class,
            val_per_class=args.val_per_class,
        )

    if args.auto_train:
        py_exe = sys.executable
        cache_dir = PROJECT_ROOT / "data" / "daisee_cache"
        print("\n[STEP 2/3] 启动多进程真人视频去反光光学应变与 7 部位特征提取...")
        subprocess.run(
            [py_exe, str(PROJECT_ROOT / "backend" / "training" / "preprocess_daisee.py"),
             "--daisee-root", str(TARGET_DAISEE_DIR), "--out-dir", str(cache_dir), "--seq-len", "12"],
            check=True,
        )
        print("\n[STEP 3/3] 启动 RTX 4080 42M 双流四态对比解耦网络正式训练...")
        subprocess.run(
            [py_exe, str(PROJECT_ROOT / "backend" / "training" / "train_confusion.py"),
             "--daisee-root", str(TARGET_DAISEE_DIR), "--cache-dir", str(cache_dir),
             "--epochs", str(args.epochs), "--patience", "6", "--batch-size", "16", "--pretrained"],
            check=True,
        )


if __name__ == "__main__":
    main()
