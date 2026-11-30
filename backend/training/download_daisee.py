from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import kagglehub
from kagglehub.cache import Cache
from kagglehub.clients import build_kaggle_client
from kagglehub.handle import parse_dataset_handle
from kagglehub.http_resolver import _build_dataset_download_request
import requests
from requests.adapters import HTTPAdapter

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


def _resolve_signed_gcs_url() -> Tuple[str, int, Path]:
    """向 Kaggle 匿名解析最新的 Google Cloud Storage 签名直链与总字节数。"""
    h = parse_dataset_handle(DATASET_HANDLE).with_version(1)
    cache = Cache()
    out_path = Path(cache.get_path(h, None))
    with build_kaggle_client() as client:
        req = _build_dataset_download_request(h, None)
        resp = client.datasets.dataset_api_client.download_dataset(req)
        signed_url = resp.url
        total_size = int(resp.headers.get("Content-Length") or 0)
        resp.close()
    if total_size <= 0:
        raise RuntimeError("未能获取到 DAiSEE 全量归档有效字节长度")
    return signed_url, total_size, out_path


def _parallel_download_full_archive(num_threads: int = 32, chunk_mb: int = 16) -> Path:
    """
    32 线程 HTTP Range 分片并发下载器（支持断点续传、TLS Keep-Alive 连接池复用与签名链接自动刷新）：
      解决国内直连 storage.googleapis.com 单流限速 ~170KB/s 的瓶颈，提速 40~60 倍至 ~8~15MB/s！
    """
    signed_url, total_size, extract_dir = _resolve_signed_gcs_url()
    if (extract_dir / "DAiSEE" / "DataSet" / "Test").exists():
        return extract_dir

    cache_parent = extract_dir.parent.parent
    cache_parent.mkdir(parents=True, exist_ok=True)
    # 清理旧版单流遗留半成品
    old_partial = cache_parent / "1.archive"
    if old_partial.exists():
        try:
            old_partial.unlink()
        except OSError:
            pass

    archive_file = cache_parent / "daisee_full_fast.zip"
    state_file = cache_parent / "daisee_full_fast.chunks.json"
    chunk_size = chunk_mb * 1024 * 1024
    num_chunks = (total_size + chunk_size - 1) // chunk_size

    done_chunks: Set[int] = set()
    if archive_file.exists() and archive_file.stat().st_size == total_size and state_file.exists():
        try:
            done_chunks = set(json.loads(state_file.read_text(encoding="utf-8")))
        except Exception:
            done_chunks = set()
    else:
        print(f"[ALLOC] 预分配 {total_size / (1024**3):.2f} GB 高速分片缓存文件: {archive_file}", flush=True)
        with archive_file.open("wb") as f:
            f.seek(total_size - 1)
            f.write(b"\0")
        state_file.write_text("[]", encoding="utf-8")

    pending = [idx for idx in range(num_chunks) if idx not in done_chunks]
    print(
        f"[FAST-RANGE] 启动 {num_threads} 线程并发拉取全量 DAiSEE | "
        f"总大小: {total_size / (1024**3):.2f} GB | 待传分片: {len(pending)}/{num_chunks} ({chunk_mb}MB/片)",
        flush=True,
    )

    url_state = {"url": signed_url, "ts": time.monotonic()}
    url_lock = threading.Lock()
    io_lock = threading.Lock()
    tls_local = threading.local()

    def get_session() -> requests.Session:
        sess = getattr(tls_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=2)
            sess.mount("https://", adapter)
            tls_local.session = sess
        return sess

    def get_fresh_url(force: bool = False) -> str:
        with url_lock:
            if force or (time.monotonic() - url_state["ts"] > 1200):
                new_u, _, _ = _resolve_signed_gcs_url()
                url_state["url"] = new_u
                url_state["ts"] = time.monotonic()
            return url_state["url"]

    t_start = time.perf_counter()
    bytes_this_run = 0

    with archive_file.open("r+b") as fp:
        def download_one_chunk(c_idx: int) -> int:
            start_b = c_idx * chunk_size
            end_b = min(total_size - 1, start_b + chunk_size - 1)
            expected_len = end_b - start_b + 1
            sess = get_session()

            for attempt in range(5):
                cur_url = get_fresh_url(force=(attempt >= 2))
                try:
                    with sess.get(
                        cur_url,
                        headers={"Range": f"bytes={start_b}-{end_b}"},
                        timeout=(12, 60),
                    ) as r:
                        if r.status_code in (400, 401, 403):
                            get_fresh_url(force=True)
                            continue
                        r.raise_for_status()
                        buf = r.content
                        if len(buf) != expected_len:
                            raise IOError(f"分片长度不完整: {len(buf)} != {expected_len}")
                    with io_lock:
                        fp.seek(start_b)
                        fp.write(buf)
                        done_chunks.add(c_idx)
                    return expected_len
                except Exception as exc:
                    if attempt == 4:
                        raise RuntimeError(f"分片 #{c_idx} 重试 5 次失败: {exc}") from exc
                    time.sleep(1.2 * (attempt + 1))
            return 0

        if pending:
            with ThreadPoolExecutor(max_workers=num_threads) as pool:
                futs = {pool.submit(download_one_chunk, cid): cid for cid in pending}
                completed_now = 0
                for fut in as_completed(futs):
                    n_b = fut.result()
                    bytes_this_run += n_b
                    completed_now += 1
                    if completed_now % 20 == 0 or len(done_chunks) == num_chunks:
                        with io_lock:
                            fp.flush()
                            state_file.write_text(json.dumps(sorted(done_chunks)), encoding="utf-8")
                        elapsed = max(0.1, time.perf_counter() - t_start)
                        speed_mbs = (bytes_this_run / (1024 ** 2)) / elapsed
                        pct = len(done_chunks) * 100.0 / num_chunks
                        rem_mb = (num_chunks - len(done_chunks)) * chunk_mb
                        eta_min = rem_mb / max(0.1, speed_mbs) / 60.0
                        print(
                            f"  [PROGRESS] {pct:5.1f}% ({len(done_chunks)}/{num_chunks} 片) | "
                            f"实时速率: {speed_mbs:5.2f} MB/s | 预计剩余: {eta_min:4.1f} 分钟",
                            flush=True,
                        )

    print(f"[UNZIP] 分片校验完成！正在解压 9,068 段真人视频至: {extract_dir} ...", flush=True)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_file, "r") as zf:
        zf.extractall(extract_dir)

    # 解压成功后释放 14.3GB 压缩包空间
    try:
        archive_file.unlink()
        state_file.unlink()
    except OSError:
        pass
    return extract_dir


def download_full_dataset(target_root: Path) -> None:
    """
    全量模式 (全部 9,068 段官方 DAiSEE 视频, 约 14.3 GB 原始包)：
      32 线程 Range 高速下载解压并秒级目录联接挂载至 data/DAiSEE。
    """
    extracted_dir = _parallel_download_full_archive(num_threads=32, chunk_mb=16)
    src_daisee = extracted_dir / "DAiSEE" if (extracted_dir / "DAiSEE").exists() else extracted_dir
    print(f"[CACHE-READY] 全量 DAiSEE 下载解压完成: {src_daisee}", flush=True)

    target_root.parent.mkdir(parents=True, exist_ok=True)
    if target_root.exists() and not (target_root / "DataSet" / "Test").exists():
        shutil.rmtree(target_root)

    if not target_root.exists():
        # Windows 下使用目录联接 (Junction) 免除二次拷贝 14GB 文件，瞬间就绪！
        cmd = ["cmd", "/c", "mklink", "/J", str(target_root), str(src_daisee)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[LINKED] 已通过目录联接秒级挂载至: {target_root}", flush=True)
            return
        shutil.copytree(src_daisee, target_root, dirs_exist_ok=True)
    print(f"[READY] 全量 DAiSEE 数据集已就绪: {target_root}", flush=True)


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
