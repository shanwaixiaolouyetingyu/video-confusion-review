from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv_engine.gaze_and_screen import GazeScreenMapper, PupilLuminanceDeconfounder
from backend.cv_engine.holistic_cues import AnatomicalNodeExtractor
from backend.cv_engine.signal_enhancer import compute_optical_strain_rgb, remove_specular_glare_and_clahe
from backend.cv_engine.webcam_tracker import DEFAULT_MODEL_PATH, WebcamConfusionEngine
from backend.training.daisee_dataset import map_daisee_row_to_4state

# 每个子进程独立持有一个常驻 FaceLandmarker 实例，避免每段视频重复初始化模型开销
_WORKER_LANDMARKER = None
_WORKER_TS_OFFSET = 0


def _init_worker(model_path_str: str) -> None:
    global _WORKER_LANDMARKER, _WORKER_TS_OFFSET
    cv2.setNumThreads(1)
    model_bytes = Path(model_path_str).read_bytes()
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    _WORKER_LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    _WORKER_TS_OFFSET = 1000


def _process_one_clip_task(task: Tuple[str, str, int, int, int, int]) -> bool:
    """子进程执行单元：(video_path, target_pt_path, confusion, four_state, seq_len, img_size)"""
    global _WORKER_LANDMARKER, _WORKER_TS_OFFSET
    vp_str, out_pt_str, c_v, state_4, seq_len, img_size = task
    out_pt = Path(out_pt_str)
    if out_pt.exists():
        return True

    cap = cv2.VideoCapture(vp_str)
    if not cap.isOpened():
        return False

    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_indices = set(np.linspace(0, max(0, total - 1), seq_len, dtype=int).tolist())

    node_extractor = AnatomicalNodeExtractor(fps=max(8.0, seq_len / 10.0))
    gaze_mapper = GazeScreenMapper()
    pupil_dec = PupilLuminanceDeconfounder()

    prev_gray: Optional[np.ndarray] = None
    strain_list: List[np.ndarray] = []
    nodes_list: List[np.ndarray] = []

    frame_idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break
        if frame_idx in sample_indices:
            h, w = frame_bgr.shape[:2]
            wall_sec = frame_idx / fps
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            _WORKER_TS_OFFSET += 34
            res = _WORKER_LANDMARKER.detect_for_video(mp_img, _WORKER_TS_OFFSET)

            if res.face_landmarks:
                lm_list = res.face_landmarks[0]
                lms = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
                bs_map = (
                    {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
                    if res.face_blendshapes
                    else {}
                )

                x1 = max(0, int(np.min(lms[:, 0]) - 18))
                y1 = max(0, int(np.min(lms[:, 1]) - 24))
                x2 = min(w, int(np.max(lms[:, 0]) + 18))
                y2 = min(h, int(np.max(lms[:, 1]) + 24))
                face_crop = (
                    cv2.resize(frame_bgr[y1:y2, x1:x2], (img_size, img_size))
                    if (x2 > x1 + 20 and y2 > y1 + 20)
                    else cv2.resize(frame_bgr, (img_size, img_size))
                )

                clean = remove_specular_glare_and_clahe(face_crop)
                strain_rgb, _ = compute_optical_strain_rgb(prev_gray, clean.cleaned_gray, out_size=(img_size, img_size))
                prev_gray = clean.cleaned_gray

                yaw, pitch, roll = WebcamConfusionEngine.estimate_head_pose(lms, w, h)
                _, _, _, reg_saccade, _ = gaze_mapper.map_gaze(lms, yaw, pitch, wall_sec)
                p_ratio, p_conf = pupil_dec.estimate_pupil_iris_ratio(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), lms, clean.glare_ratio
                )
                p_res = pupil_dec.compute_residual(p_ratio, p_conf, clean.illumination_score, wall_sec, calibrating=False)

                cues = node_extractor.extract(
                    lms,
                    bs_map,
                    yaw,
                    pitch,
                    roll,
                    wall_sec,
                    frame_bgr=frame_bgr,
                    regressive_saccade=reg_saccade,
                    pupil_residual=p_res,
                )
                strain_list.append(strain_rgb.transpose(2, 0, 1))
                nodes_list.append(cues.node_features)
            else:
                strain_list.append(np.zeros((3, img_size, img_size), dtype=np.uint8))
                nodes_list.append(np.zeros((7, 16), dtype=np.float32))
        frame_idx += 1

    cap.release()
    if not strain_list:
        return False

    while len(strain_list) < seq_len:
        strain_list.append(strain_list[-1])
        nodes_list.append(nodes_list[-1])

    t_imgs = torch.from_numpy(np.stack(strain_list[:seq_len], axis=0)).to(torch.uint8)
    t_nodes = torch.from_numpy(np.stack(nodes_list[:seq_len], axis=0)).to(torch.float32)
    torch.save(
        {
            "strain_imgs": t_imgs,
            "node_feats": t_nodes,
            "confusion": c_v,
            "four_state": state_4,
        },
        out_pt,
    )
    return True


def run_preprocess(
    daisee_root: Path,
    out_dir: Path,
    seq_len: int = 16,
    img_size: int = 224,
    workers: int = 0,
    max_clips: int = 0,
    include_test: bool = False,
) -> None:
    num_workers = workers if workers > 0 else max(4, min(10, (os.cpu_count() or 6) - 2))
    print(f"[PREPROCESS] 启用 {num_workers} 个并行工作进程提取 DAiSEE 特征 (常驻算子复用模式)", flush=True)

    target_splits = ("Train", "Validation", "Test") if include_test else ("Train", "Validation")
    for split in target_splits:
        csv_file = daisee_root / "Labels" / f"{split}Labels.csv"
        video_dir = daisee_root / "DataSet" / split
        if not csv_file.exists() or not video_dir.exists():
            print(f"[SKIP] 未找到 {split} 分区 ({csv_file})")
            continue

        split_out = out_dir / split
        split_out.mkdir(parents=True, exist_ok=True)

        vmap: Dict[str, Path] = {}
        for ext in ("*.avi", "*.mp4"):
            for p in video_dir.rglob(ext):
                vmap[p.name] = p
                vmap[p.stem] = p

        tasks: List[Tuple[str, str, int, int, int, int]] = []
        already_done = 0
        with csv_file.open("r", encoding="utf-8-sig") as f:
            for raw_row in csv.DictReader(f):
                row = {k.strip(): (v or "").strip() for k, v in raw_row.items() if k}
                clip_id = row.get("ClipID", "")
                stem = Path(clip_id).stem
                target_pt = split_out / f"{stem}.pt"
                if target_pt.exists():
                    already_done += 1
                    if max_clips > 0 and already_done >= max_clips:
                        break
                    continue
                vp = vmap.get(clip_id) or vmap.get(stem)
                if vp is None:
                    continue

                b_v, e_v = int(row.get("Boredom") or 0), int(row.get("Engagement") or 2)
                c_v, f_v = int(row.get("Confusion") or 0), int(row.get("Frustration") or 0)
                tasks.append(
                    (
                        str(vp),
                        str(target_pt),
                        c_v,
                        map_daisee_row_to_4state(b_v, e_v, c_v, f_v),
                        seq_len,
                        img_size,
                    )
                )
                if max_clips > 0 and (already_done + len(tasks)) >= max_clips:
                    break

        if not tasks:
            print(f"[DONE] {split} 分区全部已缓存 ({already_done} 条)。")
            continue

        saved = already_done
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(str(DEFAULT_MODEL_PATH),),
        ) as pool:
            futures = [pool.submit(_process_one_clip_task, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futures), 1):
                if fut.result():
                    saved += 1
                if idx % 200 == 0 or idx == len(tasks):
                    print(f"[{split}] 并行进度 {idx}/{len(tasks)} | 累计成功缓存: {saved}", flush=True)

        print(f"[DONE] {split} 分区预处理完成，共 {saved} 条样本。", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DAiSEE 多进程并行去反光应变与 7 分区特征预提取工具")
    parser.add_argument("--daisee-root", type=str, required=True, help="DAiSEE 解压根目录（含 DataSet/ 与 Labels/）")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "data" / "daisee_cache"), help="输出张量缓存目录")
    parser.add_argument("--seq-len", type=int, default=16, help="每段 10s 视频均匀采样帧数")
    parser.add_argument("--workers", type=int, default=0, help="并行 CPU 进程数（0 表示自动按核心数分配）")
    parser.add_argument("--max-clips", type=int, default=0, help="调试用：每个分区最多处理条数（0为全量）")
    parser.add_argument("--include-test", action="store_true", help="是否同时预提取 Test 分区（训练阶段默认仅需 Train+Validation）")
    args = parser.parse_args()

    run_preprocess(
        Path(args.daisee_root),
        Path(args.out_dir),
        seq_len=args.seq_len,
        workers=args.workers,
        max_clips=args.max_clips,
        include_test=args.include_test,
    )


if __name__ == "__main__":
    main()
