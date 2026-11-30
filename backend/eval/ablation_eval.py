from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# 支持在 PyCharm 中直接运行当前脚本
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.fusion.confusion_ranker import ConfusionRanker, build_5s_sliding_windows, filter_valid_signals
from backend.schemas import BehaviorEvent, CVMetricPoint, KnowledgeSegment, SubtitleCue
from backend.segmenter.video_segmenter import VideoSegmenter, load_mock_course

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "sample_eval_dataset.json"


def refine_cut_point_in_segment(
    seg: KnowledgeSegment,
    mode: str,
    valid_events: Sequence[BehaviorEvent],
    valid_cv: Sequence[CVMetricPoint],
    subtitles: Sequence[SubtitleCue],
) -> float:
    """
    在命中的候选知识点内部定位具体回看切点，并经 2–4 秒句首回溯校准：
      - behavior_only: 依据段内首次有效回拖目标点 / 降速点定位，若无行为则回退到章节起点；
      - cv_only: 依据段内 5s 视觉困惑峰值起点定位，若弱响应则回退到章节起点；
      - multimodal: 融合 5s 多模态峰值起点与句首回溯校准（VideoSegmenter.calibrate_sentence_start）。
    """
    windows = build_5s_sliding_windows(seg.end_sec, valid_events, valid_cv, window_sec=5.0)
    seg_wins = [w for w in windows if seg.start_sec <= w["start_sec"] < seg.end_sec]

    raw_onset = seg.start_sec
    if mode == "behavior_only":
        beh_wins = [w for w in seg_wins if w["s_beh"] >= 0.25]
        if beh_wins:
            raw_onset = beh_wins[0]["start_sec"]
    elif mode == "cv_only":
        cv_wins = [w for w in seg_wins if w["s_cv"] >= 0.35]
        if cv_wins:
            raw_onset = cv_wins[0]["start_sec"]
    else:
        mm_wins = [w for w in seg_wins if (w["s_fused"] >= 0.22 or w["s_cv"] >= 0.40 or w["s_beh"] >= 0.30)]
        if mm_wins:
            raw_onset = mm_wins[0]["start_sec"]

    if subtitles:
        return VideoSegmenter.calibrate_sentence_start(raw_onset, subtitles, backtrack_sec=3.0)
    return max(seg.start_sec, round(raw_onset - 3.0, 2))


def evaluate_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> List[Dict[str, float | str]]:
    """
    执行三组消融对比实验（Spec Stage 4）：
      1. 仅交互行为 (behavior_only)
      2. 仅端侧 CV (cv_only)
      3. CV + 行为多模态融合 (multimodal)
    计算指标：Hit@1、Hit@2、切点平均绝对误差 MAE (秒)
    """
    payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    sessions = payload.get("sessions", [])
    default_segments = load_mock_course()
    seg_map = {s.id: s for s in default_segments}
    ranker = ConfusionRanker(window_sec=5.0)

    configs = [
        ("behavior_only", "仅交互行为 (Behavior-Only)"),
        ("cv_only", "仅端侧 CV (CV-Only)"),
        ("multimodal", "CV + 行为多模态融合 (Multimodal)"),
    ]

    summary_rows: List[Dict[str, float | str]] = []

    for mode_key, mode_label in configs:
        hit1_list: List[float] = []
        hit2_list: List[float] = []
        mae_list: List[float] = []

        for sess in sessions:
            sid = sess["session_id"]
            gt_ids = set(sess.get("ground_truth_ids", []))
            gt_start_sec = float(sess.get("gt_start_sec", 0.0))

            segs = (
                [KnowledgeSegment.model_validate(s) for s in sess["segments"]]
                if "segments" in sess
                else default_segments
            )
            events = [BehaviorEvent.model_validate(e) for e in sess.get("events", [])]
            cv_pts = [CVMetricPoint.model_validate(p) for p in sess.get("cv_points", [])]
            subs = [SubtitleCue.model_validate(c) for c in sess.get("subtitles", [])]

            resp = ranker.rank(
                session_id=sid,
                segments=segs,
                events=events,
                cv_points=cv_pts,
                ablation_mode=mode_key,  # type: ignore[arg-type]
            )
            recs = resp.recommendations
            if not recs:
                hit1_list.append(0.0)
                hit2_list.append(0.0)
                continue

            top1_hit = 1.0 if recs[0].segment_id in gt_ids else 0.0
            top2_hit = 1.0 if any(r.segment_id in gt_ids for r in recs[:2]) else 0.0
            hit1_list.append(top1_hit)
            hit2_list.append(top2_hit)

            # 计算首选推荐片段经定位与句首回溯后的切点误差 |t_pred - t_gt|
            valid_ev, valid_cv = filter_valid_signals(events, cv_pts)
            pred_seg = seg_map.get(recs[0].segment_id, segs[0])
            pred_cut_sec = refine_cut_point_in_segment(
                pred_seg,
                mode=mode_key,
                valid_events=valid_ev,
                valid_cv=valid_cv,
                subtitles=subs,
            )
            mae_list.append(abs(pred_cut_sec - gt_start_sec))

        summary_rows.append(
            {
                "mode": mode_key,
                "label": mode_label,
                "sessions": len(sessions),
                "hit_at_1": round(float(np.mean(hit1_list)) if hit1_list else 0.0, 4),
                "hit_at_2": round(float(np.mean(hit2_list)) if hit2_list else 0.0, 4),
                "mae_sec": round(float(np.mean(mae_list)) if mae_list else 0.0, 2),
            }
        )

    return summary_rows


def print_markdown_table(rows: Sequence[Dict[str, float | str]], dataset_path: Path) -> None:
    print(f"\n=== 消融实验评估报告 (数据集: {dataset_path.name}, 样本会话数: {rows[0]['sessions'] if rows else 0}) ===\n")
    header = f"| {'实验组别 (Ablation Group)':<34} | {'Hit@1':>8} | {'Hit@2':>8} | {'切点 MAE (s)':>12} |"
    sep = f"|{'-' * 36}|{'-' * 10}|{'-' * 10}|{'-' * 14}|"
    print(header)
    print(sep)
    for r in rows:
        h1_pct = f"{float(r['hit_at_1']) * 100:6.1f}%"
        h2_pct = f"{float(r['hit_at_2']) * 100:6.1f}%"
        mae_str = f"{float(r['mae_sec']):8.2f} s"
        print(f"| {str(r['label']):<34} | {h1_pct:>8} | {h2_pct:>8} | {mae_str:>12} |")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="学习困惑定位消融实验评估脚本 (仅行为 vs 仅CV vs 多模态融合)")
    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="标注评估集 JSON 文件路径（默认使用内置 sample_eval_dataset.json）",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="可选：将评估汇总结果保存为 JSON 文件",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[ERROR] 找不到评估标注文件: {in_path}", file=sys.stderr)
        sys.exit(1)

    rows = evaluate_dataset(in_path)
    print_markdown_table(rows, in_path)

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] 评估结果已导出至: {args.output_json}")


if __name__ == "__main__":
    main()
