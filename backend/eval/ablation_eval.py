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

from backend.fusion.confusion_ranker import ConfusionRanker, filter_valid_signals
from backend.schemas import BehaviorEvent, CVMetricPoint, KnowledgeSegment, SubtitleCue
from backend.segmenter.video_segmenter import load_mock_course

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "sample_eval_dataset.json"


def refine_cut_point_in_segment(
    seg: KnowledgeSegment,
    mode: str,
    valid_events: Sequence[BehaviorEvent],
    valid_cv: Sequence[CVMetricPoint],
    subtitles: Sequence[SubtitleCue],
) -> float:
    """复用生产代码 ConfusionRanker.refine_cut_point，保证评估与线上跳转逻辑一致。"""
    return ConfusionRanker.refine_cut_point(
        seg=seg,
        mode=mode,
        valid_events=valid_events,
        valid_cv=valid_cv,
        subtitles=subtitles,
        window_sec=5.0,
        backtrack_sec=3.0,
    )


def evaluate_dataset(dataset_path: Path = DEFAULT_DATASET_PATH) -> List[Dict[str, float | str | int | None]]:
    """
    执行三组消融对比实验：
      1. behavior_only: 行为 + 课程先验
      2. cv_only: 视觉 + 课程先验
      3. multimodal: 视觉 + 行为 + 课程先验多模态融合
    严格从当前会话的实际分段查找推荐片段（不再错误回退到默认课程），
    并分别报告：Hit@1、Hit@2、覆盖率、全体有推荐样本切点 MAE、首选命中时切点 MAE。
    """
    payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    sessions = payload.get("sessions", [])
    dataset_kind = str(payload.get("dataset_kind", "builtin_scenarios_with_given_cv"))
    default_segments = load_mock_course()
    ranker = ConfusionRanker(window_sec=5.0)

    configs = [
        ("behavior_only", "行为 + 课程先验 (Behavior+Prior)"),
        ("cv_only", "视觉 + 课程先验 (CV+Prior)"),
        ("multimodal", "多模态融合 (CV+Behavior+Prior)"),
    ]

    summary_rows: List[Dict[str, float | str | int | None]] = []

    for mode_key, mode_label in configs:
        hit1_list: List[float] = []
        hit2_list: List[float] = []
        mae_all_list: List[float] = []
        mae_hit1_list: List[float] = []
        covered = 0

        for sess in sessions:
            sid = sess["session_id"]
            gt_ids = set(sess.get("ground_truth_ids", []))
            gt_start_sec = float(sess.get("gt_start_sec", 0.0))

            segs = (
                [KnowledgeSegment.model_validate(s) for s in sess["segments"]]
                if "segments" in sess
                else default_segments
            )
            sess_seg_map = {s.id: s for s in segs}
            events = [BehaviorEvent.model_validate(e) for e in sess.get("events", [])]
            cv_pts = [CVMetricPoint.model_validate(p) for p in sess.get("cv_points", [])]
            subs = [SubtitleCue.model_validate(c) for c in sess.get("subtitles", [])]

            resp = ranker.rank(
                session_id=sid,
                segments=segs,
                events=events,
                cv_points=cv_pts,
                ablation_mode=mode_key,  # type: ignore[arg-type]
                subtitles=subs,
                refine_jump=True,
            )
            recs = resp.recommendations
            if not recs:
                hit1_list.append(0.0)
                hit2_list.append(0.0)
                continue

            covered += 1
            top1_id = recs[0].segment_id
            if top1_id not in sess_seg_map:
                raise KeyError(f"会话 {sid} 推荐片段 {top1_id} 不在当前课程分段中")

            top1_hit = 1.0 if top1_id in gt_ids else 0.0
            top2_hit = 1.0 if any(r.segment_id in gt_ids for r in recs[:2]) else 0.0
            hit1_list.append(top1_hit)
            hit2_list.append(top2_hit)

            # 直接复用生产代码返回并校准后的跳转切点 start_sec
            cut_err = abs(float(recs[0].start_sec) - gt_start_sec)
            mae_all_list.append(cut_err)
            if top1_hit > 0.0:
                mae_hit1_list.append(cut_err)

        n_sess = len(sessions)
        summary_rows.append(
            {
                "mode": mode_key,
                "label": mode_label,
                "dataset_kind": dataset_kind,
                "sessions": n_sess,
                "covered": covered,
                "coverage_rate": round(covered / n_sess, 4) if n_sess else 0.0,
                "hit_at_1": round(float(np.mean(hit1_list)) if hit1_list else 0.0, 4),
                "hit_at_2": round(float(np.mean(hit2_list)) if hit2_list else 0.0, 4),
                "mae_sec": round(float(np.mean(mae_all_list)) if mae_all_list else 0.0, 2) if mae_all_list else None,
                "mae_hit1_sec": round(float(np.mean(mae_hit1_list)) if mae_hit1_list else 0.0, 2) if mae_hit1_list else None,
            }
        )

    return summary_rows


def print_markdown_table(rows: Sequence[Dict[str, float | str | int | None]], dataset_path: Path) -> None:
    kind = rows[0].get("dataset_kind", "unknown") if rows else "unknown"
    n_sess = rows[0].get("sessions", 0) if rows else 0
    print(f"\n=== 消融实验评估报告 (数据集: {dataset_path.name} | 类型: {kind} | 会话数: {n_sess}) ===\n")
    header = f"| {'实验组别':<32} | {'覆盖率':>7} | {'Hit@1':>7} | {'Hit@2':>7} | {'全体MAE(s)':>10} | {'命中MAE(s)':>10} |"
    sep = f"|{'-' * 34}|{'-' * 9}|{'-' * 9}|{'-' * 9}|{'-' * 12}|{'-' * 12}|"
    print(header)
    print(sep)
    for r in rows:
        cov = f"{float(r['coverage_rate'] or 0) * 100:5.1f}%"
        h1 = f"{float(r['hit_at_1'] or 0) * 100:5.1f}%"
        h2 = f"{float(r['hit_at_2'] or 0) * 100:5.1f}%"
        mae_all = f"{float(r['mae_sec']):8.2f}" if r["mae_sec"] is not None else "      N/A"
        mae_hit = f"{float(r['mae_hit1_sec']):8.2f}" if r["mae_hit1_sec"] is not None else "      N/A"
        print(f"| {str(r['label']):<32} | {cov:>7} | {h1:>7} | {h2:>7} | {mae_all:>10} | {mae_hit:>10} |")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="学习困惑定位消融实验评估脚本 (行为+先验 vs 视觉+先验 vs 多模态融合)")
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
