"""P2 个人端真实试采与多组对照评估入口（支持参与者独立汇总、新课留出、无困难误报率与静默困惑专项统计）。

同一批观看记录下对比 5 组（保持分段、样本、Top-K 数量完全一致）：
  1. behavior_plus_prior:       仅播放行为 + 课程先验
  2. behavior_plus_rules:       播放行为 + 动作物理规则视觉 + 课程先验
  3. behavior_plus_rules_dl:    播放行为 + 动作物理规则 + 深度模型融合视觉 + 课程先验
  4. cv_only_rules:             仅动作物理规则视觉 + 课程先验
  5. cv_only_fused:             仅融合视觉 + 课程先验

隐私约束：输入 JSON 仅含匿名会话摘要、脱敏数值点与学习者盲标结果，绝不包含原始人脸帧。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.fusion.confusion_ranker import ConfusionRanker, filter_valid_signals
from backend.schemas import BehaviorEvent, CVMetricPoint, KnowledgeSegment, SubtitleCue

DEFAULT_TRIAL_SCHEMA_EXAMPLE = PROJECT_ROOT / "backend" / "eval" / "sample_eval_dataset.json"


def _build_cv_points(raw_pts: Sequence[dict], score_field: str) -> List[CVMetricPoint]:
    out: List[CVMetricPoint] = []
    for p in raw_pts:
        item = dict(p)
        if score_field in item and item[score_field] is not None:
            item["s_cv_calibrated"] = float(item[score_field])
        out.append(CVMetricPoint.model_validate(item))
    return out


def evaluate_personal_study(dataset_path: Path, fp_score_threshold: float = 0.55) -> Dict[str, object]:
    """
    评估个人端试采数据（支持每条 session 携带 participant_id、course_id、is_heldout_course、
    blind_self_report_ids（空列表表示“都能跟上”）、events、cv_points）。
    """
    payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    sessions = payload.get("sessions", [])
    dataset_kind = str(payload.get("dataset_kind", "real_personal_trial"))
    ranker = ConfusionRanker(window_sec=5.0)

    arms = [
        ("behavior_plus_prior", "behavior_only", None, "行为 + 先验"),
        ("behavior_plus_rules", "multimodal", "s_cv_rules", "行为 + 动作规则 + 先验"),
        ("behavior_plus_rules_dl", "multimodal", "s_cv_calibrated", "行为 + 动作规则 + 深度融合 + 先验"),
        ("cv_only_rules", "cv_only", "s_cv_rules", "纯视觉(动作规则) + 先验"),
        ("cv_only_fused", "cv_only", "s_cv_calibrated", "纯视觉(规则+深度) + 先验"),
    ]

    arm_reports: List[Dict[str, object]] = []
    for arm_key, ab_mode, cv_field, arm_label in arms:
        by_participant: Dict[str, List[float]] = defaultdict(list)
        hit1_all: List[float] = []
        hit2_all: List[float] = []
        silent_hit1: List[float] = []
        no_diff_fp: List[float] = []
        mae_hit1: List[float] = []
        cv_coverages: List[float] = []
        heldout_hit1: List[float] = []

        for sess in sessions:
            sid = sess["session_id"]
            pid = str(sess.get("participant_id", sid))
            segs = [KnowledgeSegment.model_validate(s) for s in sess.get("segments", [])]
            if not segs:
                continue
            gt_ids = set(sess.get("blind_self_report_ids", sess.get("ground_truth_ids", [])))
            gt_start = sess.get("gt_start_sec")
            events = [BehaviorEvent.model_validate(e) for e in sess.get("events", [])]
            raw_cv = sess.get("cv_points", [])
            cv_pts = _build_cv_points(raw_cv, cv_field) if cv_field else []
            subs = [SubtitleCue.model_validate(c) for c in sess.get("subtitles", [])]

            valid_ev, valid_cv = filter_valid_signals(events, cv_pts)
            dur = max((s.end_sec for s in segs), default=1.0)
            if raw_cv:
                cv_coverages.append(min(1.0, len(valid_cv) / max(1.0, len(raw_cv))))

            resp = ranker.rank(
                session_id=sid,
                segments=segs,
                events=events,
                cv_points=cv_pts,
                ablation_mode=ab_mode,  # type: ignore[arg-type]
                subtitles=subs,
                refine_jump=True,
            )
            recs = resp.recommendations

            if not gt_ids:
                # “都能跟上”无困难样本：若仍输出高分强推，计为误报
                fp = 1.0 if (recs and recs[0].score >= fp_score_threshold) else 0.0
                no_diff_fp.append(fp)
                continue

            h1 = 1.0 if (recs and recs[0].segment_id in gt_ids) else 0.0
            h2 = 1.0 if any(r.segment_id in gt_ids for r in recs[:2]) else 0.0
            hit1_all.append(h1)
            hit2_all.append(h2)
            by_participant[pid].append(h1)

            if sess.get("is_heldout_course"):
                heldout_hit1.append(h1)

            # 静默困惑子集：无回拖/暂停/降速等有效行为事件，但学习者独立报告了困难
            if not valid_ev:
                silent_hit1.append(h1)

            if h1 > 0.0 and recs and gt_start is not None:
                mae_hit1.append(abs(float(recs[0].start_sec) - float(gt_start)))

        per_user_hit1 = [float(np.mean(v)) for v in by_participant.values() if v]
        arm_reports.append(
            {
                "arm": arm_key,
                "label": arm_label,
                "uses_course_prior": True,
                "difficult_sessions": len(hit1_all),
                "no_difficulty_sessions": len(no_diff_fp),
                "silent_confusion_sessions": len(silent_hit1),
                "hit_at_1": round(float(np.mean(hit1_all)), 4) if hit1_all else None,
                "hit_at_2": round(float(np.mean(hit2_all)), 4) if hit2_all else None,
                "participant_macro_hit1": round(float(np.mean(per_user_hit1)), 4) if per_user_hit1 else None,
                "heldout_course_hit1": round(float(np.mean(heldout_hit1)), 4) if heldout_hit1 else None,
                "silent_confusion_hit1": round(float(np.mean(silent_hit1)), 4) if silent_hit1 else None,
                "no_difficulty_fp_rate": round(float(np.mean(no_diff_fp)), 4) if no_diff_fp else None,
                "valid_cv_coverage": round(float(np.mean(cv_coverages)), 4) if cv_coverages else None,
                "mae_hit1_sec": round(float(np.mean(mae_hit1)), 2) if mae_hit1 else None,
            }
        )

    return {
        "dataset_path": str(dataset_path),
        "dataset_kind": dataset_kind,
        "total_sessions": len(sessions),
        "arms": arm_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P2 个人端真实试采与五组对照评估工具")
    parser.add_argument("--input", type=str, required=True, help="匿名试采评估集 JSON 路径")
    parser.add_argument("--output-json", type=str, default="", help="可选：保存评估报告 JSON")
    args = parser.parse_args()

    res = evaluate_personal_study(Path(args.input))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
