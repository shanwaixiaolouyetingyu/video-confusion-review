"""P0 评估口径与数据划分防泄漏回归测试。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from backend.eval.ablation_eval import evaluate_dataset
from backend.fusion.confusion_ranker import ConfusionRanker
from backend.schemas import BehaviorEvent, CVMetricPoint, KnowledgeSegment
from backend.training.train_confusion import build_dataloaders


def test_ablation_eval_uses_custom_course_segments_and_reports_coverage(tmp_path: Path):
    ds = {
        "dataset_kind": "custom_unit_test",
        "sessions": [
            {
                "session_id": "custom_s1",
                "ground_truth_ids": ["bio_2"],
                "gt_start_sec": 310.0,
                "segments": [
                    {"id": "bio_1", "title": "细胞膜结构", "start_sec": 0.0, "end_sec": 200.0, "prior_difficulty": 0.35},
                    {"id": "bio_2", "title": "主动运输机制", "start_sec": 200.0, "end_sec": 420.0, "prior_difficulty": 0.65},
                ],
                "events": [
                    {"session_id": "custom_s1", "video_url": "https://example.com/bio", "event_type": "rewind", "video_time": 325.0, "delta_sec": -15.0, "playback_rate": 1.0, "duration_sec": 0.0, "timestamp": 100.0}
                ],
                "cv_points": [
                    {"video_time": 312.0, "flow_micro_score": 0.6, "au_confusion_score": 0.7, "yaw": 1.0, "pitch": 1.0, "roll": 0.0, "s_cv_calibrated": 0.82, "vis_confidence": 0.9, "is_away": False},
                    {"video_time": 316.0, "flow_micro_score": 0.7, "au_confusion_score": 0.8, "yaw": 1.0, "pitch": 1.0, "roll": 0.0, "s_cv_calibrated": 0.85, "vis_confidence": 0.9, "is_away": False},
                ],
                "subtitles": [],
            },
            {
                "session_id": "empty_seg_s2",
                "ground_truth_ids": ["none"],
                "gt_start_sec": 0.0,
                "segments": [],
                "events": [],
                "cv_points": [],
                "subtitles": [],
            },
        ],
    }
    p = tmp_path / "custom_eval.json"
    p.write_text(json.dumps(ds, ensure_ascii=False), encoding="utf-8")

    rows = evaluate_dataset(p)
    mm = [r for r in rows if r["mode"] == "multimodal"][0]
    assert mm["sessions"] == 2
    assert mm["covered"] == 1
    assert mm["coverage_rate"] == 0.5
    assert mm["hit_at_1"] == 0.5
    assert mm["mae_hit1_sec"] is not None
    assert float(mm["mae_hit1_sec"]) <= 10.0


def test_cross_segment_rewind_scores_target_segment():
    segs = [
        KnowledgeSegment(id="c1", title="前置概念", start_sec=0.0, end_sec=120.0, prior_difficulty=0.4),
        KnowledgeSegment(id="c2", title="核心推导", start_sec=120.0, end_sec=260.0, prior_difficulty=0.4),
    ]
    # 从 c2 段首 130s 回拖 25s 回到 c1 105s（跨片段回拖）
    ev = [
        BehaviorEvent(
            session_id="cross_1",
            video_url="https://example.com/c",
            event_type="rewind",
            video_time=130.0,
            delta_sec=-25.0,
            playback_rate=1.0,
            duration_sec=0.0,
            timestamp=10.0,
        )
    ]
    ranker = ConfusionRanker()
    resp = ranker.rank("cross_1", segs, ev, [], ablation_mode="behavior_only", refine_jump=True)
    assert len(resp.recommendations) == 2
    assert {r.segment_id for r in resp.recommendations} == {"c1", "c2"}


def test_silent_confusion_regression_eval04():
    """eval_04_morphology_silent_squint：无播放事件时视觉通道应能单独拉起目标片段。"""
    rows = evaluate_dataset()
    beh = [r for r in rows if r["mode"] == "behavior_only"][0]
    mm = [r for r in rows if r["mode"] == "multimodal"][0]
    assert float(mm["hit_at_1"]) >= float(beh["hit_at_1"])
    assert mm["dataset_kind"] == "builtin_scenarios_with_given_cv"


def test_build_dataloaders_rejects_missing_validation_split(tmp_path: Path):
    (tmp_path / "Train").mkdir(parents=True)
    args = argparse.Namespace(
        smoke_test=False,
        smoke_samples=16,
        cache_dir=str(tmp_path),
        daisee_root="",
        batch_size=4,
        workers=0,
        seq_len=12,
        img_size=224,
    )
    with pytest.raises(FileNotFoundError):
        build_dataloaders(args)


def test_personal_study_eval_reports_silent_and_no_difficulty_fp(tmp_path: Path):
    from backend.eval.personal_study_eval import evaluate_personal_study

    trial = {
        "dataset_kind": "unit_trial",
        "sessions": [
            {
                "session_id": "u1_s1",
                "participant_id": "u1",
                "is_heldout_course": True,
                "blind_self_report_ids": ["s2"],
                "gt_start_sec": 160.0,
                "segments": [
                    {"id": "s1", "title": "导论", "start_sec": 0.0, "end_sec": 120.0, "prior_difficulty": 0.3},
                    {"id": "s2", "title": "核函数", "start_sec": 120.0, "end_sec": 260.0, "prior_difficulty": 0.6},
                ],
                "events": [],
                "cv_points": [
                    {"video_time": 162.0, "flow_micro_score": 0.7, "au_confusion_score": 0.8, "yaw": 0.0, "pitch": 0.0, "roll": 0.0, "s_cv_rules": 0.84, "s_cv_calibrated": 0.80, "vis_confidence": 0.9, "is_away": False}
                ],
            },
            {
                "session_id": "u1_s2_easy",
                "participant_id": "u1",
                "blind_self_report_ids": [],
                "segments": [
                    {"id": "e1", "title": "复习回顾", "start_sec": 0.0, "end_sec": 120.0, "prior_difficulty": 0.25},
                ],
                "events": [],
                "cv_points": [],
            },
        ],
    }
    p = tmp_path / "trial.json"
    p.write_text(json.dumps(trial, ensure_ascii=False), encoding="utf-8")
    out = evaluate_personal_study(p)
    assert out["total_sessions"] == 2
    by_arm = {a["arm"]: a for a in out["arms"]}
    assert by_arm["behavior_plus_rules"]["silent_confusion_hit1"] == 1.0
    assert by_arm["behavior_plus_rules"]["no_difficulty_fp_rate"] == 0.0
