import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.cv_engine.gaze_and_screen import PupilLuminanceDeconfounder
from backend.cv_engine.signal_enhancer import remove_specular_glare_and_clahe


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "session_mgr", main.SessionManager())
    return TestClient(main.app)


def weights(client, sid):
    return client.get("/api/model/info", params={"session_id": sid}).json()["online_adapter_weights"]


def post_event(client, sid, kind, t, delta=0):
    r = client.post("/api/events", json={"session_id": sid, "events": [{
        "session_id": sid, "video_url": "https://example.com/lesson", "event_type": kind,
        "video_time": t, "delta_sec": delta,
    }]})
    assert r.json()["accepted"] == 1


def inject_cv(client, sid, t):
    result = client.post(f"/api/cv/points?session_id={sid}", json=[{
        "video_time": t, "flow_micro_score": .8, "au_confusion_score": .9, "is_away": False,
        "s_cv_calibrated": .98, "pitch": 0, "roll": 0, "yaw": 0,
    }])
    assert result.is_success


def test_click_on_shared_boundary_updates_right_segment_and_only_its_session(client):
    for sid in ("A", "B"):
        client.post("/api/session/start", json={"session_id": sid})
        inject_cv(client, sid, 260)
    initial = weights(client, "A")
    before = client.post("/api/recommend", json={"session_id": "A"}).json()["recommendations"][0]
    assert before["start_sec"] == 245
    post_event(client, "A", "click_rec", 245)
    updated = weights(client, "A")
    assert updated["w_cv"] > initial["w_cv"]
    assert updated["w_beh"] < initial["w_beh"]
    assert updated["bias"] > 0
    assert weights(client, "B") == initial
    assert client.get("/api/model/info").json()["online_adapter_weights"] == updated
    after = client.post("/api/recommend", json={"session_id": "A"}).json()["recommendations"][0]
    assert after["score"] > before["score"]
    assert client.post("/api/recommend", json={"session_id": "B"}).json()["recommendations"][0] == before
    post_event(client, "A", "click_rec", 999)
    assert weights(client, "A") == updated


def test_rewind_feedback_personalizes_behavior_only_without_camera(client):
    client.post("/api/session/start", json={"session_id": "behavior"})
    initial = weights(client, "behavior")
    for _ in range(3):
        post_event(client, "behavior", "rewind", 180, -20)
    before = client.post("/api/recommend", json={"session_id": "behavior"}).json()["recommendations"][0]
    post_event(client, "behavior", "click_rec", 138)
    assert weights(client, "behavior")["w_beh"] > initial["w_beh"]
    after = client.post("/api/recommend", json={"session_id": "behavior"}).json()["recommendations"][0]
    assert after["score"] > before["score"]


def test_click_on_live_peak_uses_pinpointed_window_instead_of_default_grid(client):
    client.post("/api/session/start", json={
        "session_id": "peak", "video_url": "https://course.test/peak",
        "video_title": "Calculus", "duration_sec": 600,
    })
    inject_cv(client, "peak", 76)
    before = weights(client, "peak")
    rec = client.post("/api/recommend", json={"session_id": "peak"}).json()["recommendations"][0]
    assert rec["start_sec"] < 75 < rec["end_sec"]
    post_event(client, "peak", "click_rec", rec["start_sec"])
    assert weights(client, "peak")["w_cv"] > before["w_cv"]


def test_actual_face_luma_distinguishes_dark_and_bright_uniform_patches():
    for level in (40, 214):
        clean = remove_specular_glare_and_clahe(np.full((32, 64, 3), level, dtype=np.uint8))
        assert getattr(clean, "face_luma_norm", None) == pytest.approx(level / 255)


@pytest.mark.parametrize("constant", [None, 0.5, 0.9, float("nan")])
def test_missing_or_constant_screen_light_cannot_affect_face_regression(constant):
    estimator = PupilLuminanceDeconfounder()
    for i in range(50):
        if constant is not None:
            estimator.update_screen_luma(i, constant)
        face = (i % 10) / 10
        estimator.compute_residual(.5 - .1 * face, 1, face, i, True)
    # Turning on the screen signal *after* calibration must not distort the prediction.
    estimator.update_screen_luma(51, 0)
    low = estimator.compute_residual(.49, 1, .5, 51.3, False)
    estimator.update_screen_luma(52, 1)
    high = estimator.compute_residual(.49, 1, .5, 52.3, False)
    assert low == high == pytest.approx(.5, abs=.01)
    assert estimator._weights.shape == (2,)


def test_varying_screen_light_keeps_its_own_regression_coefficient():
    estimator = PupilLuminanceDeconfounder()
    for i in range(60):
        light = i % 2
        face = (i % 5) / 5
        estimator.update_screen_luma(i, light)
        estimator.compute_residual(.5 - .1 * light - .05 * face, 1, face, i + .3, True)
    estimator.update_screen_luma(61, 0)
    assert estimator.compute_residual(.43, 1, .4, 61.3, False) == 0
    estimator.update_screen_luma(62, 1)
    assert estimator.compute_residual(.43, 1, .4, 62.3, False) == pytest.approx(.625, abs=.02)


def test_paused_tab_switch_does_not_discard_future_playback_signals():
    from backend.fusion.confusion_ranker import filter_valid_signals
    from backend.schemas import BehaviorEvent, CVMetricPoint

    events = [
        BehaviorEvent(session_id="s", video_url="https://example.com/v", event_type="tab_hidden", video_time=100.0, timestamp=1000.0),
        BehaviorEvent(session_id="s", video_url="https://example.com/v", event_type="tab_visible", video_time=100.0, timestamp=1060.0),
        BehaviorEvent(session_id="s", video_url="https://example.com/v", event_type="rewind", video_time=125.0, delta_sec=-15.0, timestamp=1085.0),
    ]
    cv_points = [
        CVMetricPoint(video_time=120.0, flow_micro_score=0.7, au_confusion_score=0.7, yaw=0.0, pitch=0.0, roll=0.0, is_away=False, s_cv_calibrated=0.75),
    ]
    valid_ev, valid_cv = filter_valid_signals(events, cv_points)
    assert len(valid_ev) == 1 and valid_ev[0].video_time == 125.0
    assert len(valid_cv) == 1 and valid_cv[0].video_time == 120.0


def test_segment_cv_aggregation_resists_brief_single_frame_spike():
    from backend.fusion.confusion_ranker import ConfusionRanker
    from backend.schemas import CVMetricPoint, KnowledgeSegment

    seg = KnowledgeSegment(id="kp_01", title="测试片段", start_sec=0.0, end_sec=100.0)
    # 19 calm frames + 1 brief 1.0 glitch spike
    pts = [
        CVMetricPoint(
            video_time=float(i * 5), flow_micro_score=0.1, au_confusion_score=0.1,
            yaw=0.0, pitch=0.0, roll=0.0, is_away=False, s_cv_calibrated=(1.0 if i == 10 else 0.10),
        )
        for i in range(20)
    ]
    s_cv, _, _, _ = ConfusionRanker._score_segment_cv(seg, pts)
    assert s_cv < 0.20


def test_five_second_cooccurrence_rewards_aligned_cv_and_behavior():
    from backend.fusion.confusion_ranker import ConfusionRanker
    from backend.schemas import BehaviorEvent, CVMetricPoint, KnowledgeSegment

    ranker = ConfusionRanker(window_sec=5.0)
    seg_sync = KnowledgeSegment(id="sync", title="同步卡壳", start_sec=0.0, end_sec=120.0, prior_difficulty=0.5)
    seg_split = KnowledgeSegment(id="split", title="错位巧合", start_sec=120.0, end_sec=240.0, prior_difficulty=0.5)
    # Segment 1: frown and rewind happen at the exact same 5s window (t=40s)
    # Segment 2: identical rewind at t=140s, but frown happens 90s later at t=230s
    events = [
        BehaviorEvent(session_id="s", video_url="u", event_type="rewind", video_time=45.0, delta_sec=-10.0, timestamp=10.0),
        BehaviorEvent(session_id="s", video_url="u", event_type="rewind", video_time=145.0, delta_sec=-10.0, timestamp=20.0),
    ]
    cv_points = [
        CVMetricPoint(video_time=40.0, flow_micro_score=0.7, au_confusion_score=0.8, yaw=0.0, pitch=0.0, roll=0.0, is_away=False, s_cv_calibrated=0.80),
        CVMetricPoint(video_time=230.0, flow_micro_score=0.7, au_confusion_score=0.8, yaw=0.0, pitch=0.0, roll=0.0, is_away=False, s_cv_calibrated=0.80),
    ]
    res = ranker.rank("s", [seg_sync, seg_split], events, cv_points, ablation_mode="multimodal")
    assert res.recommendations[0].segment_id == "sync"
    assert res.recommendations[0].score > res.recommendations[1].score


def test_cross_subject_prior_difficulty_distinguishes_dense_novel_biology_text():
    from backend.segmenter.video_segmenter import _estimate_prior_difficulty

    seen = {"细胞", "代谢", "基础"}
    dense_bio = "线粒体内膜上的氧化磷酸化通过质子梯度驱动ATP合酶催化ADP磷酸化，同时伴随电子传递链中NADH与FADH2的递氢反应。"
    filler = "今天我们继续看这页内容，大家看这里，我们再看一遍，好的好的，继续看这里。"
    assert _estimate_prior_difficulty(dense_bio, 12.0, seen_ngrams=seen) > _estimate_prior_difficulty(filler, 12.0, seen_ngrams=seen) + 0.12
