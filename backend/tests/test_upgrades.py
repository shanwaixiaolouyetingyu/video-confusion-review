from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
import pytest

from backend import main
from backend.cv_engine.holistic_cues import AnatomicalNodeExtractor
from backend.review_ledger import ReviewLedger


def _make_landmarks(ear_open: bool = True) -> np.ndarray:
    lms = np.zeros((478, 2), dtype=np.float32)
    lms[33] = [100.0, 100.0]
    lms[133] = [140.0, 100.0]
    lms[263] = [220.0, 100.0]
    lms[362] = [180.0, 100.0]
    gap = 12.0 if ear_open else 4.0
    lms[159] = [120.0, 100.0 - gap * 0.5]
    lms[145] = [120.0, 100.0 + gap * 0.5]
    lms[386] = [200.0, 100.0 - gap * 0.5]
    lms[374] = [200.0, 100.0 + gap * 0.5]
    lms[107] = [135.0, 82.0]
    lms[336] = [185.0, 82.0]
    lms[152] = [160.0, 210.0]
    return lms


def test_zoning_out_gate_detects_droopy_blank_stare_and_preserves_frown():
    ext = AnatomicalNodeExtractor(fps=30.0)
    droopy_lms = _make_landmarks(ear_open=False)
    calm_bs = {"eyeBlinkLeft": 0.55, "eyeBlinkRight": 0.55, "jawOpen": 0.12}
    summary = None
    for i in range(25):
        summary = ext.extract(droopy_lms, calm_bs, yaw=0.0, pitch=0.0, roll=0.0, wall_ts=i * 0.2, regressive_saccade=0.0)
    assert summary is not None
    assert summary.zoning_out_score >= 0.58
    assert summary.is_zoning_out is True

    # Genuine frowning + regressive saccades must NOT be classified as zoning out
    ext.reset()
    open_lms = _make_landmarks(ear_open=True)
    frown_bs = {"browDownLeft": 0.85, "browDownRight": 0.85, "browInnerUp": 0.60, "mouthPressLeft": 0.5}
    frown_summary = None
    for i in range(20):
        frown_summary = ext.extract(open_lms, frown_bs, yaw=0.0, pitch=0.0, roll=0.0, wall_ts=i * 0.2, regressive_saccade=0.45)
    assert frown_summary is not None
    assert frown_summary.is_zoning_out is False


def test_review_ledger_spaced_repetition_lifecycle(monkeypatch):
    ledger = ReviewLedger(db_path=Path(":memory:"))
    monkeypatch.setattr(main, "ledger_mgr", ledger)
    client = TestClient(main.app)

    rec = client.post(
        "/api/ledger/record",
        json={
            "course_title": "计算机视觉",
            "segment_id": "kp_01",
            "segment_title": "图像卷积",
            "start_sec": 138.0,
            "end_sec": 245.0,
            "reason": "皱眉与回拖共振",
            "summary": "局部加权求和",
        },
    )
    assert rec.status_code == 200
    entry = rec.json()["item"]
    assert entry["review_count"] == 0 and entry["mastered"] is False

    # 3 passed reviews -> 1d -> 3d -> 7d -> mastered
    for expected_cnt, expected_mastered in [(1, False), (2, False), (3, True)]:
        r = client.post(f"/api/ledger/{entry['id']}/review", json={"passed": True})
        assert r.status_code == 200
        assert r.json()["item"]["review_count"] == expected_cnt
        assert r.json()["item"]["mastered"] is expected_mastered

    listed = client.get("/api/ledger").json()
    assert listed["total"] == 1 and listed["mastered_count"] == 1
    assert client.delete(f"/api/ledger/{entry['id']}").json()["ok"] is True


def test_local_asr_bounds_and_graceful_status():
    client = TestClient(main.app)
    st = client.get("/api/asr/status")
    assert st.status_code == 200
    assert st.json()["max_window_sec"] == 60.0

    # Window > 60s must be rejected with 422
    too_long = client.post(
        "/api/asr/transcribe",
        json={"local_media_name": "test_lecture.webm", "start_sec": 0, "end_sec": 90},
    )
    assert too_long.status_code == 422

    # Valid slice when faster_whisper not installed returns actionable 503
    if not st.json()["available"]:
        r = client.post(
            "/api/asr/transcribe",
            json={"local_media_name": "test_lecture.webm", "start_sec": 10, "end_sec": 45},
        )
        assert r.status_code == 503
        assert "faster-whisper" in r.text


def test_teacher_dashboard_contains_export_and_radar():
    client = TestClient(main.app)
    page = client.get("/teacher")
    assert page.status_code == 200
    assert "btn-export-md" in page.text
    assert "radar-canvas" in page.text
