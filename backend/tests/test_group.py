from fastapi.testclient import TestClient
import pytest

from backend import main
from backend.group_analytics import GroupAnalyticsManager


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "group_mgr", GroupAnalyticsManager(main.PROJECT_ROOT))
    return TestClient(main.app)


def test_group_submit_rejects_pii_or_face_fields(client):
    resp = client.post(
        "/api/group/submit",
        json={
            "course_id": "cv_test",
            "face_frame": "raw_pixels",
            "buckets": [],
        },
    )
    assert resp.status_code == 422


def test_group_resonance_excludes_disengaged_and_detects_hotspot(client):
    # 4 students at [150, 155]: 2 engaged+confused, 1 engaged+calm, 1 disengaged/zoning_out (marked confused=True should be ignored)
    submissions = [
        {"engaged": True, "confused": True, "zoning_out": False, "cv_hit": True, "beh_hit": True},
        {"engaged": True, "confused": True, "zoning_out": False, "cv_hit": True, "beh_hit": False},
        {"engaged": True, "confused": False, "zoning_out": False, "cv_hit": False, "beh_hit": False},
        {"engaged": False, "confused": True, "zoning_out": True, "cv_hit": False, "beh_hit": False},
    ]
    for item in submissions:
        r = client.post(
            "/api/group/submit",
            json={
                "course_id": "cv_test",
                "duration_sec": 720,
                "buckets": [{"start_sec": 150, "end_sec": 155, **item}],
            },
        )
        assert r.status_code == 200

    hm = client.get("/api/group/cv_test/heatmap").json()
    assert hm["student_count"] == 4
    bin_150 = next(b for b in hm["buckets"] if b["start_sec"] == 150.0)
    assert bin_150["engaged_count"] == 3
    assert bin_150["confused_count"] == 2
    assert bin_150["zoning_count"] == 1
    assert bin_150["resonance_rate"] == pytest.approx(2 / 3, abs=0.001)
    assert bin_150["is_hotspot"] is True
    assert hm["hotspots"][0]["title"] == "图像卷积"
    assert hm["hotspots"][0]["teaching_advice"]


def test_group_seed_and_teacher_page_work(client):
    page = client.get("/teacher")
    assert page.status_code == 200
    assert "智慧课堂多模态认知态势指挥中心" in page.text

    seeded = client.post(
        "/api/group/seed",
        json={"course_id": "cv101_lecture", "mode": "daisee", "student_count": 20},
    ).json()
    assert seeded["ok"] is True
    assert seeded["students_seeded"] >= 10

    hm = client.get("/api/group/cv101_lecture/heatmap").json()
    assert hm["student_count"] == seeded["students_seeded"]
    assert len(hm["hotspots"]) >= 2
    assert hm["peak_resonance_rate"] > 0.25
