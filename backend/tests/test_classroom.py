from __future__ import annotations

from fastapi.testclient import TestClient

from backend.cv_engine.classroom_tracker import (
    ByteTrackLite,
    ClassroomDetection,
    _solve_assignment,
    classify_classroom_tracks,
)
from backend.group_analytics import GroupAnalyticsManager
from backend.main import PROJECT_ROOT, app
import numpy as np


def test_bytetrack_preserves_ids_across_motion_and_brief_occlusion():
    tracker = ByteTrackLite(max_lost_frames=4)
    d1 = [
        ClassroomDetection(bbox=(100, 100, 190, 190), score=0.88),
        ClassroomDetection(bbox=(320, 110, 370, 160), score=0.82),
    ]
    out1 = tracker.update(d1)
    assert len(out1) == 2
    id_left, id_right = out1[0][0].track_id, out1[1][0].track_id

    # 轻微移动 + 右侧目标降为低置信度（验证 ByteTrack 二阶段恢复）
    d2 = [
        ClassroomDetection(bbox=(106, 102, 196, 192), score=0.86),
        ClassroomDetection(bbox=(323, 112, 373, 162), score=0.38),
    ]
    out2 = tracker.update(d2)
    ids2 = {tr.track_id for tr, _ in out2}
    assert ids2 == {id_left, id_right}

    # 右侧目标短暂被遮挡 2 帧后重现，仍保持原 track_id
    tracker.update([ClassroomDetection(bbox=(110, 102, 200, 192), score=0.85)])
    tracker.update([ClassroomDetection(bbox=(112, 102, 202, 192), score=0.85)])
    out_reappear = tracker.update(
        [
            ClassroomDetection(bbox=(114, 102, 204, 192), score=0.85),
            ClassroomDetection(bbox=(325, 112, 375, 162), score=0.80),
        ]
    )
    assert {tr.track_id for tr, _ in out_reappear} == {id_left, id_right}


def test_resolution_adaptive_micro_vs_macro_and_group_synchrony():
    tracker = ByteTrackLite()
    # 先稳定 8 帧建立远景座位基线
    for _ in range(8):
        dets = [
            ClassroomDetection(
                bbox=(80, 100, 175, 195),  # 95px 近景
                score=0.90,
                yaw_deg=2.0,
                pitch_deg=0.0,
                brow_down=0.05,
                mouth_press=0.05,
                eye_blink=0.05,
            ),
            ClassroomDetection(
                bbox=(300, 120, 342, 162),  # 42px 远景后排
                score=0.70,
                source="haar",
            ),
            ClassroomDetection(
                bbox=(420, 120, 462, 162),  # 42px 远景后排
                score=0.70,
                source="haar",
                yaw_deg=2.0,
                pitch_deg=0.0,
            ),
        ]
        classify_classroom_tracks(tracker.update(dets))

    # 第 9~13 帧：近景皱眉困惑 + 远景#2趴桌下沉发呆 + 远景#3侧头交头接耳困惑
    summary = {}
    for _ in range(6):
        dets = [
            ClassroomDetection(
                bbox=(80, 100, 175, 195),
                score=0.90,
                yaw_deg=10.0,
                pitch_deg=2.0,
                brow_down=0.62,
                mouth_press=0.45,
                eye_blink=0.08,
            ),
            ClassroomDetection(
                bbox=(300, 145, 342, 187),  # 下沉 25px / 42px = 0.60 > 0.32
                score=0.70,
                source="haar",
            ),
            ClassroomDetection(
                bbox=(420, 120, 462, 162),
                score=0.70,
                source="haar",
                yaw_deg=32.0,
                pitch_deg=0.0,
            ),
        ]
        tracked = tracker.update(dets)
        summary = classify_classroom_tracks(tracked)

    by_id = {tr.track_id: tr for tr in tracker.tracks.values()}
    assert by_id[1].mode == "micro_plus_pose"
    assert by_id[1].state == "confused"
    assert by_id[2].mode == "macro_pose"
    assert by_id[2].state == "zoning_out"
    assert by_id[3].mode == "macro_pose"
    assert by_id[3].state == "confused"
    assert summary["group_synchrony_ratio"] >= 0.5


def test_pure_numpy_assignment_fallback(monkeypatch):
    import backend.cv_engine.classroom_tracker as ct

    monkeypatch.setattr(ct, "_scipy_lsa", None)
    cost = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
    r, c = _solve_assignment(cost)
    assert list(zip(r, c)) == [(0, 0), (1, 1)]


def test_classroom_window_aggregation_does_not_inflate_student_count():
    mgr = GroupAnalyticsManager(PROJECT_ROOT)
    for w in range(4):
        mgr.submit_classroom_window(
            "room_101",
            w * 5.0,
            (w + 1) * 5.0,
            [
                {"engaged": True, "confused": True, "zoning_out": False, "cv_hit": True},
                {"engaged": True, "confused": False, "zoning_out": False, "cv_hit": False},
                {"engaged": False, "confused": False, "zoning_out": True, "cv_hit": False},
            ],
        )
    hm = mgr.get_heatmap("room_101")
    # 4 个 5 秒窗口后人数仍是 3，不会错误膨胀为 12
    assert hm["student_count"] == 3
    assert hm["buckets"][0]["confused_count"] == 1
    assert hm["buckets"][0]["zoning_count"] == 1


def test_classroom_api_status_and_security():
    client = TestClient(app)
    r = client.get("/api/classroom/status")
    assert r.status_code == 200
    assert r.json()["running"] is False

    # 非法路径返回 404
    r_missing = client.post(
        "/api/classroom/start",
        json={"course_id": "room_test", "video_path": "nonexistent_classroom_clip.mp4"},
    )
    assert r_missing.status_code == 404

    # 跨源网页禁止启动教室单摄
    r_evil = client.post(
        "/api/classroom/start",
        headers={"Origin": "https://evil.example"},
        json={"course_id": "room_test"},
    )
    assert r_evil.status_code == 403


def test_presentation_hub_and_fast_calibrate():
    client = TestClient(app)
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "STAGE COMMAND HUB" in r_root.text

    r_present = client.get("/present")
    assert r_present.status_code == 200

    r_cal = client.post("/api/cv/calibrate_now")
    assert r_cal.status_code == 200
    assert "calibrating" in r_cal.json()
