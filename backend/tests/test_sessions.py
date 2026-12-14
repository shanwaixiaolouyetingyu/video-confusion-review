from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.cv_engine import webcam_tracker
from backend.schemas import BehaviorEvent


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(value=0.0)
    timer = SimpleNamespace(monotonic=lambda: now.value)
    monkeypatch.setattr(main, "time", timer, raising=False)
    monkeypatch.setattr(webcam_tracker, "time", timer)
    monkeypatch.setattr(main, "cv_service", webcam_tracker.WebcamTrackerService())
    monkeypatch.setattr(main, "session_mgr", main.SessionManager())
    return now


def event(sid, kind="pause", t=17):
    return BehaviorEvent(session_id=sid, video_url="lesson", event_type=kind, video_time=t)


@pytest.mark.parametrize("foreground, playing", [(False, False), (True, False), (False, True), (None, None)])
def test_background_events_preserve_playing_owner_and_clock(clock, foreground, playing):
    client = TestClient(main.app)
    main.cv_service.sync_video_clock(0, session_id="sess_popup_default")
    assert client.post("/api/events", json={
        "session_id": "A", "is_foreground": True, "is_playing": True,
        "current_video_time": 100, "playback_rate": 1.5,
    }).is_success
    clock.value = 2
    result = client.post("/api/events", json={
        "session_id": "B", "is_foreground": foreground, "is_playing": playing,
        "current_video_time": 17, "events": [event("B").model_dump()],
    })
    assert result.json()["accepted"] == 1
    assert main.cv_service.get_status().session_id == "A"
    assert main.cv_service._current_video_time_and_luma()[0] == 103
    assert client.get("/api/session/B/timeline").json()["events_total"] == 1

    # The owning tab can pause. A new, foreground playing tab can take over.
    client.post("/api/events", json={"session_id": "A", "current_video_time": 104, "is_playing": False})
    clock.value = 3
    assert main.cv_service._current_video_time_and_luma()[0] == 104
    client.post("/api/events", json={"session_id": "B", "current_video_time": 20, "is_playing": True})
    assert main.cv_service.get_status().session_id == "B"


def test_stale_paused_sync_cannot_replace_playing_owner(clock):
    client = TestClient(main.app)
    main.cv_service.sync_video_clock(41, session_id="A")
    client.post("/api/cv/sync", json={"session_id": "B", "video_time": 0, "is_playing": False})
    assert main.cv_service.get_status().session_id == "A"
    assert main.cv_service._current_video_time_and_luma()[0] == 41


@pytest.mark.parametrize("creation_path", ["start", "event", "snapshot", "points"])
def test_idle_eviction_protects_recent_reads_writes_and_camera_session(clock, creation_path):
    manager = main.session_mgr
    main.cv_service.sync_video_clock(0, session_id="bound")
    for sid in ("expired", "read", "write", "bound"):
        manager.get_or_create(sid, "lesson", [])
    clock.value = 3600
    manager.snapshot("read", [])
    manager.add_events([event("write")], "write", [])
    manager.get_or_create("boundary", "lesson", [])
    assert manager.count() == 5  # exactly one hour is still valid
    clock.value = 3601
    if creation_path == "start":
        manager.get_or_create("new", "lesson", [])
    elif creation_path == "snapshot":
        manager.snapshot("new", [])
    elif creation_path == "event":
        manager.add_events([event("new")], "new", [])
    else:
        manager.add_cv_points_batch("new", [], [])
    assert manager.count() == 5
    for sid in ("bound", "read", "write", "boundary", "new"):
        manager.snapshot(sid, [])
    assert manager.count() == 5
    assert manager.snapshot("write", []).events[0].video_time == 17


def test_same_page_switching_lessons_does_not_reuse_cached_title(clock):
    client = TestClient(main.app)
    url = "https://course.test/player"
    for title in ("Linear Algebra", "Python"):
        data = client.post("/api/session/start", json={
            "session_id": title, "video_title": title, "video_url": url, "duration_sec": 120,
        }).json()
        assert all(title in seg["title"] for seg in data["segments"])


def test_camera_transfer_drops_frame_from_previous_timeline(monkeypatch):
    service = webcam_tracker.WebcamTrackerService()
    service.sync_video_clock(85, session_id="first")
    received = []

    def process(frame, video_time, wall_ts):
        # Foreground changes while a frame is being processed on the old timeline.
        service.sync_video_clock(2, session_id="second")
        service._stop_event.set()
        point = main.CVMetricPoint(video_time=video_time, flow_micro_score=0, au_confusion_score=0,
                                   yaw=0, pitch=0, roll=0, is_away=False, s_cv_calibrated=0)
        return point, SimpleNamespace(calibrating=False, calibration_progress=1, fps=30)

    service._cached_engine = SimpleNamespace(
        reset_session=lambda: None, update_screen_context=lambda *args, **kwargs: None, process_frame=process,
    )
    fake_input = SimpleNamespace(
        isOpened=lambda: True, read=lambda: (True, object()), set=lambda *args: None, release=lambda: None,
    )
    monkeypatch.setattr(webcam_tracker.cv2, "VideoCapture", lambda *args: fake_input)
    service._capture_loop("first", lambda sid, point: received.append(sid), 0, "synthetic")
    assert service.get_status().error is None
    assert service.get_status().session_id == "second"
    assert service.get_status().latest_point is None
    assert received == []
