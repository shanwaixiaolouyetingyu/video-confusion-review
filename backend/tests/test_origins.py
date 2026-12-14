import pytest
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)
EXTENSION = "chrome-extension://" + "a" * 32


@pytest.mark.parametrize("origin", [
    "https://evil.example.org", "null", "http://localhost:8765.evil.test",
    "http://127.0.0.1:8764", "chrome-extension://abc@evil.test", "chrome-extension://abc/path",
])
def test_foreign_websites_cannot_read_status_or_preflight_camera_controls(origin):
    headers = {"Origin": origin}
    status = client.get("/api/cv/status", headers=headers)
    assert status.status_code == 403
    assert "access-control-allow-origin" not in status.headers
    # Invalid payload ensures the camera can't be opened even if the guard regresses.
    assert client.post("/api/cv/start", json={}, headers=headers).status_code == 403
    preflight = client.options("/api/cv/start", headers={
        **headers, "Access-Control-Request-Method": "POST", "Access-Control-Request-Private-Network": "true",
    })
    assert preflight.status_code == 403
    assert "access-control-allow-private-network" not in preflight.headers


@pytest.mark.parametrize("origin", ["http://127.0.0.1:8765", "http://localhost:8765", EXTENSION])
def test_local_player_and_extension_keep_explicit_cors_access(origin):
    response = client.get("/player", headers={"Origin": origin})
    assert response.status_code == 200 and "<video" in response.text
    assert response.headers["access-control-allow-origin"] == origin
    preflight = client.options("/api/events", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Private-Network": "true", "Access-Control-Request-Headers": "content-type",
    })
    assert preflight.is_success
    assert preflight.headers["access-control-allow-origin"] == origin
    assert preflight.headers["access-control-allow-private-network"] == "true"


def test_no_origin_cli_allowed_but_duplicate_origin_rejected():
    assert client.get("/api/cv/status").is_success
    assert client.get("/api/cv/status", headers=[
        ("Origin", EXTENSION), ("Origin", "https://evil.example.org"),
    ]).status_code == 403
