"""Paid API contract. The transport is fully local, including concurrent calls."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import threading
import time

import httpx
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin
import pytest

from backend import main


ORIGIN = "chrome-extension://" + "a" * 32
HEADERS = {"Origin": ORIGIN}
TOKEN_HEADER = "X-VCR-Session-Token"
ANSWER = {
    "summary": "卷积计算局部加权和。",
    "explanation": "用一张小表逐格覆盖图像。",
    "example": "九个像素的均值可以平滑噪声。",
    "prerequisites": "像素和矩阵。",
    "self_test": "你能用自己的话解释卷积核吗？",
}
LIVE = {
    "session_id": "course", "segment_key": "live-42", "course_title": "卷积",
    "start_sec": 12, "end_sec": 52, "trigger_sec": 42,
    "material": "九个像素相加除以九。", "question": "为什么会模糊？",
}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("VCR_EXTENSION_ID", "a" * 32)
    monkeypatch.setenv("VCR_LLM_API_BASE", "https://model.test/v1")
    monkeypatch.setenv("VCR_LLM_API_KEY", "unit-secret")
    monkeypatch.setenv("VCR_LLM_MODEL", "teacher-test")
    monkeypatch.delenv("VCR_LLM_VISION", raising=False)
    monkeypatch.setattr(main, "session_mgr", main.SessionManager())
    monkeypatch.setattr(main, "cv_service", main.WebcamTrackerService())
    monkeypatch.setattr(main.cv_service, "warmup_async", lambda: None)
    async def block_external(self, request, **kwargs):
        pytest.fail("unexpected external request")
    monkeypatch.setattr(httpx.AsyncClient, "send", block_external)
    with TestClient(main.app) as test_client:
        yield test_client


def start(client, sid="course", headers=HEADERS):
    assert client.post("/api/session/start", json={
        "session_id": sid, "video_url": "https://lectures.test/private?token=hidden",
        "duration_sec": 150, "video_title": "卷积",
    }, headers=headers).is_success


def grant(client, sid="course", report=False):
    r = client.post("/api/explain/session", json={"session_id": sid, "report": report}, headers=HEADERS)
    assert r.is_success, r.text
    return r.json()


def auth(client, sid="course"):
    start(client, sid)
    return {**HEADERS, TOKEN_HEADER: grant(client, sid)["token"]}


def test_paid_api_checks_origin_before_parsing_payload_and_binds_session(client):
    headers = auth(client)
    start(client, "other")
    for origin in ("https://evil.example.org", "http://localhost:8765", "chrome-extension://" + "b" * 32, None):
        spoof = {TOKEN_HEADER: headers[TOKEN_HEADER]}
        if origin:
            spoof["Origin"] = origin
        for endpoint in ("/api/explain", "/api/explain/session", "/api/explain/close"):
            assert client.post(endpoint, json={}, headers=spoof).status_code == 403
        assert client.options("/api/explain", headers=spoof).status_code == 403
    assert client.post("/api/explain", headers=HEADERS, json=LIVE).status_code == 403
    assert client.post("/api/explain", headers=headers, json={**LIVE, "session_id": "other"}).status_code == 403
    start(client, "web", headers={})
    for sid in ("web", "missing"):
        assert client.post("/api/explain/session", headers=HEADERS, json={"session_id": sid}).status_code == 403
    preflight = client.options("/api/explain", headers={**HEADERS, "Access-Control-Request-Method": "POST"})
    assert TOKEN_HEADER.lower() in preflight.headers["access-control-allow-headers"].lower()


def test_missing_config_is_actionable_and_does_not_disable_recommendations(client, monkeypatch):
    monkeypatch.delenv("VCR_LLM_API_KEY")
    headers = auth(client)
    cfg = grant(client)
    assert cfg["configured"] is False and "VCR_LLM_API_KEY" in cfg["message"]
    response = client.post("/api/explain", json=LIVE, headers=headers)
    assert response.status_code == 503 and "VCR_LLM_API_KEY" in response.text
    assert len(client.post("/api/recommend", json={"session_id": "course"}).json()["recommendations"]) == 2


@pytest.mark.parametrize("change", [
    {"url": "https://evil.example.org"}, {"api_base": "https://evil.example.org"},
    {"video_url": "https://private.test"}, {"face_frame": "raw"}, {"yaw": 10},
    {"s_cv_calibrated": .9}, {"metrics": {"vis_confidence": .9}},
    {"material": "   "}, {"material": "字" * 3001}, {"material": "https://sensitive.test/"},
    {"material": "s_cv_calibrated=0.75"}, {"question": "data:image/jpeg;base64,Zm9v"},
    {"start_sec": -1}, {"end_sec": 10}, {"end_sec": 53}, {"trigger_sec": 180},
    {"trigger_sec": None}, {"end_sec": 151}, {"start_sec": "NaN"},
])
def test_only_bounded_course_material_is_accepted(client, change):
    r = client.post("/api/explain", headers=auth(client), json={**LIVE, **change})
    assert r.status_code == 422, r.text[:100]
    assert LIVE["question"] not in r.text


def test_payload_size_and_content_type_checked_before_validation(client):
    headers = auth(client)
    assert client.post("/api/explain", headers=headers, content=b"plain").status_code == 415
    r = client.post("/api/explain", headers={**headers, "Content-Type": "application/json"}, content=b" " * 1_500_000)
    assert r.status_code == 413


@pytest.fixture
def upstream(monkeypatch):
    calls = []

    async def send(self, request, **kwargs):
        calls.append(request)
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": json.dumps(ANSWER, ensure_ascii=False)}}],
        })

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return calls


def test_minimal_payload_output_cache_and_provider_change(client, upstream, monkeypatch, caplog):
    headers = auth(client)
    cfg = grant(client)
    assert cfg["receiver"] == "https://model.test" and cfg["model"] == "teacher-test"
    assert cfg["configured"] and not cfg["vision"]
    assert "unit-secret" not in str(cfg)
    for _ in range(2):
        response = client.post("/api/explain", json=LIVE, headers=headers)
        assert response.status_code == 200 and response.json() == ANSWER
    assert len(upstream) == 1
    sent = upstream[0]
    assert str(sent.url) == "https://model.test/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer unit-secret"
    payload = json.loads(sent.content)
    assert "tools" not in payload and payload["model"] == "teacher-test"
    material = json.loads(payload["messages"][1]["content"])
    assert material == {k: LIVE[k] for k in ("course_title", "start_sec", "end_sec", "material", "question")}
    assert "unit-secret" not in caplog.text and LIVE["material"] not in caplog.text
    for change in ({"question": "为什么？"}, {"material": "变更后的材料"}, {"segment_key": "live-42-other"}):
        assert client.post("/api/explain", json={**LIVE, **change}, headers=headers).is_success
    assert len(upstream) == 4
    monkeypatch.setenv("VCR_LLM_MODEL", "another")
    assert client.post("/api/explain", json=LIVE, headers=headers).status_code == 409
    fresh = grant(client)
    assert fresh["provider_id"] != cfg["provider_id"]
    assert client.post("/api/explain", headers={**HEADERS, TOKEN_HEADER: fresh["token"]}, json=LIVE).is_success
    assert len(upstream) == 5


def test_report_accepts_real_recommended_ranges_only(client, upstream):
    headers = auth(client)
    recommendation = client.post("/api/recommend", json={"session_id": "course"}).json()["recommendations"][0]
    data = {
        "session_id": "course", "segment_key": recommendation["segment_id"], "material": "本节内容",
        "start_sec": recommendation["start_sec"], "end_sec": recommendation["end_sec"],
    }
    assert client.post("/api/explain", json=data, headers=headers).is_success
    assert client.post("/api/explain", json={**data, "end_sec": data["end_sec"] - 1},
                       headers=headers).status_code == 422
    assert len(upstream) == 1


def screenshot(size=(120, 60), color="orange"):
    output = BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("comment", "private-metadata")
    Image.new("RGB", size, color).save(output, format="PNG", pnginfo=meta)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def test_preview_requires_vision_valid_time_size_and_decodable_image(client, upstream, monkeypatch):
    headers = auth(client)
    image = screenshot()
    data = {**LIVE, "material": "", "screenshot": image, "screenshot_sec": 43}
    assert client.post("/api/explain", json=data, headers=headers).status_code == 422
    monkeypatch.setenv("VCR_LLM_VISION", "1")
    headers[TOKEN_HEADER] = grant(client)["token"]
    for change in (
        {"screenshot": screenshot((1281, 100))}, {"screenshot": screenshot(color="black")},
        {"screenshot": "data:image/jpeg;base64,Zm9v"}, {"screenshot": "https://test.invalid/x.png"},
        {"screenshot": "data:image/png;base64," + base64.b64encode(b"x" * 1048577).decode("ascii")},
        {"screenshot_sec": 88}, {"screenshot_sec": None},
    ):
        assert client.post("/api/explain", headers=headers, json={**data, **change}).status_code in (413, 422)
    assert not upstream
    assert client.post("/api/explain", json=data, headers=headers).is_success
    picture = json.loads(upstream[0].content)["messages"][1]["content"][1]["image_url"]["url"]
    assert picture.startswith("data:image/jpeg;base64,")
    assert b"private-metadata" not in base64.b64decode(picture.split(",", 1)[1])
    assert image not in str(json.loads(upstream[0].content))

def test_rate_limit_exempts_repeated_cached_requests_and_allows_retry(client, upstream):
    headers = auth(client)
    for i in range(6):
        assert client.post("/api/explain", json={**LIVE, "question": str(i)}, headers=headers).is_success
    assert client.post("/api/explain", json={**LIVE, "question": "0"}, headers=headers).is_success
    blocked = client.post("/api/explain", json=LIVE, headers=headers)
    assert blocked.status_code == 429 and len(upstream) == 6
    assert "retry-after" in blocked.headers


def test_timeout_and_invalid_answers_are_safe_and_not_cached(client, monkeypatch, caplog):
    headers = auth(client)
    import backend.explain as explain
    explain._tls_context()  # Do not include machine-specific TLS startup in the simulated network delay.
    monkeypatch.setattr(explain, "TIMEOUT_SEC", .1)
    attempts = 0

    async def slow_then_invalid(self, request, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            await asyncio.sleep(.5)
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": '{"summary": "private response"}'}}],
        })

    monkeypatch.setattr(httpx.AsyncClient, "send", slow_then_invalid)
    for expected in (504, 502):
        response = client.post("/api/explain", json=LIVE, headers=headers)
        assert response.status_code == expected
        assert "private response" not in response.text + caplog.text
    assert attempts == 2


@pytest.mark.parametrize("close", [True, False])
def test_inflight_requests_merge_and_are_cancelled_only_by_session_end(client, monkeypatch, close):
    headers = auth(client)
    started = threading.Event()
    finish = threading.Event()
    sent = []

    async def hold(self, request, **kwargs):
        sent.append(request)
        started.set()
        while not finish.is_set():
            await asyncio.sleep(.005)
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": json.dumps(ANSWER)}}],
        })

    monkeypatch.setattr(httpx.AsyncClient, "send", hold)
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(client.post, "/api/explain", json=LIVE, headers=headers) for _ in range(2)]
        try:
            assert started.wait(10)
            grant(client, report=True)
            if close:
                closed = client.post("/api/explain/close", json={"session_id": "course"}, headers=headers)
                assert closed.is_success
                assert client.post("/api/explain", json=LIVE, headers=headers).status_code == 403
            else:
                finish.set()
            results = [item.result(timeout=3) for item in requests]
            assert len(sent) == 1
            if close:
                assert all(r.status_code in (403, 410) for r in results)
            else:
                assert all(r.json() == ANSWER for r in results)
        finally:
            finish.set()


def test_short_token_renewal_cache_expiry_and_hard_report_deadline(client, upstream, monkeypatch):
    headers = auth(client)
    import backend.explain as explain
    now = [time.monotonic()]
    monkeypatch.setattr(explain, "monotonic", lambda: now[0])
    assert client.post("/api/explain", json=LIVE, headers=headers).is_success
    now[0] += 601
    assert client.post("/api/explain", json=LIVE, headers=headers).status_code == 403
    headers[TOKEN_HEADER] = grant(client)["token"]
    assert client.post("/api/explain", json=LIVE, headers=headers).is_success
    assert len(upstream) == 1
    now[0] += 1200
    headers[TOKEN_HEADER] = grant(client, report=True)["token"]
    assert client.post("/api/explain", json=LIVE, headers=headers).is_success
    assert len(upstream) == 2
    now[0] += 1801
    assert client.post("/api/explain/session", headers=HEADERS, json={"session_id": "course"}).status_code == 410
