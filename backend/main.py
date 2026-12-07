from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import mimetypes
import sys
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".mjs")

# 支持在 PyCharm 中直接运行 backend/main.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv_engine.webcam_tracker import STUDENT_CKPT_PATH, TEACHER_CKPT_PATH, WebcamTrackerService
from backend.fusion.confusion_ranker import ConfusionRanker, build_5s_sliding_windows, filter_valid_signals
from backend.schemas import (
    BehaviorEvent,
    CVMetricPoint,
    CVStartRequest,
    CVStatusResponse,
    CVStopRequest,
    CVSyncRequest,
    ChatProxyRequest,
    EventsBatchRequest,
    KnowledgeSegment,
    RecommendRequest,
    RecommendResponse,
    SegmentParseRequest,
    SessionStartRequest,
    SessionStartResponse,
)
from backend.segmenter.video_segmenter import VideoSegmenter, pinpoint_segments_from_live_signals


@dataclass
class WatchSession:
    session_id: str
    video_url: str
    video_title: Optional[str] = None
    duration_sec: Optional[float] = None
    segments: List[KnowledgeSegment] = field(default_factory=list)
    events: List[BehaviorEvent] = field(default_factory=list)
    cv_points: List[CVMetricPoint] = field(default_factory=list)
    feedback_clicks: List[BehaviorEvent] = field(default_factory=list)
    current_video_time: float = 0.0


class SessionManager:
    """线程安全的本地内存会话状态中心（严格不落盘任何原始图像数据）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, WatchSession] = {}

    def get_or_create(
        self,
        session_id: Optional[str],
        video_url: str,
        default_segments: List[KnowledgeSegment],
        video_title: Optional[str] = None,
        duration_sec: Optional[float] = None,
        overwrite_segments: bool = False,
    ) -> WatchSession:
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = WatchSession(
                    session_id=sid,
                    video_url=video_url or "https://example.com/lesson1",
                    video_title=video_title,
                    duration_sec=duration_sec,
                    segments=list(default_segments),
                )
            else:
                sess = self._sessions[sid]
                if video_url and sess.video_url != video_url:
                    sess.video_url = video_url
                    sess.segments = list(default_segments)
                elif overwrite_segments or not sess.segments:
                    sess.segments = list(default_segments)
                if video_title:
                    sess.video_title = video_title
                if duration_sec and duration_sec > 0:
                    sess.duration_sec = duration_sec
            return self._sessions[sid]

    def add_events(
        self,
        events: List[BehaviorEvent],
        fallback_session_id: Optional[str],
        default_segments: List[KnowledgeSegment],
        current_video_time: Optional[float] = None,
    ) -> int:
        accepted = 0
        with self._lock:
            if fallback_session_id and fallback_session_id in self._sessions and current_video_time is not None:
                self._sessions[fallback_session_id].current_video_time = max(0.0, current_video_time)

            for ev in events:
                sid = ev.session_id or fallback_session_id or "sess_default"
                if sid not in self._sessions:
                    self._sessions[sid] = WatchSession(
                        session_id=sid,
                        video_url=ev.video_url,
                        segments=list(default_segments),
                    )
                sess = self._sessions[sid]
                sess.current_video_time = max(sess.current_video_time, ev.video_time)
                if ev.event_type == "click_rec":
                    sess.feedback_clicks.append(ev)
                sess.events.append(ev)
                accepted += 1
        return accepted

    def add_cv_point(self, session_id: str, point: CVMetricPoint, default_segments: List[KnowledgeSegment]) -> None:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = WatchSession(
                    session_id=session_id,
                    video_url="https://example.com/lesson1",
                    segments=list(default_segments),
                )
            self._sessions[session_id].cv_points.append(point)
            # 控制单次长课程最大时序点缓存上限（约 3 小时 5Hz = 54000 点）
            if len(self._sessions[session_id].cv_points) > 60_000:
                self._sessions[session_id].cv_points = self._sessions[session_id].cv_points[-60_000:]

    def add_cv_points_batch(
        self, session_id: str, points: List[CVMetricPoint], default_segments: List[KnowledgeSegment]
    ) -> int:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = WatchSession(
                    session_id=session_id,
                    video_url="https://example.com/lesson1",
                    segments=list(default_segments),
                )
            self._sessions[session_id].cv_points.extend(points)
            return len(points)

    def update_segments(self, session_id: str, segments: List[KnowledgeSegment]) -> None:
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].segments = list(segments)

    def snapshot(self, session_id: str, default_segments: List[KnowledgeSegment]) -> WatchSession:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = WatchSession(
                    session_id=session_id,
                    video_url="https://example.com/lesson1",
                    segments=list(default_segments),
                )
            s = self._sessions[session_id]
            return WatchSession(
                session_id=s.session_id,
                video_url=s.video_url,
                video_title=s.video_title,
                duration_sec=s.duration_sec,
                segments=list(s.segments),
                events=list(s.events),
                cv_points=list(s.cv_points),
                feedback_clicks=list(s.feedback_clicks),
                current_video_time=s.current_video_time,
            )

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)


segmenter = VideoSegmenter()
ranker = ConfusionRanker(window_sec=5.0)
session_mgr = SessionManager()
cv_service = WebcamTrackerService()

@asynccontextmanager
async def _lifespan(_: FastAPI):
    cv_service.warmup_async()
    yield
    cv_service.stop()


app = FastAPI(
    title="Video Confusion Review Local Service",
    description="跨站在线视频学习困惑定位与 Top-2 精准回看端侧服务（零原始人脸帧落盘）",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_private_network_access_headers(request: Request, call_next) -> Response:
    """兼容 Chrome Private Network Access (HTTPS 网课站访问 127.0.0.1 本地服务)。"""
    if request.method == "OPTIONS" and request.headers.get("access-control-request-private-network") == "true":
        resp = Response(status_code=204)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "*"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp

    response: Response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.get("/api/health")
def health_check() -> dict:
    status = cv_service.get_status()
    return {
        "status": "ok",
        "sessions_active": session_mgr.count(),
        "cv_running": status.running,
        "calibrating": status.calibrating,
        "teacher_42m_ready": TEACHER_CKPT_PATH.exists(),
        "student_distilled_ready": STUDENT_CKPT_PATH.exists(),
    }


@app.get("/api/model/info")
def get_model_info() -> dict:
    import torch

    return {
        "teacher_arch": "TwoStreamConfusionTeacherNet (ConvNeXt-Tiny + 4L-ST-GAT + MS-TCN + 3L-Transformer)",
        "teacher_params_m": 43.35,
        "teacher_checkpoint": str(TEACHER_CKPT_PATH),
        "teacher_ready": TEACHER_CKPT_PATH.exists(),
        "student_checkpoint": str(STUDENT_CKPT_PATH),
        "student_ready": STUDENT_CKPT_PATH.exists(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "online_adapter_weights": {
            "w_cv": round(float(ranker.personal_adapter.weights[0]), 4),
            "w_beh": round(float(ranker.personal_adapter.weights[1]), 4),
            "w_gaze": round(float(ranker.personal_adapter.weights[2]), 4),
            "w_prior": round(float(ranker.personal_adapter.weights[3]), 4),
        },
    }


TUTOR_DIR = PROJECT_ROOT / "confusion_tutor"
TUTOR_ASSETS_DIR = TUTOR_DIR / "assets"
if TUTOR_ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=TUTOR_ASSETS_DIR), name="tutor_assets_root")
    app.mount("/tutor/assets", StaticFiles(directory=TUTOR_ASSETS_DIR), name="tutor_assets_nested")


@app.get("/")
@app.get("/tutor")
def serve_confusion_tutor() -> FileResponse:
    """提供『困惑解答 · 学习视频智能助教』一体化工作台（支持表情检测自动暂停 + 截帧 AI 讲解 + 追问）。"""
    return FileResponse(
        TUTOR_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/chat")
def proxy_ai_tutor_chat(payload: ChatProxyRequest) -> JSONResponse:
    """多模态视觉/文本大模型本地 CORS 安全代理（兼容豆包火山方舟 / OpenAI / 自定义接口）。"""
    def _trim(txt: str, limit: int = 600) -> str:
        cleaned = (txt or "").replace("\n", " ")
        return cleaned[:limit] + ("…" if len(cleaned) > limit else "")

    base = (payload.baseUrl or "").strip().rstrip("/")
    key = (payload.apiKey or "").strip()
    model = (payload.model or "").strip()
    messages = payload.messages or []

    if not base or not model:
        return JSONResponse(status_code=400, content={"ok": False, "error": "请先填写接口地址和模型 ID"})
    if not key:
        return JSONResponse(status_code=400, content={"ok": False, "error": "请先填写 API Key"})

    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    body: dict = {"model": model, "messages": messages, "stream": False}
    if payload.thinkingDisabled:
        body["thinking"] = {"type": "disabled"}

    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=150) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        err_raw = exc.read().decode("utf-8", "replace")
        return JSONResponse(status_code=502, content={"ok": False, "error": f"接口返回 {exc.code}：{_trim(err_raw)}"})
    except urllib.error.URLError as exc:
        return JSONResponse(status_code=502, content={"ok": False, "error": f"连接接口失败：{exc.reason}（检查网络或接口地址）"})
    except Exception as exc:
        return JSONResponse(status_code=502, content={"ok": False, "error": f"调用失败：{exc}"})

    try:
        obj = json.loads(raw)
        content = obj["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not content:
            raise ValueError("空回复")
    except Exception:
        return JSONResponse(status_code=502, content={"ok": False, "error": f"回复解析失败：{_trim(raw)}"})

    return JSONResponse(status_code=200, content={"ok": True, "content": content, "model": model})


@app.get("/player")
def serve_test_player() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "test_player.html", media_type="text/html")


@app.get("/test_lecture.webm")
def serve_test_lecture() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "test_lecture.webm", media_type="video/webm")


@app.get("/extension/overlay.css")
def serve_overlay_css() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "extension" / "overlay.css", media_type="text/css")


@app.post("/api/session/start", response_model=SessionStartResponse)
def start_session(req: SessionStartRequest) -> SessionStartResponse:
    if req.subtitles:
        segs = segmenter.parse(
            subtitles=req.subtitles,
            duration_sec=req.duration_sec,
            video_url=req.video_url,
            video_title=req.video_title,
        )
    else:
        segs = segmenter.get_or_default(
            req.video_url,
            video_title=req.video_title,
            duration_sec=req.duration_sec,
        )

    sess = session_mgr.get_or_create(
        session_id=req.session_id,
        video_url=req.video_url,
        default_segments=segs,
        video_title=req.video_title,
        duration_sec=req.duration_sec,
        overwrite_segments=True,
    )
    cv_st = cv_service.get_status()
    return SessionStartResponse(
        session_id=sess.session_id,
        video_url=sess.video_url,
        segments=sess.segments,
        cv_running=cv_st.running,
        calibrating=cv_st.calibrating,
    )


@app.post("/api/cv/start", response_model=CVStatusResponse)
def start_cv(req: CVStartRequest) -> CVStatusResponse:
    default_segs = segmenter.get_or_default("https://live-course.local/watch")
    # 传入空 video_url，避免覆盖浏览器已创建的真实 B 站/慕课课程 URL 与知识点列表
    session_mgr.get_or_create(req.session_id, "", default_segs)

    def _on_metric(sid: str, pt: CVMetricPoint) -> None:
        session_mgr.add_cv_point(sid, pt, default_segs)

    return cv_service.start(
        session_id=req.session_id,
        on_metric=_on_metric,
        camera_index=req.camera_index,
        video_path=req.video_path,
        initial_video_time=req.initial_video_time,
    )


@app.post("/api/cv/stop", response_model=CVStatusResponse)
def stop_cv(_: Optional[CVStopRequest] = None) -> CVStatusResponse:
    return cv_service.stop()


@app.get("/api/cv/status", response_model=CVStatusResponse)
def get_cv_status() -> CVStatusResponse:
    return cv_service.get_status()


@app.post("/api/cv/sync")
def sync_cv_clock(req: CVSyncRequest) -> dict:
    cv_service.sync_video_clock(
        video_time=req.video_time,
        is_playing=req.is_playing,
        playback_rate=req.playback_rate,
        screen_luma=req.screen_luma,
        session_id=req.session_id,
    )
    return {"ok": True, "video_time": req.video_time, "session_id": req.session_id}


@app.post("/api/cv/points")
def upload_cv_points(session_id: str, points: List[CVMetricPoint]) -> dict:
    """注入已计算的端侧 CV 数值点（用于离线回放与单元测试，绝不接收图像）。"""
    default_segs = segmenter.get_or_default("https://example.com/lesson1")
    count = session_mgr.add_cv_points_batch(session_id, points, default_segs)
    return {"ok": True, "accepted": count}


@app.post("/api/events")
def report_events(payload: Union[EventsBatchRequest, List[BehaviorEvent]]) -> dict:
    default_segs = segmenter.get_or_default("https://example.com/lesson1")
    if isinstance(payload, list):
        events = payload
        fallback_sid = events[0].session_id if events else None
        curr_vt = events[-1].video_time if events else None
        is_playing = None
        playback_rate = None
    else:
        events = payload.events
        fallback_sid = payload.session_id or (events[0].session_id if events else None)
        curr_vt = payload.current_video_time
        is_playing = payload.is_playing
        playback_rate = payload.playback_rate

    if curr_vt is not None:
        cv_service.sync_video_clock(
            video_time=curr_vt,
            is_playing=True if is_playing is None else is_playing,
            playback_rate=1.0 if playback_rate is None else playback_rate,
            session_id=fallback_sid,
        )

    accepted = session_mgr.add_events(
        events=events,
        fallback_session_id=fallback_sid,
        default_segments=default_segs,
        current_video_time=curr_vt,
    )
    return {"ok": True, "accepted": accepted}


@app.post("/api/segments/parse", response_model=List[KnowledgeSegment])
def parse_segments(req: SegmentParseRequest) -> List[KnowledgeSegment]:
    segs = segmenter.parse(
        subtitles=req.subtitles,
        slide_changes=req.slide_changes,
        video_path=req.video_path,
        backtrack_sec=req.backtrack_sec,
        duration_sec=req.duration_sec,
        video_url=req.video_url,
    )
    if req.session_id:
        session_mgr.update_segments(req.session_id, segs)
    return segs


@app.post("/api/recommend", response_model=RecommendResponse)
def recommend_review_segments(req: RecommendRequest) -> RecommendResponse:
    default_segs = segmenter.get_or_default(
        req.video_url or "https://live-course.local/watch",
        video_title=req.video_title,
        duration_sec=req.duration_sec,
    )
    snap = session_mgr.snapshot(req.session_id, default_segs)
    eff_title = req.video_title or snap.video_title
    known_duration = req.duration_sec or snap.duration_sec
    eff_dur = known_duration or max(
        max((s.end_sec for s in snap.segments), default=0.0),
        float(req.current_video_time or 0.0) + 30.0,
    )

    target_segments = snap.segments
    # 若该会话此前因未挂载而存有旧版演示段，但当前请求携带了真实网课 URL/标题，立即修正为真实网课分段
    if req.video_url and "example.com" not in req.video_url and "127.0.0.1" not in req.video_url and "cv101" not in req.video_url:
        if any(s.title in ("图像卷积", "边缘检测") for s in target_segments):
            target_segments = default_segs
            session_mgr.update_segments(req.session_id, target_segments)
    if req.subtitles and len(req.subtitles) >= 2:
        target_segments = segmenter.parse(
            subtitles=req.subtitles,
            duration_sec=eff_dur,
            video_url=req.video_url or snap.video_url,
            video_title=eff_title,
        )
        session_mgr.update_segments(req.session_id, target_segments)
    elif target_segments and all(s.id.startswith("auto_") for s in target_segments):
        if known_duration and target_segments[-1].end_sec != known_duration:
            target_segments = segmenter.get_or_default(
                req.video_url or snap.video_url, eff_title, known_duration
            )
        valid_ev, valid_cv = filter_valid_signals(snap.events, snap.cv_points)
        target_segments = pinpoint_segments_from_live_signals(
            video_title=eff_title,
            duration_sec=eff_dur,
            events=valid_ev,
            cv_points=valid_cv,
            base_segments=target_segments,
        )

    return ranker.rank(
        session_id=snap.session_id,
        segments=target_segments,
        events=snap.events,
        cv_points=snap.cv_points,
        ablation_mode=req.ablation_mode,
    )


@app.get("/api/session/{session_id}/timeline")
def get_session_timeline(session_id: str) -> dict:
    default_segs = segmenter.get_or_default("https://example.com/lesson1")
    snap = session_mgr.snapshot(session_id, default_segs)
    valid_ev, valid_cv = filter_valid_signals(snap.events, snap.cv_points)
    max_t = max((s.end_sec for s in snap.segments), default=600.0)
    windows = build_5s_sliding_windows(max_t, valid_ev, valid_cv, window_sec=5.0)
    return {
        "session_id": session_id,
        "events_total": len(snap.events),
        "events_valid": len(valid_ev),
        "cv_points_valid": len(valid_cv),
        "feedback_clicks": len(snap.feedback_clicks),
        "windows_5s": windows,
    }


@app.websocket("/ws/status/{session_id}")
async def ws_realtime_status(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    default_segs = segmenter.get_or_default("https://example.com/lesson1")
    try:
        while True:
            cv_st = cv_service.get_status()
            snap = session_mgr.snapshot(session_id, default_segs)
            await websocket.send_json(
                {
                    "session_id": session_id,
                    "cv": cv_st.model_dump(),
                    "events_count": len(snap.events),
                    "cv_points_count": len(snap.cv_points),
                    "feedback_clicks": len(snap.feedback_clicks),
                }
            )
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
