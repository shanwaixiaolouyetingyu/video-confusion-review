from __future__ import annotations

from contextlib import asynccontextmanager
from copy import deepcopy
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
import uvicorn

# 支持在 PyCharm 与 PyInstaller 打包环境中定位资源根目录
PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import explain
from backend.cv_engine.classroom_tracker import ClassroomTrackerService
from backend.group_analytics import GroupAnalyticsManager, GroupSeedRequest, GroupSessionSubmitRequest
from backend.local_asr import LocalASRRequest, LocalASRService
from backend.review_ledger import LedgerRecordRequest, LedgerReviewRequest, ReviewLedger
from backend.cv_engine.webcam_tracker import (
    STUDENT_CKPT_PATH,
    STUDENT_ONNX_PATH,
    TEACHER_CKPT_PATH,
    WebcamTrackerService,
)
from backend.dl_models.ugmu_fusion import OnlinePersonalAdapter
from backend.fusion.confusion_ranker import ConfusionRanker, build_5s_sliding_windows, filter_valid_signals
from backend.schemas import (
    BehaviorEvent,
    CVMetricPoint,
    CVStartRequest,
    CVStatusResponse,
    CVStopRequest,
    CVSyncRequest,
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
    adapter: OnlinePersonalAdapter = field(default_factory=OnlinePersonalAdapter)
    recommended: List[KnowledgeSegment] = field(default_factory=list)
    review: Optional[explain.ReviewSession] = field(default=None, repr=False)
    current_video_time: float = 0.0
    last_active_ts: float = field(default_factory=lambda: time.monotonic())


class SessionManager:
    """线程安全的本地内存会话状态中心（严格不落盘任何原始图像数据）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, WatchSession] = {}
        self._last_feedback_sid: Optional[str] = None

    def _touch_locked(
        self, sid: str, segments: List[KnowledgeSegment], video_url: str = ""
    ) -> WatchSession:
        """所有创建路径共用同一过期策略。调用者持有会话锁。"""
        now = time.monotonic()
        if sid not in self._sessions:
            bound = cv_service.get_status().session_id
            expired = [
                key for key, sess in self._sessions.items()
                if key != bound and now - sess.last_active_ts > 3600
            ]
            for key in expired:
                del self._sessions[key]
                if self._last_feedback_sid == key:
                    self._last_feedback_sid = None
            self._sessions[sid] = WatchSession(
                sid, video_url or "https://example.com/lesson1", segments=list(segments)
            )
        sess = self._sessions[sid]
        sess.last_active_ts = now
        return sess

    def get_or_create(
        self,
        session_id: Optional[str],
        video_url: str,
        default_segments: List[KnowledgeSegment],
        video_title: Optional[str] = None,
        duration_sec: Optional[float] = None,
        overwrite_segments: bool = False,
        origin: Optional[str] = None,
    ) -> WatchSession:
        sid = session_id or f"sess_{uuid.uuid4().hex[:8]}"
        with self._lock:
            sess = self._touch_locked(sid, default_segments, video_url)
            if overwrite_segments and sess.review and (origin != sess.review.origin or sess.video_url != video_url):
                raise explain.reject(403, "ownership", "请为新课程建立独立会话。")
            if origin and origin == explain.extension_origin() and sess.review is None:
                sess.review = explain.ReviewSession(origin)
            if video_url and sess.video_url != video_url:
                sess.video_url = video_url
                sess.segments = list(default_segments)
            elif overwrite_segments or not sess.segments:
                sess.segments = list(default_segments)
            if video_title:
                sess.video_title = video_title
            if duration_sec and duration_sec > 0:
                sess.duration_sec = duration_sec
            return sess

    def add_events(
        self,
        events: List[BehaviorEvent],
        fallback_session_id: Optional[str],
        default_segments: List[KnowledgeSegment],
        current_video_time: Optional[float] = None,
    ) -> int:
        with self._lock:
            for ev in events:
                sid = ev.session_id or fallback_session_id or "sess_default"
                sess = self._touch_locked(sid, default_segments, ev.video_url)
                sess.current_video_time = max(sess.current_video_time, ev.video_time)
                if ev.event_type == "click_rec":
                    sess.feedback_clicks.append(ev)
                    # 优先使用用户实际点击的候选区间（包括无字幕课程的动态峰值）。
                    seg = next((s for s in sess.recommended if abs(s.start_sec - ev.video_time) < 0.005), None)
                    if seg is None:
                        seg = max(
                            (s for s in sess.segments if s.start_sec <= ev.video_time < s.end_sec),
                            key=lambda s: s.start_sec, default=None,
                        )
                    if seg is not None:
                        features, vis_conf = ranker.feedback_features(seg, sess.events, sess.cv_points)
                        sess.adapter.update_from_feedback(features, clicked=True, vis_confidence=vis_conf)
                        # 对同批推荐中未被点击的候选做轻度负样本更新，避免 bias 与先验权重单向漂移
                        for other in sess.recommended:
                            if other.id != seg.id:
                                neg_feat, neg_conf = ranker.feedback_features(other, sess.events, sess.cv_points)
                                sess.adapter.update_from_feedback(
                                    neg_feat, clicked=False, vis_confidence=neg_conf, step_scale=0.35
                                )
                        self._last_feedback_sid = sid
                sess.events.append(ev)
            if fallback_session_id and current_video_time is not None:
                sess = self._touch_locked(fallback_session_id, default_segments)
                sess.current_video_time = max(0.0, current_video_time)
        return len(events)

    def add_cv_point(self, session_id: str, point: CVMetricPoint, default_segments: List[KnowledgeSegment]) -> None:
        self.add_cv_points_batch(session_id, [point], default_segments)

    def add_cv_points_batch(
        self, session_id: str, points: List[CVMetricPoint], default_segments: List[KnowledgeSegment]
    ) -> int:
        with self._lock:
            sess = self._touch_locked(session_id, default_segments)
            sess.cv_points.extend(points)
            # 单次长课程最多保留约 3 小时的 5 Hz 采样，包括批量注入。
            del sess.cv_points[:-60_000]
            return len(points)

    def update_segments(self, session_id: str, segments: List[KnowledgeSegment]) -> None:
        with self._lock:
            if session_id in self._sessions:
                self._touch_locked(session_id, segments).segments = list(segments)

    def snapshot(self, session_id: str, default_segments: List[KnowledgeSegment]) -> WatchSession:
        with self._lock:
            s = self._touch_locked(session_id, default_segments)
            return replace(
                s,
                segments=list(s.segments),
                events=list(s.events),
                cv_points=list(s.cv_points),
                feedback_clicks=list(s.feedback_clicks),
                recommended=list(s.recommended),
                adapter=deepcopy(s.adapter),
                review=None,
            )

    def review_context(
        self, session_id: str, origin: str,
    ) -> tuple[explain.ReviewSession, float, List[KnowledgeSegment]]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess or not sess.review or sess.review.origin != origin:
                raise explain.reject(403, "ownership", "请从本课程的扩展面板发起讲解。")
            sess.last_active_ts = time.monotonic()
            duration = sess.duration_sec or max(
                sess.current_video_time + 10, max((s.end_sec for s in sess.segments), default=0)
            )
            return sess.review, duration, list(sess.recommended)

    def remember_recommendations(self, session_id: str, segments: List[KnowledgeSegment]) -> None:
        with self._lock:
            if session_id in self._sessions:
                self._touch_locked(session_id, []).recommended = segments

    def adapter_parameters(self, session_id: Optional[str]) -> Dict[str, float]:
        with self._lock:
            sid = session_id or self._last_feedback_sid
            if sid and sid in self._sessions:
                return self._touch_locked(sid, []).adapter.parameters()
            return OnlinePersonalAdapter().parameters()

    def count(self) -> int:
        with self._lock:
            return len(self._sessions)


segmenter = VideoSegmenter()
ranker = ConfusionRanker(window_sec=5.0)
session_mgr = SessionManager()
group_mgr = GroupAnalyticsManager(PROJECT_ROOT)
ledger_mgr = ReviewLedger()
asr_service = LocalASRService(PROJECT_ROOT)
cv_service = WebcamTrackerService()
classroom_service = ClassroomTrackerService()
_clock_lock = threading.Lock()


@asynccontextmanager
async def _lifespan(_: FastAPI):
    cv_service.warmup_async()
    yield
    classroom_service.stop()
    cv_service.stop()


app = FastAPI(
    title="Video Confusion Review Local Service",
    description="跨站在线视频学习困惑定位与 Top-2 精准回看端侧服务（零原始人脸帧落盘）",
    version="1.0.0",
    lifespan=_lifespan,
)

LOCAL_ORIGINS = {"http://127.0.0.1:8765", "http://localhost:8765"}
EXTENSION_ORIGIN = re.compile(r"chrome-extension://[a-z0-9_-]+")


@app.middleware("http")
async def check_origin(request: Request, call_next) -> Response:
    """在读取请求体及执行任何副作用前拒绝非授权网页，包括私网预检。"""
    origins = request.headers.getlist("origin")
    origin = origins[0] if origins else None
    if len(origins) > 1 or (
        origin is not None and origin not in LOCAL_ORIGINS and not EXTENSION_ORIGIN.fullmatch(origin)
    ):
        return Response(status_code=403)

    paid = request.url.path == "/api/explain" or request.url.path.startswith("/api/explain/")
    if paid and (not origin or origin != explain.extension_origin()):
        return Response(status_code=403)

    if origin and request.method == "OPTIONS":
        response = Response(status_code=204, headers={
            "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type" + (f", {explain.TOKEN_HEADER}" if paid else ""),
        })
        if request.headers.get("access-control-request-private-network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
    else:
        response = await call_next(request)
    if paid:
        response.headers["Cache-Control"] = "no-store"
    if origin:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers.add_vary_header("Origin")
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
        "student_onnx_ready": STUDENT_ONNX_PATH.exists(),
    }


@app.get("/api/model/info")
def get_model_info(session_id: Optional[str] = None) -> dict:
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    except (ImportError, OSError):
        cuda_ok = False
        gpu_name = None

    return {
        "teacher_arch": "TwoStreamConfusionTeacherNet (ConvNeXt-Tiny + 4L-ST-GAT + MS-TCN + 3L-Transformer)",
        "teacher_params_m": 43.44,
        "student_params_m": 2.54,
        "teacher_checkpoint": str(TEACHER_CKPT_PATH),
        "teacher_ready": TEACHER_CKPT_PATH.exists(),
        "student_checkpoint": str(STUDENT_CKPT_PATH),
        "student_ready": STUDENT_CKPT_PATH.exists(),
        "student_onnx_path": str(STUDENT_ONNX_PATH),
        "student_onnx_ready": STUDENT_ONNX_PATH.exists(),
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "online_adapter_weights": session_mgr.adapter_parameters(session_id),
    }


@app.get("/")
@app.get("/present")
def serve_presentation_hub() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "presentation_hub.html", media_type="text/html")


@app.get("/player")
def serve_test_player() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "test_player.html", media_type="text/html")


@app.get("/demo")
def serve_demo_showcase() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "demo_showcase.html", media_type="text/html")


@app.get("/teacher")
def serve_teacher_dashboard() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "teacher_dashboard.html", media_type="text/html")


@app.post("/api/group/submit")
def submit_group_anonymous_buckets(req: GroupSessionSubmitRequest) -> dict:
    return group_mgr.submit_session(req)


@app.post("/api/group/seed")
def seed_group_cohort(req: GroupSeedRequest) -> dict:
    return group_mgr.seed_cohort(req)


@app.get("/api/group/courses")
def list_group_courses() -> dict:
    return {"courses": group_mgr.list_courses()}


@app.get("/api/group/{course_id}/heatmap")
def get_group_heatmap(course_id: str) -> dict:
    return group_mgr.get_heatmap(course_id)


@app.post("/api/group/{course_id}/reset")
def reset_group_course(course_id: str) -> dict:
    return group_mgr.reset_course(course_id)


class ClassroomStartRequest(BaseModel):
    """单摄像头教室多人接入启动参数（仅本机调用）。"""

    model_config = ConfigDict(extra="forbid")

    course_id: str = Field(default="cv101_lecture", min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_.-]+$")
    camera_index: int = Field(default=0, ge=0, le=16)
    video_path: Optional[str] = Field(default=None, max_length=512)
    max_faces: int = Field(default=12, ge=1, le=24)


@app.post("/api/classroom/start")
def start_classroom_cam(req: ClassroomStartRequest, request: Request) -> dict:
    origin = request.headers.get("origin")
    if origin and origin not in LOCAL_ORIGINS:
        raise explain.reject(403, "forbidden", "仅允许从本机页面启动教室单摄模式。")
    if req.video_path:
        p = Path(req.video_path).expanduser().resolve()
        if not p.is_file():
            raise explain.reject(404, "video_not_found", f"教室视频文件不存在: {p}")
        vpath: Optional[str] = str(p)
    else:
        vpath = None
        # 避免与个人端单摄争抢同一个物理摄像头句柄
        if cv_service.get_status().running:
            cv_service.stop()

    def _on_flush(cid: str, w_start: float, w_end: float, buckets: List[dict]) -> None:
        group_mgr.submit_classroom_window(cid, w_start, w_end, buckets)

    return classroom_service.start(
        course_id=req.course_id,
        on_window_flush=_on_flush,
        camera_index=req.camera_index,
        video_path=vpath,
        max_faces=max(1, min(24, req.max_faces)),
    )


@app.post("/api/classroom/stop")
def stop_classroom_cam() -> dict:
    return classroom_service.stop()


@app.get("/api/classroom/status")
def get_classroom_cam_status() -> dict:
    return classroom_service.get_status()


@app.get("/api/ledger")
def list_review_ledger() -> dict:
    return ledger_mgr.list_items()


@app.post("/api/ledger/record")
def record_weakness_item(req: LedgerRecordRequest) -> dict:
    return {"ok": True, "item": ledger_mgr.record(req)}


@app.post("/api/ledger/{entry_id}/review")
def mark_weakness_reviewed(entry_id: int, req: LedgerReviewRequest) -> dict:
    item = ledger_mgr.complete_review(entry_id, passed=req.passed)
    if item is None:
        raise explain.reject(404, "not_found", "未找到该复习记录。")
    return {"ok": True, "item": item}


@app.delete("/api/ledger/{entry_id}")
def delete_weakness_item(entry_id: int) -> dict:
    return {"ok": ledger_mgr.delete_item(entry_id)}


@app.get("/api/asr/status")
def get_local_asr_status() -> dict:
    return asr_service.status()


@app.post("/api/asr/transcribe")
def transcribe_local_slice(req: LocalASRRequest) -> dict:
    try:
        return asr_service.transcribe_slice(req)
    except RuntimeError:
        raise explain.reject(
            503,
            "asr_not_installed",
            "未安装 faster-whisper。可在虚拟环境执行 pip install faster-whisper 启用无字幕局部语音转写。",
        ) from None
    except FileNotFoundError as exc:
        raise explain.reject(404, "media_not_found", str(exc)) from None
    except ValueError as exc:
        raise explain.reject(422, "invalid_audio", str(exc)) from None


@app.get("/settings")
def serve_settings_page() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "settings.html", media_type="text/html")


@app.get("/api/settings")
def get_local_settings(request: Request) -> dict:
    origin = request.headers.get("origin")
    if origin and origin not in LOCAL_ORIGINS:
        raise explain.reject(403, "forbidden", "仅允许从本机设置页访问。")
    cfg = explain.Settings.read()
    return {
        "api_base": cfg.base,
        "model": cfg.model,
        "vision": cfg.vision,
        "has_key": bool(cfg.key),
        "configured": not cfg.message,
        "message": cfg.message,
        "config_path": str(explain.user_config_path()),
    }


@app.post("/api/settings")
async def save_local_settings(request: Request) -> dict:
    origin = request.headers.get("origin")
    if origin and origin not in LOCAL_ORIGINS:
        raise explain.reject(403, "forbidden", "仅允许从本机设置页修改配置。")
    body = await request.json()
    saved = explain.save_user_config(
        api_base=str(body.get("api_base") or ""),
        api_key=str(body.get("api_key") or ""),
        model=str(body.get("model") or ""),
        vision=bool(body.get("vision", False)),
        keep_existing_key=bool(body.get("keep_existing_key", False)),
    )
    return {"ok": True, **saved}


@app.get("/test_lecture.webm")
def serve_test_lecture() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "test_lecture.webm", media_type="video/webm")


@app.get("/extension/overlay.css")
def serve_overlay_css() -> FileResponse:
    return FileResponse(PROJECT_ROOT / "extension" / "overlay.css", media_type="text/css")


@app.get("/assets/{filename}")
def serve_local_asset(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = PROJECT_ROOT / "assets" / safe_name
    if not target.is_file():
        raise explain.reject(404, "not_found", "资源不存在")
    return FileResponse(target)


@app.post("/api/session/start", response_model=SessionStartResponse)
def start_session(req: SessionStartRequest, request: Request) -> SessionStartResponse:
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
        origin=request.headers.get("origin"),
    )
    cv_st = cv_service.get_status()
    return SessionStartResponse(
        session_id=sess.session_id,
        video_url=sess.video_url,
        segments=sess.segments,
        cv_running=cv_st.running,
        calibrating=cv_st.calibrating,
    )


@app.post("/api/explain/session")
async def explanation_settings(request: Request) -> dict:
    req = await explain.read_payload(request, explain.GrantRequest)
    review, _, _ = session_mgr.review_context(req.session_id, request.headers["origin"])
    return review.grant(explain.Settings.read(), req.report)


@app.post("/api/explain/close")
async def close_review(request: Request) -> dict:
    req = await explain.read_payload(request, explain.SessionRequest)
    review, _, _ = session_mgr.review_context(req.session_id, request.headers["origin"])
    review.authorize(request.headers.get(explain.TOKEN_HEADER, ""))
    review.close()
    return {"ok": True}


@app.post("/api/explain", response_model=explain.Explanation)
async def explain_segment(request: Request) -> explain.Explanation:
    req = await explain.read_payload(request, explain.ExplainRequest)
    review, duration, recommendations = session_mgr.review_context(req.session_id, request.headers["origin"])
    settings = explain.Settings.read()
    review.authorize(request.headers.get(explain.TOKEN_HEADER, ""), settings)
    req.check_range(duration, recommendations)
    return await review.explain(settings, req)


@app.post("/api/cv/start", response_model=CVStatusResponse)
def start_cv(req: CVStartRequest) -> CVStatusResponse:
    if not req.video_path and classroom_service.get_status().get("running"):
        classroom_service.stop()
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


@app.post("/api/cv/calibrate_now", response_model=CVStatusResponse)
def fast_calibrate_cv() -> CVStatusResponse:
    return cv_service.fast_lock_baseline()


@app.get("/api/cv/status", response_model=CVStatusResponse)
def get_cv_status() -> CVStatusResponse:
    return cv_service.get_status()


def _sync_clock(
    session_id: Optional[str], video_time: float, is_playing: Optional[bool],
    playback_rate: Optional[float], is_foreground: Optional[bool] = None,
    screen_luma: Optional[float] = None,
) -> bool:
    # 将归属判断和同步串行化，防止两个请求同时读到“尚未绑定”。
    if not session_id:
        return False
    with _clock_lock:
        bound = cv_service.get_status().session_id
        if (is_foreground is not False and is_playing is True) or (
            not bound or bound == "sess_popup_default" or bound == session_id
        ):
            cv_service.sync_video_clock(
                video_time=video_time,
                is_playing=True if is_playing is None else is_playing,
                playback_rate=playback_rate or 1.0,
                screen_luma=screen_luma,
                session_id=session_id,
            )
            return True
        return False


@app.post("/api/cv/sync")
def sync_cv_clock(req: CVSyncRequest) -> dict:
    synced = _sync_clock(req.session_id, req.video_time, req.is_playing, req.playback_rate,
                         req.is_foreground, req.screen_luma)
    return {"ok": synced, "video_time": req.video_time, "session_id": req.session_id}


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
        is_foreground = None
    else:
        events = payload.events
        fallback_sid = payload.session_id or (events[0].session_id if events else None)
        curr_vt = payload.current_video_time
        is_playing = payload.is_playing
        playback_rate = payload.playback_rate
        is_foreground = payload.is_foreground

    if curr_vt is not None:
        _sync_clock(fallback_sid, curr_vt, is_playing, playback_rate, is_foreground)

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

    result = ranker.rank(
        session_id=snap.session_id,
        segments=target_segments,
        events=snap.events,
        cv_points=snap.cv_points,
        ablation_mode=req.ablation_mode,
        adapter=snap.adapter,
    )
    ids = {item.segment_id for item in result.recommendations}
    session_mgr.remember_recommendations(req.session_id, [seg for seg in target_segments if seg.id in ids])
    return result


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


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
