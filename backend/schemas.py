from __future__ import annotations

import time
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


def format_mmss(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS if >= 3600)."""
    sec = max(0, int(round(seconds)))
    if sec >= 3600:
        h = sec // 3600
        m = (sec % 3600) // 60
        s = sec % 60
        return f"{h:02d}:{m:02d}:{s:02d}"
    m = sec // 60
    s = sec % 60
    return f"{m:02d}:{s:02d}"


class KnowledgeSegment(BaseModel):
    """知识点索引契约（Spec 3.1）"""

    id: str = Field(..., description="知识点唯一 ID，例如 kp_01")
    title: str = Field(..., description="知识点标题，例如 图像卷积")
    start_sec: float = Field(..., ge=0.0, description="讲解起始秒数（已经句首回溯校准）")
    end_sec: float = Field(..., gt=0.0, description="讲解结束秒数")
    prior_difficulty: float = Field(default=0.5, ge=0.0, le=1.0, description="先验难度系数 [0, 1]")
    prereq_ids: List[str] = Field(default_factory=list, description="前置依赖知识点 ID 列表")


class BehaviorEvent(BaseModel):
    """播放器交互事件契约（Spec 3.2）"""

    session_id: str
    video_url: str
    event_type: Literal["rewind", "speed_drop", "pause", "tab_hidden", "tab_visible", "click_rec"]
    video_time: float = Field(..., ge=0.0)
    delta_sec: float = 0.0
    playback_rate: float = Field(default=1.0, gt=0.0)
    duration_sec: float = Field(default=0.0, ge=0.0)
    timestamp: float = Field(default_factory=time.time)


class CVMetricPoint(BaseModel):
    """端侧 CV 时序输出契约（兼容 V1 与 V2 多线索深度学习字段）"""

    video_time: float = Field(..., ge=0.0)
    flow_micro_score: float = Field(..., ge=0.0, le=1.0)
    au_confusion_score: float = Field(..., ge=0.0, le=1.0)
    yaw: float
    pitch: float
    roll: float
    is_away: bool
    s_cv_calibrated: float = Field(..., ge=0.0, le=1.0)
    # V2 多部位与抗噪置信度扩展字段
    mouth_press_score: float = Field(default=0.0, ge=0.0, le=1.0)
    cognitive_freeze_score: float = Field(default=0.0, ge=0.0, le=1.0)
    hand_on_face_score: float = Field(default=0.0, ge=0.0, le=1.0)
    regressive_saccade_score: float = Field(default=0.0, ge=0.0, le=1.0)
    pupil_residual_score: float = Field(default=0.0, ge=0.0, le=1.0)
    glare_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    vis_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    gaze_x: float = Field(default=0.5, ge=0.0, le=1.0)
    gaze_y: float = Field(default=0.5, ge=0.0, le=1.0)
    focus_bbox: Optional[List[float]] = None


class SubtitleCue(BaseModel):
    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., ge=0.0)
    text: str


class SlideChangeCue(BaseModel):
    video_time: float = Field(..., ge=0.0)
    ssim_score: float = Field(default=0.0, ge=-1.0, le=1.0)


class SessionStartRequest(BaseModel):
    session_id: Optional[str] = None
    video_url: str = "https://example.com/lesson1"
    video_title: Optional[str] = None
    duration_sec: Optional[float] = None
    subtitles: Optional[List[SubtitleCue]] = None


class SessionStartResponse(BaseModel):
    session_id: str
    video_url: str
    segments: List[KnowledgeSegment]
    cv_running: bool
    calibrating: bool


class CVStartRequest(BaseModel):
    session_id: str
    camera_index: int = 0
    video_path: Optional[str] = None
    initial_video_time: float = 0.0


class CVStopRequest(BaseModel):
    session_id: Optional[str] = None


class CVSyncRequest(BaseModel):
    session_id: str
    video_time: float = Field(..., ge=0.0)
    is_playing: bool = True
    playback_rate: float = Field(default=1.0, gt=0.0)
    screen_luma: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class RecommendationItem(BaseModel):
    segment_id: str
    title: str
    start_sec: float
    end_sec: float
    formatted_time: str
    score: float = Field(..., ge=0.0, le=1.0)
    s_cv: float = Field(..., ge=0.0, le=1.0)
    s_beh: float = Field(..., ge=0.0, le=1.0)
    prior_difficulty: float = Field(..., ge=0.0, le=1.0)
    reason: str
    gate_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    focus_bbox: Optional[List[float]] = None
    focus_category: Optional[str] = None


class CVStatusResponse(BaseModel):
    running: bool
    session_id: Optional[str] = None
    calibrating: bool = False
    calibration_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    fps: float = 0.0
    latest_point: Optional[CVMetricPoint] = None
    points_count: int = 0
    error: Optional[str] = None


class EventsBatchRequest(BaseModel):
    session_id: Optional[str] = None
    current_video_time: Optional[float] = None
    is_playing: Optional[bool] = None
    playback_rate: Optional[float] = None
    events: List[BehaviorEvent] = Field(default_factory=list)


class SegmentParseRequest(BaseModel):
    session_id: Optional[str] = None
    video_url: Optional[str] = None
    subtitles: Optional[List[SubtitleCue]] = None
    slide_changes: Optional[List[SlideChangeCue]] = None
    video_path: Optional[str] = None
    backtrack_sec: float = Field(default=3.0, ge=0.0, le=8.0)
    duration_sec: Optional[float] = None


class RecommendRequest(BaseModel):
    session_id: str
    video_url: Optional[str] = None
    video_title: Optional[str] = None
    duration_sec: Optional[float] = None
    current_video_time: Optional[float] = None
    subtitles: Optional[List[SubtitleCue]] = None
    ablation_mode: Literal["auto", "multimodal", "behavior_only", "cv_only"] = "auto"


class RecommendResponse(BaseModel):
    session_id: str
    mode: str
    recommendations: List[RecommendationItem]


class ChatProxyRequest(BaseModel):
    baseUrl: str = ""
    apiKey: str = ""
    model: str = ""
    messages: list = Field(default_factory=list)
    thinkingDisabled: bool = False
