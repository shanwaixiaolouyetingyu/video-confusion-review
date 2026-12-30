"""匿名群体困惑共振聚合引擎（零人脸、零身份标识，仅聚合 5 秒匿名统计桶）。"""
from __future__ import annotations

import csv
import math
import random
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from backend.schemas import KnowledgeSegment, format_mmss
from backend.segmenter.video_segmenter import load_mock_course


class AnonymousBucket(BaseModel):
    """单个学生在某个 5 秒时间桶内的匿名状态摘要（严格不含人脸或个人身份）。"""

    model_config = ConfigDict(extra="forbid")

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    engaged: bool = True
    confused: bool = False
    zoning_out: bool = False
    cv_hit: bool = False
    beh_hit: bool = False


class GroupSessionSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: str = Field(..., min_length=1, max_length=96, pattern=r"^[A-Za-z0-9_.-]+$")
    course_title: str = Field(default="计算机视觉核心算子精讲", max_length=160)
    duration_sec: float = Field(default=720.0, gt=0.0, le=18000.0)
    source: Literal["live_client", "daisee_real", "demo_cohort", "classroom_cam"] = "live_client"
    segments: Optional[List[KnowledgeSegment]] = None
    buckets: List[AnonymousBucket] = Field(default_factory=list, max_length=3600)


class GroupSeedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: str = Field(default="cv101_lecture", pattern=r"^[A-Za-z0-9_.-]+$")
    mode: Literal["daisee", "demo_cohort"] = "daisee"
    student_count: int = Field(default=32, ge=5, le=120)
    replace_existing: bool = True


@dataclass
class _CourseGroupStore:
    course_id: str
    course_title: str
    duration_sec: float
    segments: List[KnowledgeSegment]
    submissions: int = 0
    daisee_subjects: int = 0
    live_clients: int = 0
    # bin_idx -> [engaged, confused, zoning_out, cv_hit, beh_hit]
    bin_counts: Dict[int, List[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))


def _teaching_advice(title: str, resonance: float, cv_ratio: float, beh_ratio: float, zoning: float) -> tuple[str, str]:
    pct = round(resonance * 100)
    if cv_ratio >= 0.45 and beh_ratio >= 0.45:
        cause = "视觉阻力 + 回拖/降速双重共振"
        advice = (
            f"「{title}」出现 {pct}% 群体高共振（看表情卡壳且普遍回拖重听），"
            "说明概念跳跃或公式推导过快；建议下次授课时放慢语速，补充 1 个分步数值算例并插入 30 秒随堂检验。"
        )
    elif beh_ratio > cv_ratio:
        cause = "高频回拖与降速集中（信息密度过高）"
        advice = (
            f"「{title}」有 {pct}% 在场学生通过回拖/降速消化，属于语速或板书切换偏快；"
            "建议在课件该页保留完整中间步骤，并在切页前增加 5 秒停顿总结。"
        )
    elif zoning >= 0.25:
        cause = "隐性卡壳伴随部分低唤醒走神"
        advice = (
            f"「{title}」共振率 {pct}% 且低唤醒/发呆比例偏高（{round(zoning * 100)}%），"
            "建议拆分为更短的小步讲解，用具体生活类比或互动提问把注意力拉回核心概念。"
        )
    else:
        cause = "静默视觉困惑集中（未主动回拖但理解受阻）"
        advice = (
            f"「{title}」有 {pct}% 学生虽未频繁操作进度条但持续呈现皱眉/抿嘴等静默困惑，"
            "属于容易被传统平台漏检的隐性难点；建议补充直观图示并在课后推送该段微讲解卡片。"
        )
    return cause, advice


class GroupAnalyticsManager:
    """线程安全的群体困惑共振聚合管理器（5 秒滑窗分辨率）。"""

    WINDOW_SEC = 5.0
    HOTSPOT_THRESHOLD = 0.25

    def __init__(self, project_root: Path) -> None:
        self._root = project_root
        self._lock = threading.Lock()
        self._courses: Dict[str, _CourseGroupStore] = {}

    def _get_or_create_locked(
        self,
        course_id: str,
        course_title: str,
        duration_sec: float,
        segments: Optional[Sequence[KnowledgeSegment]],
    ) -> _CourseGroupStore:
        store = self._courses.get(course_id)
        if store is None:
            segs = list(segments) if segments else load_mock_course()
            eff_dur = max(duration_sec, max((s.end_sec for s in segs), default=720.0))
            store = _CourseGroupStore(
                course_id=course_id,
                course_title=course_title or "计算机视觉核心算子精讲",
                duration_sec=eff_dur,
                segments=segs,
            )
            self._courses[course_id] = store
        else:
            if course_title:
                store.course_title = course_title
            if duration_sec > store.duration_sec:
                store.duration_sec = duration_sec
            if segments:
                store.segments = list(segments)
        return store

    def submit_session(self, req: GroupSessionSubmitRequest) -> dict:
        with self._lock:
            store = self._get_or_create_locked(
                req.course_id, req.course_title, req.duration_sec, req.segments
            )
            store.submissions += 1
            if req.source == "daisee_real":
                store.daisee_subjects += 1
            elif req.source == "live_client":
                store.live_clients += 1

            n_bins = max(1, int(math.ceil(store.duration_sec / self.WINDOW_SEC)))
            seen_bins = set()
            for b in req.buckets:
                mid = 0.5 * (b.start_sec + b.end_sec)
                idx = min(n_bins - 1, max(0, int(mid // self.WINDOW_SEC)))
                if idx in seen_bins:
                    continue
                seen_bins.add(idx)
                counts = store.bin_counts[idx]
                if b.engaged:
                    counts[0] += 1
                # 操作性定义：仅在注意力在场时计入有效困惑共振
                if b.engaged and b.confused:
                    counts[1] += 1
                if b.zoning_out:
                    counts[2] += 1
                if b.engaged and b.cv_hit:
                    counts[3] += 1
                if b.engaged and b.beh_hit:
                    counts[4] += 1

            return {
                "ok": True,
                "course_id": store.course_id,
                "student_count": store.submissions,
                "accepted_buckets": len(seen_bins),
            }

    def submit_classroom_window(
        self,
        course_id: str,
        start_sec: float,
        end_sec: float,
        student_buckets: Sequence[dict],
        course_title: str = "单摄像头教室多人实时聚合（MOT + 宏观姿态）",
    ) -> dict:
        """接收单摄像头教室端每 5 秒窗口的多人匿名状态，直接写入对应时间桶且不重复膨胀总人数。"""
        with self._lock:
            store = self._get_or_create_locked(course_id, course_title, max(720.0, end_sec + 30.0), None)
            n_cur = len(student_buckets)
            store.submissions = max(store.submissions, n_cur)
            store.live_clients = max(store.live_clients, n_cur)
            n_bins = max(1, int(math.ceil(store.duration_sec / self.WINDOW_SEC)))
            mid = 0.5 * (start_sec + end_sec)
            idx = min(n_bins - 1, max(0, int(mid // self.WINDOW_SEC)))

            eng_c = conf_c = zone_c = cv_c = beh_c = 0
            for b in student_buckets:
                eng = bool(b.get("engaged", True))
                conf = bool(b.get("confused", False))
                zone = bool(b.get("zoning_out", False))
                cv_h = bool(b.get("cv_hit", False))
                beh_h = bool(b.get("beh_hit", False))
                if eng:
                    eng_c += 1
                if eng and conf and not zone:
                    conf_c += 1
                if zone:
                    zone_c += 1
                if eng and cv_h and not zone:
                    cv_c += 1
                if eng and beh_h and not zone:
                    beh_c += 1

            store.bin_counts[idx] = [eng_c, conf_c, zone_c, cv_c, beh_c]
            return {
                "ok": True,
                "course_id": store.course_id,
                "window_idx": idx,
                "tracked_students": n_cur,
                "student_count": store.submissions,
            }

    def reset_course(self, course_id: str) -> dict:
        with self._lock:
            removed = self._courses.pop(course_id, None) is not None
        return {"ok": True, "course_id": course_id, "removed": removed}

    def list_courses(self) -> List[dict]:
        with self._lock:
            return [
                {
                    "course_id": s.course_id,
                    "course_title": s.course_title,
                    "student_count": s.submissions,
                    "daisee_subjects": s.daisee_subjects,
                    "live_clients": s.live_clients,
                    "duration_sec": s.duration_sec,
                }
                for s in self._courses.values()
            ]

    def seed_cohort(self, req: GroupSeedRequest) -> dict:
        """
        载入群体演示队列：
          - mode='daisee': 优先读取本地 data/DAiSEE/Labels/ValidationLabels.csv 的真实多被试标注，
            按被试编号聚合到课程时间轴（无本地数据集时自动回退至确定性 32 人模拟队列）；
          - mode='demo_cohort': 生成 32 人线上翻转课堂多模态匿名上报队列（含 2 个典型共性难点峰值）。
        """
        if req.replace_existing:
            self.reset_course(req.course_id)

        segs = load_mock_course()
        duration = max(720.0, max((s.end_sec for s in segs), default=720.0))
        n_bins = int(math.ceil(duration / self.WINDOW_SEC))

        daisee_csv = self._root / "data" / "DAiSEE" / "Labels" / "ValidationLabels.csv"
        used_mode = req.mode
        subjects_loaded = 0

        if req.mode == "daisee" and daisee_csv.is_file():
            by_subject: Dict[str, List[tuple[int, int, int]]] = defaultdict(list)
            with daisee_csv.open("r", encoding="utf-8-sig") as f:
                for raw in csv.DictReader(f):
                    row = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
                    cid = row.get("ClipID", "")
                    if len(cid) < 6:
                        continue
                    subj = cid[:6]
                    eng = int(row.get("Engagement") or 2)
                    conf = int(row.get("Confusion") or 0)
                    bore = int(row.get("Boredom") or 0)
                    by_subject[subj].append((eng, conf, bore))

            rng = random.Random(42)
            subject_ids = sorted(by_subject.keys())[: req.student_count]
            # 将每位真实被试的多段 10s 标注按课程节奏映射到 12 分钟课堂时间轴，叠加难点段共现行为特征
            for subj_id in subject_ids:
                clips = by_subject[subj_id]
                if not clips:
                    continue
                buckets: List[AnonymousBucket] = []
                for b_idx in range(n_bins):
                    t_start = b_idx * self.WINDOW_SEC
                    t_end = t_start + self.WINDOW_SEC
                    eng, conf, bore = clips[(b_idx // 2) % len(clips)]
                    engaged = eng >= 2
                    zoning = (not engaged) or (bore >= 2 and conf == 0)
                    # 结合真实 DAiSEE 被试的困惑倾向 + 课程高难段（图像卷积 150-210s、阈值分割 425-480s）的课堂同步触发
                    in_hard_1 = 150.0 <= t_start <= 210.0
                    in_hard_2 = 425.0 <= t_start <= 480.0
                    subj_sensitive = any(c >= 1 for _, c, _ in clips)
                    cv_hit = (conf >= 1) or (engaged and in_hard_1 and subj_sensitive and rng.random() < 0.42)
                    beh_hit = engaged and (
                        (in_hard_1 and rng.random() < 0.34)
                        or (in_hard_2 and rng.random() < 0.30)
                        or (conf >= 2 and rng.random() < 0.55)
                    )
                    confused = engaged and (cv_hit or beh_hit) and not zoning
                    buckets.append(
                        AnonymousBucket(
                            start_sec=t_start,
                            end_sec=t_end,
                            engaged=engaged,
                            confused=confused,
                            zoning_out=zoning,
                            cv_hit=cv_hit,
                            beh_hit=beh_hit,
                        )
                    )
                self.submit_session(
                    GroupSessionSubmitRequest(
                        course_id=req.course_id,
                        course_title="计算机视觉核心算子精讲（DAiSEE 真实多被试群体聚合）",
                        duration_sec=duration,
                        source="daisee_real",
                        segments=segs,
                        buckets=buckets,
                    )
                )
                subjects_loaded += 1
        else:
            used_mode = "demo_cohort"
            rng = random.Random(2026)
            for _ in range(req.student_count):
                buckets = []
                for b_idx in range(n_bins):
                    t_start = b_idx * self.WINDOW_SEC
                    t_end = t_start + self.WINDOW_SEC
                    engaged = rng.random() > 0.10
                    zoning = (not engaged) or (310.0 <= t_start <= 360.0 and rng.random() < 0.24)
                    if 155.0 <= t_start <= 205.0:
                        cv_hit = engaged and rng.random() < 0.46
                        beh_hit = engaged and rng.random() < 0.38
                    elif 430.0 <= t_start <= 485.0:
                        cv_hit = engaged and rng.random() < 0.24
                        beh_hit = engaged and rng.random() < 0.36
                    elif 580.0 <= t_start <= 625.0:
                        cv_hit = engaged and rng.random() < 0.30
                        beh_hit = engaged and rng.random() < 0.14
                    else:
                        cv_hit = engaged and rng.random() < 0.05
                        beh_hit = engaged and rng.random() < 0.03
                    confused = engaged and (cv_hit or beh_hit) and not zoning
                    buckets.append(
                        AnonymousBucket(
                            start_sec=t_start,
                            end_sec=t_end,
                            engaged=engaged,
                            confused=confused,
                            zoning_out=zoning,
                            cv_hit=cv_hit,
                            beh_hit=beh_hit,
                        )
                    )
                self.submit_session(
                    GroupSessionSubmitRequest(
                        course_id=req.course_id,
                        course_title="计算机视觉核心算子精讲（32人翻转课堂队列）",
                        duration_sec=duration,
                        source="demo_cohort",
                        segments=segs,
                        buckets=buckets,
                    )
                )
                subjects_loaded += 1

        return {
            "ok": True,
            "course_id": req.course_id,
            "mode_used": used_mode,
            "students_seeded": subjects_loaded,
        }

    def get_heatmap(self, course_id: str) -> dict:
        with self._lock:
            store = self._courses.get(course_id)
            if store is None:
                segs = load_mock_course()
                return {
                    "course_id": course_id,
                    "course_title": "尚未有群体数据（请点击载入队列或从个人端同步）",
                    "student_count": 0,
                    "daisee_subjects": 0,
                    "live_clients": 0,
                    "duration_sec": 720.0,
                    "avg_engagement_rate": 0.0,
                    "avg_zoning_out_rate": 0.0,
                    "peak_resonance_rate": 0.0,
                    "peak_time_sec": 0.0,
                    "peak_time_formatted": "00:00",
                    "hotspot_threshold": self.HOTSPOT_THRESHOLD,
                    "buckets": [],
                    "hotspots": [],
                }

            n_students = max(1, store.submissions)
            n_bins = max(1, int(math.ceil(store.duration_sec / self.WINDOW_SEC)))
            buckets_out: List[dict] = []
            eng_rates: List[float] = []
            zone_rates: List[float] = []
            peak_res = 0.0
            peak_sec = 0.0

            for idx in range(n_bins):
                t_start = round(idx * self.WINDOW_SEC, 1)
                t_end = round(min(store.duration_sec, t_start + self.WINDOW_SEC), 1)
                eng_c, conf_c, zone_c, cv_c, beh_c = store.bin_counts.get(idx, [0, 0, 0, 0, 0])
                eng_rate = eng_c / n_students
                zone_rate = zone_c / n_students
                resonance = (conf_c / eng_c) if eng_c > 0 else 0.0
                if resonance > peak_res:
                    peak_res = resonance
                    peak_sec = t_start
                eng_rates.append(eng_rate)
                zone_rates.append(zone_rate)
                buckets_out.append(
                    {
                        "start_sec": t_start,
                        "end_sec": t_end,
                        "engaged_count": eng_c,
                        "confused_count": conf_c,
                        "zoning_count": zone_c,
                        "cv_count": cv_c,
                        "beh_count": beh_c,
                        "resonance_rate": round(resonance, 4),
                        "engagement_rate": round(eng_rate, 4),
                        "zoning_rate": round(zone_rate, 4),
                        "is_hotspot": resonance >= self.HOTSPOT_THRESHOLD,
                    }
                )

            # 按知识点聚合 Top-3 共性教学难点诊断
            hotspots: List[dict] = []
            for seg in store.segments:
                seg_bins = [
                    b for b in buckets_out if b["end_sec"] > seg.start_sec and b["start_sec"] < seg.end_sec
                ]
                if not seg_bins:
                    continue
                peak_bin = max(seg_bins, key=lambda x: x["resonance_rate"])
                top_k = sorted(seg_bins, key=lambda x: x["resonance_rate"], reverse=True)[: max(1, len(seg_bins) // 4)]
                seg_res = sum(x["resonance_rate"] for x in top_k) / len(top_k)
                seg_zone = sum(x["zoning_rate"] for x in seg_bins) / len(seg_bins)
                total_hits = sum(x["cv_count"] + x["beh_count"] for x in top_k)
                cv_share = sum(x["cv_count"] for x in top_k) / max(1, total_hits)
                beh_share = sum(x["beh_count"] for x in top_k) / max(1, total_hits)
                cause, advice = _teaching_advice(seg.title, seg_res, cv_share, beh_share, seg_zone)
                hotspots.append(
                    {
                        "segment_id": seg.id,
                        "title": seg.title,
                        "start_sec": seg.start_sec,
                        "end_sec": seg.end_sec,
                        "formatted_range": f"{format_mmss(seg.start_sec)}–{format_mmss(seg.end_sec)}",
                        "peak_time_formatted": format_mmss(peak_bin["start_sec"]),
                        "resonance_rate": round(seg_res, 4),
                        "peak_resonance_rate": peak_bin["resonance_rate"],
                        "confused_peak_students": peak_bin["confused_count"],
                        "engaged_peak_students": peak_bin["engaged_count"],
                        "cv_share": round(cv_share, 3),
                        "beh_share": round(beh_share, 3),
                        "zoning_rate": round(seg_zone, 4),
                        "is_common_bottleneck": seg_res >= self.HOTSPOT_THRESHOLD,
                        "cause": cause,
                        "teaching_advice": advice,
                    }
                )

            hotspots.sort(key=lambda h: h["resonance_rate"], reverse=True)
            return {
                "course_id": store.course_id,
                "course_title": store.course_title,
                "student_count": store.submissions,
                "daisee_subjects": store.daisee_subjects,
                "live_clients": store.live_clients,
                "duration_sec": store.duration_sec,
                "avg_engagement_rate": round(sum(eng_rates) / max(1, len(eng_rates)), 4),
                "avg_zoning_out_rate": round(sum(zone_rates) / max(1, len(zone_rates)), 4),
                "peak_resonance_rate": round(peak_res, 4),
                "peak_time_sec": peak_sec,
                "peak_time_formatted": format_mmss(peak_sec),
                "hotspot_threshold": self.HOTSPOT_THRESHOLD,
                "buckets": buckets_out,
                "hotspots": hotspots[:3],
            }
