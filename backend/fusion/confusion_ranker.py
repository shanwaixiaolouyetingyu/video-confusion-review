from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np

from backend.dl_models.ugmu_fusion import OnlinePersonalAdapter
from backend.schemas import (
    BehaviorEvent,
    CVMetricPoint,
    KnowledgeSegment,
    RecommendationItem,
    RecommendResponse,
    SubtitleCue,
    format_mmss,
)
from backend.segmenter.video_segmenter import VideoSegmenter

AblationMode = Literal["auto", "multimodal", "behavior_only", "cv_only"]


@dataclass
class SegmentDiag:
    segment: KnowledgeSegment
    s_cv: float
    s_beh: float
    score: float
    rewind_count: int
    speed_drop_count: int
    short_pause_count: int
    vis_conf: float = 1.0
    gate_alpha: float = 0.5
    has_mouth_or_hand: bool = False
    has_freeze_or_saccade: bool = False


def extract_tab_hidden_intervals(
    events: Sequence[BehaviorEvent],
) -> List[Tuple[float, float]]:
    """
    从播放器交互流中提取切屏 (tab_hidden -> tab_visible) 时间区间（以 video_time 计）。
    切屏期间的所有交互或视觉信号均视为离席噪声，权重置零（Spec 4.2.1）。
    """
    sorted_ev = sorted(events, key=lambda e: (e.timestamp, e.video_time))
    intervals: List[Tuple[float, float]] = []
    hidden_start_vt: float | None = None
    hidden_start_wall: float | None = None

    for ev in sorted_ev:
        if ev.event_type == "tab_hidden":
            if hidden_start_vt is None:
                hidden_start_vt = ev.video_time
                hidden_start_wall = ev.timestamp
            # 若事件本身携带了切屏持续秒数 duration_sec > 0，可直接闭合区间
            if ev.duration_sec > 0:
                intervals.append((ev.video_time, ev.video_time + ev.duration_sec))
                hidden_start_vt = None
                hidden_start_wall = None
        elif ev.event_type == "tab_visible":
            if hidden_start_vt is not None:
                if ev.video_time > hidden_start_vt:
                    # 视频在切屏期间继续播放了，屏蔽期间走过的视频时间区间
                    intervals.append((hidden_start_vt, ev.video_time + 0.5))
                else:
                    # 视频在切屏期间处于暂停状态，绝不能把现实等待秒数加到未来播放时间上
                    intervals.append((hidden_start_vt, hidden_start_vt + 0.5))
                hidden_start_vt = None
                hidden_start_wall = None

    # 若出现未闭合的 tab_hidden（例如切走后未切回），默认屏蔽后续 30s 窗口或直到末尾
    if hidden_start_vt is not None:
        intervals.append((hidden_start_vt, hidden_start_vt + 30.0))

    return intervals


def _in_intervals(t: float, intervals: Sequence[Tuple[float, float]]) -> bool:
    return any(start - 0.05 <= t <= end + 0.05 for start, end in intervals)


def filter_valid_signals(
    events: Sequence[BehaviorEvent],
    cv_points: Sequence[CVMetricPoint],
) -> Tuple[List[BehaviorEvent], List[CVMetricPoint]]:
    """
    执行多模态噪声剔除（Spec 4.2.1）：
      1. tab_hidden 期间的交互事件与 CV 点直接丢弃；
      2. 单次 pause > 30s 的长暂停视为中断离开，直接丢弃；
      3. CV 点标记为 is_away=True 的离席帧直接丢弃。
    """
    hidden_intervals = extract_tab_hidden_intervals(events)

    valid_events: List[BehaviorEvent] = []
    for ev in events:
        if ev.event_type in ("tab_hidden", "tab_visible", "click_rec"):
            continue
        if _in_intervals(ev.video_time, hidden_intervals):
            continue
        if ev.event_type == "pause" and ev.duration_sec > 30.0:
            # 单次超过 30 秒的长暂停直接置零丢弃
            continue
        valid_events.append(ev)

    valid_cv: List[CVMetricPoint] = []
    for pt in cv_points:
        if pt.is_away:
            continue
        if _in_intervals(pt.video_time, hidden_intervals):
            continue
        valid_cv.append(pt)

    return valid_events, valid_cv


def build_5s_sliding_windows(
    max_time_sec: float,
    valid_events: Sequence[BehaviorEvent],
    valid_cv: Sequence[CVMetricPoint],
    window_sec: float = 5.0,
) -> List[Dict[str, float]]:
    """
    按 5 秒滑窗融合 S_cv(t) 与播放器微行为（Spec 1.3 & 4.2），生成细粒度困惑时间轴。
    """
    horizon = max(window_sec, float(max_time_sec))
    n_bins = max(1, int(math.ceil(horizon / window_sec)))
    windows: List[Dict[str, float]] = []

    for b in range(n_bins):
        w_start = b * window_sec
        w_end = w_start + window_sec

        cv_vals = [
            pt.s_cv_calibrated
            for pt in valid_cv
            if w_start <= pt.video_time < w_end
        ]
        s_cv_win = float(np.mean(cv_vals)) if cv_vals else 0.0

        beh_energy = 0.0
        for ev in valid_events:
            if ev.event_type == "rewind" and 5.0 <= abs(ev.delta_sec) <= 45.0:
                rw_target = max(0.0, ev.video_time - abs(ev.delta_sec))
                if not (ev.video_time < w_start or rw_target > w_end):
                    beh_energy += 0.55
            elif w_start <= ev.video_time < w_end:
                if ev.event_type == "speed_drop":
                    beh_energy += 0.45
                elif ev.event_type == "pause" and 3.0 <= ev.duration_sec <= 25.0:
                    beh_energy += 0.35

        s_beh_win = float(1.0 - math.exp(-beh_energy))
        windows.append(
            {
                "start_sec": round(w_start, 1),
                "end_sec": round(w_end, 1),
                "s_cv": round(s_cv_win, 4),
                "s_beh": round(s_beh_win, 4),
                "s_fused": round(0.55 * s_cv_win + 0.45 * s_beh_win, 4),
            }
        )
    return windows


class ConfusionRanker:
    """
    5 秒滑窗多模态困惑聚合、视觉置信度动态门控、在线反馈微调与 MMR Top-2 重排器
    """

    def __init__(self, window_sec: float = 5.0) -> None:
        self.window_sec = window_sec

    @staticmethod
    def _score_segment_cv(
        seg: KnowledgeSegment,
        valid_cv: Sequence[CVMetricPoint],
    ) -> Tuple[float, float, bool, bool]:
        """计算区间内有效视觉困惑分、平均观测质量置信度及辅助线索。"""
        seg_pts = [pt for pt in valid_cv if seg.start_sec <= pt.video_time <= seg.end_sec]
        if not seg_pts:
            return 0.0, 0.0, False, False

        arr = np.sort(np.array([pt.s_cv_calibrated for pt in seg_pts], dtype=np.float32))
        mean_val = float(np.mean(arr))
        if len(arr) >= 5:
            # 取 P75–P95 稳健上分位均值，削弱短暂 1–2 帧噪声毛刺对推荐的劫持
            lo = int(math.floor(len(arr) * 0.75))
            hi = max(lo + 1, int(math.ceil(len(arr) * 0.95)))
            robust_peak = float(np.mean(arr[lo:hi]))
        else:
            k_top = max(1, int(math.ceil(len(arr) * 0.20)))
            robust_peak = float(np.mean(arr[-k_top:]))
        s_cv = float(np.clip(0.60 * mean_val + 0.40 * robust_peak, 0.0, 1.0))

        vis_conf = float(np.mean([pt.vis_confidence for pt in seg_pts]))
        has_mh = any((p.mouth_press_score > 0.45 or p.hand_on_face_score > 0.45) for p in seg_pts)
        has_fs = any((p.cognitive_freeze_score > 0.55 or p.regressive_saccade_score > 0.45) for p in seg_pts)
        return s_cv, vis_conf, has_mh, has_fs

    @staticmethod
    def _score_segment_behavior(
        seg: KnowledgeSegment,
        valid_events: Sequence[BehaviorEvent],
    ) -> Tuple[float, int, int, int]:
        """
        对局部回拖 (5–45s)、倍速骤降、高密度短暂停 (3–25s) 加权归一化（Spec 4.2.2）。
        返回: (s_beh, rewind_cnt, speed_drop_cnt, short_pause_cnt)
        """
        raw_points = 0.0
        rewind_cnt = 0
        speed_drop_cnt = 0
        short_pause_cnt = 0

        for ev in valid_events:
            if ev.event_type == "rewind":
                span = abs(ev.delta_sec)
                if 5.0 <= span <= 45.0:
                    target_t = max(0.0, ev.video_time - span)
                    # 回拖区间与知识点重叠（覆盖学习者刚听完回拉重听的情形）
                    overlap_start = max(seg.start_sec, min(target_t, ev.video_time))
                    overlap_end = min(seg.end_sec, max(target_t, ev.video_time))
                    in_point = seg.start_sec <= ev.video_time <= seg.end_sec or seg.start_sec <= target_t <= seg.end_sec
                    if overlap_end > overlap_start or in_point:
                        rewind_cnt += 1
                        raw_points += 0.65 + 0.30 * min(1.0, span / 30.0)

            elif ev.event_type == "speed_drop":
                if seg.start_sec <= ev.video_time <= seg.end_sec:
                    speed_drop_cnt += 1
                    drop_mag = max(0.15, 1.0 - ev.playback_rate) if ev.playback_rate < 1.0 else max(0.15, abs(ev.delta_sec))
                    raw_points += 0.45 + 0.45 * min(1.0, drop_mag / 0.50)

            elif ev.event_type == "pause":
                if 3.0 <= ev.duration_sec <= 25.0 and seg.start_sec <= ev.video_time <= seg.end_sec:
                    short_pause_cnt += 1
                    raw_points += 0.36 + 0.24 * min(1.0, ev.duration_sec / 15.0)

        # 高密度短暂停额外协同增益
        if short_pause_cnt >= 2:
            raw_points += 0.22 * (short_pause_cnt - 1)

        s_beh = float(1.0 - math.exp(-0.92 * raw_points)) if raw_points > 0 else 0.0
        return float(np.clip(s_beh, 0.0, 1.0)), rewind_cnt, speed_drop_cnt, short_pause_cnt

    def _window_cooccurrence_bonus(
        self,
        seg: KnowledgeSegment,
        valid_events: Sequence[BehaviorEvent],
        valid_cv: Sequence[CVMetricPoint],
    ) -> float:
        """
        5 秒滑窗级跨模态共现协同增益：
          只有当视觉困惑信号与播放器回拖/降速/短暂停落在同一 5s（或相邻 ±5s）窗口内时，
          才给予共现协同增益（上限 +0.10），区分“真实卡壳共振”与“段首皱眉+段尾回拖的巧合”。
        """
        if not valid_events or not valid_cv:
            return 0.0
        span = max(self.window_sec, seg.end_sec - seg.start_sec)
        n_bins = max(1, int(math.ceil(span / self.window_sec)))
        cv_bins = [0.0] * n_bins
        beh_bins = [0.0] * n_bins

        for b in range(n_bins):
            w_start = seg.start_sec + b * self.window_sec
            w_end = min(seg.end_sec, w_start + self.window_sec)
            vals = [pt.s_cv_calibrated for pt in valid_cv if w_start <= pt.video_time <= w_end]
            if vals:
                cv_bins[b] = float(np.mean(vals))
            energy = 0.0
            for ev in valid_events:
                if ev.event_type == "rewind" and 5.0 <= abs(ev.delta_sec) <= 45.0:
                    rw_t = max(0.0, ev.video_time - abs(ev.delta_sec))
                    if not (ev.video_time < w_start or rw_t > w_end):
                        energy += 0.55
                elif w_start <= ev.video_time <= w_end:
                    if ev.event_type == "speed_drop":
                        energy += 0.45
                    elif ev.event_type == "pause" and 3.0 <= ev.duration_sec <= 25.0:
                        energy += 0.35
            if energy > 0.0:
                beh_bins[b] = float(1.0 - math.exp(-energy))

        best_sync = 0.0
        for b in range(n_bins):
            if beh_bins[b] < 0.25:
                continue
            local_cv = max(cv_bins[max(0, b - 1) : min(n_bins, b + 2)])
            if local_cv >= 0.35:
                best_sync = max(best_sync, math.sqrt(local_cv * beh_bins[b]))
        return round(min(0.10, 0.14 * best_sync), 4)

    def feedback_features(
        self, segment: KnowledgeSegment, events: Sequence[BehaviorEvent], cv_points: Sequence[CVMetricPoint]
    ) -> Tuple[np.ndarray, float]:
        """与排序共用信号过滤和片段聚合，点击本身不计入行为分；同时返回视觉观测置信度。"""
        valid_events, valid_cv = filter_valid_signals(events, cv_points)
        s_cv, vis_conf, _, _ = self._score_segment_cv(segment, valid_cv)
        s_beh = self._score_segment_behavior(segment, valid_events)[0]
        return np.array([s_cv, s_beh, segment.prior_difficulty], dtype=np.float64), vis_conf

    @staticmethod
    def _build_reason(
        diag: SegmentDiag,
        mode: str,
        linked_with_top1: bool = False,
    ) -> str:
        parts: List[str] = []
        if mode != "behavior_only" and diag.s_cv >= 0.38:
            cues_desc: List[str] = []
            if diag.s_cv >= 0.68:
                cues_desc.append("眉口微应变脉冲密集")
            if diag.has_mouth_or_hand:
                cues_desc.append("抿嘴/托腮思考")
            if diag.has_freeze_or_saccade:
                cues_desc.append("定格或视线回移")
            parts.append("、".join(cues_desc[:2]) if cues_desc else "检测到持续困惑微表情")

        if mode != "cv_only":
            beh_tags: List[str] = []
            if diag.rewind_count > 0:
                beh_tags.append(f"{diag.rewind_count}次局部回拖")
            if diag.speed_drop_count > 0:
                beh_tags.append("降速细看")
            if diag.short_pause_count > 0:
                beh_tags.append("短暂停驻思考")
            if beh_tags:
                parts.append("与".join(beh_tags[:2]))

        if parts:
            base = "、".join(parts) + "集中出现"
            if linked_with_top1:
                return f"{base}（关联前置概念）"
            return base

        if linked_with_top1:
            return "与高困惑片段存在前置依赖关联，建议联动复习"

        if mode == "cold_start_prior" or (diag.s_cv < 0.15 and diag.s_beh < 0.05):
            return f"本节高难核心概念（先验难度 {diag.segment.prior_difficulty:.2f}）"

        return "综合注意力波动较高，建议快速巩固"

    @staticmethod
    def refine_cut_point(
        seg: KnowledgeSegment,
        mode: str,
        valid_events: Sequence[BehaviorEvent],
        valid_cv: Sequence[CVMetricPoint],
        subtitles: Sequence[SubtitleCue] = (),
        window_sec: float = 5.0,
        backtrack_sec: float = 3.0,
    ) -> float:
        """
        生产与评估共用的知识点内部回看切点定位（含 2–4 秒句首回溯校准）：
          - behavior_only: 依据段内首次有效行为窗定位，无行为回退段首；
          - cv_only: 依据段内首次有效视觉困惑窗定位，无信号回退段首；
          - multimodal / auto: 融合 5s 窗视觉与行为信号起点并回溯至句首。
        """
        windows = build_5s_sliding_windows(seg.end_sec, valid_events, valid_cv, window_sec=window_sec)
        seg_wins = [w for w in windows if seg.start_sec <= w["start_sec"] < seg.end_sec]

        raw_onset = seg.start_sec
        if mode == "behavior_only":
            beh_wins = [w for w in seg_wins if w["s_beh"] >= 0.25]
            if beh_wins:
                raw_onset = beh_wins[0]["start_sec"]
        elif mode == "cv_only":
            cv_wins = [w for w in seg_wins if w["s_cv"] >= 0.35]
            if cv_wins:
                raw_onset = cv_wins[0]["start_sec"]
        else:
            mm_wins = [w for w in seg_wins if (w["s_fused"] >= 0.22 or w["s_cv"] >= 0.40 or w["s_beh"] >= 0.30)]
            if mm_wins:
                raw_onset = mm_wins[0]["start_sec"]

        if subtitles:
            return VideoSegmenter.calibrate_sentence_start(raw_onset, subtitles, backtrack_sec=backtrack_sec)
        return max(seg.start_sec, round(raw_onset - backtrack_sec, 2))

    def rank(
        self,
        session_id: str,
        segments: Sequence[KnowledgeSegment],
        events: Sequence[BehaviorEvent],
        cv_points: Sequence[CVMetricPoint],
        ablation_mode: AblationMode = "auto",
        adapter: OnlinePersonalAdapter | None = None,
        subtitles: Sequence[SubtitleCue] = (),
        refine_jump: bool = False,
    ) -> RecommendResponse:
        if not segments:
            return RecommendResponse(session_id=session_id, mode="empty", recommendations=[])

        valid_events, valid_cv = filter_valid_signals(events, cv_points)

        adapter = adapter or OnlinePersonalAdapter()
        raw_diags = []
        for seg in segments:
            s_cv, vis_conf, has_mh, has_fs = self._score_segment_cv(seg, valid_cv)
            s_beh, rw_c, sd_c, sp_c = self._score_segment_behavior(seg, valid_events)
            raw_diags.append((seg, s_cv, s_beh, rw_c, sd_c, sp_c, vis_conf, has_mh, has_fs))

        max_cv = max((d[1] for d in raw_diags), default=0.0)
        max_beh = max((d[2] for d in raw_diags), default=0.0)
        has_cv = len(valid_cv) > 0

        if ablation_mode == "behavior_only":
            resolved_mode = "behavior_only"
        elif ablation_mode == "cv_only":
            resolved_mode = "cv_only"
        elif ablation_mode == "multimodal":
            resolved_mode = "multimodal"
        else:
            if max_beh < 1e-4 and not has_cv:
                resolved_mode = "cold_start_prior"
            elif not has_cv:
                resolved_mode = "behavior_only"
            else:
                resolved_mode = "multimodal"

        diags: List[SegmentDiag] = []
        for seg, s_cv, s_beh, rw_c, sd_c, sp_c, vis_conf, has_mh, has_fs in raw_diags:
            prior = seg.prior_difficulty
            gate_alpha = 0.50
            if resolved_mode == "cold_start_prior":
                score = 0.88 * prior + 0.12 * s_cv
            elif resolved_mode == "behavior_only":
                if ablation_mode == "auto":
                    # 无摄像头时只在行为和先验之间归一化，保留显式消融模式的固定系数。
                    _, w_beh, w_prior = adapter.weights
                    score = (w_beh * s_beh + w_prior * prior) / (w_beh + w_prior) + adapter.bias
                else:
                    score = prior if max_beh < 1e-4 else (0.80 * s_beh + 0.20 * prior)
                s_cv = 0.0 if ablation_mode == "behavior_only" else s_cv
                gate_alpha = 0.0
            elif resolved_mode == "cv_only":
                score = prior if max_cv < 1e-4 else (0.82 * s_cv + 0.18 * prior)
                s_beh = 0.0
                gate_alpha = 1.0
            else:
                if max_cv < 1e-4 and max_beh < 1e-4:
                    score = prior
                else:
                    score, gate_alpha = adapter.score(
                        s_cv=s_cv,
                        s_beh=s_beh,
                        prior_diff=prior,
                        vis_confidence=vis_conf if has_cv else 0.0,
                    )
                    score = float(
                        np.clip(score + self._window_cooccurrence_bonus(seg, valid_events, valid_cv), 0.0, 1.0)
                    )

            diags.append(
                SegmentDiag(
                    segment=seg,
                    s_cv=round(float(np.clip(s_cv, 0.0, 1.0)), 4),
                    s_beh=round(float(np.clip(s_beh, 0.0, 1.0)), 4),
                    score=round(float(np.clip(score, 0.0, 1.0)), 4),
                    rewind_count=rw_c,
                    speed_drop_count=sd_c,
                    short_pause_count=sp_c,
                    vis_conf=round(vis_conf, 4),
                    gate_alpha=gate_alpha,
                    has_mouth_or_hand=has_mh,
                    has_freeze_or_saccade=has_fs,
                )
            )

        # MMR 多样性 Top-2 重排（Spec 4.2.3）
        diags_sorted = sorted(diags, key=lambda d: (d.score, d.segment.prior_difficulty), reverse=True)
        k1 = diags_sorted[0]

        if len(diags_sorted) == 1:
            selected = [(k1, False)]
        else:
            best_k2: SegmentDiag | None = None
            best_mmr = -1e9
            best_linked = False

            for cand in diags_sorted[1:]:
                if cand.segment.id == k1.segment.id:
                    continue
                is_prereq = (
                    cand.segment.id in k1.segment.prereq_ids
                    or k1.segment.id in cand.segment.prereq_ids
                )
                time_gap = max(
                    0.0,
                    cand.segment.start_sec - k1.segment.end_sec,
                    k1.segment.start_sec - cand.segment.end_sec,
                )
                is_immediately_adjacent = time_gap < 10.0

                # MMR 目标：兼顾高困惑得分 + 前置知识联动奖励 - 无依赖紧邻片段的冗余惩罚
                prereq_bonus = 0.07 if is_prereq else 0.0
                adj_penalty = 0.06 if (is_immediately_adjacent and not is_prereq) else 0.0
                mmr_val = 0.82 * cand.score + prereq_bonus - adj_penalty

                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_k2 = cand
                    best_linked = is_prereq

            selected = [(k1, False)]
            if best_k2 is not None:
                selected.append((best_k2, best_linked))

        items: List[RecommendationItem] = []
        for diag, linked in selected[:2]:
            seg = diag.segment
            jump_sec = (
                self.refine_cut_point(
                    seg,
                    mode=resolved_mode,
                    valid_events=valid_events,
                    valid_cv=valid_cv,
                    subtitles=subtitles,
                    window_sec=self.window_sec,
                )
                if refine_jump
                else seg.start_sec
            )
            items.append(
                RecommendationItem(
                    segment_id=seg.id,
                    title=seg.title,
                    start_sec=jump_sec,
                    end_sec=seg.end_sec,
                    formatted_time=format_mmss(jump_sec),
                    score=diag.score,
                    s_cv=diag.s_cv,
                    s_beh=diag.s_beh,
                    prior_difficulty=seg.prior_difficulty,
                    reason=self._build_reason(diag, resolved_mode, linked_with_top1=linked),
                    gate_alpha=diag.gate_alpha,
                )
            )

        return RecommendResponse(
            session_id=session_id,
            mode=resolved_mode,
            recommendations=items,
        )
