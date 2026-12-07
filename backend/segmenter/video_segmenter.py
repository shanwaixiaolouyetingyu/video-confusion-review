from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.schemas import BehaviorEvent, CVMetricPoint, KnowledgeSegment, SlideChangeCue, SubtitleCue, format_mmss

MOCK_COURSE_PATH = Path(__file__).resolve().parent / "mock_course.json"

TRANSITION_PATTERNS = [
    re.compile(r"^(接下来|下面我们|现在我们|下面来?看|接着我们|然后我们|最后我们)"),
    re.compile(r"(第[一二三四五六七八九十1-9][部分节章个]|Part\s*\d+|Section\s*\d+|[一二三四五六七八九十]+、)", re.IGNORECASE),
    re.compile(r"^(Moving on|Next,?\s+we|Let'?s\s+look\s+at|Now\s+let'?s)", re.IGNORECASE),
]

TECH_TERMS = [
    "卷积", "算子", "核函数", "梯度", "导数", "边缘", "拉普拉斯", "高斯", "滤波",
    "阈值", "双峰", "直方图", "Otsu", "大津法", "形态学", "腐蚀", "膨胀", "开运算", "闭运算",
    "特征", "矩阵", "傅里叶", "变换", "损失函数", "反向传播", "概率", "分布",
    "数据库", "数据模型", "关系代数", "元组", "属性", "主键", "外键", "参照完整性", "SQL",
    "索引", "B+树", "视图", "事务", "ACID", "并发控制", "封锁", "死锁", "范式", "函数依赖",
    "指针", "链表", "二叉树", "红黑树", "动态规划", "时间复杂度", "进程", "线程", "虚拟内存",
]


def clean_course_title(raw_title: Optional[str]) -> str:
    """清洗网页标题，去除平台后缀与噪声前缀标签（例如 '【自用】数据库系统概论学习_哔哩哔哩_bilibili' -> '数据库系统概论学习'）。"""
    if not raw_title:
        return "当前课程"
    t = raw_title.strip()
    t = re.sub(r"(_哔哩哔哩_bilibili|-哔哩哔哩|_bilibili|\s*-\s*YouTube|_中国大学MOOC.*|_学堂在线.*)$", "", t, flags=re.IGNORECASE).strip()
    # 去除开头常见的【自用】【考研】[高清] 等非知识性标签，若去除后为空则保留原主体
    stripped = re.sub(r"^(\s*[【\[（(][^】\]）)]{1,10}[】\]）)]\s*)+", "", t).strip()
    if len(stripped) >= 2:
        t = stripped
    return t[:18] if len(t) > 18 else t


def is_mock_demo_context(
    video_url: Optional[str],
    video_title: Optional[str] = None,
    duration_sec: Optional[float] = None,
) -> bool:
    """仅对内置本地测试页 (/player, example.com) 或无任何标题/时长的纯单元测试请求使用内置 CV 演示章节。"""
    u = (video_url or "").lower()
    if "127.0.0.1" in u or "localhost" in u or "example.com" in u or "test_player" in u:
        return True
    if "演练场" in (video_title or ""):
        return True
    if not video_title and not duration_sec:
        return True
    return False


def build_adaptive_course_segments(
    video_title: Optional[str],
    duration_sec: Optional[float],
) -> List[KnowledgeSegment]:
    """当外部真实网课暂无字幕/目录时，按真实视频总时长动态划分课程区间（绝不套用图像卷积等无关科目名称）。"""
    short_title = clean_course_title(video_title)
    total = duration_sec if duration_sec and duration_sec > 0 else 600.0
    # 按视频时长估算每段跨度，极短视频只保留一段。
    seg_span = float(np.clip(total / 8.0, 60.0, 180.0))
    n_segs = max(2 if total >= 10 else 1, math.ceil(total / seg_span))
    actual_span = total / n_segs

    segs: List[KnowledgeSegment] = []
    for i in range(n_segs):
        s_sec = round(i * actual_span, 2)
        e_sec = total if i == n_segs - 1 else round((i + 1) * actual_span, 2)
        prereq = [f"auto_{i:02d}"] if i > 0 else []
        segs.append(
            KnowledgeSegment(
                id=f"auto_{i + 1:02d}",
                title=f"{short_title} · 片段 {i + 1:02d}",
                start_sec=s_sec,
                end_sec=e_sec,
                prior_difficulty=round(0.48 + 0.04 * min(5, i), 2),
                prereq_ids=prereq,
            )
        )
    return segs


def pinpoint_segments_from_live_signals(
    video_title: Optional[str],
    duration_sec: float,
    events: Sequence[BehaviorEvent],
    cv_points: Sequence[CVMetricPoint],
    base_segments: Sequence[KnowledgeSegment],
) -> List[KnowledgeSegment]:
    """
    针对无字幕外部网课（如 B 站无 CC 字幕视频），根据用户真实的微表情困惑峰值与回拖/暂停时间点，
    以 5 秒分辨率精准锚定疑难发生位置（并自动向前回溯 6 秒留出讲解引入句），彻底消除生硬的固定网格跳跃。
    """
    short_title = clean_course_title(video_title)
    max_sig_t = duration_sec if duration_sec > 0 else max(
        [120.0]
        + [e.video_time for e in events]
        + [p.video_time for p in cv_points]
    )
    bin_sec = 5.0
    n_bins = max(4, int(math.ceil(max_sig_t / bin_sec)))
    scores = np.zeros(n_bins, dtype=np.float32)

    for pt in cv_points:
        if pt.video_time > max_sig_t:
            continue
        if not pt.is_away and pt.s_cv_calibrated >= 0.15:
            b = min(n_bins - 1, max(0, int(pt.video_time // bin_sec)))
            scores[b] = max(scores[b], float(pt.s_cv_calibrated))

    for ev in events:
        if ev.video_time > max_sig_t:
            continue
        if ev.event_type == "rewind" and 5.0 <= abs(ev.delta_sec) <= 45.0:
            target_t = max(0.0, ev.video_time - abs(ev.delta_sec))
            b = min(n_bins - 1, max(0, int(target_t // bin_sec)))
            scores[b] += 0.65
        elif ev.event_type == "pause" and 3.0 <= ev.duration_sec <= 30.0:
            b = min(n_bins - 1, max(0, int(ev.video_time // bin_sec)))
            scores[b] += 0.45
        elif ev.event_type == "speed_drop":
            b = min(n_bins - 1, max(0, int(ev.video_time // bin_sec)))
            scores[b] += 0.50

    if float(np.max(scores)) < 0.40:
        return list(base_segments)

    # 非极大值抑制 (NMS)：挑选间隔至少 40s 的真实困惑峰值点 (>=0.40) 构建精准回看窗口
    order = np.argsort(scores)[::-1]
    chosen_bins: List[int] = []
    for b_idx in order:
        if scores[b_idx] < 0.38:
            break
        if all(abs(int(b_idx) - c) * bin_sec >= 40.0 for c in chosen_bins):
            chosen_bins.append(int(b_idx))
        if len(chosen_bins) >= 5:
            break

    chosen_bins.sort()
    pinpointed: List[KnowledgeSegment] = []
    for idx, b_idx in enumerate(chosen_bins):
        peak_t = b_idx * bin_sec
        # 向前回溯 6 秒，保证跳回后能完整听到困惑发生前的那句关键概念引入
        win_start = round(max(0.0, peak_t - 6.0), 2)
        win_end = min(max_sig_t, win_start + 38.0)
        if pinpointed and win_start < pinpointed[-1].end_sec:
            win_start = pinpointed[-1].end_sec
            win_end = min(max_sig_t, win_start + 32.0)
        if win_end <= win_start + 3.0:
            continue
        pinpointed.append(
            KnowledgeSegment(
                id=f"auto_peak_{idx + 1:02d}",
                title=f"{short_title} · 疑难点 {idx + 1}",
                start_sec=win_start,
                end_sec=win_end,
                prior_difficulty=0.68,
                prereq_ids=[pinpointed[-1].id] if pinpointed else [],
            )
        )

    # 若只捕获到 1 个峰值点，补充一个不重叠的课程基准段以保证 Top-2 正常产出
    if len(pinpointed) == 1:
        p0 = pinpointed[0]
        for bseg in base_segments:
            if bseg.end_sec <= p0.start_sec - 10.0 or bseg.start_sec >= p0.end_sec + 10.0:
                pinpointed.append(bseg)
                break
        if len(pinpointed) == 1:
            alt_start = 0.0 if p0.start_sec > 45.0 else p0.end_sec + 10.0
            if max_sig_t - alt_start < 5.0:
                return pinpointed
            pinpointed.append(
                KnowledgeSegment(
                    id="auto_context_02",
                    title=f"{short_title} · 关联上下文",
                    start_sec=round(max(0.0, alt_start), 2),
                    end_sec=min(max_sig_t, alt_start + 45.0),
                    prior_difficulty=0.52,
                    prereq_ids=[],
                )
            )
    return sorted(pinpointed or base_segments, key=lambda s: s.start_sec)


def load_mock_course() -> List[KnowledgeSegment]:
    """加载内置测试课程知识点时间轴（Spec Stage 2）。"""
    raw = json.loads(MOCK_COURSE_PATH.read_text(encoding="utf-8"))
    return [KnowledgeSegment.model_validate(item) for item in raw]


def compute_grayscale_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """
    计算两幅灰度缩略图的结构相似性指标 SSIM（用于低频 PPT 切页检测）。
    """
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_AREA)

    a = img_a.astype(np.float32)
    b = img_b.astype(np.float32)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = cv2.GaussianBlur(a, (7, 7), 1.5)
    mu_b = cv2.GaussianBlur(b, (7, 7), 1.5)

    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(a * a, (7, 7), 1.5) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(b * b, (7, 7), 1.5) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(a * b, (7, 7), 1.5) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = num / (den + 1e-8)
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def detect_slide_changes_from_video(
    video_path: str,
    sample_interval_sec: float = 2.0,
    ssim_threshold: float = 0.82,
    min_gap_sec: float = 35.0,
) -> List[SlideChangeCue]:
    """低频采样本地课程视频帧，通过 SSIM 骤降检测课件翻页切点。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step_frames = max(1, int(round(fps * sample_interval_sec)))
    prev_thumb: Optional[np.ndarray] = None
    last_cut_sec = -999.0
    changes: List[SlideChangeCue] = []

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step_frames == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                thumb = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                t_sec = frame_idx / fps
                if prev_thumb is not None:
                    ssim_val = compute_grayscale_ssim(prev_thumb, thumb)
                    if ssim_val < ssim_threshold and (t_sec - last_cut_sec) >= min_gap_sec:
                        changes.append(SlideChangeCue(video_time=round(t_sec, 2), ssim_score=round(ssim_val, 4)))
                        last_cut_sec = t_sec
                prev_thumb = thumb
            frame_idx += 1
    finally:
        cap.release()

    return changes


def _char_ngrams(text: str, n: int = 2) -> Counter:
    cleaned = re.sub(r"[\s，。！？、；：“”‘’（）()\[\].,!?;:\-]", "", text.lower())
    if len(cleaned) < n:
        return Counter([cleaned]) if cleaned else Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def _cosine_sim(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    dot = sum(c1[k] * c2[k] for k in common)
    norm1 = math.sqrt(sum(v * v for v in c1.values()))
    norm2 = math.sqrt(sum(v * v for v in c2.values()))
    if norm1 < 1e-8 or norm2 < 1e-8:
        return 0.0
    return dot / (norm1 * norm2)


def _extract_title(text_block: str, fallback_idx: int) -> str:
    """从片段首句或高频技术词中提炼简洁知识点标题。"""
    # 优先匹配已知专业术语组合
    for term in [
        "图像卷积", "卷积核", "边缘检测", "阈值分割", "形态学处理",
        "高斯滤波", "直方图均衡", "傅里叶变换", "特征提取", "反向传播",
    ]:
        if term in text_block:
            return term

    first_clause = re.split(r"[，。！？；,.!?;]", text_block.strip())[0]
    first_clause = re.sub(
        r"^(接下来|下面|现在|接着|然后|最后)?(我们)?(来看一下|来看看|介绍一下|讲解一下|学习一下|讨论一下|进入)?",
        "",
        first_clause,
    ).strip()
    if 2 <= len(first_clause) <= 14:
        return first_clause
    if len(first_clause) > 14:
        return first_clause[:12]
    return f"核心知识点 {fallback_idx:02d}"


def _estimate_prior_difficulty(text_block: str, duration_sec: float) -> float:
    if not text_block.strip() or duration_sec <= 0:
        return 0.55
    term_hits = sum(1 for t in TECH_TERMS if t in text_block)
    chars_per_sec = len(text_block) / max(10.0, duration_sec)
    formula_hits = len(re.findall(r"[=+\-*/^∑∫σμλ×÷]|[a-zA-Z]_[a-zA-Z0-9]", text_block))
    raw = 0.42 + 0.06 * min(5, term_hits) + 0.03 * min(4, formula_hits) + 0.03 * min(3.0, chars_per_sec / 4.0)
    return round(float(np.clip(raw, 0.35, 0.92)), 2)


class VideoSegmenter:
    """
    课程视频知识点时间轴分段器：
      1. 字幕直读与轻量语义切分
      2. 视觉 SSIM 课件切页融合
      3. 句首回溯校准（2–4 秒，防止跳转截断讲解首句）
    """

    def __init__(self) -> None:
        self._cache: Dict[str, List[KnowledgeSegment]] = {}

    def get_or_default(
        self,
        video_url: str,
        video_title: Optional[str] = None,
        duration_sec: Optional[float] = None,
    ) -> List[KnowledgeSegment]:
        if video_url in self._cache and self._cache[video_url]:
            cached = self._cache[video_url]
            # 播放器拿到真实时长后，重新划分之前按估算时长生成的片段。
            if duration_sec and duration_sec > 0 and duration_sec != cached[-1].end_sec:
                if all(s.id.startswith("auto_") for s in cached):
                    segs = build_adaptive_course_segments(video_title, duration_sec)
                    self.cache_segments(video_url, segs)
                    return segs
            return cached
        if is_mock_demo_context(video_url, video_title=video_title, duration_sec=duration_sec):
            return load_mock_course()
        segs = build_adaptive_course_segments(video_title, duration_sec)
        if video_url:
            self.cache_segments(video_url, segs)
        return segs

    def cache_segments(self, video_url: str, segments: List[KnowledgeSegment]) -> None:
        if video_url and segments:
            self._cache[video_url] = segments

    @staticmethod
    def calibrate_sentence_start(
        raw_cut_sec: float,
        subtitles: Optional[Sequence[SubtitleCue]] = None,
        backtrack_sec: float = 3.0,
    ) -> float:
        """
        句首回溯校准（Spec 3.4 & 2）：
          将原始视觉翻页点或语义切点向前回溯 2–4 秒，并优先对齐到最近一条完整字幕句首，
          确保点击推荐卡片执行 `video.currentTime = start_sec` 时完整听到过渡引入句。
        """
        bt = float(np.clip(backtrack_sec, 2.0, 4.0)) if backtrack_sec > 0 else 0.0
        target = max(0.0, raw_cut_sec - bt)

        if not subtitles:
            return round(target, 2)

        # 在 [raw_cut_sec - bt - 2.0, raw_cut_sec + 1.0] 范围内寻找最贴近 target 的句首起点
        candidates = [
            cue.start_sec
            for cue in subtitles
            if max(0.0, raw_cut_sec - bt - 2.5) <= cue.start_sec <= raw_cut_sec + 1.0
        ]
        if candidates:
            best = min(candidates, key=lambda s: abs(s - target))
            return round(max(0.0, best), 2)
        return round(target, 2)

    def parse(
        self,
        subtitles: Optional[Sequence[SubtitleCue]] = None,
        slide_changes: Optional[Sequence[SlideChangeCue]] = None,
        video_path: Optional[str] = None,
        backtrack_sec: float = 3.0,
        duration_sec: Optional[float] = None,
        video_url: Optional[str] = None,
        video_title: Optional[str] = None,
    ) -> List[KnowledgeSegment]:
        """根据字幕和/或视觉切页生成校准后的知识点列表。"""
        detected_slides = list(slide_changes or [])
        if video_path and not detected_slides:
            detected_slides = detect_slide_changes_from_video(video_path)

        cues = sorted(list(subtitles or []), key=lambda c: c.start_sec)

        if not cues and not detected_slides:
            if is_mock_demo_context(video_url, video_title=video_title, duration_sec=duration_sec):
                segs = load_mock_course()
            else:
                segs = build_adaptive_course_segments(video_title, duration_sec)
            if video_url:
                self.cache_segments(video_url, segs)
            return segs

        # 确定总时长
        total_dur = duration_sec or 0.0
        if total_dur <= 0:
            total_dur = max(
                120.0,
                max((c.end_sec for c in cues), default=0.0),
                max((s.video_time + 90.0 for s in detected_slides), default=0.0),
            )

        cut_points: List[float] = [cues[0].start_sec if cues else 0.0]

        # 1. 融合视觉切页点
        for sc in detected_slides:
            if sc.video_time - cut_points[-1] >= 40.0:
                cut_points.append(sc.video_time)

        # 2. 基于字幕过渡词、停顿间隙与局部词汇相似度低谷补充语义切点
        if cues:
            for i in range(1, len(cues)):
                t_curr = cues[i].start_sec
                if any(abs(t_curr - cp) < 35.0 for cp in cut_points):
                    continue

                text_curr = cues[i].text.strip()
                has_transition = any(pat.search(text_curr) for pat in TRANSITION_PATTERNS)
                pause_gap = t_curr - cues[i - 1].end_sec

                prev_text = " ".join(c.text for c in cues[max(0, i - 3) : i])
                next_text = " ".join(c.text for c in cues[i : min(len(cues), i + 3)])
                lex_sim = _cosine_sim(_char_ngrams(prev_text), _char_ngrams(next_text))

                since_last = max(t_curr - cp for cp in cut_points if cp <= t_curr)
                if has_transition or (pause_gap >= 2.5 and since_last >= 45.0) or (lex_sim < 0.12 and since_last >= 75.0):
                    cut_points.append(t_curr)

        cut_points = sorted(set(round(cp, 2) for cp in cut_points if cp < total_dur - 15.0))
        if not cut_points:
            cut_points = [0.0]

        # 若只有一个切点且时长充裕，按中点二分确保至少有 2 个候选知识点用于 Top-2 推荐
        if len(cut_points) == 1 and total_dur >= 60.0:
            mid = round(total_dur * 0.5, 2)
            cut_points.append(mid)

        segments: List[KnowledgeSegment] = []
        prev_ngrams: List[Tuple[str, Counter]] = []

        for idx, raw_start in enumerate(cut_points):
            raw_end = cut_points[idx + 1] if idx + 1 < len(cut_points) else total_dur
            cal_start = (
                raw_start
                if idx == 0
                else self.calibrate_sentence_start(raw_start, cues, backtrack_sec=backtrack_sec)
            )
            if segments and cal_start < segments[-1].start_sec + 5.0:
                cal_start = raw_start

            seg_cues = [c for c in cues if raw_start - 0.5 <= c.start_sec < raw_end]
            block_text = " ".join(c.text for c in seg_cues)
            title = _extract_title(block_text, idx + 1) if block_text else f"课程章节 {idx + 1:02d}"
            prior_diff = _estimate_prior_difficulty(block_text, raw_end - cal_start)

            # 轻量前置依赖推断：若当前段落复现前面段落的核心词，则建立 prereq_ids
            curr_ng = _char_ngrams(block_text)
            prereqs: List[str] = []
            for prev_id, p_ng in prev_ngrams:
                if _cosine_sim(curr_ng, p_ng) >= 0.22:
                    prereqs.append(prev_id)

            seg_id = f"kp_{idx + 1:02d}"
            segments.append(
                KnowledgeSegment(
                    id=seg_id,
                    title=title,
                    start_sec=round(cal_start, 2),
                    end_sec=min(total_dur, max(cal_start + 5.0, raw_end)),
                    prior_difficulty=prior_diff,
                    prereq_ids=prereqs[-1:],
                )
            )
            prev_ngrams.append((seg_id, curr_ng))

        if video_url:
            self.cache_segments(video_url, segments)
        return segments
