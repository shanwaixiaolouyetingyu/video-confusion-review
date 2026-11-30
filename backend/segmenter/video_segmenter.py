from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.schemas import KnowledgeSegment, SlideChangeCue, SubtitleCue

MOCK_COURSE_PATH = Path(__file__).resolve().parent / "mock_course.json"

TRANSITION_PATTERNS = [
    re.compile(r"^(接下来|下面我们|现在我们|下面来?看|接着我们|然后我们|最后我们)"),
    re.compile(r"(第[一二三四五六七八九十1-9][部分节章个]|Part\s*\d+|Section\s*\d+)", re.IGNORECASE),
    re.compile(r"^(Moving on|Next,?\s+we|Let'?s\s+look\s+at|Now\s+let'?s)", re.IGNORECASE),
]

TECH_TERMS = [
    "卷积", "算子", "核函数", "梯度", "导数", "边缘", "拉普拉斯", "高斯", "滤波",
    "阈值", "双峰", "直方图", "Otsu", "大津法", "形态学", "腐蚀", "膨胀", "开运算", "闭运算",
    "特征", "矩阵", "傅里叶", "变换", "损失函数", "反向传播", "概率", "分布",
]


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

    def get_or_default(self, video_url: str) -> List[KnowledgeSegment]:
        if video_url in self._cache and self._cache[video_url]:
            return self._cache[video_url]
        return load_mock_course()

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
    ) -> List[KnowledgeSegment]:
        """根据字幕和/或视觉切页生成校准后的知识点列表。"""
        detected_slides = list(slide_changes or [])
        if video_path and not detected_slides:
            detected_slides = detect_slide_changes_from_video(video_path)

        cues = sorted(list(subtitles or []), key=lambda c: c.start_sec)

        if not cues and not detected_slides:
            segs = load_mock_course()
            if video_url:
                self.cache_segments(video_url, segs)
            return segs

        # 确定总时长
        total_dur = duration_sec or 0.0
        if cues:
            total_dur = max(total_dur, cues[-1].end_sec)
        if detected_slides:
            total_dur = max(total_dur, detected_slides[-1].video_time + 90.0)
        total_dur = max(total_dur, 120.0)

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
                    end_sec=round(max(cal_start + 5.0, raw_end), 2),
                    prior_difficulty=prior_diff,
                    prereq_ids=prereqs[-1:],
                )
            )
            prev_ngrams.append((seg_id, curr_ng))

        if video_url:
            self.cache_segments(video_url, segments)
        return segments
