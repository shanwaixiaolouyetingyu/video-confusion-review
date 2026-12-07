from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.fusion.confusion_ranker import ConfusionRanker, filter_valid_signals
from backend.main import app
from backend.schemas import BehaviorEvent, CVMetricPoint, SubtitleCue
from backend.segmenter.video_segmenter import VideoSegmenter, compute_grayscale_ssim, load_mock_course

client = TestClient(app)


def test_mock_course_contains_spec_chapters():
    """验证内置测试课程包含规范要求的 4 个标准知识点及精确起始秒数。"""
    segs = load_mock_course()
    assert len(segs) == 4
    expected = [
        ("kp_01", "图像卷积", 138.0),    # 02:18
        ("kp_02", "边缘检测", 245.0),    # 04:05
        ("kp_03", "阈值分割", 402.0),    # 06:42
        ("kp_04", "形态学处理", 555.0),  # 09:15
    ]
    for seg, (eid, etitle, estart) in zip(segs, expected):
        assert seg.id == eid
        assert seg.title == etitle
        assert seg.start_sec == estart


def test_noise_filtering_tab_hidden_long_pause_and_away():
    """验证切屏期间事件、单次 >30s 长暂停以及 is_away=True 视觉帧被严格剔除。"""
    events = [
        # 有效短暂停 (8.5s) 与局部回拖 (-18s) -> 应保留
        BehaviorEvent(
            session_id="s1",
            video_url="https://example.com/cv",
            event_type="pause",
            video_time=160.0,
            duration_sec=8.5,
            timestamp=1000.0,
        ),
        BehaviorEvent(
            session_id="s1",
            video_url="https://example.com/cv",
            event_type="rewind",
            video_time=175.0,
            delta_sec=-18.0,
            timestamp=1010.0,
        ),
        # >30s 超长暂停 (45s) -> 应被过滤
        BehaviorEvent(
            session_id="s1",
            video_url="https://example.com/cv",
            event_type="pause",
            video_time=280.0,
            duration_sec=45.0,
            timestamp=1050.0,
        ),
        # 切屏区间 [410s, 450s] 内的回拖与降速 -> 应被全部过滤
        BehaviorEvent(
            session_id="s1",
            video_url="https://example.com/cv",
            event_type="tab_hidden",
            video_time=410.0,
            timestamp=1100.0,
        ),
        BehaviorEvent(
            session_id="s1",
            video_url="https://example.com/cv",
            event_type="rewind",
            video_time=430.0,
            delta_sec=-15.0,
            timestamp=1115.0,
        ),
        BehaviorEvent(
            session_id="s1",
            video_url="https://example.com/cv",
            event_type="tab_visible",
            video_time=450.0,
            timestamp=1140.0,
        ),
    ]

    cv_points = [
        # 有效专注困惑点 -> 保留
        CVMetricPoint(
            video_time=168.0,
            flow_micro_score=0.72,
            au_confusion_score=0.78,
            yaw=3.0,
            pitch=-2.0,
            roll=12.0,
            is_away=False,
            s_cv_calibrated=0.76,
        ),
        # 偏头/低头离席帧 (is_away=True) -> 过滤
        CVMetricPoint(
            video_time=290.0,
            flow_micro_score=0.80,
            au_confusion_score=0.85,
            yaw=38.0,
            pitch=-28.0,
            roll=2.0,
            is_away=True,
            s_cv_calibrated=0.0,
        ),
        # 切屏期间的 CV 点 (425s in [410, 450]) -> 过滤
        CVMetricPoint(
            video_time=425.0,
            flow_micro_score=0.90,
            au_confusion_score=0.90,
            yaw=0.0,
            pitch=0.0,
            roll=0.0,
            is_away=False,
            s_cv_calibrated=0.88,
        ),
    ]

    valid_ev, valid_cv = filter_valid_signals(events, cv_points)
    assert len(valid_ev) == 2
    assert all(ev.video_time in (160.0, 175.0) for ev in valid_ev)
    assert len(valid_cv) == 1
    assert valid_cv[0].video_time == 168.0


def test_api_multimodal_recommend_returns_exact_two_distinct_segments():
    """验证模拟困惑信号后 POST /api/recommend 返回恰好 2 条不重复的高困惑知识点。"""
    sid = "sess_unit_multimodal"
    r_start = client.post(
        "/api/session/start",
        json={"session_id": sid, "video_url": "https://bilibili.com/video/cv101"},
    )
    assert r_start.status_code == 200
    assert len(r_start.json()["segments"]) == 4

    # 在 kp_01 (图像卷积 138~245s) 与 kp_03 (阈值分割 402~555s) 注入高困惑行为与微表情
    # 同时在 kp_02 (边缘检测 245~402s) 注入切屏与 >30s 无效暂停噪声，验证抗噪性
    events = [
        {
            "session_id": sid,
            "video_url": "https://bilibili.com/video/cv101",
            "event_type": "rewind",
            "video_time": 182.0,
            "delta_sec": -20.0,
            "playback_rate": 1.0,
            "duration_sec": 0.0,
            "timestamp": 2000.0,
        },
        {
            "session_id": sid,
            "video_url": "https://bilibili.com/video/cv101",
            "event_type": "speed_drop",
            "video_time": 195.0,
            "delta_sec": -0.25,
            "playback_rate": 0.75,
            "duration_sec": 0.0,
            "timestamp": 2015.0,
        },
        # kp_02 无效长暂停噪声 (>30s)
        {
            "session_id": sid,
            "video_url": "https://bilibili.com/video/cv101",
            "event_type": "pause",
            "video_time": 300.0,
            "delta_sec": 0.0,
            "playback_rate": 1.0,
            "duration_sec": 52.0,
            "timestamp": 2100.0,
        },
        # kp_03 有效回拖与短暂停
        {
            "session_id": sid,
            "video_url": "https://bilibili.com/video/cv101",
            "event_type": "rewind",
            "video_time": 455.0,
            "delta_sec": -16.0,
            "playback_rate": 1.0,
            "duration_sec": 0.0,
            "timestamp": 2250.0,
        },
        {
            "session_id": sid,
            "video_url": "https://bilibili.com/video/cv101",
            "event_type": "pause",
            "video_time": 470.0,
            "delta_sec": 0.0,
            "playback_rate": 1.0,
            "duration_sec": 9.0,
            "timestamp": 2270.0,
        },
    ]
    r_ev = client.post("/api/events", json={"session_id": sid, "events": events})
    assert r_ev.status_code == 200
    assert r_ev.json()["accepted"] == 5

    cv_pts = [
        {
            "video_time": t,
            "flow_micro_score": 0.78,
            "au_confusion_score": 0.82,
            "yaw": 2.1,
            "pitch": -3.0,
            "roll": 11.5,
            "is_away": False,
            "s_cv_calibrated": 0.80,
        }
        for t in (165.0, 172.0, 185.0, 442.0, 450.0, 462.0)
    ] + [
        {
            "video_time": t,
            "flow_micro_score": 0.05,
            "au_confusion_score": 0.06,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "is_away": False,
            "s_cv_calibrated": 0.05,
        }
        for t in (280.0, 320.0, 600.0, 640.0)
    ]
    r_cv = client.post(f"/api/cv/points?session_id={sid}", json=cv_pts)
    assert r_cv.status_code == 200

    r_rec = client.post("/api/recommend", json={"session_id": sid})
    assert r_rec.status_code == 200
    data = r_rec.json()
    assert data["mode"] == "multimodal"
    recs = data["recommendations"]
    assert len(recs) == 2
    assert recs[0]["segment_id"] != recs[1]["segment_id"]
    rec_ids = {recs[0]["segment_id"], recs[1]["segment_id"]}
    assert rec_ids == {"kp_01", "kp_03"}
    assert recs[0]["formatted_time"] in ("02:18", "06:42")
    assert all(len(item["reason"]) > 4 for item in recs)


def test_cold_start_zero_interaction_returns_two_reasonable_candidates():
    """验证零交互且未开摄像头（或视觉平淡）冷启动时，仍稳定返回 2 条不重复合理候选。"""
    sid = "sess_cold_start_01"
    client.post("/api/session/start", json={"session_id": sid, "video_url": "https://mooc.org/lesson2"})

    r_rec = client.post("/api/recommend", json={"session_id": sid})
    assert r_rec.status_code == 200
    data = r_rec.json()
    assert data["mode"] == "cold_start_prior"
    recs = data["recommendations"]
    assert len(recs) == 2
    assert recs[0]["segment_id"] != recs[1]["segment_id"]
    # kp_01 (prior 0.82) 最高，应当作为第一条先验推荐
    assert recs[0]["segment_id"] == "kp_01"
    assert recs[0]["start_sec"] == 138.0


def test_segmenter_subtitle_parsing_and_sentence_backtrack():
    """验证字幕语义切分、2–4 秒句首回溯校准及 SSIM 课件切页计算。"""
    cues = [
        SubtitleCue(start_sec=0.0, end_sec=25.0, text="欢迎来到计算机视觉基础课程，我们先回顾像素矩阵表示。"),
        SubtitleCue(start_sec=26.0, end_sec=58.0, text="图像在计算机中是一个二维离散强度函数。"),
        SubtitleCue(start_sec=61.5, end_sec=64.0, text="接下来我们正式讲解图像卷积算子的数学定义与滑动求和。"),
        SubtitleCue(start_sec=64.5, end_sec=125.0, text="卷积核在图像上逐像素滑动，计算局部加权内积得到特征响应。"),
        SubtitleCue(start_sec=128.0, end_sec=131.0, text="下面我们进入第二部分阈值分割与大津法双峰直方图。"),
        SubtitleCue(start_sec=131.5, end_sec=195.0, text="当灰度直方图呈现双峰分布时，Otsu 算法最大化类间方差。"),
    ]
    seg_engine = VideoSegmenter()
    # 验证句首回溯校准：若视觉切页发生在 64.5s，回溯 3s 应对齐到 61.5s 的过渡引入句首
    cal = seg_engine.calibrate_sentence_start(64.5, cues, backtrack_sec=3.0)
    assert cal == 61.5

    r_parse = client.post(
        "/api/segments/parse",
        json={
            "subtitles": [c.model_dump() for c in cues],
            "backtrack_sec": 3.0,
            "duration_sec": 200.0,
            "video_url": "https://example.com/custom_sub",
        },
    )
    assert r_parse.status_code == 200
    parsed = r_parse.json()
    assert len(parsed) >= 2
    titles = " ".join(s["title"] for s in parsed)
    assert "图像卷积" in titles or "阈值分割" in titles

    # 验证 SSIM：相同课件接近 1.0，翻页后显著下降
    slide_a = np.full((90, 160), 220, dtype=np.uint8)
    slide_a[20:40, 30:130] = 30
    slide_b = np.full((90, 160), 40, dtype=np.uint8)
    slide_b[50:80, 10:80] = 240
    assert compute_grayscale_ssim(slide_a, slide_a.copy()) > 0.99
    assert compute_grayscale_ssim(slide_a, slide_b) < 0.50


def test_mmr_prereq_awareness_and_click_feedback():
    """验证 MMR 对前置依赖知识点的协同加分，以及 click_rec 隐式反馈记录。"""
    segs = load_mock_course()
    ranker = ConfusionRanker()
    # kp_04 (形态学处理, prereq=["kp_03"]) 得分最高，kp_02 与 kp_03 分数接近时优先推荐前置 kp_03
    cv_pts = [
        CVMetricPoint(
            video_time=580.0, flow_micro_score=0.9, au_confusion_score=0.9,
            yaw=0, pitch=0, roll=0, is_away=False, s_cv_calibrated=0.92,
        ),
        CVMetricPoint(
            video_time=300.0, flow_micro_score=0.52, au_confusion_score=0.52,
            yaw=0, pitch=0, roll=0, is_away=False, s_cv_calibrated=0.52,
        ),
        CVMetricPoint(
            video_time=440.0, flow_micro_score=0.52, au_confusion_score=0.52,
            yaw=0, pitch=0, roll=0, is_away=False, s_cv_calibrated=0.52,
        ),
    ]
    res = ranker.rank("sess_mmr", segs, [], cv_pts)
    assert len(res.recommendations) == 2
    assert res.recommendations[0].segment_id == "kp_04"
    assert res.recommendations[1].segment_id == "kp_03"

    # 上报 click_rec 回看点击反馈
    r_fb = client.post(
        "/api/events",
        json=[
            {
                "session_id": "sess_mmr",
                "video_url": "https://example.com/lesson1",
                "event_type": "click_rec",
                "video_time": 402.0,
                "delta_sec": 0.0,
                "playback_rate": 1.0,
                "duration_sec": 0.0,
                "timestamp": 3000.0,
            }
        ],
    )
    assert r_fb.status_code == 200
    tl = client.get("/api/session/sess_mmr/timeline").json()
    assert tl["feedback_clicks"] == 1


def test_ablation_eval_multimodal_outperforms_single_modality():
    """验证消融实验脚本可正常评估三组指标，且多模态融合在 Hit@1/Hit@2 与切点 MAE 上优于单模态。"""
    from backend.eval.ablation_eval import evaluate_dataset

    rows = {r["mode"]: r for r in evaluate_dataset()}
    assert set(rows.keys()) == {"behavior_only", "cv_only", "multimodal"}
    mm = rows["multimodal"]
    beh = rows["behavior_only"]
    cv_only = rows["cv_only"]

    assert mm["hit_at_1"] >= beh["hit_at_1"]
    assert mm["hit_at_1"] >= cv_only["hit_at_1"]
    assert mm["hit_at_2"] >= beh["hit_at_2"]
    assert mm["mae_sec"] <= beh["mae_sec"]
    assert mm["mae_sec"] <= cv_only["mae_sec"]


def test_v2_antiglare_gaze_and_42m_deep_model_forward():
    """验证 V2 镜片去反光、3D 视线标定、7 分区节点特征以及 ~42M 双流四态对比解耦网络前向/反向传播。"""
    import cv2
    import torch
    from backend.cv_engine.gaze_and_screen import GazeScreenMapper, PupilLuminanceDeconfounder, SlideLayoutDetector
    from backend.cv_engine.signal_enhancer import compute_optical_strain_rgb, remove_specular_glare_and_clahe
    from backend.dl_models.confusion_net import (
        LightweightConfusionStudentNet,
        TwoStreamConfusionTeacherNet,
        count_parameters,
    )
    from backend.dl_models.losses import OrdinalFocalLoss, SupervisedContrastiveLoss

    # 1. 验证镜片白光反光掩码修复
    synth_eye = np.full((64, 128, 3), 120, dtype=np.uint8)
    synth_eye[18:36, 40:72] = 250  # 模拟屏幕刺眼白光反射斑
    clean = remove_specular_glare_and_clahe(synth_eye)
    assert clean.glare_ratio > 0.05
    strain_rgb, _ = compute_optical_strain_rgb(clean.cleaned_gray, clean.cleaned_gray, out_size=(224, 224))
    assert strain_rgb.shape == (224, 224, 3)

    # 2. 验证 5 点屏幕视线单应标定与课件公式框检测
    mapper = GazeScreenMapper()
    targets = [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)]
    vecs = [np.array([(tx - 0.5) * -0.4, (ty - 0.5) * 0.4, 0.0, 0.0, 1.0]) for tx, ty in targets]
    assert mapper.calibrate_5_points(vecs, targets)

    slide = np.full((360, 640, 3), 245, dtype=np.uint8)
    cv2.putText(slide, "H_out = floor((H + 2P - K)/S) + 1", (80, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    boxes, density = SlideLayoutDetector().detect_layout(slide)
    assert len(boxes) >= 1 and density > 0.1

    # 3. 验证 ~42M Teacher 网络参数规模与 Grad-CAM / 损失计算
    teacher = TwoStreamConfusionTeacherNet(pretrained_backbone=False)
    _, m_params = count_parameters(teacher)
    assert 38.0 <= m_params <= 48.0, f"Expected ~42M params, got {m_params}M"

    teacher.enable_gradcam_hooks()
    x_img = torch.rand(2, 4, 3, 224, 224)
    x_node = torch.randn(2, 4, 7, 16)
    out = teacher(x_img, x_node)
    loss = OrdinalFocalLoss()(out["ordinal_logits"], torch.tensor([2, 0])) + SupervisedContrastiveLoss()(
        out["supcon_emb"], torch.tensor([0, 1])
    )
    loss.backward()
    cam = teacher.compute_gradcam_heatmap()
    assert cam is not None and cam.shape == (8, 7, 7)
    assert out["zone_importance"].shape == (2, 7)

    student = LightweightConfusionStudentNet(pretrained_backbone=False)
    _, stu_m = count_parameters(student)
    assert stu_m < 8.0


def test_external_bilibili_database_course_pinpoints_real_confusion_peaks():
    """验证观看外部 B 站《数据库系统概论学习》(32:25) 时，绝不串出内置 CV 演示标题，且精准定位真实困惑秒数。"""
    sid = "sess_bili_db_1945"
    bili_url = "https://www.bilibili.com/video/BV1db411x7x"
    raw_title = "【自用】数据库系统概论学习_哔哩哔哩_bilibili"

    r1 = client.post(
        "/api/session/start",
        json={
            "session_id": sid,
            "video_url": bili_url,
            "video_title": raw_title,
            "duration_sec": 1945.0,
        },
    )
    assert r1.status_code == 200
    segs = r1.json()["segments"]
    assert all("图像卷积" not in s["title"] and "边缘检测" not in s["title"] for s in segs)
    assert all("数据库系统概论学习" in s["title"] for s in segs)

    # 模拟用户在 04:10 (250s) 和 18:30 (1110s) 出现微表情困惑与回拖
    client.post(
        f"/api/cv/points?session_id={sid}",
        json=[
            {
                "video_time": 250.0,
                "flow_micro_score": 0.78,
                "au_confusion_score": 0.81,
                "yaw": 1.0,
                "pitch": -2.0,
                "roll": 10.0,
                "is_away": False,
                "s_cv_calibrated": 0.82,
            },
            {
                "video_time": 1110.0,
                "flow_micro_score": 0.74,
                "au_confusion_score": 0.76,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "is_away": False,
                "s_cv_calibrated": 0.79,
            },
        ],
    )

    r_rec = client.post(
        "/api/recommend",
        json={
            "session_id": sid,
            "video_url": bili_url,
            "video_title": raw_title,
            "duration_sec": 1945.0,
            "current_video_time": 1200.0,
        },
    )
    assert r_rec.status_code == 200
    recs = r_rec.json()["recommendations"]
    assert len(recs) == 2
    for item in recs:
        assert "数据库系统概论学习" in item["title"]
        assert "图像卷积" not in item["title"]
        assert "边缘检测" not in item["title"]
    starts = sorted(item["start_sec"] for item in recs)
    assert 238.0 <= starts[0] <= 252.0
    assert 1098.0 <= starts[1] <= 1112.0


def test_popup_unmounted_fallback_with_tab_title_never_shows_cv_mock():
    """验证即使旧标签页尚未挂载 <video>，Popup 携带当前标签页标题兜底请求时也绝不串出『图像卷积/边缘检测』。"""
    sid = "sess_popup_default"
    r_rec = client.post(
        "/api/recommend",
        json={
            "session_id": sid,
            "video_url": "https://mooc1.chaoxing.com/mycourse/studentstudy",
            "video_title": "第1章 绪论 - 数据库系统概论",
            "current_video_time": 125.0,
        },
    )
    assert r_rec.status_code == 200
    recs = r_rec.json()["recommendations"]
    assert len(recs) == 2
    for item in recs:
        assert "图像卷积" not in item["title"]
        assert "边缘检测" not in item["title"]
        assert "数据库系统概论" in item["title"] or "第1章" in item["title"]




def test_real_duration_replaces_estimated_segments():
    segmenter = VideoSegmenter()
    url = "https://course.test/short"
    segmenter.get_or_default(url, "Lecture")
    segments = segmenter.get_or_default(url, "Lecture", 17.25)
    assert segments[-1].end_sec == 17.25


def test_short_video_peak_stays_inside_media():
    from backend.segmenter.video_segmenter import pinpoint_segments_from_live_signals

    event = BehaviorEvent(session_id="short", video_url="lecture", event_type="pause",
                          video_time=12, duration_sec=5)
    segments = pinpoint_segments_from_live_signals("Lecture", 17.25, [event], [], [])
    assert segments
    assert all(0 <= s.start_sec < s.end_sec <= 17.25 for s in segments)


def test_recommend_near_end_uses_reported_duration():
    response = client.post("/api/recommend", json={
        "session_id": "short-captions", "video_title": "Lecture",
        "video_url": "https://course.test/captions", "duration_sec": 17.25,
        "current_video_time": 17, "subtitles": [
            {"start_sec": 0, "end_sec": 6, "text": "First"},
            {"start_sec": 6, "end_sec": 17, "text": "Second"},
        ],
    })
    assert response.status_code == 200
    segments = response.json()["recommendations"]
    assert segments and max(s["end_sec"] for s in segments) == 17.25


def test_confusion_tutor_workbench_and_wasm_assets_served():
    """验证统一后端已完整挂载『困惑解答 · 智能视频助教』工作台 (/tutor) 及其离线 MediaPipe WASM 资源。"""
    r_html = client.get("/tutor")
    assert r_html.status_code == 200
    assert "Confusion Tutor" in r_html.text
    assert "生成课后 Top-2 回看建议" in r_html.text

    r_mjs = client.get("/assets/vision/vision_bundle.mjs")
    assert r_mjs.status_code == 200
    assert len(r_mjs.content) > 50_000


def test_ai_tutor_chat_proxy_validation():
    """验证 /api/chat 多模态大模型代理的参数校验与安全返回格式。"""
    r_missing_model = client.post("/api/chat", json={"baseUrl": "", "apiKey": "", "model": ""})
    assert r_missing_model.status_code == 400
    assert r_missing_model.json()["ok"] is False

    r_missing_key = client.post(
        "/api/chat",
        json={"baseUrl": "https://ark.cn-beijing.volces.com/api/v3", "apiKey": "", "model": "doubao-seed-2-1-pro-260915"},
    )
    assert r_missing_key.status_code == 400
    assert "API Key" in r_missing_key.json()["error"]

