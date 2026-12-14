from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from backend.cv_engine import webcam_tracker as tracker
from backend.dl_models import confusion_net


@pytest.mark.parametrize("enabled", [False, True])
def test_real_flow_cadence_with_synthetic_landmarks(monkeypatch, enabled):
    # Exercise the actual two Farneback paths without opening a camera or loading model files.
    points = [SimpleNamespace(x=.5, y=.5) for _ in range(468)]
    points[33] = SimpleNamespace(x=.25, y=.4)
    points[263] = SimpleNamespace(x=.75, y=.4)
    result = SimpleNamespace(face_landmarks=[points], face_blendshapes=[])
    marker = SimpleNamespace(detect_for_video=lambda image, ts: result)
    monkeypatch.setattr(tracker.WebcamConfusionEngine, "_init_face_landmarker", lambda self: marker)
    monkeypatch.setattr(tracker.DeepConfusionRuntime, "_try_load_checkpoint", lambda self: None)
    engine = tracker.WebcamConfusionEngine()
    runtime = engine._dl_runtime
    runtime.available = enabled
    runtime._device = torch.device("cpu")
    windows = []

    def forward(images, nodes, neutral_prototype):
        assert images.shape[1] == nodes.shape[1]
        if neutral_prototype is None:
            windows.append(images.shape[1])
        return {"clip_feat": torch.zeros(1, 512), "confusion_prob": torch.tensor(.3),
                "vis_quality": torch.tensor(.7)}

    runtime._model = forward if enabled else None
    calls = Counter()
    farneback = cv2.calcOpticalFlowFarneback

    def measured_flow(previous, current, *args, **kwargs):
        calls[current.shape] += 1
        return farneback(previous, current, *args, **kwargs)

    monkeypatch.setattr(cv2, "calcOpticalFlowFarneback", measured_flow)
    frame = np.random.default_rng(1).integers(20, 210, (180, 240, 3), dtype=np.uint8)
    # 24 frames within 0.8s at 30 FPS should trigger at most 1 strain sample (~0.75s cadence),
    # then stepping 5 more times at 0.75s intervals builds windows [4, 5, 6] aligned with DAiSEE (~0.83s).
    for i in range(24):
        engine.process_frame(np.roll(frame, i, axis=1), wall_ts=i / 30)
    assert calls[(64, 128)] == 23
    assert calls[(224, 224)] == (1 if enabled else 0)
    for step in range(1, 6):
        engine.process_frame(np.roll(frame, step, axis=1), wall_ts=0.80 + step * 0.75)
    assert calls[(224, 224)] == (6 if enabled else 0)
    assert windows == ([4, 5, 6] if enabled else [])
    # No prior face or temporal model samples can survive a loss of tracking.
    result.face_landmarks = []
    engine.process_frame(frame, wall_ts=5.0)
    assert not runtime._img_buf and not runtime._node_buf
    result.face_landmarks = [points]
    for i in range(4):
        engine.process_frame(frame, wall_ts=5.0 + (i + 1) / 30)
    assert calls[(224, 224)] == (6 if enabled else 0)


@pytest.mark.parametrize("preference, free_gib, broken, expected", [
    ("student", 10, None, "student"),
    ("teacher", 1, None, "teacher"),
    ("teacher", 0, None, "teacher"),
    ("", 1, None, "student"),
    ("", 10, None, "teacher"),
    ("", 0, None, "student"),
    ("student", 8, "student", "teacher"),
    ("teacher", 8, "teacher", "student"),
])
def test_runtime_obeys_preference_memory_and_fallback(monkeypatch, tmp_path, preference, free_gib, broken, expected):
    monkeypatch.setenv("VCR_MODEL_PREFER", preference)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: free_gib > 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free_gib * 2**30, 12 * 2**30))

    class FakeNet:
        def __init__(self, pretrained_backbone):
            pass

        def load_state_dict(self, state, strict):
            self.loaded = state

        def eval(self):
            return self

        def to(self, device):
            return self

    def load(file, **kwargs):
        if file.name == broken:
            raise RuntimeError("invalid checkpoint")
        return {"model_state": file.name}

    for name in ("student", "teacher"):
        path = tmp_path / name
        path.touch()
        monkeypatch.setattr(tracker, f"{name.upper()}_CKPT_PATH", path)
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(confusion_net, "LightweightConfusionStudentNet", FakeNet)
    monkeypatch.setattr(confusion_net, "TwoStreamConfusionTeacherNet", FakeNet)
    runtime = tracker.DeepConfusionRuntime()
    assert runtime.available
    assert runtime._model.loaded == expected
    assert expected in runtime.mode_name.lower()


def test_visual_fusion_gates_noisy_flow_caps_hand_and_allows_dl_veto():
    # 1. Pure optical flow spike without AU corroboration must stay low (no web noise false positive).
    noisy_flow, _, _ = tracker.fuse_visual_signals(
        au_cal=0.02, flow_cal=0.95, mouth_press=0.02, reg_saccade=0.0,
        forward_lean=0.0, hand_on_face=0.0, roll_deg=0.0,
        is_away=False, speech_artifact=False, vis_conf=0.85, dl_out=None,
    )
    assert noisy_flow < 0.05

    # 2. Heuristic hand_on_face shadow alone is capped at <= 0.03.
    _, _, hand_boost = tracker.fuse_visual_signals(
        au_cal=0.0, flow_cal=0.0, mouth_press=0.0, reg_saccade=0.0,
        forward_lean=0.0, hand_on_face=1.0, roll_deg=0.0,
        is_away=False, speech_artifact=False, vis_conf=0.85, dl_out=None,
    )
    assert hand_boost <= 0.03 + 1e-6

    # 3. High-quality DL prediction (0.10) pulls a physics false positive safely below the 0.70 alert threshold.
    vetoed, fused_conf, _ = tracker.fuse_visual_signals(
        au_cal=0.90, flow_cal=0.90, mouth_press=0.80, reg_saccade=0.20,
        forward_lean=0.0, hand_on_face=0.0, roll_deg=0.0,
        is_away=False, speech_artifact=False, vis_conf=0.80, dl_out=(0.10, 0.80),
    )
    assert fused_conf == pytest.approx(0.80)
    assert vetoed < 0.62

    # 4. Natural frown alone (without forced lip press) responds crisply without straining.
    natural_frown, _, _ = tracker.fuse_visual_signals(
        au_cal=0.72, flow_cal=0.65, mouth_press=0.05, reg_saccade=0.0,
        forward_lean=0.0, hand_on_face=0.0, roll_deg=0.0,
        is_away=False, speech_artifact=False, vis_conf=0.80, dl_out=None,
    )
    assert natural_frown >= 0.68

    # 5. Genuine frown + DL agreement produces a strong visual confusion signal.
    genuine, _, _ = tracker.fuse_visual_signals(
        au_cal=0.82, flow_cal=0.78, mouth_press=0.45, reg_saccade=0.25,
        forward_lean=0.1, hand_on_face=0.0, roll_deg=0.0,
        is_away=False, speech_artifact=False, vis_conf=0.80, dl_out=(0.85, 0.80),
    )
    assert genuine > 0.78


def test_onnx_distilled_student_loads_and_runs_end_to_end(monkeypatch):
    if not tracker.STUDENT_ONNX_PATH.is_file():
        pytest.skip("student_distilled.onnx not exported yet")
    monkeypatch.setenv("VCR_MODEL_PREFER", "onnx")
    runtime = tracker.DeepConfusionRuntime(seq_len=12)
    assert runtime.available
    assert "ONNX" in runtime.mode_name
    gray = np.random.default_rng(7).integers(30, 220, (224, 224), dtype=np.uint8)
    nodes = np.zeros((7, 16), dtype=np.float32)
    out = None
    for k in range(6):
        out = runtime.step(np.roll(gray, k * 2, axis=1), nodes, calibrating=(k < 2), wall_ts=k * 0.80)
    assert out is not None
    prob, qual = out
    assert 0.0 <= prob <= 1.0
    assert 0.0 <= qual <= 1.0
