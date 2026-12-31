from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv_engine.gaze_and_screen import GazeScreenMapper, PupilLuminanceDeconfounder
from backend.cv_engine.holistic_cues import AnatomicalNodeExtractor
from backend.cv_engine.optical_flow import (
    FarnebackMicroFlowAnalyzer,
    OpticalFlowResult,
    extract_aligned_brow_eye_roi,
)
from backend.cv_engine.signal_enhancer import compute_optical_strain_rgb, remove_specular_glare_and_clahe
from backend.schemas import CVMetricPoint, CVStatusResponse

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "face_landmarker.task"
TEACHER_CKPT_PATH = PROJECT_ROOT / "backend" / "checkpoints" / "best_teacher_42m.pt"
STUDENT_CKPT_PATH = PROJECT_ROOT / "backend" / "checkpoints" / "best_student_distilled.pt"
STUDENT_ONNX_PATH = PROJECT_ROOT / "backend" / "checkpoints" / "student_distilled.onnx"

CANONICAL_FACE_3D = np.array(
    [
        [0.0, 0.0, -30.0],
        [0.0, 65.0, -5.0],
        [-43.3, -32.7, -5.0],
        [43.3, -32.7, -5.0],
        [-28.9, 28.9, -10.0],
        [28.9, 28.9, -10.0],
    ],
    dtype=np.float64,
)
PNP_LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]


def calibrated_sigmoid(z: float, deadzone: float = 0.68, slope: float = 1.65) -> float:
    """
    带静息底噪死区的 S 型响应曲线：
      - 当 z <= deadzone（处于个人静息波动与摄像头 CMOS 噪点带内）时，输出被压制在 0.00~0.08；
      - 当真实皱眉/挑眉/抿嘴使 z 突破 2.0~3.5σ 时，迅速平滑拉升至 0.50~0.90+。
    """
    z_val = min(max(0.0, float(z)), 12.0)
    if z_val <= 0.25:
        return 0.0
    shifted = z_val - deadzone
    base = 1.0 / (1.0 + math.exp(slope * deadzone))
    val = 1.0 / (1.0 + math.exp(-slope * shifted))
    return float(np.clip((val - base) / max(1e-6, 1.0 - base), 0.0, 1.0))


def fuse_visual_signals(
    au_cal: float,
    flow_cal: float,
    mouth_press: float,
    reg_saccade: float,
    forward_lean: float,
    hand_on_face: float,
    roll_deg: float,
    is_away: bool,
    speech_artifact: bool,
    vis_conf: float,
    dl_out: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float]:
    """
    抗弱信号误报的实时视觉融合：
      1. 眉眼光流受 AU 交叉佐证门控 flow_gated = min(flow_cal, 1.2 * au_cal)，防止画面闪烁/噪点单点冲高；
      2. 物理底座采用加权综合 P = 0.65*AU + 0.20*flow_gated + 0.15*Mouth；
         无屏幕亮度联动时的瞳孔残差与认知冻结仅作为 7 节点 ST-GAT 特征输入，启发式托腮增益封顶 <= 0.03；
      3. 深度学习模型按综合视觉质量置信度 q_vis 双向加权融合 S_inst = q_vis*S_DL + (1-q_vis)*S_physics，
         移除 0.92*S_physics 单向托底，使四态解耦模型能够真正否决物理规则误报。
    """
    posture_boost = 0.0
    if not is_away:
        if 10.0 <= abs(roll_deg) <= 24.0:
            posture_boost += 0.05
        eff_hand = max(0.0, hand_on_face - 0.35)
        posture_boost += 0.06 * forward_lean + min(0.03, 0.05 * eff_hand)

    flow_gated = min(flow_cal, 1.25 * au_cal)
    # 眉眼上脸通道与口唇下脸通道互补融合（单独皱眉或单独抿嘴都能自然响应，不再强求同时做）
    upper_face = 0.78 * au_cal + 0.22 * flow_gated
    primary_micro = max(upper_face, 0.90 * mouth_press) + 0.12 * min(upper_face, mouth_press)
    physics_score = float(
        np.clip(
            primary_micro
            + 0.08 * reg_saccade
            + posture_boost,
            0.0,
            1.0,
        )
    )
    if speech_artifact:
        physics_score *= 0.25

    if dl_out is not None:
        dl_prob, _untrained_dl_qual = dl_out
        # P1 诊断证实原训练未对 quality_head 施加质量监督（验证集输出 std=0.0226 近似常数），
        # 因此仅采用可测量的光学画面质量 vis_conf（反光/光照/偏头）控制深度学习融合权重（上限 0.48）
        eff_qual = float(np.clip(vis_conf, 0.0, 1.0))
        dl_weight = float(np.clip(0.55 * eff_qual, 0.10, 0.48))
        inst_score = float(np.clip(dl_weight * dl_prob + (1.0 - dl_weight) * physics_score, 0.0, 1.0))
        fused_conf = round(eff_qual, 4)
    else:
        inst_score = physics_score
        fused_conf = round(vis_conf, 4)

    return inst_score, fused_conf, posture_boost


@dataclass
class FrameDebugInfo:
    calibrating: bool
    calibration_progress: float
    calibration_remaining_sec: float
    face_detected: bool
    is_micro_pulse: bool
    is_apex_frame: bool
    posture_boost: float
    fps: float
    model_mode: str
    point: CVMetricPoint
    roi_gray: Optional[np.ndarray] = None
    landmarks_px: Optional[np.ndarray] = None


class PersonalBaselineCalibrator:
    """前 15 秒个人中性基线校准器"""

    def __init__(self, duration_sec: float = 15.0) -> None:
        self.duration_sec = duration_sec
        self.reset()

    def reset(self) -> None:
        self._start_ts: Optional[float] = None
        self._last_sample_ts: Optional[float] = None
        self._valid_sec = 0.0
        self._au_samples: List[float] = []
        self._flow_samples: List[float] = []
        self._iod_samples: List[float] = []
        self._finalized: bool = False

        self.mu_au: float = 0.12
        self.sigma_au: float = 0.05
        self.mu_flow: float = 0.08
        self.sigma_flow: float = 0.04
        self.baseline_iod: float = 70.0

    def update(
        self,
        wall_ts: float,
        au_raw: float,
        flow_raw: float,
        iod: float,
        valid_neutral_frame: bool,
    ) -> Tuple[bool, float, float]:
        if self._start_ts is None:
            self._start_ts = wall_ts

        elapsed = max(0.0, wall_ts - self._start_ts)
        if not self._finalized:
            # 同时要求经过校准窗口和足够的有效观测，避免空镜头锁定默认值。
            warmup = 1.0 if self.duration_sec >= 5.0 else 0.0
            required = min(5.0, max(0.001, self.duration_sec - warmup))
            if valid_neutral_frame and elapsed >= warmup:
                if self._last_sample_ts is not None:
                    self._valid_sec += min(0.25, max(0.0, wall_ts - self._last_sample_ts))
                self._last_sample_ts = wall_ts
                self._au_samples.append(au_raw)
                self._flow_samples.append(flow_raw)
                if iod > 15.0:
                    self._iod_samples.append(iod)
                self._recompute_stats()
            else:
                self._last_sample_ts = None

            progress = min(elapsed / max(0.001, self.duration_sec),
                           self._valid_sec / required, len(self._au_samples) / 5.0)
            if progress < 1.0:
                remaining = max(self.duration_sec - elapsed, required - self._valid_sec, 0.0)
                return True, min(progress, 0.99), remaining
            self._finalized = True
        elif valid_neutral_frame:
            # 慢速视角与环境光基线自适应：防止校准后低头或灯光微变导致静态基线漂移
            if au_raw <= self.mu_au + 1.8 * self.sigma_au:
                self.mu_au = 0.985 * self.mu_au + 0.015 * au_raw
            if flow_raw <= self.mu_flow + 1.8 * self.sigma_flow:
                self.mu_flow = 0.985 * self.mu_flow + 0.015 * flow_raw

        return False, 1.0, 0.0

    def force_finalize(self) -> bool:
        """现场汇报极速锁基线：利用已采集的中性样本立即收敛，免去上台干等 15 秒。"""
        if len(self._au_samples) >= 3:
            self._recompute_stats()
        self._finalized = True
        return True

    def _recompute_stats(self) -> None:
        if len(self._au_samples) >= 5:
            arr_au = np.array(self._au_samples, dtype=np.float32)
            # 取 65 分位作为常态静息上沿基线（避免截尾均值过低导致静坐时误超阈值）
            self.mu_au = float(np.percentile(arr_au, 65))
            self.sigma_au = max(0.045, float(np.std(arr_au)))

        if len(self._flow_samples) >= 5:
            arr_fl = np.array(self._flow_samples, dtype=np.float32)
            self.mu_flow = float(np.percentile(arr_fl, 65))
            self.sigma_flow = max(0.055, float(np.std(arr_fl)))

        if len(self._iod_samples) >= 5:
            self.baseline_iod = float(np.median(np.array(self._iod_samples, dtype=np.float32)))

    def calibrate_scores(self, au_raw: float, flow_raw: float) -> Tuple[float, float]:
        z_au = max(0.0, (au_raw - self.mu_au) / (self.sigma_au + 0.035))
        z_flow = max(0.0, (flow_raw - self.mu_flow) / (self.sigma_flow + 0.045))
        return calibrated_sigmoid(z_au), calibrated_sigmoid(z_flow)


class DeepConfusionRuntime:
    """按 DAiSEE 训练时间尺度 (~0.75s/帧, 12 帧覆盖 ~9s) 采样更新全脸应变图和 7 分区节点序列，支持 ONNX / PyTorch 推理。"""

    SAMPLE_INTERVAL_SEC = 0.75
    MAX_SAMPLE_GAP_SEC = 4.0
    MIN_SAMPLES = 4
    TEACHER_FREE_BYTES = 4 * 1024**3

    def __init__(self, seq_len: int = 12) -> None:
        self.seq_len = seq_len
        self.available = False
        self.mode_name = "MultiCue-Physics"
        self._model = None
        self._onnx_session = None
        self._device = None
        self._img_buf: Deque[np.ndarray] = deque(maxlen=seq_len)
        self._node_buf: Deque[np.ndarray] = deque(maxlen=seq_len)
        self._calib_probs: Deque[float] = deque(maxlen=40)
        self._neutral_prob_base: float = 0.22
        self.reset_motion()

        self._try_load_checkpoint()

    def _try_load_onnx(self, onnx_path: Path) -> bool:
        if not onnx_path.is_file():
            return False
        try:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            sess = ort.InferenceSession(str(onnx_path), providers=providers)
            active_prov = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
            dev_tag = "CUDA" if "CUDA" in active_prov else "CPU"
            self._onnx_session = sess
            self.mode_name = f"2.54M-Student-ONNX({dev_tag})"
            self.available = True
            return True
        except Exception as exc:
            print(f"[WARN] 2.54M-Student-ONNX 加载失败，尝试备用模型 ({type(exc).__name__})", file=sys.stderr)
            return False

    def _try_load_checkpoint(self) -> None:
        preference = os.getenv("VCR_MODEL_PREFER", "").strip().lower()
        onnx_candidate = STUDENT_CKPT_PATH.with_name(STUDENT_ONNX_PATH.name)

        if preference == "onnx" and self._try_load_onnx(onnx_candidate):
            return

        try:
            import torch
            from backend.dl_models.confusion_net import (
                LightweightConfusionStudentNet,
                TwoStreamConfusionTeacherNet,
            )
        except (ImportError, OSError):
            # 无 PyTorch 环境时直接回退至轻量化 ONNX 蒸馏学生网
            self._try_load_onnx(onnx_candidate)
            return

        use_cuda = torch.cuda.is_available()
        if preference not in ("student", "teacher"):
            try:
                enough_memory = use_cuda and torch.cuda.mem_get_info()[0] >= self.TEACHER_FREE_BYTES
            except (RuntimeError, OSError):
                enough_memory = False
            preference = "teacher" if enough_memory else "student"

        # CPU / 低显存模式下优先使用导出好的 ONNX 蒸馏学生网（推理更快、内存更低）
        if preference == "student" and not use_cuda and self._try_load_onnx(onnx_candidate):
            return

        self._device = torch.device("cuda" if use_cuda else "cpu")
        choices = [
            (STUDENT_CKPT_PATH, LightweightConfusionStudentNet, "2.54M-Student"),
            (TEACHER_CKPT_PATH, TwoStreamConfusionTeacherNet, "43.44M-Teacher"),
        ]
        if preference == "teacher":
            choices.reverse()
        for path, network, name in choices:
            if not path.is_file():
                continue
            try:
                # 先在 CPU 反序列化，避免在显存里同时持有权重字典和推理模型。
                params = torch.load(path, map_location="cpu", weights_only=True)["model_state"]
                net = network(pretrained_backbone=False)
                net.load_state_dict(params, strict=True)
                self._model = net.eval().to(self._device)
                self.mode_name = f"{name}({self._device.type.upper()})"
                self.available = True
                return
            except Exception as exc:
                print(f"[WARN] {name} 加载失败，尝试备用模型 ({type(exc).__name__})", file=sys.stderr)

        # PyTorch 权重缺失或加载失败时兜底尝试 ONNX 蒸馏学生网
        self._try_load_onnx(onnx_candidate)

    def reset_motion(self) -> None:
        """跟踪中断时只清理时序数据，保留校准好的中性基线。"""
        self._img_buf.clear()
        self._node_buf.clear()
        self._prev_gray: Optional[np.ndarray] = None
        self._last_sample_ts: Optional[float] = None
        self._suppress_motion = False
        self._has_inference = False
        self._last_prob = 0.12
        self._last_qual = 0.9

    def reset(self) -> None:
        self.reset_motion()
        self._calib_probs.clear()
        self._neutral_prob_base = 0.22

    def step(
        self,
        face_gray: np.ndarray,
        node_feats: np.ndarray,
        calibrating: bool,
        wall_ts: Optional[float] = None,
        suppress_motion: bool = False,
    ) -> Optional[Tuple[float, float]]:
        if not self.available or (self._model is None and self._onnx_session is None):
            return None

        now = time.monotonic() if wall_ts is None else float(wall_ts)
        self._suppress_motion |= suppress_motion

        if self._last_sample_ts is None:
            self._prev_gray = face_gray
            self._last_sample_ts = now
            return (self._last_prob, self._last_qual) if self._has_inference else None

        elapsed = now - self._last_sample_ts
        if elapsed < 0.0 or elapsed > self.MAX_SAMPLE_GAP_SEC:
            self._prev_gray = face_gray
            self._last_sample_ts = now
            self._suppress_motion = False
            return (self._last_prob, self._last_qual) if self._has_inference else None

        if elapsed < self.SAMPLE_INTERVAL_SEC - 1e-6:
            return (self._last_prob, self._last_qual) if self._has_inference else None

        # 按与 DAiSEE 训练一致的时间间隔 (~0.75s) 采样光学应变与 7 节点特征
        strain_rgb, _ = compute_optical_strain_rgb(self._prev_gray, face_gray, out_size=(224, 224))
        self._prev_gray = face_gray
        self._last_sample_ts = now
        if self._suppress_motion:
            strain_rgb //= 4
            self._suppress_motion = False
        self._img_buf.append(strain_rgb.transpose(2, 0, 1))
        self._node_buf.append(node_feats)
        if len(self._img_buf) < self.MIN_SAMPLES:
            return (self._last_prob, self._last_qual) if self._has_inference else None

        imgs_np = np.stack(list(self._img_buf), axis=0).astype(np.float32) / 255.0
        nodes_np = np.stack(list(self._node_buf), axis=0).astype(np.float32)

        if self._onnx_session is not None:
            outputs = self._onnx_session.run(
                ["confusion_prob", "vis_quality"],
                {
                    "strain_imgs": imgs_np[np.newaxis, ...],
                    "node_feats": nodes_np[np.newaxis, ...],
                },
            )
            raw_prob = float(np.asarray(outputs[0]).reshape(-1)[0])
            raw_qual = float(np.asarray(outputs[1]).reshape(-1)[0])
        else:
            import torch

            imgs_t = torch.from_numpy(imgs_np).unsqueeze(0).to(self._device)
            nodes_t = torch.from_numpy(nodes_np).unsqueeze(0).to(self._device)

            # 与训练分布保持一致 (neutral_prototype=None)，避免不同特征空间错位减法
            with torch.inference_mode():
                with torch.amp.autocast(device_type=self._device.type, enabled=(self._device.type == "cuda")):
                    out = self._model(imgs_t, nodes_t, neutral_prototype=None)
            raw_prob = float(out["confusion_prob"].item())
            raw_qual = float(out["vis_quality"].item())

        if calibrating:
            self._calib_probs.append(raw_prob)
            if len(self._calib_probs) >= 3:
                self._neutral_prob_base = float(np.median(self._calib_probs))
            cal_prob = float(np.clip(0.12 + max(0.0, raw_prob - self._neutral_prob_base), 0.05, 0.40))
        else:
            # 扣除个人中性期深度网络静态偏置，放大真实微表情引起的相对上升响应
            delta_p = raw_prob - self._neutral_prob_base
            cal_prob = float(np.clip(0.12 + (1.45 * delta_p if delta_p >= 0 else 0.55 * delta_p), 0.04, 1.0))

        self._has_inference = True
        self._last_prob = cal_prob
        self._last_qual = float(np.clip(raw_qual, 0.05, 1.0))
        return self._last_prob, self._last_qual


class WebcamConfusionEngine:
    """
    端侧 30 FPS 多部位抗反光与深度学习困惑判别引擎（纯内存运行，严禁保存或上传任何原始人脸帧）：
      - 镜片屏幕反光掩码修复 + CLAHE 增强 + 0.4–4.0Hz 微动作带通放大
      - 7 解剖部位特征（前倾、托腮、眉心、抿嘴、认知冻结、视线回扫、屏幕亮度解耦瞳孔残差）
      - 自动加载已训练的 ~42M 双流四态对比解耦网络权重（若存在），并与物理多线索平滑协同
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        calibration_sec: float = 15.0,
        smooth_window_sec: float = 5.0,
    ) -> None:
        self.model_path = Path(model_path)
        self.calibration_sec = calibration_sec
        self.smooth_window_sec = smooth_window_sec

        self._landmarker = self._init_face_landmarker()
        self._flow_analyzer = FarnebackMicroFlowAnalyzer(target_size=(128, 64))
        self._calibrator = PersonalBaselineCalibrator(duration_sec=calibration_sec)
        self._node_extractor = AnatomicalNodeExtractor(fps=30.0)
        self._gaze_mapper = GazeScreenMapper()
        self._pupil_dec = PupilLuminanceDeconfounder()
        self._dl_runtime = DeepConfusionRuntime(seq_len=12)

        self._smooth_crop_box: Optional[np.ndarray] = None
        self._prev_yaw_pitch: Optional[Tuple[float, float]] = None
        self._last_mp_ts_ms: int = 0
        self._prev_wall_ts: Optional[float] = None
        self._pose_extreme_dur: float = 0.0
        self._no_face_dur: float = 0.0

        self._smooth_buf: Deque[Tuple[float, float]] = deque(maxlen=120)
        self._ema_scv: float = 0.10
        self._persistence_sec: float = 0.0
        self._fps_timestamps: Deque[float] = deque(maxlen=45)


    def _ensure_model_file(self) -> Path:
        if self.model_path.exists() and self.model_path.stat().st_size > 100_000:
            return self.model_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, str(self.model_path))
        return self.model_path

    def _init_face_landmarker(self):
        model_bytes = self._ensure_model_file().read_bytes()
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        return mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def update_screen_context(
        self,
        wall_ts: float,
        screen_luma: Optional[float] = None,
    ) -> None:
        if screen_luma is not None:
            self._pupil_dec.update_screen_luma(wall_ts, screen_luma)

    def reset_session(self) -> None:
        self._flow_analyzer.reset()
        self._calibrator.reset()
        self._node_extractor.reset()
        self._gaze_mapper.reset()
        self._pupil_dec.reset()
        self._dl_runtime.reset()
        self._smooth_crop_box = None
        self._prev_yaw_pitch = None
        self._prev_wall_ts = None
        self._pose_extreme_dur = 0.0
        self._no_face_dur = 0.0
        self._smooth_buf.clear()
        self._ema_scv = 0.10
        self._persistence_sec = 0.0
        self._fps_timestamps.clear()

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    @staticmethod
    def estimate_head_pose(landmarks_px: np.ndarray, img_w: int, img_h: int) -> Tuple[float, float, float]:
        pts_2d = landmarks_px[PNP_LANDMARK_INDICES].astype(np.float64)
        if pts_2d[2, 0] > pts_2d[3, 0]:
            pts_2d[[2, 3]] = pts_2d[[3, 2]]
        if pts_2d[4, 0] > pts_2d[5, 0]:
            pts_2d[[4, 5]] = pts_2d[[5, 4]]

        focal_length = float(img_w)
        cam_matrix = np.array(
            [[focal_length, 0.0, img_w * 0.5], [0.0, focal_length, img_h * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        rvec_init = np.zeros((3, 1), dtype=np.float64)
        tvec_init = np.array([[0.0], [0.0], [500.0]], dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            CANONICAL_FACE_3D,
            pts_2d,
            cam_matrix,
            dist_coeffs,
            rvec_init,
            tvec_init,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or float(tvec[2, 0]) <= 0.0:
            return 0.0, 0.0, 0.0

        rot_mat, _ = cv2.Rodrigues(rvec)
        sy = math.hypot(rot_mat[0, 0], rot_mat[1, 0])
        pitch_rad = -math.atan2(rot_mat[2, 1], rot_mat[2, 2])
        yaw_rad = math.atan2(-rot_mat[2, 0], max(1e-6, sy))
        roll_rad = math.atan2(rot_mat[1, 0], rot_mat[0, 0])

        return (
            float(np.clip(math.degrees(yaw_rad), -89.0, 89.0)),
            float(np.clip(math.degrees(pitch_rad), -89.0, 89.0)),
            float(np.clip(math.degrees(roll_rad), -89.0, 89.0)),
        )

    @staticmethod
    def extract_au_features(blendshapes_map: Dict[str, float], pitch_deg: float = 0.0) -> Tuple[float, bool]:
        au4 = 0.5 * (blendshapes_map.get("browDownLeft", 0.0) + blendshapes_map.get("browDownRight", 0.0))
        au1 = blendshapes_map.get("browInnerUp", 0.0)
        au2 = 0.5 * (blendshapes_map.get("browOuterUpLeft", 0.0) + blendshapes_map.get("browOuterUpRight", 0.0))
        au7_raw = 0.5 * (blendshapes_map.get("eyeSquintLeft", 0.0) + blendshapes_map.get("eyeSquintRight", 0.0))
        # 补偿笔记本自然微低头看屏幕 (pitch < -8°) 引起的上眼睑自然下垂伪眯眼分量
        down_gaze_offset = 0.012 * max(0.0, -pitch_deg - 8.0)
        au7 = max(0.0, au7_raw - down_gaze_offset)
        mouth_press = 0.5 * (blendshapes_map.get("mouthPressLeft", 0.0) + blendshapes_map.get("mouthPressRight", 0.0))
        mouth_tight = 0.65 * mouth_press + 0.35 * (
            0.5 * (blendshapes_map.get("mouthPucker", 0.0) + blendshapes_map.get("mouthRollLower", 0.0))
        )

        blink = 0.5 * (blendshapes_map.get("eyeBlinkLeft", 0.0) + blendshapes_map.get("eyeBlinkRight", 0.0))
        jaw_open = blendshapes_map.get("jawOpen", 0.0)
        suppress_artifact = (blink > 0.52) or (jaw_open > 0.32)

        brow_peak = max(au4, 0.88 * au1, 0.78 * au2)
        au_raw = 0.52 * brow_peak + 0.24 * max(au7, mouth_tight) + 0.24 * (0.5 * au7 + 0.5 * mouth_tight)
        if jaw_open > 0.32:
            au_raw *= 0.35
        return float(au_raw), suppress_artifact

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        video_time: float = 0.0,
        wall_ts: Optional[float] = None,
    ) -> Tuple[CVMetricPoint, FrameDebugInfo]:
        now = time.monotonic() if wall_ts is None else float(wall_ts)
        dt = 1.0 / 30.0 if self._prev_wall_ts is None else float(np.clip(now - self._prev_wall_ts, 1e-3, 0.5))
        self._prev_wall_ts = now

        self._fps_timestamps.append(now)
        fps = (
            (len(self._fps_timestamps) - 1) / max(1e-3, self._fps_timestamps[-1] - self._fps_timestamps[0])
            if len(self._fps_timestamps) >= 2
            else 30.0
        )

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = max(self._last_mp_ts_ms + 1, int(round(now * 1000.0)))
        self._last_mp_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            self._no_face_dur += dt
            self._flow_analyzer.reset()
            self._dl_runtime.reset_motion()
            calibrating, cal_prog, cal_rem = self._calibrator.update(now, 0.0, 0.0, 0.0, valid_neutral_frame=False)
            is_away = self._no_face_dur >= 0.30 or len(self._smooth_buf) == 0
            point = CVMetricPoint(
                video_time=round(max(0.0, video_time), 3),
                flow_micro_score=0.0,
                au_confusion_score=0.0,
                yaw=0.0,
                pitch=0.0,
                roll=0.0,
                is_away=bool(is_away),
                s_cv_calibrated=0.0,
                vis_confidence=0.0,
            )
            debug = FrameDebugInfo(
                calibrating=calibrating,
                calibration_progress=cal_prog,
                calibration_remaining_sec=cal_rem,
                face_detected=False,
                is_micro_pulse=False,
                is_apex_frame=False,
                posture_boost=0.0,
                fps=round(fps, 1),
                model_mode=self._dl_runtime.mode_name,
                point=point,
            )
            return point, debug

        self._no_face_dur = 0.0
        lm_list = result.face_landmarks[0]
        landmarks_px = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
        blendshapes_map: Dict[str, float] = (
            {cat.category_name: float(cat.score) for cat in result.face_blendshapes[0]}
            if result.face_blendshapes
            else {}
        )

        # 1. 去镜片屏幕反光 + CLAHE 增强（对人脸裁剪框做平滑滤波，消除关键点微抖动导致的整脸虚假光流）
        raw_box = np.array(
            [
                max(0.0, float(np.min(landmarks_px[:, 0]) - 16.0)),
                max(0.0, float(np.min(landmarks_px[:, 1]) - 22.0)),
                min(float(w), float(np.max(landmarks_px[:, 0]) + 16.0)),
                min(float(h), float(np.max(landmarks_px[:, 1]) + 22.0)),
            ],
            dtype=np.float32,
        )
        if self._smooth_crop_box is None:
            self._smooth_crop_box = raw_box
        else:
            self._smooth_crop_box = 0.72 * self._smooth_crop_box + 0.28 * raw_box
        fx1, fy1, fx2, fy2 = [int(round(v)) for v in self._smooth_crop_box]
        face_crop = (
            cv2.resize(frame_bgr[fy1:fy2, fx1:fx2], (224, 224))
            if (fx2 > fx1 + 24 and fy2 > fy1 + 24)
            else cv2.resize(frame_bgr, (224, 224))
        )
        glare_clean = remove_specular_glare_and_clahe(face_crop)

        # 2. 三维头姿 + 3D 虹膜视线屏幕投影 + 屏幕亮度解耦瞳孔残差
        yaw, pitch, roll = self.estimate_head_pose(landmarks_px, w, h)
        if self._prev_yaw_pitch is None:
            head_rot_speed = 0.0
        else:
            head_rot_speed = math.hypot(yaw - self._prev_yaw_pitch[0], pitch - self._prev_yaw_pitch[1]) / max(0.015, dt)
        self._prev_yaw_pitch = (yaw, pitch)
        # 当用户在视频中心与浏览器右上角插件弹窗之间快速转头/抬眼查看数值 (>15°/s) 时，抑制刚体转头产生的伪光流
        is_glancing_shift = head_rot_speed > 15.0

        au_raw, suppress_artifact = self.extract_au_features(blendshapes_map, pitch_deg=pitch)
        suppress_artifact = suppress_artifact or is_glancing_shift
        roi_raw = extract_aligned_brow_eye_roi(frame_bgr, landmarks_px, target_size=(128, 64))
        # 仅在检测到显著镜片高光时才对 128x64 光流 ROI 做反光修补，避免静坐时逐帧 CLAHE 放大摄像头 CMOS 颗粒闪烁
        if roi_raw is not None and glare_clean.glare_ratio > 0.025:
            roi_clean = remove_specular_glare_and_clahe(roi_raw).cleaned_gray
        else:
            roi_clean = roi_raw
        flow_res: OpticalFlowResult = self._flow_analyzer.update(
            roi_clean, timestamp_sec=now, suppress_blink_or_speech=suppress_artifact
        )
        sx, sy, gaze_away, reg_saccade = self._gaze_mapper.map_gaze(landmarks_px, yaw, pitch, now)

        if abs(yaw) > 30.0 or pitch < -25.0:
            self._pose_extreme_dur += dt
        else:
            self._pose_extreme_dur = max(0.0, self._pose_extreme_dur - 2.0 * dt)
        is_away = (self._pose_extreme_dur > 3.0) or gaze_away

        iod = float(np.linalg.norm(landmarks_px[33] - landmarks_px[263]))
        valid_for_baseline = (not is_away) and (not suppress_artifact) and (abs(yaw) <= 22.0)
        calibrating, cal_prog, cal_rem = self._calibrator.update(
            now, au_raw, flow_res.raw_score, iod, valid_neutral_frame=valid_for_baseline
        )
        self._node_extractor.set_baseline_iod(self._calibrator.baseline_iod)

        frame_gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        p_ratio, p_conf = self._pupil_dec.estimate_pupil_iris_ratio(
            frame_gray_full, landmarks_px, glare_clean.glare_ratio
        )
        pupil_res = self._pupil_dec.compute_residual(
            p_ratio, p_conf, glare_clean.face_luma_norm, now, calibrating=calibrating
        )

        # 3. 7 节点多部位拓扑特征（含抿嘴、托腮、前倾、认知冻结定格）
        cues = self._node_extractor.extract(
            landmarks_px,
            blendshapes_map,
            yaw,
            pitch,
            roll,
            now,
            frame_bgr=frame_bgr,
            regressive_saccade=reg_saccade,
            pupil_residual=pupil_res,
        )

        # 4. 双流对比解耦深度学习推理 (ONNX / PyTorch) + 物理多线索融合
        dl_out = self._dl_runtime.step(
            glare_clean.cleaned_gray,
            cues.node_features,
            calibrating,
            wall_ts=now,
            suppress_motion=is_glancing_shift,
        )
        au_cal, flow_cal = self._calibrator.calibrate_scores(au_raw, flow_res.raw_score)

        vis_conf = float(
            np.clip(
                (1.0 - min(0.85, glare_clean.glare_ratio * 2.2))
                * glare_clean.illumination_score
                * max(0.25, math.cos(math.radians(min(60.0, abs(yaw))))),
                0.05,
                1.0,
            )
        )
        inst_score, vis_conf, posture_boost = fuse_visual_signals(
            au_cal=au_cal,
            flow_cal=flow_cal,
            mouth_press=cues.mouth_press,
            reg_saccade=reg_saccade,
            forward_lean=cues.forward_lean,
            hand_on_face=cues.hand_on_face,
            roll_deg=roll,
            is_away=is_away,
            speech_artifact=cues.speech_artifact,
            vis_conf=vis_conf,
            dl_out=dl_out,
        )
        # 低唤醒发呆门控：放空/慢眨眼下垂且无眉口努力时压低困惑分，防止发呆误报
        if cues.is_zoning_out:
            inst_score *= 0.35

        if calibrating or is_away:
            self._smooth_buf.clear()
            s_cv_final = 0.0
            self._ema_scv = 0.0
            self._persistence_sec = 0.0
        else:
            if not suppress_artifact and not cues.speech_artifact:
                # 时序状态持续累积器：一闪而过的抖动不放大，自然轻中度困惑持续 1.2s~5.0s 平滑累进增益，放松后快速回落
                if inst_score >= 0.34:
                    self._persistence_sec = min(10.0, self._persistence_sec + dt)
                elif inst_score < 0.28:
                    self._persistence_sec = max(0.0, self._persistence_sec - 2.2 * dt)
                persistence_gain = 0.22 * min(1.0, max(0.0, (self._persistence_sec - 1.2) / 3.8))
                state_score = float(np.clip(inst_score + persistence_gain, 0.0, 1.0))

                self._smooth_buf.append((now, state_score))
                alpha = 0.30 if state_score >= self._ema_scv else 0.18
                self._ema_scv = (1.0 - alpha) * self._ema_scv + alpha * state_score
            cutoff = now - min(1.5, self.smooth_window_sec)
            while self._smooth_buf and self._smooth_buf[0][0] < cutoff:
                self._smooth_buf.popleft()
            if self._smooth_buf:
                vals = np.array([v for _, v in self._smooth_buf], dtype=np.float32)
                s_cv_final = float(np.clip(0.68 * self._ema_scv + 0.32 * float(np.mean(vals)), 0.0, 1.0))
            else:
                s_cv_final = inst_score

        point = CVMetricPoint(
            video_time=round(max(0.0, video_time), 3),
            flow_micro_score=round(flow_cal, 4),
            au_confusion_score=round(au_cal, 4),
            yaw=round(yaw, 2),
            pitch=round(pitch, 2),
            roll=round(roll, 2),
            is_away=is_away,
            s_cv_calibrated=round(s_cv_final, 4),
            mouth_press_score=cues.mouth_press,
            cognitive_freeze_score=cues.cognitive_freeze,
            hand_on_face_score=cues.hand_on_face,
            regressive_saccade_score=reg_saccade,
            pupil_residual_score=pupil_res,
            glare_ratio=glare_clean.glare_ratio,
            vis_confidence=round(vis_conf, 4),
            gaze_x=sx,
            gaze_y=sy,
            zoning_out_score=cues.zoning_out_score,
            is_zoning_out=cues.is_zoning_out,
        )
        debug = FrameDebugInfo(
            calibrating=calibrating,
            calibration_progress=round(cal_prog, 3),
            calibration_remaining_sec=round(cal_rem, 1),
            face_detected=True,
            is_micro_pulse=flow_res.is_micro_pulse,
            is_apex_frame=flow_res.is_apex_frame,
            posture_boost=round(posture_boost, 3),
            fps=round(fps, 1),
            model_mode=self._dl_runtime.mode_name,
            point=point,
            roi_gray=flow_res.roi_gray,
            landmarks_px=landmarks_px,
        )
        return point, debug


class WebcamTrackerService:
    """后台 30 FPS 端侧视觉采集线程服务"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine_lock = threading.Lock()
        self._cached_engine: Optional[WebcamConfusionEngine] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._running: bool = False
        self._session_id: Optional[str] = None
        self._calibrating: bool = False
        self._calibration_progress: float = 0.0
        self._fps: float = 0.0
        self._latest_point: Optional[CVMetricPoint] = None
        self._points_count: int = 0
        self._error: Optional[str] = None

        self._base_video_time: float = 0.0
        self._base_wall_ts: float = 0.0
        self._is_playing: bool = True
        self._playback_rate: float = 1.0
        self._screen_luma: Optional[float] = None

    def warmup_async(self) -> None:
        """后台预热 MediaPipe 与 42M CUDA 模型及 cuDNN 算子，使浏览器插件开关秒级响应且丝滑推进校准。"""
        def _warm() -> None:
            try:
                with self._engine_lock:
                    if self._cached_engine is None:
                        eng = WebcamConfusionEngine()
                        if eng._dl_runtime.available:
                            dummy_img = np.zeros((224, 224), dtype=np.uint8)
                            dummy_nodes = np.zeros((7, 16), dtype=np.float32)
                            step_dt = DeepConfusionRuntime.SAMPLE_INTERVAL_SEC + 0.05
                            for k in range(DeepConfusionRuntime.MIN_SAMPLES + 1):
                                eng._dl_runtime.step(dummy_img, dummy_nodes, calibrating=True, wall_ts=k * step_dt)
                            eng.reset_session()
                        self._cached_engine = eng
            except Exception as exc:
                print(f"[WARN] 端侧视觉引擎后台预热失败: {exc}", file=sys.stderr)

        threading.Thread(target=_warm, daemon=True, name="CVEngineWarmup").start()

    def sync_video_clock(
        self,
        video_time: float,
        is_playing: bool = True,
        playback_rate: float = 1.0,
        screen_luma: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> None:
        with self._lock:
            if session_id and session_id != self._session_id:
                self._session_id = session_id
                self._latest_point = None
                self._points_count = 0
            self._base_video_time = max(0.0, float(video_time))
            self._base_wall_ts = time.monotonic()
            self._is_playing = bool(is_playing)
            self._playback_rate = max(0.25, float(playback_rate))
            self._screen_luma = screen_luma

    def _current_video_time_and_luma(self) -> Tuple[float, Optional[float], Optional[str]]:
        with self._lock:
            luma = self._screen_luma if time.monotonic() - self._base_wall_ts <= 3.0 else None
            if not self._is_playing:
                return self._base_video_time, luma, self._session_id
            elapsed = max(0.0, time.monotonic() - self._base_wall_ts)
            return self._base_video_time + elapsed * self._playback_rate, luma, self._session_id

    def start(
        self,
        session_id: str,
        on_metric: Callable[[str, CVMetricPoint], None],
        camera_index: int = 0,
        video_path: Optional[str] = None,
        initial_video_time: float = 0.0,
    ) -> CVStatusResponse:
        self.stop()
        self._stop_event.clear()
        with self._lock:
            self._session_id = session_id
            self._screen_luma = None
            self._running = True
            self._calibrating = True
            self._calibration_progress = 0.0
            self._latest_point = None
            self._points_count = 0
            self._error = None
            self._base_video_time = max(0.0, float(initial_video_time))
            self._base_wall_ts = time.monotonic()
            self._is_playing = True
            self._playback_rate = 1.0

        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(session_id, on_metric, camera_index, video_path),
            daemon=True,
            name="WebcamTracker30FPS",
        )
        self._thread.start()
        time.sleep(0.15)
        return self.get_status()

    def stop(self) -> CVStatusResponse:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._running = False
            self._calibrating = False
        return self.get_status()

    def fast_lock_baseline(self) -> CVStatusResponse:
        """立即锁定当前中性基线（现场答辩/汇报快速就绪）。"""
        with self._engine_lock:
            if self._cached_engine is not None:
                self._cached_engine._calibrator.force_finalize()
        with self._lock:
            if self._running:
                self._calibrating = False
                self._calibration_progress = 1.0
        return self.get_status()

    def get_status(self) -> CVStatusResponse:
        with self._lock:
            return CVStatusResponse(
                running=self._running,
                session_id=self._session_id,
                calibrating=self._calibrating,
                calibration_progress=self._calibration_progress,
                fps=self._fps,
                latest_point=self._latest_point,
                points_count=self._points_count,
                error=self._error,
            )

    def _capture_loop(
        self,
        session_id: str,
        on_metric: Callable[[str, CVMetricPoint], None],
        camera_index: int,
        video_path: Optional[str],
    ) -> None:
        cap = None
        engine: Optional[WebcamConfusionEngine] = None
        try:
            if video_path:
                cap = cv2.VideoCapture(video_path)
            else:
                cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(camera_index)

            if cap is None or not cap.isOpened():
                with self._lock:
                    self._running = False
                    self._calibrating = False
                    self._error = "无法打开摄像头或测试视频源，已自动退化为交互行为感知模式"
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            # 物理摄像头刚开启时先丢弃前 15 帧自动曝光/白平衡黑屏过渡帧，与 --demo 模式硬件稳态对齐
            if not video_path:
                for _ in range(15):
                    if self._stop_event.is_set():
                        break
                    cap.read()

            with self._engine_lock:
                if self._cached_engine is None:
                    self._cached_engine = WebcamConfusionEngine()
                else:
                    self._cached_engine.reset_session()
                engine = self._cached_engine

            target_dt = 1.0 / 30.0
            last_emit_ts = 0.0

            while not self._stop_event.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if video_path:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    with self._lock:
                        self._error = "摄像头视频流中断（请检查是否被其他程序占用）"
                        self._running = False
                    break

                v_time, s_luma, sampled_sid = self._current_video_time_and_luma()
                engine.update_screen_context(t0, screen_luma=s_luma)
                point, debug = engine.process_frame(frame, video_time=v_time, wall_ts=t0)
                del frame

                emit_now = not debug.calibrating and (t0 - last_emit_ts) >= 0.20
                with self._lock:
                    if sampled_sid != self._session_id:
                        continue  # 推理期间切换了课程，丢弃旧时间轴上的帧。
                    active_sid = sampled_sid or session_id
                    self._calibrating = debug.calibrating
                    self._calibration_progress = debug.calibration_progress
                    self._fps = debug.fps
                    self._latest_point = point
                    if emit_now:
                        self._points_count += 1

                if emit_now:
                    last_emit_ts = t0
                    on_metric(active_sid, point)

                elapsed = time.monotonic() - t0
                if target_dt - elapsed > 0.001:
                    time.sleep(target_dt - elapsed)
        except Exception as exc:  # pragma: no cover
            print(f"[ERROR] 端侧视觉推理线程异常退出: {exc}", file=sys.stderr)
            with self._lock:
                self._error = f"端侧视觉推理异常: {exc}"
                self._running = False
                self._calibrating = False
        finally:
            if cap is not None:
                cap.release()
            if engine is not None:
                engine.reset_session()


def draw_demo_hud(frame_bgr: np.ndarray, debug: FrameDebugInfo) -> np.ndarray:
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    pt = debug.point

    if debug.landmarks_px is not None:
        for idx in [33, 133, 263, 362, 70, 105, 107, 300, 334, 336, 61, 291, 152]:
            if idx < len(debug.landmarks_px):
                px, py = int(debug.landmarks_px[idx, 0]), int(debug.landmarks_px[idx, 1])
                cv2.circle(vis, (px, py), 2, (0, 255, 180), -1)

    overlay = vis.copy()
    cv2.rectangle(overlay, (12, 10), (425, 272), (18, 22, 32), -1)
    cv2.addWeighted(overlay, 0.80, vis, 0.20, 0, vis)

    cal_text = (
        f"Calibration(15s): {int(debug.calibration_progress * 100)}% ({debug.calibration_remaining_sec:.1f}s)"
        if debug.calibrating
        else f"Calibrated: LOCKED | Engine: {debug.model_mode}"
    )
    cal_color = (0, 210, 255) if debug.calibrating else (100, 245, 140)
    cv2.putText(vis, cal_text, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, cal_color, 1, cv2.LINE_AA)

    pulse_tag = " [APEX!]" if debug.is_apex_frame else (" [PULSE]" if debug.is_micro_pulse else "")
    cv2.putText(
        vis,
        f"Flow: {pt.flow_micro_score:.2f}{pulse_tag} | AU(1/4/7): {pt.au_confusion_score:.2f} | FPS: {debug.fps:.1f}",
        (22, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"MouthPress: {pt.mouth_press_score:.2f} | Freeze: {pt.cognitive_freeze_score:.2f} | HandFace: {pt.hand_on_face_score:.2f}",
        (22, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (190, 235, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Gaze: ({pt.gaze_x:.2f},{pt.gaze_y:.2f}) | Saccade: {pt.regressive_saccade_score:.2f} | Pupil+r: {pt.pupil_residual_score:.2f}",
        (22, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 255, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Pose Y/P/R: {pt.yaw:+.1f}/{pt.pitch:+.1f}/{pt.roll:+.1f} | Glare: {pt.glare_ratio*100:.0f}% | ConfQ: {pt.vis_confidence:.2f}",
        (22, 138),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (210, 220, 255),
        1,
        cv2.LINE_AA,
    )

    away_color = (70, 90, 255) if pt.is_away else (120, 235, 130)
    away_str = "YES (Filtered -> 0.0)" if pt.is_away else ("NO (In-Screen)" if debug.face_detected else "NO FACE")
    cv2.putText(vis, f"Away: {away_str}", (22, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.50, away_color, 2 if pt.is_away else 1, cv2.LINE_AA)

    bar_color = (80, 220, 120) if pt.s_cv_calibrated < 0.45 else ((0, 190, 255) if pt.s_cv_calibrated < 0.70 else (70, 80, 255))
    cv2.putText(vis, f"S_cv(Confusion): {pt.s_cv_calibrated:.2f}", (22, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.58, bar_color, 2, cv2.LINE_AA)
    cv2.rectangle(vis, (22, 216), (402, 236), (65, 70, 80), -1)
    fill_w = int(round(380 * float(np.clip(pt.s_cv_calibrated, 0.0, 1.0))))
    if fill_w > 0:
        cv2.rectangle(vis, (22, 216), (22 + fill_w, 236), bar_color, -1)

    if debug.roi_gray is not None:
        roi_bgr = cv2.cvtColor(debug.roi_gray, cv2.COLOR_GRAY2BGR)
        rh, rw = roi_bgr.shape[:2]
        if w > rw + 24 and h > rh + 36:
            x0, y0 = w - rw - 16, 28
            vis[y0 : y0 + rh, x0 : x0 + rw] = roi_bgr
            cv2.rectangle(vis, (x0 - 1, y0 - 1), (x0 + rw + 1, y0 + rh + 1), (0, 220, 180), 1)
            cv2.putText(vis, "De-Glared ROI (CLAHE)", (x0 - 12, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 180), 1, cv2.LINE_AA)

    cv2.putText(
        vis,
        "Press 'q' or ESC to quit | Privacy: In-Memory Only (Zero Frame Saved)",
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return vis


def run_cli_demo(
    video_path: Optional[str] = None,
    camera_index: int = 0,
    max_frames: int = 0,
    headless: bool = False,
) -> int:
    if video_path:
        cap = cv2.VideoCapture(video_path)
        source_desc = f"video={video_path}"
    else:
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
        source_desc = f"camera_index={camera_index}"

    if not cap.isOpened():
        print(
            f"[ERROR] 无法打开视频源 ({source_desc})。若当前机器未连接摄像头，请使用 --video <test.mp4> 运行离线测试模式。",
            file=sys.stderr,
        )
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    engine = WebcamConfusionEngine()
    print(f"[INFO] 端侧 CV 引擎已启动 ({source_desc} | Mode={engine._dl_runtime.mode_name}) | 内存零落盘保护已开启")

    frame_idx = 0
    start_wall = time.monotonic()
    try:
        while True:
            t0 = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                if video_path and max_frames > 0 and frame_idx < max_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            video_sec = time.monotonic() - start_wall
            point, debug = engine.process_frame(frame, video_time=video_sec, wall_ts=t0)
            frame_idx += 1

            if frame_idx == 1 or frame_idx % 30 == 0:
                print(
                    f"[Frame {frame_idx:04d} | t={point.video_time:5.1f}s | {debug.model_mode}] "
                    f"Calib={int(debug.calibration_progress*100):3d}% | "
                    f"Flow={point.flow_micro_score:.2f} | AU={point.au_confusion_score:.2f} | "
                    f"Mouth={point.mouth_press_score:.2f} | Freeze={point.cognitive_freeze_score:.2f} | "
                    f"Away={point.is_away} | S_cv={point.s_cv_calibrated:.2f} | FPS={debug.fps:.1f}"
                )

            if not headless:
                hud = draw_demo_hud(frame, debug)
                cv2.imshow("End-Side CV Confusion Demo (30 FPS)", hud)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                elapsed = time.monotonic() - t0
                if elapsed < (1.0 / 30.0):
                    time.sleep(max(0.0, (1.0 / 30.0) - elapsed))

            del frame

            if max_frames > 0 and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        engine.close()
        if not headless:
            cv2.destroyAllWindows()

    print(f"[OK] 演示结束，共处理 {frame_idx} 帧，零原始图像落盘。")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="30 FPS 端侧多部位抗反光与深度学习困惑感知引擎")
    parser.add_argument("--demo", action="store_true", help="打开本地摄像头实时叠加显示多部位困惑感知面板")
    parser.add_argument("--video", type=str, default=None, help="离线视频测试路径")
    parser.add_argument("--camera", type=int, default=0, help="摄像头设备索引，默认 0")
    parser.add_argument("--max-frames", type=int, default=0, help="处理指定帧数后自动退出")
    parser.add_argument("--headless", action="store_true", help="无 GUI 窗口模式")
    args = parser.parse_args()

    if not args.demo and not args.video:
        parser.print_help()
        sys.exit(0)

    sys.exit(
        run_cli_demo(
            video_path=args.video,
            camera_index=args.camera,
            max_frames=args.max_frames,
            headless=args.headless,
        )
    )


if __name__ == "__main__":
    main()
