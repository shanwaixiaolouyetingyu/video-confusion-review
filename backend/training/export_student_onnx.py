"""将蒸馏后的 2.54M LightweightConfusionStudentNet 导出为跨平台 ONNX 模型并校验数值一致性。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.cv_engine.webcam_tracker import STUDENT_CKPT_PATH, STUDENT_ONNX_PATH
from backend.dl_models.confusion_net import LightweightConfusionStudentNet, count_parameters


class _StudentOnnxWrapper(nn.Module):
    """仅导出推理所需的两个标量/批次输出：confusion_prob 与 vis_quality。"""

    def __init__(self, student: LightweightConfusionStudentNet) -> None:
        super().__init__()
        self.student = student

    def forward(
        self, strain_imgs: torch.Tensor, node_feats: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.student(strain_imgs, node_feats, neutral_prototype=None)
        return out["confusion_prob"], out["vis_quality"]


def export_student_to_onnx(
    ckpt_path: Path = STUDENT_CKPT_PATH,
    onnx_path: Path = STUDENT_ONNX_PATH,
    opset: int = 17,
) -> dict:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到蒸馏学生网权重文件: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)["model_state"]
    student = LightweightConfusionStudentNet(pretrained_backbone=False)
    student.load_state_dict(state, strict=True)
    student.eval()
    _, params_m = count_parameters(student)

    wrapper = _StudentOnnxWrapper(student).eval()
    dummy_imgs = torch.rand(1, 8, 3, 224, 224, dtype=torch.float32)
    dummy_nodes = torch.rand(1, 8, 7, 16, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_imgs, dummy_nodes),
        str(onnx_path),
        input_names=["strain_imgs", "node_feats"],
        output_names=["confusion_prob", "vis_quality"],
        dynamic_axes={
            "strain_imgs": {0: "batch", 1: "seq_len"},
            "node_feats": {0: "batch", 1: "seq_len"},
            "confusion_prob": {0: "batch"},
            "vis_quality": {0: "batch"},
        },
        opset_version=opset,
        dynamo=False,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    max_prob_diff = 0.0
    max_qual_diff = 0.0
    for t_len in (4, 8, 12):
        test_imgs = torch.rand(1, t_len, 3, 224, 224, dtype=torch.float32)
        test_nodes = torch.rand(1, t_len, 7, 16, dtype=torch.float32)
        with torch.inference_mode():
            pt_prob, pt_qual = wrapper(test_imgs, test_nodes)
        ort_prob, ort_qual = sess.run(
            ["confusion_prob", "vis_quality"],
            {"strain_imgs": test_imgs.numpy(), "node_feats": test_nodes.numpy()},
        )
        max_prob_diff = max(max_prob_diff, float(np.max(np.abs(pt_prob.numpy() - ort_prob))))
        max_qual_diff = max(max_qual_diff, float(np.max(np.abs(pt_qual.numpy() - ort_qual))))

    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    return {
        "onnx_path": str(onnx_path),
        "params_m": params_m,
        "size_mb": size_mb,
        "max_prob_diff": max_prob_diff,
        "max_qual_diff": max_qual_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 2.54M 蒸馏学生网至 ONNX 并验证精度")
    parser.add_argument("--ckpt", type=Path, default=STUDENT_CKPT_PATH)
    parser.add_argument("--out", type=Path, default=STUDENT_ONNX_PATH)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    info = export_student_to_onnx(args.ckpt, args.out, opset=args.opset)
    print(
        f"[OK] 已导出蒸馏学生网 ONNX: {info['onnx_path']} "
        f"({info['params_m']}M params, {info['size_mb']} MB | "
        f"max_prob_diff={info['max_prob_diff']:.2e}, max_qual_diff={info['max_qual_diff']:.2e})"
    )


if __name__ == "__main__":
    main()
