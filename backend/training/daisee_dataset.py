from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from backend.cv_engine.holistic_cues import AnatomicalNodeExtractor
from backend.cv_engine.signal_enhancer import compute_optical_strain_rgb, remove_specular_glare_and_clahe


def map_daisee_row_to_4state(boredom: int, engagement: int, confusion: int, frustration: int) -> int:
    """
    将 DAiSEE 官方四维标签 (0..3) 映射为四态监督对比解耦类别：
      0: 真困惑 (Confused)
      1: 认真专注 (Engaged)
      2: 无聊走神 (Bored)
      3: 挫败/剧烈动作伪影 (Frustrated / Artifact)
    """
    if confusion >= 2 or (confusion == 1 and boredom <= 1 and frustration <= 1):
        return 0
    if boredom >= 2:
        return 2
    if frustration >= 2:
        return 3
    return 1


class CachedDAiSEEDataset(Dataset):
    """读取由 preprocess_daisee.py 预提取落盘的紧凑 .pt 张量序列分片（极速吞吐）。"""

    def __init__(self, cache_dir: Path, split: str = "Train") -> None:
        self.split_dir = Path(cache_dir) / split
        self.files = sorted(self.split_dir.glob("*.pt"))
        if not self.files:
            raise FileNotFoundError(f"未在 {self.split_dir} 下找到预处理 .pt 样本，请先运行 preprocess_daisee.py")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = torch.load(self.files[idx], map_location="cpu", weights_only=False)
        # 保持 uint8 传输，在 GPU 端一次性转 float32，节省 4 倍内存带宽与多进程拷贝开销
        imgs = sample["strain_imgs"]
        nodes = sample["node_feats"].float()
        conf_lvl = torch.tensor(int(sample["confusion"]), dtype=torch.long)
        state_lbl = torch.tensor(int(sample["four_state"]), dtype=torch.long)
        return {
            "strain_imgs": imgs,
            "node_feats": nodes,
            "confusion_level": conf_lvl,
            "four_state": state_lbl,
        }


class RawDAiSEEVideoDataset(Dataset):
    """
    直接读取官方 DAiSEE 原始目录结构，支持 ConvNeXt-Tiny 端到端视频微调：
      <daisee_root>/
        ├── DataSet/
        │   ├── Train/<UserID>/<ClipID>/<ClipID>.avi (.mp4)
        │   ├── Validation/...
        │   └── Test/...
        └── Labels/
            ├── TrainLabels.csv
            ├── ValidationLabels.csv
            └── TestLabels.csv
    """

    def __init__(
        self,
        daisee_root: Path,
        split: str = "Train",
        seq_len: int = 16,
        img_size: int = 224,
    ) -> None:
        self.root = Path(daisee_root)
        self.split = split
        self.seq_len = seq_len
        self.img_size = img_size

        csv_path = self.root / "Labels" / f"{split}Labels.csv"
        video_root = self.root / "DataSet" / split
        if not csv_path.exists():
            raise FileNotFoundError(f"找不到 DAiSEE 标签文件: {csv_path}")

        video_lookup: Dict[str, Path] = {}
        for ext in ("*.avi", "*.mp4"):
            for vp in video_root.rglob(ext):
                video_lookup[vp.name] = vp
                video_lookup[vp.stem] = vp

        self.records: List[Tuple[Path, int, int]] = []
        with csv_path.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for raw_row in reader:
                row = {k.strip(): (v or "").strip() for k, v in raw_row.items() if k}
                clip_id = row.get("ClipID", "")
                vp = video_lookup.get(clip_id) or video_lookup.get(Path(clip_id).stem)
                if vp is None:
                    continue
                b_v = int(row.get("Boredom") or 0)
                e_v = int(row.get("Engagement") or 2)
                c_v = int(row.get("Confusion") or 0)
                f_v = int(row.get("Frustration") or 0)
                state_4 = map_daisee_row_to_4state(b_v, e_v, c_v, f_v)
                self.records.append((vp, c_v, state_4))

        if not self.records:
            raise RuntimeError(f"在 {video_root} 中未匹配到任何有效视频片段")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        vpath, conf_lvl, state_4 = self.records[idx]
        cap = cv2.VideoCapture(str(vpath))
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        indices = np.linspace(0, max(0, total_frames - 1), self.seq_len, dtype=int)

        frames_gray: List[np.ndarray] = []
        glare_ratios: List[float] = []
        last_valid = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        target_set = set(indices.tolist())
        curr_idx = 0
        sampled_bgr: Dict[int, np.ndarray] = {}
        while cap.isOpened() and len(sampled_bgr) < len(target_set):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if curr_idx in target_set:
                h, w = frame.shape[:2]
                # 裁剪中心人脸区域并去反光增强
                cx1, cy1 = int(w * 0.22), int(h * 0.12)
                cx2, cy2 = int(w * 0.78), int(h * 0.88)
                crop = cv2.resize(frame[cy1:cy2, cx1:cx2], (self.img_size, self.img_size))
                sampled_bgr[curr_idx] = crop
                last_valid = crop
            curr_idx += 1
        cap.release()

        strain_seq: List[np.ndarray] = []
        node_seq: List[np.ndarray] = []
        prev_g: Optional[np.ndarray] = None

        for frame_i in indices:
            crop = sampled_bgr.get(int(frame_i), last_valid)
            clean_res = remove_specular_glare_and_clahe(crop)
            strain_rgb, energy = compute_optical_strain_rgb(
                prev_g, clean_res.cleaned_gray, out_size=(self.img_size, self.img_size)
            )
            prev_g = clean_res.cleaned_gray
            strain_seq.append(strain_rgb.transpose(2, 0, 1))  # (3, H, W)
            glare_ratios.append(clean_res.glare_ratio)

            # 轻量区域统计填充 7x16 节点向量（若未运行离线精细关键点预提取时的快速回退）
            nf = np.zeros((7, 16), dtype=np.float32)
            nf[0, 0] = min(1.0, energy * 1.5)
            nf[5, 6] = float(np.exp(-energy * 4.0))
            node_seq.append(nf)

        imgs_t = torch.from_numpy(np.stack(strain_seq, axis=0)).float() / 255.0
        nodes_t = torch.from_numpy(np.stack(node_seq, axis=0)).float()
        return {
            "strain_imgs": imgs_t,
            "node_feats": nodes_t,
            "confusion_level": torch.tensor(conf_lvl, dtype=torch.long),
            "four_state": torch.tensor(state_4, dtype=torch.long),
        }


class SyntheticConfusionDataset(Dataset):
    """
    内置四态高拟真训练验证集生成器（用于 --smoke-test 免等待立即验证 RTX 4080 GPU 训练、
    四态对比解耦收敛、师生知识蒸馏与可视化出图全流程）。
    模拟四种精细子模式：
      - State 0 (真困惑): 包含『眉心挤压型』、『抿嘴托腮型』、『认知定格+回扫型』三类异构正样本！
      - State 1 (认真专注): 前倾但无非刚性挤压、运动平稳
      - State 2 (无聊走神): 眼睑下垂、低唤醒慢漂移
      - State 3 (说话/镜片反光伪影): 口部大幅张合或全局闪烁，非困惑
    """

    def __init__(
        self,
        num_samples: int = 160,
        seq_len: int = 12,
        img_size: int = 224,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.img_size = img_size
        self.rng = np.random.RandomState(seed)
        self.labels_4state = [i % 4 for i in range(num_samples)]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rng = np.random.RandomState(1000 + idx)
        state = self.labels_4state[idx]
        t_len = self.seq_len
        sz = self.img_size

        imgs = rng.uniform(0.02, 0.10, size=(t_len, 3, sz, sz)).astype(np.float32)
        nodes = rng.normal(0.05, 0.04, size=(t_len, 7, 16)).astype(np.float32)

        if state == 0:
            # 真困惑：随机抽样三种不同人群的困惑表达习惯，测试 SupCon 聚合异构困惑的能力
            conf_lvl = int(rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))
            subtype = idx % 3
            if subtype == 0:
                # 亚型A：眉心挤压 + 视线回扫
                imgs[3:9, 0, sz // 5 : sz // 2, sz // 4 : 3 * sz // 4] += 0.65
                nodes[3:9, 0, :4] += 0.72
                nodes[3:9, 1:3, 5] += 0.68
            elif subtype == 1:
                # 亚型B：不皱眉，但抿嘴咬唇 + 手部托腮 + 前倾
                imgs[2:10, 1, 2 * sz // 3 :, sz // 3 : 2 * sz // 3] += 0.62
                nodes[2:10, 4, :5] += 0.75
                nodes[2:10, 6, :3] += 0.80
                nodes[2:10, 5, 3] += 0.60
            else:
                # 亚型C：2秒认知冻结定格 → 连眨爆发 + 瞳孔正残差
                imgs[6:9, 2, sz // 4 : sz // 2, sz // 4 : 3 * sz // 4] += 0.58
                nodes[1:6, 5, 6] += 0.85
                nodes[6:10, 1:3, 3] += 0.78
                nodes[3:9, 1:3, 6] += 0.62
        elif state == 1:
            # 认真专注：轻微前倾，无局部挤压，眼动平稳
            conf_lvl = 0
            imgs[:, 2, :, :] += 0.12
            nodes[:, 5, 3] += 0.35
            nodes[:, 1:3, 1] += 0.30
        elif state == 2:
            # 无聊走神：眼睑松弛低 EAR，头姿慢漂移
            conf_lvl = 0
            nodes[:, 1:3, 2] += 0.60
            nodes[:, 5, 0:2] += 0.55
        else:
            # 说话 / 打哈欠 / 反光伪影：面中与下颌大幅开合 (speech_artifact=1)
            conf_lvl = 0
            imgs[::2, :, 3 * sz // 5 :, :] += 0.70
            nodes[:, 3, 4] = 1.0
            nodes[:, 4, 7] += 0.75

        imgs = np.clip(imgs, 0.0, 1.0)
        nodes = np.clip(nodes, -1.0, 1.5)
        return {
            "strain_imgs": torch.from_numpy(imgs),
            "node_feats": torch.from_numpy(nodes),
            "confusion_level": torch.tensor(conf_lvl, dtype=torch.long),
            "four_state": torch.tensor(state, dtype=torch.long),
        }
