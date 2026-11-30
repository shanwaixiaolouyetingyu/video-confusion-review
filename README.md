# Video Confusion Review · 跨站在线视频学习困惑判别与精准回看系统 (V2 深度学习版)

面向任意 HTML5 在线视频学习网站（B 站、YouTube、MOOC、高校录播及本地测试页）的细粒度学习困惑判别与复习推荐系统，由 **~42M 双流时空对比解耦网络（PyTorch CUDA + 师生蒸馏）**、**本地 30 FPS 内存推理服务（FastAPI）** 与 **Chrome Manifest V3 跨站扩展** 组成。

> **隐私安全承诺**：日常看课时所有视觉推理均严格在本地进程内存中完成，单帧即算即焚，**严禁保存或上传任何原始人脸视频帧**。

---

## 1. V2 核心深度学习架构（~42M 参数）

1. **多部位抗反光特征增强 (`backend/cv_engine/`)**：
   - `signal_enhancer.py`：镜片屏幕白光反光掩码修复 (`cv2.inpaint`) + `CLAHE` 增强 + `0.4–4.0 Hz` 巴特沃斯微动作带通放大 + `224×224×3` 二维有限光学应变张量图；
   - `holistic_cues.py`：提取 **7 解剖分区特征**（眉心挤压、左/右眼周眨眼爆发、面中、不受镜框遮挡的口唇紧抿咬唇、头姿前倾与 **2–4s 认知冻结定格**、托腮/挠头手脸交互）；
   - `gaze_and_screen.py`：头姿耦合虹膜 **5 点屏幕视线投影**、公式回扫率、耦合 `<video>` 实时画面亮度扣除对光反射的 **认知瞳孔残差**，以及课件版面公式框对齐。
2. **双流四态监督对比解耦网络 (`backend/dl_models/`)**：
   - **主力教师网 (`TwoStreamConfusionTeacherNet`, ~43.3M 参数)**：`ConvNeXt-Tiny` 空间流 + `4层8头 ST-GAT` 解剖图注意力 + 15s 隐空间中性原型减法 + `MS-TCN (d=1,2,4,8)` + `3层 Temporal Transformer`，联合 `Ordinal Focal Loss` 与 `SupCon` 四态对比解耦损失（区分 **真困惑 / 认真专注 / 无聊走神 / 说话反光伪影**），内置 `Grad-CAM` 与 7 部位贡献权重导出；
   - **轻量蒸馏学生网 (`LightweightConfusionStudentNet`, ~3.8M 参数)**：由 42M 教师网跨尺度蒸馏，兼顾无独显核显电脑 30FPS 实时运行；
   - **动态跨模态门控 (`ugmu_fusion.py`)**：按镜片反光/照度置信度动态切换视觉与鼠标微行为主导权，并支持课后点击卡片 (`click_rec`) 在线个性化校准。

---

## 2. 在 PyCharm 中一键训练与运行

用 PyCharm 打开 `C:\Users\13172\PycharmProjects\video-confusion-review`，右上角运行配置下拉框已预置 **7 个一键启动项**：

1. **5. 训练42M模型-GPU快速验证 (`--smoke-test`)**：免等待数据下载，直接调用本机 **RTX 4080 GPU (FP16)** 跑通 42M 教师网训练 + 学生网知识蒸馏 + 导出曲线/混淆矩阵/7部位权重图并生成 `backend/checkpoints/best_teacher_42m.pt`！
2. **7. 预处理DAiSEE视频特征缓存**：将官方 DAiSEE 视频集一次性提取为紧凑去反光应变张量 `.pt` 缓存；
3. **6. 训练42M模型-正式DAiSEE数据集**：在真实 DAiSEE 数据集上执行完整 35 轮混合精度端到端训练；
4. **1. 启动后端服务 (FastAPI)**：自动检测并加载 `best_teacher_42m.pt`（GPU 30FPS 实时推理），监听 `http://127.0.0.1:8765`；
5. **2. 端侧CV实时演示 (`--demo`)**：打开本地摄像头 HUD 面板，实时查看 `42M-Teacher(CUDA)`、去反光率、抿嘴/定格/托腮、视线回扫、瞳孔残差与 `S_cv`；
6. **3. 运行单元测试 (`pytest`)** & **4. 运行消融实验 (`ablation_eval`)**。

---

## 3. 正式 DAiSEE 数据集放置与训练步骤

1. 下载公开数据集 **DAiSEE** 解压至项目下 `data/DAiSEE/`，目录结构如下：
   ```text
   video-confusion-review/data/DAiSEE/
   ├── DataSet/
   │   ├── Train/
   │   ├── Validation/
   │   └── Test/
   └── Labels/
       ├── TrainLabels.csv
       ├── ValidationLabels.csv
       └── TestLabels.csv
   ```
2. （推荐提速）运行一次性张量预提取（支持断点续跑）：
   ```powershell
   .\.venv\Scripts\python.exe backend\training\preprocess_daisee.py --daisee-root data\DAiSEE --out-dir data\daisee_cache --seq-len 16
   ```
3. 启动 RTX 4080 混合精度训练与师生蒸馏（训练完成后权重自动保存在 `backend/checkpoints/`，图表保存在 `backend/checkpoints/plots/`）：
   ```powershell
   .\.venv\Scripts\python.exe backend\training\train_confusion.py --daisee-root data\DAiSEE --cache-dir data\daisee_cache --epochs 35 --batch-size 12 --pretrained
   ```
