# Video Confusion Review · 跨站在线视频学习困惑判别与精准回看系统 (V2 深度学习版)

面向任意 HTML5 在线视频学习网站（B 站、YouTube、MOOC、高校录播及本地测试页）的细粒度学习困惑判别与复习推荐系统，由 **~42M 双流时空对比解耦网络（PyTorch CUDA + 师生蒸馏）**、**本地 30 FPS 内存推理服务（FastAPI）** 与 **Chrome Manifest V3 跨站扩展** 组成。

> **隐私安全承诺**：日常看课时所有摄像头视觉推理均严格在本地进程内存中完成，单帧即算即焚，**严禁保存或上传任何原始人脸视频帧或面部指标**。可选的 AI 课程讲解功能仅在用户主动点击确认（或为当前课程单次开启课后自动讲解）后，向后端配置的模型接口发送**纯课程字幕/讲义文本、用户提问及可选的单帧课件视频画面**（内存重编码并清除图片元数据），绝不包含任何摄像头数据、面部特征、网页 URL 或浏览记录。

---

## 1. V2 核心深度学习架构（~42M 参数）

1. **多部位抗反光特征增强 (`backend/cv_engine/`)**：
   - `signal_enhancer.py`：镜片屏幕白光反光掩码修复 (`cv2.inpaint`) + `CLAHE` 增强 + `0.4–4.0 Hz` 巴特沃斯微动作带通放大 + `224×224×3` 二维有限光学应变张量图；
   - `holistic_cues.py`：提取 **7 解剖分区特征**（眉心挤压、左/右眼周眨眼爆发、面中、不受镜框遮挡的口唇紧抿咬唇、头姿前倾与 **2–4s 认知冻结定格**、托腮/挠头手脸交互）；
   - `gaze_and_screen.py`：根据头姿和虹膜位置估计屏幕视线、水平回扫率、离屏状态与瞳孔残差。
2. **双流四态监督对比解耦网络 (`backend/dl_models/`)**：
   - **主力教师网 (`TwoStreamConfusionTeacherNet`, ~43.44M 参数)**：`ConvNeXt-Tiny` 空间流 + `4层8头 ST-GAT` 解剖图注意力 + 15s 隐空间中性原型减法 + `MS-TCN (d=1,2,4,8)` + `3层 Temporal Transformer`，联合 `Ordinal Focal Loss` 与 `SupCon` 四态对比解耦损失（区分 **真困惑 / 认真专注 / 无聊走神 / 说话反光伪影**），内置 `Grad-CAM` 与 7 部位贡献权重导出；
   - **轻量蒸馏学生网 (`LightweightConfusionStudentNet`, ~2.54M 参数)**：由 42M 教师网跨尺度蒸馏，兼顾无独显核显电脑 30FPS 实时运行；
   - **动态跨模态门控 (`ugmu_fusion.py`)**：按镜片反光/照度置信度动态切换视觉与鼠标微行为主导权，并支持课后点击卡片 (`click_rec`) 在线个性化校准。

---

## 2. 快速启动与训练配置

### 日常省内存一键启动（无需打开 PyCharm）
直接双击项目根目录下的 **`一键启动后端服务_省内存版.bat`**，即可在极低内存占用下启动本地 `http://127.0.0.1:8765` 服务（后台预热 MediaPipe 与选中的推理模型），配合 Chrome 插件跨站观看 B 站、超星学习通、中国大学 MOOC 等任意 HTML5 网课。

在 PowerShell 中可先设置 `$env:VCR_MODEL_PREFER = "onnx"`、`"student"` 或 `"teacher"` 再启动后端。未设置时，CUDA 可用显存 ≥ 4 GiB 优先 43.44M 教师网，CPU/低显存环境优先加载已导出的 **2.54M 蒸馏学生网 ONNX (`backend/checkpoints/student_distilled.onnx`)**，权重缺失时自动回退至 PyTorch 权重。每帧进行眉眼微光流检测，并按与 DAiSEE 训练一致的 `0.75s` 时间间隔采样全脸应变与 7 节点特征（12 帧覆盖约 9 秒窗口）。可通过 `.\.venv\Scripts\python.exe backend\training\export_student_onnx.py` 重新导出并校验 ONNX 模型。

### PyCharm 一键运行与训练项（已排除 `data/` 大目录索引防卡顿）
用 PyCharm 打开项目，右上角运行配置下拉框预置了完整启动项：

1. **1. 启动后端服务 (FastAPI)**：后台预热选中的模型，监听 `http://127.0.0.1:8765`（内置答辩演示大屏 `http://127.0.0.1:8765/demo` 与插件联调页 `http://127.0.0.1:8765/player`）；
2. **2. 端侧CV实时演示 (`--demo`)**：打开本地摄像头 HUD 面板，实时查看当前模型、去反光率、抿嘴/定格/托腮、视线回扫、瞳孔残差与 `S_cv`；
3. **3. 运行单元测试 (`pytest`)** & **4. 运行消融实验 (`ablation_eval`)**；
4. **5. 训练42M模型-GPU快速验证 (`--smoke-test`)**：免等待数据下载，直接验证 RTX 4080 混合精度训练与师生蒸馏全链路；
5. **6. 训练42M模型-正式DAiSEE数据集** / **7. 快速拉取真实DAiSEE精选集并训练**；
6. **8. 一键下载全量DAiSEE并全自动训练 (9068段·挂机版)**：内置 **32 线程 HTTP Range 分片并发下载器**（支持断点续传与目录联接秒级挂载），免登录拉取全量 9,068 段真人视频并自动完成 10 进程特征预提取、四态均衡采样训练与学生网蒸馏。

---

## 3. 跨站浏览器插件特性 (`extension/`)

- **全平台与多层 `iframe` 穿透 (`all_frames: true`)**：兼容 B 站、YouTube、超星学习通、中国大学 MOOC 等顶层或嵌套 `<iframe>` 播放器，点开插件弹窗支持**免刷新自动热注入 (`chrome.scripting`)**，首屏展示实时视觉信号分数、最近 60 秒趋势、暂停/回退次数与当前倍速，并可展开查看微表情、抿嘴、视线回移、可见度与帧率明细（注：实时视觉分与课后综合排序分均不代表“未理解概率”）；
- **真实课程自适应分段与 5s 峰值锚定**：自动提取页面真实课程标题、分 P 标题、简介时间戳章节与实时 CC 字幕；对无字幕课程按真实微表情/回拖/暂停峰值锚定疑难区间（自动向前回溯 6 秒引入句），并严格对齐真实媒体总时长边界；
- **无打扰课中轻提示与课后集中复习报告（方案 C）**：
  - **课中轻提示**：当校准后视觉信号连续 5 秒偏高（`vis_confidence ≥ 0.6` 且 `s_cv_calibrated ≥ 0.70`）或 30 秒内两次回退到相近位置时，弹出可忽略的“这段需要讲解吗？”气泡（8 秒自动消失、90 秒冷却、不自动暂停或调用模型）；点击后可预览并编辑 `[t-30s, t+10s]` 字幕材料、补充问题或单次预览当前课件画面后再发送；
  - **课后复习报告**：视频结束或手动请求时生成 Top-2 重点报告，复用课中在途/已完成讲解以避免重复计费，支持一键精准回看（回传 `click_rec` 在线个性化反馈）及补齐缺失片段讲解；关闭报告或切换课程即刻取消在途请求并销毁会话缓存。

### 可选：配置 AI 课程讲解服务（兼容 OpenAI Chat Completions）

AI 讲解默认关闭外部调用；未配置环境变量时不影响本地视觉感知、Top-2 排序与跳转回看。如需启用讲解，请在启动后端前于服务端设置环境变量（客户端不可指定上游地址，且 `/api/explain` 仅接受当前本地扩展来源与短期会话令牌）：

```powershell
$env:VCR_LLM_API_BASE = "https://your-llm-endpoint.example.com/v1"   # 仅支持 HTTPS 或本机回环 HTTP
$env:VCR_LLM_API_KEY  = "sk-..."
$env:VCR_LLM_MODEL    = "your-model-name"
$env:VCR_LLM_VISION   = "0"                                          # 设为 "1" 时启用课中单帧课件截图支持
```

---

## 4. 命令行手动拉取 DAiSEE 与训练步骤

1. 免登录高速拉取全量 DAiSEE 并自动提取特征与训练：
   ```powershell
   .\.venv\Scripts\python.exe backend\training\download_daisee.py --mode full --auto-train --epochs 25
   ```
2. 或单独运行多进程特征预提取与 GPU 训练：
   ```powershell
   .\.venv\Scripts\python.exe backend\training\preprocess_daisee.py --daisee-root data\DAiSEE --out-dir data\daisee_cache --seq-len 12
   .\.venv\Scripts\python.exe backend\training\train_confusion.py --daisee-root data\DAiSEE --cache-dir data\daisee_cache --epochs 25 --batch-size 16 --pretrained
   ```

---

## 5. 评估口径与实测基准（严格区分公开验证集、内置场景与真实试采）

1. **DAiSEE 公开验证集单模态视觉基准**（`data/daisee_cache`，Train 5,358 段 / 69 人，Validation 1,429 段 / 19 人，参与者零重叠；正例口径 `confusion >= 1` 共 487 段；不含个人基线校准、动作规则或播放行为融合）：
   - 原 `best_teacher_42m.pt` (43.44M)：`AUC(>=1)=0.5146`、`AP=0.3538`、`AUC(>=2)=0.4666`、`F1@0.48=0.2271`（Recall `16.8%`）
   - 原 `student_distilled.onnx` (2.54M，与 `.pt` 最大误差 `1.22e-6`)：`AUC(>=1)=0.5715`、`AP=0.3984`、`AUC(>=2)=0.5326`、`F1@0.48=0.2109`（Recall `14.0%`）
   - P1 可控消融（独立保存于 `backend/checkpoints/experiments/`，不覆盖旧权重）：
     - `node_ordinal_only` (73K 纯 7 节点时序)：`AUC(>=1)=0.5463`、`AP=0.3837`、**`AUC(>=2)=0.6133`**、`F1@0.48=0.3391`
     - `student_ordinal_4state` (2.54M)：**`AUC(>=1)=0.5729`**、**`AP=0.4031`**、`AUC(>=2)=0.5397`、`F1@0.48=0.3858`（Prec `40.6%`）
     - `student_ordinal_4state_supcon` (2.54M)：`AUC(>=1)=0.5684`、`AP=0.3973`、`AUC(>=2)=0.5475`、**`F1@0.48=0.3949`**（Recall `41.3%`）
   - **在线推理修正**：诊断证实 `quality_head` 未受显式质量监督（验证集输出 `std=0.0226`），在线融合已改为仅由可测光学画质 `vis_conf` 控制深度权重（上限 `0.48`）。
2. **6 个内置场景排序消融**（`.\.venv\Scripts\python.exe -m backend.eval.ablation_eval`，视觉分已给定，非真实用户试采）：
   - `行为 + 课程先验`：Hit@1 `5/6 (83.3%)`、Hit@2 `5/6 (83.3%)`、全体 MAE `84.00s`、命中 MAE `8.20s`
   - `视觉 + 课程先验`：Hit@1 `5/6 (83.3%)`、Hit@2 `6/6 (100.0%)`、全体 MAE `54.33s`、命中 MAE `4.60s`
   - `多模态融合`：Hit@1 `6/6 (100.0%)`、Hit@2 `6/6 (100.0%)`、全体 MAE `2.83s`、命中 MAE `2.83s`
3. **真实个人试采评估入口（P2 待采集）**：
   - 运行 `.\.venv\Scripts\python.exe -m backend.eval.personal_study_eval --input <trial.json>`，详见 [P2_PERSONAL_TRIAL_PROTOCOL.md](docs/P2_PERSONAL_TRIAL_PROTOCOL.md)。
