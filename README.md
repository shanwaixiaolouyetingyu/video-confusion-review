# Video Confusion Review · 跨站在线视频学习困惑定位与复习推荐系统

面向任意 HTML5 在线视频学习网站（B 站、YouTube、MOOC、高校录播及本地测试页）的个人学习困惑定位与一键回看推荐系统，由 **本地端侧 Python 30 FPS 视觉融合服务（FastAPI）** 与 **Chrome Manifest V3 跨站扩展** 组成。

> **隐私安全承诺**：所有端侧视觉推理（人脸关键点、Blendshapes 动作单元、眉眼 ROI 稠密光流与三维头姿）均严格在本地进程内存中实时计算，处理完单帧立即释放，**严禁保存或上传任何原始人脸视频帧**。

---

## 1. 项目目录结构

```text
video-confusion-review/
├── README.md
├── test_player.html                 # 本地 HTML5 跨站联调测试页
├── test_lecture.webm                # 内置 12 分钟（4 章节）测试课程视频流
├── backend/
│   ├── requirements.txt
│   ├── main.py                      # FastAPI 服务入口（REST + WebSocket 实时状态，默认 127.0.0.1:8765）
│   ├── schemas.py                   # Pydantic 数据契约
│   ├── models/
│   │   └── face_landmarker.task     # 本地 MediaPipe Face Landmarker 模型文件
│   ├── cv_engine/
│   │   ├── webcam_tracker.py        # 30 FPS 采集 + MediaPipe + 眉眼 ROI 光流 + 头姿 + 15s 基线校准
│   │   └── optical_flow.py          # Farneback 稠密光流幅值、局部空间应变与微表情 Apex 检测
│   ├── segmenter/
│   │   ├── video_segmenter.py       # 字幕语义切分 / 视觉 SSIM 切页 / 2–4s 句首回溯校准
│   │   └── mock_course.json         # 内置测试课程（图像卷积、边缘检测、阈值分割、形态学处理）
│   ├── fusion/
│   │   └── confusion_ranker.py      # 5s 滑窗多模态融合 + 噪声剔除 + 冷启动退化 + MMR Top-2 重排
│   ├── eval/
│   │   ├── ablation_eval.py         # 消融实验评估（仅行为 vs 仅CV vs 多模态融合：Hit@1 / Hit@2 / MAE）
│   │   └── sample_eval_dataset.json # 标注测试数据集
│   └── tests/
│       └── test_backend.py          # Pytest 单元与接口集成测试套件
└── extension/
    ├── manifest.json                # Chrome Extension Manifest V3
    ├── content.js                   # 自动挂载主 <video>、微行为去噪埋点、课后 Top-2 悬浮跳转卡片
    ├── background.js                # 本地服务通信桥接与可选 tabCapture 音频流桥接
    ├── overlay.css                  # 课后复习推荐浮层样式
    └── popup/
        ├── popup.html               # 30 FPS 摄像头感知开关、15s 校准进度、手动触发推荐
        └── popup.js
```

---

## 2. 在 PyCharm 中一键运行

用 PyCharm 直接打开项目根目录 `C:\Users\13172\PycharmProjects\video-confusion-review`：
- 已自动绑定本地 `.venv` Python 虚拟环境；
- 右上角运行配置下拉框已预置 4 个一键启动项：
  1. **1. 启动后端服务 (FastAPI)**：启动 `http://127.0.0.1:8765` 本地多模态服务；
  2. **2. 端侧CV实时演示 (--demo)**：打开本地摄像头 30 FPS 实时预览窗口，叠加显示 `Calibration(15s) / Flow / AU / HeadPose / Away / S_cv`；
  3. **3. 运行单元测试 (pytest)**：执行全部后端算法与 API 回归测试；
  4. **4. 运行消融实验 (ablation_eval)**：输出三组消融对比指标表格。

---

## 3. 命令行分阶段运行指南

在项目根目录下使用 `.venv` 运行：

```powershell
# 阶段 1：端侧 CV 实时摄像头演示（按 q 或 ESC 退出）
.\.venv\Scripts\python.exe backend\cv_engine\webcam_tracker.py --demo

# 若当前环境无物理摄像头，支持离线视频测试模式：
.\.venv\Scripts\python.exe backend\cv_engine\webcam_tracker.py --video test_lecture.webm --max-frames 60 --headless

# 阶段 2：运行 pytest 单元测试与启动 FastAPI 服务
.\.venv\Scripts\python.exe -m pytest backend\tests -v
.\.venv\Scripts\python.exe backend\main.py

# 阶段 4：运行消融实验对比评估（支持 --input 自定义标注集）
.\.venv\Scripts\python.exe backend\eval\ablation_eval.py
```

---

## 4. Chrome 跨站扩展加载与联调步骤

1. 打开 Chrome 浏览器，在地址栏访问 `chrome://extensions/`；
2. 打开右上角的 **开发者模式（Developer mode）** 开关；
3. 点击左上角 **加载已解压的扩展程序（Load unpacked）**，选择本项目下的 `extension` 文件夹；
   - *提示*：若希望通过本地 `file://` 双击打开 `test_player.html`，请在插件详情页勾选 **允许访问文件网址（Allow access to file URLs）**；
4. 确保已启动 `backend/main.py` 后，在浏览器访问：
   - 本地联调测试台：`http://127.0.0.1:8765/player`（或直接打开 `test_player.html`）；
   - 或任意在线视频页面（如 B 站、YouTube 等含 `<video>` 的网课页面）；
5. 点击浏览器右上角扩展图标可开启 **30 FPS 端侧摄像头感知**（前 15 秒自动完成个人中性基线校准），观看结束或点击 **生成本节 Top-2 复习建议** 时，视频右下角将弹出 2 张候选复习卡片，点击任意卡片即刻精准跳回对应讲解起点（`video.currentTime = start_sec`）并记录 `click_rec` 隐式反馈。
