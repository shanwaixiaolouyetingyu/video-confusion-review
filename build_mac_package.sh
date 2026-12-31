#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

LITE_VENV="$PROJECT_ROOT/.venv-lite-mac"
PY="$LITE_VENV/bin/python3"

if [ ! -x "$PY" ]; then
  echo "[1/4] 创建无 PyTorch 轻量化 macOS 打包虚拟环境 (.venv-lite-mac)..."
  python3 -m venv "$LITE_VENV"
fi

echo "[2/4] 安装轻量化推理与托盘依赖（不含 PyTorch）..."
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q \
  fastapi uvicorn pydantic numpy opencv-python-headless mediapipe \
  onnxruntime httpx pillow pystray pyinstaller

# 若本地尚未下载 MediaPipe 模型，自动拉取一次
if [ ! -f "backend/models/face_landmarker.task" ]; then
  echo "[INFO] 正在下载 MediaPipe face_landmarker.task..."
  mkdir -p backend/models
  curl -L -sS "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
    -o "backend/models/face_landmarker.task"
fi

ADD_ONNX=()
if [ -f "backend/checkpoints/student_distilled.onnx" ]; then
  ADD_ONNX=(--add-data "backend/checkpoints/student_distilled.onnx:backend/checkpoints")
fi

echo "[3/4] 运行 PyInstaller 打包 VideoConfusionReview.app..."
rm -rf build/lite-mac dist/VideoConfusionReview-macOS dist/VideoConfusionReview.app dist/VideoConfusionReview

"$PY" -m PyInstaller \
  --noconfirm \
  --clean \
  --onedir \
  --windowed \
  --name VideoConfusionReview \
  --workpath build/lite-mac \
  --distpath dist \
  --exclude-module torch \
  --exclude-module torchvision \
  --exclude-module torchaudio \
  --exclude-module pytest \
  --collect-data mediapipe \
  --collect-binaries mediapipe \
  --collect-binaries onnxruntime \
  --add-data "backend/models/face_landmarker.task:backend/models" \
  "${ADD_ONNX[@]}" \
  --add-data "backend/segmenter/mock_course.json:backend/segmenter" \
  --add-data "presentation_hub.html:." \
  --add-data "demo_showcase.html:." \
  --add-data "teacher_dashboard.html:." \
  --add-data "assets:assets" \
  --add-data "test_player.html:." \
  --add-data "settings.html:." \
  --add-data "test_lecture.webm:." \
  --add-data "extension/overlay.css:extension" \
  tray_app.py

echo "[4/4] 注入 macOS 摄像头权限声明并组装发布目录（含 .app + extension 插件 + 使用说明）..."
PLIST="dist/VideoConfusionReview.app/Contents/Info.plist"
if [ -f "$PLIST" ] && [ -x /usr/libexec/PlistBuddy ]; then
  /usr/libexec/PlistBuddy -c "Add :NSCameraUsageDescription string 本应用仅在本地内存实时分析学习者专注与困惑状态，绝不保存或上传任何原始画面。" "$PLIST" 2>/dev/null \
    || /usr/libexec/PlistBuddy -c "Set :NSCameraUsageDescription 本应用仅在本地内存实时分析学习者专注与困惑状态，绝不保存或上传任何原始画面。" "$PLIST"
fi
mkdir -p dist/VideoConfusionReview-macOS
mv dist/VideoConfusionReview.app dist/VideoConfusionReview-macOS/
cp -R extension dist/VideoConfusionReview-macOS/extension

cat <<'EOF' > dist/VideoConfusionReview-macOS/使用说明.txt
Video Confusion Review · macOS 免安装轻量化绿色版
=================================================
1. 将本压缩包完整解压后，右键 VideoConfusionReview.app ->「打开」（首次运行需在“系统设置 -> 隐私与安全性”点击仍要打开，并允许摄像头权限）。
2. 启动后顶部菜单栏会出现蓝色播放图标，点击可打开：
   - 个人端答辩演示台 (http://127.0.0.1:8765/demo)
   - 教师群体指挥中心 & 单摄多人 MOT (http://127.0.0.1:8765/teacher)
   - AI 讲解可视化设置 (http://127.0.0.1:8765/settings)
3. 安装 Chrome / Edge 跨站插件：
   - 打开 chrome://extensions -> 开启右上角「开发者模式」
   - 点击「加载已解压的扩展程序」，选择本目录下的 extension 文件夹即可！
4. 如提示 8765 端口被占用，可在终端运行：lsof -ti :8765 | xargs kill -9
EOF

echo "[DONE] macOS 打包完成: dist/VideoConfusionReview-macOS/"
