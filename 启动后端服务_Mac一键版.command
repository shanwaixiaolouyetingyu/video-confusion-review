#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "========================================================"
echo "  Video Confusion Review · macOS 一键启动器 (免 PyTorch)"
echo "========================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] 未检测到 python3，请先运行: xcode-select --install 或从 https://www.python.org/downloads/macos/ 安装 Python 3.10+"
  read -r -p "按回车键退出..."
  exit 1
fi

echo "[1/3] 清理可能占用 8765 端口的旧进程..."
PIDS="$(lsof -ti :8765 || true)"
if [ -n "$PIDS" ]; then
  kill -9 $PIDS 2>/dev/null || true
fi

VENV_DIR=".venv-lite-mac"
PY="$VENV_DIR/bin/python3"
if [ ! -x "$PY" ]; then
  echo "[2/3] 首次运行：创建免 PyTorch 轻量化环境（约 20~40 秒，后续秒开）..."
  python3 -m venv "$VENV_DIR"
  "$PY" -m pip install -q --upgrade pip || true
  DEPS=(fastapi uvicorn pydantic numpy opencv-python-headless mediapipe onnxruntime httpx pillow)
  if ! "$PY" -m pip install --timeout 30 -i https://pypi.tuna.tsinghua.edu.cn/simple "${DEPS[@]}"; then
    echo "[WARN] 清华源安装失败，自动切换官方 PyPI 重试..."
    "$PY" -m pip install --timeout 60 "${DEPS[@]}"
  fi
fi

echo "[3/3] 启动端侧学习困惑感知服务..."
(
  for _ in $(seq 1 40); do
    if curl -fsS "http://127.0.0.1:8765/api/health" >/dev/null 2>&1; then
      open "http://127.0.0.1:8765/teacher"
      open "http://127.0.0.1:8765/demo"
      exit 0
    fi
    sleep 0.5
  done
) &

echo "服务就绪后将自动打开："
echo "  - 教师群体指挥中心 & 单摄多人 MOT: http://127.0.0.1:8765/teacher"
echo "  - 个人端答辩演示台 & 复习账本:     http://127.0.0.1:8765/demo"
echo "  - AI 讲解可视化设置:               http://127.0.0.1:8765/settings"
echo "（保持本窗口开启即可，按 Ctrl+C 停止服务）"
exec "$PY" tray_app.py --no-tray
