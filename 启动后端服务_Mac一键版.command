#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/3] 清理可能占用 8765 端口的旧进程..."
PIDS="$(lsof -ti :8765 || true)"
if [ -n "$PIDS" ]; then
  kill -9 $PIDS 2>/dev/null || true
fi

VENV_DIR=".venv-lite-mac"
if [ ! -x "$VENV_DIR/bin/python3" ]; then
  echo "[2/3] 首次运行：创建免 PyTorch 轻量化环境..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python3" -m pip install -q --upgrade pip
  "$VENV_DIR/bin/python3" -m pip install -q \
    fastapi uvicorn pydantic numpy opencv-python-headless mediapipe \
    onnxruntime httpx pillow
fi

echo "[3/3] 启动端侧学习困惑感知服务 (http://127.0.0.1:8765/demo)..."
(sleep 2 && open "http://127.0.0.1:8765/demo") &
exec "$VENV_DIR/bin/python3" tray_app.py --no-tray
