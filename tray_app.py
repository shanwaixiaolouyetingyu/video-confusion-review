"""免 PyTorch 轻量化桌面托盘启动器：后台托管 127.0.0.1:8765 本地服务并提供右键菜单。"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

# PyInstaller --windowed 模式下 stdout/stderr 为 None，提前重定向至本机日志避免 uvicorn/logging 调用 isatty() 崩溃
if sys.stdout is None or sys.stderr is None:
    _log_dir = Path(os.getenv("LOCALAPPDATA") or Path.home()) / "VideoConfusionReview"
    _log_dir.mkdir(parents=True, exist_ok=True)
    _log_fp = open(_log_dir / "app.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fp
    if sys.stderr is None:
        sys.stderr = _log_fp

from PIL import Image, ImageDraw
import uvicorn

# 确保打包态与源码态都能正确导入 backend
ROOT_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app


def _make_tray_icon() -> Image.Image:
    img = Image.new("RGBA", (64, 64), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((6, 6, 58, 58), fill=(2, 132, 199, 255), outline=(56, 189, 248, 255), width=3)
    draw.polygon([(25, 20), (25, 44), (46, 32)], fill=(248, 250, 252, 255))
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Video Confusion Review 轻量化托盘服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-tray", action="store_true", help="无托盘前台运行（用于命令行/烟雾测试）")
    parser.add_argument("--open-demo", action="store_true", help="启动后自动打开 /demo 演示台")
    args = parser.parse_args()

    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", log_config=None)
    server = uvicorn.Server(config)

    if args.no_tray:
        server.run()
        return

    server_thread = threading.Thread(target=server.run, daemon=True, name="UvicornServer")
    server_thread.start()

    base_url = f"http://{args.host}:{args.port}"
    if args.open_demo:
        threading.Timer(1.2, lambda: webbrowser.open(f"{base_url}/demo")).start()

    try:
        import pystray
    except ImportError:
        print(f"[INFO] 服务已启动于 {base_url}（未安装 pystray，按 Ctrl+C 退出）")
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            server.should_exit = True
        return

    def _open(path: str):
        return lambda icon, item: webbrowser.open(f"{base_url}{path}")

    def _quit(icon, item) -> None:
        server.should_exit = True
        icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("打开答辩演示台 (/demo)", _open("/demo"), default=True),
        pystray.MenuItem("教师群体难点大屏 (/teacher)", _open("/teacher")),
        pystray.MenuItem("AI 讲解设置 (/settings)", _open("/settings")),
        pystray.MenuItem("联调测试页 (/player)", _open("/player")),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("退出本地服务", _quit),
    )
    tray = pystray.Icon(
        "VideoConfusionReview",
        _make_tray_icon(),
        "学习困惑感知助手 (127.0.0.1:8765)",
        menu,
    )
    tray.run()


if __name__ == "__main__":
    main()
