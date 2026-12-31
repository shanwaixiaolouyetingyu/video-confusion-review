"""生成可直接发给 macOS 同学的轻量化一键启动压缩包（严格 Unix LF + 0755 可执行权限）。"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_ZIP = ROOT / "dist" / "VideoConfusionReview-Mac-OneClick.zip"
TOP_DIR = "VideoConfusionReview-Mac"

MAC_README = """Video Confusion Review · macOS 轻量化一键启动包（支持 M1/M2/M3/M4 与 Intel）
==========================================================================

【1. 一键打开与使用】
1) 将本压缩包完整解压到桌面或任意文件夹。
2) 首次启动：右键点击「双击一键启动_Mac.command」-> 选择「打开」
   （如遇 macOS 安全拦截，请在“系统设置 -> 隐私与安全性”底部点击“仍要打开”）。
3) 首次运行会自动创建免 PyTorch 轻量化环境（约 20~40 秒，走清华镜像源）；
   后续每次直接双击 2 秒启动，并自动在浏览器打开：
   - 教师群体指挥中心 & 教室单摄多人 (MOT): http://127.0.0.1:8765/teacher
   - 个人端答辩演示台 & 复习账本:           http://127.0.0.1:8765/demo
   - AI 讲解可视化设置:                     http://127.0.0.1:8765/settings
4) 首次调用摄像头时，请在 macOS 弹窗中允许「终端」访问摄像头。

【2. 安装 Chrome / Edge 跨站网课插件】
1) 浏览器地址栏输入 chrome://extensions（Edge 为 edge://extensions）。
2) 打开右上角「开发者模式」。
3) 点击「加载已解压的扩展程序」，选择本目录下的 extension 文件夹即可！

【3. 可选：在 Mac 本机打成独立 .app 图标应用】
若需要无终端窗口的原生菜单栏 .app，在终端进入本目录执行：
  ./build_mac_package.sh
即可在 dist/VideoConfusionReview-macOS/ 下生成原生 VideoConfusionReview.app。

【4. 常见问题】
- 若提示未安装 python3：终端运行 xcode-select --install 或安装官网 Python 3.10+。
- 若提示 8765 端口被占用：脚本已自动清理；也可手动运行 lsof -ti :8765 | xargs kill -9。
"""

SKIP_PARTS = {"__pycache__", ".pytest_cache", "tests", "training", "eval"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".pt", ".pth", ".db"}
EXEC_NAMES = {"双击一键启动_Mac.command", "build_mac_package.sh"}
LF_SUFFIXES = {".command", ".sh", ".py", ".txt", ".json", ".html", ".js", ".css", ".md"}


def _add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, executable: bool = False) -> None:
    info = zipfile.ZipInfo(arcname)
    info.create_system = 3  # Unix
    mode = 0o100755 if executable else 0o100644
    info.external_attr = (mode & 0xFFFF) << 16
    zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def _add_file(zf: zipfile.ZipFile, src: Path, rel_arc: str, executable: bool = False) -> None:
    raw = src.read_bytes()
    if src.suffix.lower() in LF_SUFFIXES:
        raw = raw.replace(b"\r\n", b"\n")
    _add_bytes(zf, f"{TOP_DIR}/{rel_arc}", raw, executable=executable)


def build() -> Path:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w") as zf:
        # 顶层启动脚本与前端页面
        _add_file(zf, ROOT / "启动后端服务_Mac一键版.command", "双击一键启动_Mac.command", executable=True)
        _add_file(zf, ROOT / "build_mac_package.sh", "build_mac_package.sh", executable=True)
        _add_bytes(zf, f"{TOP_DIR}/Mac端使用说明.txt", MAC_README.replace("\r\n", "\n").encode("utf-8"))

        for fname in (
            "tray_app.py",
            "presentation_hub.html",
            "demo_showcase.html",
            "teacher_dashboard.html",
            "settings.html",
            "test_player.html",
            "test_lecture.webm",
        ):
            p = ROOT / fname
            if p.is_file():
                _add_file(zf, p, fname)

        # 后端精简代码 + ONNX 学生网 + MediaPipe 模型
        for sub in ("backend", "extension", "assets"):
            base = ROOT / sub
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(ROOT)
                if any(part in SKIP_PARTS for part in rel.parts):
                    continue
                if p.suffix.lower() in SKIP_SUFFIXES:
                    continue
                _add_file(zf, p, rel.as_posix(), executable=(p.name in EXEC_NAMES))

    return OUT_ZIP


if __name__ == "__main__":
    out = build()
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"[OK] Built Mac one-click package: {out} ({size_mb:.2f} MB)")
