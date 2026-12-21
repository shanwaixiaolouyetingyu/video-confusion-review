$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$LiteVenv = Join-Path $ProjectRoot ".venv-lite"
$Py = Join-Path $LiteVenv "Scripts\python.exe"

if (-not (Test-Path $Py)) {
    Write-Host "[1/4] 创建无 PyTorch 轻量化打包虚拟环境 (.venv-lite)..."
    $BasePy = (Get-Command python -ErrorAction SilentlyContinue).Source
    if (-not $BasePy) {
        $BasePy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    }
    & $BasePy -m venv $LiteVenv
}

Write-Host "[2/4] 安装轻量化推理与托盘依赖（不含 PyTorch）..."
& $Py -m pip install -q --upgrade pip
& $Py -m pip install -q `
    fastapi uvicorn pydantic numpy opencv-python-headless mediapipe `
    onnxruntime httpx pillow pystray pyinstaller

if (-not (Test-Path "backend\checkpoints\student_distilled.onnx")) {
    throw "未找到 backend\checkpoints\student_distilled.onnx，请先运行 backend\training\export_student_onnx.py 导出。"
}
if (-not (Test-Path "backend\models\face_landmarker.task")) {
    throw "未找到 backend\models\face_landmarker.task，请先启动一次后端下载模型。"
}

Write-Host "[3/4] 运行 PyInstaller 打包 VideoConfusionReview.exe..."
if (Test-Path "build\lite") { Remove-Item -Recurse -Force "build\lite" }
if (Test-Path "dist\VideoConfusionReview") { Remove-Item -Recurse -Force "dist\VideoConfusionReview" }

& $Py -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --windowed `
    --name VideoConfusionReview `
    --workpath build\lite `
    --distpath dist `
    --exclude-module torch `
    --exclude-module torchvision `
    --exclude-module torchaudio `
    --exclude-module pytest `
    --collect-data mediapipe `
    --collect-binaries mediapipe `
    --collect-binaries onnxruntime `
    --add-data "backend\models\face_landmarker.task;backend\models" `
    --add-data "backend\checkpoints\student_distilled.onnx;backend\checkpoints" `
    --add-data "backend\segmenter\mock_course.json;backend\segmenter" `
    --add-data "demo_showcase.html;." `
    --add-data "teacher_dashboard.html;." `
    --add-data "assets;assets" `
    --add-data "test_player.html;." `
    --add-data "settings.html;." `
    --add-data "test_lecture.webm;." `
    --add-data "extension\overlay.css;extension" `
    tray_app.py

Write-Host "[4/4] 复制 Chrome 扩展与使用说明到打包目录..."
Copy-Item -Recurse -Force "extension" "dist\VideoConfusionReview\extension"

@"
Video Confusion Review · 免安装轻量化绿色版
=============================================
1. 双击 VideoConfusionReview.exe 启动本地端侧服务（右下角任务栏会出现蓝色播放托盘图标）。
2. 右键托盘图标：
   - 打开答辩演示台 (/demo)：查看实时 60s 困惑演化波形、5s 多模态时间轴与 Top-2 推荐
   - AI 讲解设置 (/settings)：可视化填入 API 地址/密钥/模型名（无需配环境变量）
3. 安装跨站浏览器插件：
   - 打开 Chrome / Edge 的扩展管理页 (chrome://extensions 或 edge://extensions)
   - 开启右上角「开发者模式」
   - 点击「加载已解压的扩展程序」，选择本目录下的 extension 文件夹即可！
"@ | Set-Content -Encoding UTF8 "dist\VideoConfusionReview\使用说明.txt"

$TotalMB = [math]::Round(((Get-ChildItem -Recurse "dist\VideoConfusionReview" | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host "[DONE] 打包完成: dist\VideoConfusionReview\VideoConfusionReview.exe (总大小 $TotalMB MB)"
