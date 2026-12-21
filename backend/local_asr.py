"""按需局部语音转写模块（解决无 CC 字幕网课的课程材料缺口，仅转写困惑点前后 <=60 秒音频）。"""
from __future__ import annotations

import base64
import importlib.util
import os
import tempfile
import threading
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_ASR_WINDOW_SEC = 60.0
MAX_AUDIO_BYTES = 2 * 1024 * 1024  # 2 MB


class LocalASRRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_base64: Optional[str] = Field(default=None, description="可选：前端截取的局部音频 base64（限 2MB）")
    local_media_name: Optional[str] = Field(default=None, max_length=120, description="可选：项目根目录内置演示视频名")
    start_sec: float = Field(default=0.0, ge=0.0)
    end_sec: float = Field(default=40.0, gt=0.0)
    language: str = Field(default="zh", pattern=r"^[a-z]{2,8}$")

    @model_validator(mode="after")
    def validate_window(self) -> "LocalASRRequest":
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        if (self.end_sec - self.start_sec) > MAX_ASR_WINDOW_SEC:
            raise ValueError(f"单次按需转写窗口不能超过 {int(MAX_ASR_WINDOW_SEC)} 秒")
        if not self.audio_base64 and not self.local_media_name:
            raise ValueError("请提供局部音频数据或内置媒体文件名")
        return self


class LocalASRService:
    """基于 faster-whisper 的按需局部转写服务（未安装依赖时安全降级，不阻塞轻量化打包）。"""

    def __init__(self, project_root: Path) -> None:
        self._root = project_root
        self._lock = threading.Lock()
        self._model = None
        self._model_size = os.getenv("VCR_ASR_MODEL", "tiny").strip() or "tiny"

    def status(self) -> dict:
        installed = importlib.util.find_spec("faster_whisper") is not None
        return {
            "available": installed,
            "engine": "faster-whisper" if installed else None,
            "model_size": self._model_size,
            "max_window_sec": MAX_ASR_WINDOW_SEC,
            "install_hint": "" if installed else "可选启用：在虚拟环境中运行 pip install faster-whisper 即可开启无字幕网课 40s 局部语音转写。",
        }

    def _ensure_model(self):
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(self._model_size, device="auto", compute_type="int8")
            return self._model

    def transcribe_slice(self, req: LocalASRRequest) -> dict:
        if importlib.util.find_spec("faster_whisper") is None:
            raise RuntimeError("faster_whisper_not_installed")

        tmp_path: Optional[Path] = None
        try:
            if req.audio_base64:
                _, _, payload = req.audio_base64.partition(",") if "," in req.audio_base64 else ("", "", req.audio_base64)
                raw = base64.b64decode(payload, validate=True)
                if len(raw) > MAX_AUDIO_BYTES:
                    raise ValueError("局部音频超过 2 MB 上限")
                fd, name = tempfile.mkstemp(suffix=".webm")
                os.close(fd)
                tmp_path = Path(name)
                tmp_path.write_bytes(raw)
                media_path = tmp_path
            else:
                safe_name = Path(req.local_media_name or "").name
                media_path = self._root / safe_name
                if not media_path.is_file():
                    raise FileNotFoundError(f"未找到本地媒体文件: {safe_name}")

            model = self._ensure_model()
            segments_iter, _ = model.transcribe(
                str(media_path),
                language=req.language,
                clip_timestamps=[req.start_sec, req.end_sec],
                vad_filter=True,
            )
            cues: List[dict] = []
            texts: List[str] = []
            for seg in segments_iter:
                txt = (seg.text or "").strip()
                if not txt:
                    continue
                cues.append(
                    {
                        "start_sec": round(float(seg.start), 2),
                        "end_sec": round(float(seg.end), 2),
                        "text": txt,
                    }
                )
                texts.append(txt)

            material = "\n".join(texts)[:3000]
            return {
                "ok": True,
                "model_size": self._model_size,
                "cues": cues,
                "material": material,
            }
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
