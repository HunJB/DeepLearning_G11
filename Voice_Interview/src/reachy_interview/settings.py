from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = Path(os.environ.get("REACHY_VOICE_HOME", PACKAGE_ROOT)).resolve()
MODEL_ROOT = ASSET_ROOT / "models"
RUNTIME_ROOT = ASSET_ROOT / "runtime"
SCRIPT_ROOT = PACKAGE_ROOT / "scripts"

# Built for Windows; these keep the same code working on macOS.
MAC = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"
VENV_PYTHON = Path("Scripts/python.exe") if WINDOWS else Path("bin/python")
TTS_PYTHON = ASSET_ROOT / ".venv-tts" / VENV_PYTHON
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
LLAMA_SERVER = "llama-server.exe" if WINDOWS else "llama-server"
WHISPER_DEVICE = "cpu" if MAC else "cuda"  # CTranslate2 has no GPU backend on macOS


@dataclass(frozen=True)
class WhisperSettings:
    beam_size: int = 1
    vad_filter: bool = True
    vad_threshold: float = 0.5
    min_silence_ms: int = 2000
    speech_pad_ms: int = 400
    hotwords: str | None = None

    def __post_init__(self):
        if self.beam_size < 1 or not 0 < self.vad_threshold < 1:
            raise ValueError("Whisper beam_size 또는 vad_threshold가 범위를 벗어났습니다.")
        if min(self.min_silence_ms, self.speech_pad_ms) < 0:
            raise ValueError("VAD 시간은 0 이상이어야 합니다.")


@dataclass(frozen=True)
class RagSettings:
    chunk_size: int = 350
    chunk_overlap: int = 0
    top_k: int = 1
    min_score: float | None = None
    encoder_max_tokens: int = 256

    def __post_init__(self):
        if not 0 <= self.chunk_overlap < self.chunk_size or self.top_k < 1:
            raise ValueError("RAG chunk_size, chunk_overlap 또는 top_k가 범위를 벗어났습니다.")
        if self.min_score is not None and not -1 <= self.min_score <= 1:
            raise ValueError("RAG min_score는 -1과 1 사이여야 합니다.")
        if not 1 <= self.encoder_max_tokens <= 512:
            raise ValueError("RAG encoder_max_tokens는 1~512여야 합니다.")


@lru_cache(maxsize=1)
def load_settings():
    path = Path(os.environ.get("REACHY_CONFIG", PACKAGE_ROOT / "config/default.json"))
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    return WhisperSettings(**config["whisper"]), RagSettings(**config["rag"])
