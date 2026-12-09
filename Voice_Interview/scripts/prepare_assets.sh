#!/usr/bin/env bash
# macOS version of prepare_assets.ps1: Qwen GGUF, llama.cpp server, e5 and Whisper models.
set -euo pipefail
voice_root="$(cd "$(dirname "$0")/.." && pwd)"
export REACHY_VOICE_HOME="${REACHY_VOICE_HOME:-$voice_root}"
base="$REACHY_VOICE_HOME"
python="$base/.venv/bin/python"
[ -x "$python" ] || { echo "Set up the voice virtual environment first." >&2; exit 1; }

"$python" "$voice_root/scripts/fetch_llm.py" || { echo "The GGUF download did not complete. Run again to resume." >&2; exit 1; }

# llama.cpp from Homebrew runs on Metal. LocalLlm finds llama-server on PATH.
if ! command -v llama-server >/dev/null; then
    command -v brew >/dev/null || { echo "Install Homebrew (https://brew.sh), then run again." >&2; exit 1; }
    brew install llama.cpp
fi

"$python" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir=sys.argv[1], allow_patterns=['*.json','model.safetensors','sentencepiece.bpe.model'])" "$base/models/e5"
"$python" -c "from faster_whisper.utils import download_model; download_model('small')"
