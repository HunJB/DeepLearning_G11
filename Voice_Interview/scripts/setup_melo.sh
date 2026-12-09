#!/usr/bin/env bash
# macOS version of setup_melo.ps1 (optional: without MeloTTS the macOS Korean voice is used).
set -euo pipefail
voice_root="$(cd "$(dirname "$0")/.." && pwd)"
export REACHY_VOICE_HOME="${REACHY_VOICE_HOME:-$voice_root}"
tts_env="$REACHY_VOICE_HOME/.venv-tts"
python="$tts_env/bin/python"
if [ ! -x "$python" ]; then
    python3.11 -m venv "$tts_env"
    "$python" -m pip install torch torchaudio
fi
"$python" -m pip install 'git+https://github.com/myshell-ai/MeloTTS.git@209145371cff8fc3bd60d7be902ea69cbdb7965a'
# Same place melo_speak.py looks on macOS
"$python" -m pip install --target "$HOME/Library/Caches/ReachyVoice/mecab-ko" --only-binary=:all: 'python-mecab-ko==1.3.7'

runtime="$REACHY_VOICE_HOME/runtime"
mkdir -p "$runtime"
printf '안녕하세요.' > "$runtime/melo-warmup.txt"
"$python" "$voice_root/src/reachy_interview/melo_speak.py" "$runtime/melo-warmup.txt" "$runtime/melo-warmup.wav"
