#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash demo.sh {install|verify|demo} [--cpu] [--no-simulation] [--no-vision] [--camera N]"
}

fail() { echo "$*" >&2; exit 1; }

action=${1:-}
case "$action" in
    install|verify|demo) shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

cpu=false
simulation=true
vision=true
camera=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --cpu) cpu=true ;;
        --no-simulation) simulation=false ;;
        --no-vision) vision=false ;;
        --camera)
            [[ ${2:-} =~ ^[0-9]+$ ]] || fail "--camera requires a nonnegative integer."
            camera=$2
            shift
            ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift
done

[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] ||
    fail "This package requires a native Apple Silicon macOS terminal."

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$repo"
export REACHY_VOICE_HOME="${REACHY_VOICE_HOME:-$repo/Voice_Interview}"
export PYTHONPATH="$repo/Voice_Interview/src"
export PYTHONUTF8=1
voice_scripts="$repo/Voice_Interview/scripts"
python="$REACHY_VOICE_HOME/.venv/bin/python"
sim_home="${REACHY_SIM_HOME:-$REACHY_VOICE_HOME/.venv-sim}"
runtime="$REACHY_VOICE_HOME/runtime"

ensure_venv() {
    if [ ! -x "$1/bin/python" ]; then
        command -v python3.11 >/dev/null || fail "Install a native Apple Silicon Python 3.11 first."
        python3.11 -m venv "$1"
    fi
    "$1/bin/python" -c 'import platform, sys; sys.exit(0 if sys.version_info[:2] == (3, 11) and platform.machine() == "arm64" else "Python 3.11 arm64 is required.")'
}

install_llama() {
    local bundle="$runtime/llama/macos-arm64"
    local archive="$runtime/llama-b12844-bin-macos-arm64.tar.gz"
    local sha=755d6a9a449aa6463641030a78b1f2be038a02688ac343f4637188f263738cae
    if [ ! -x "$bundle/llama-b12844/llama-server" ]; then
        mkdir -p "$bundle"
        curl --fail --location --retry 3 --output "$archive.part" \
            "https://github.com/ggml-org/llama.cpp/releases/download/b12844/${archive##*/}"
        printf '%s  %s\n' "$sha" "$archive.part" | shasum -a 256 -c -
        tar -xzf "$archive.part" -C "$bundle"
        mv "$archive.part" "$archive"
    fi
    "$bundle/llama-b12844/llama-server" --version
}

if [ "$action" = install ]; then
    ensure_venv "$REACHY_VOICE_HOME/.venv"
    "$python" - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from reachy_interview.tts import SYSTEM_VOICE, synthesize

with TemporaryDirectory() as folder:
    synthesize("안녕하세요.", Path(folder) / "check.wav", SYSTEM_VOICE)
PY
    "$python" -m pip install 'torch==2.11.0' \
        -r "$repo/Voice_Interview/requirements.txt" -r "$repo/Image_Recognition/requirements.txt"
    "$python" -m pip check
    install_llama
    "$python" "$voice_scripts/fetch_llm.py"
    "$python" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download("intfloat/multilingual-e5-small", local_dir=sys.argv[1], allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model"])' "$REACHY_VOICE_HOME/models/e5"
    "$python" -c 'from faster_whisper.utils import download_model; download_model("small")'
    if $simulation; then
        ensure_venv "$sim_home"
        "$sim_home/bin/python" -m pip install 'reachy-mini[mujoco]==1.15.1'
        "$sim_home/bin/python" -m pip check
    fi
    echo "Installation complete. Run bash demo.sh verify."
    exit 0
fi

[ -x "$python" ] || fail "Run bash demo.sh install first."
sim_pid=
cleanup() {
    if [ -n "$sim_pid" ]; then
        kill "$sim_pid" 2>/dev/null || true
        wait "$sim_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

sim_state() {
    curl -fsS --max-time 1 http://127.0.0.1:8000/api/daemon/status 2>/dev/null |
        "$python" -c 'import json, sys; s = json.load(sys.stdin); print(s.get("state", "") if s.get("simulation_enabled") is True else "not-simulator")' 2>/dev/null
}

start_simulator() {
    local state
    state=$(sim_state || true)
    [ "$state" != running ] || return 0
    [ -z "$state" ] || fail "Port 8000 already has an unhealthy or non-simulation Reachy daemon."
    [ -x "$sim_home/bin/mjpython" ] || fail "MuJoCo is missing. Run bash demo.sh install first."
    mkdir -p "$runtime"
    "$sim_home/bin/mjpython" -m reachy_mini.daemon.app.main --sim --no-media \
        --fastapi-host 127.0.0.1 --fastapi-port 8000 --no-preload-datasets --no-goto-sleep-on-stop \
        </dev/null >"$runtime/simulator-macos.log" 2>&1 &
    sim_pid=$!
    for ((attempt = 0; attempt < 60; attempt++)); do
        state=$(sim_state || true)
        [ "$state" != running ] || return 0
        if [[ "$state" == error || "$state" == not-simulator ]] || ! kill -0 "$sim_pid" 2>/dev/null; then
            break
        fi
        sleep 0.5
    done
    fail "MuJoCo did not start. Check $runtime/simulator-macos.log."
}

if [ "$action" = verify ]; then
    "$python" -m pip check
    "$python" -m pytest -q interview Image_Recognition
    "$python" -m unittest discover -s Voice_Interview/tests
    "$python" - <<'PY'
import sys

import numpy as np

sys.path.insert(0, "Image_Recognition")
from face_tracker import FaceTracker
from pose_tracker import PoseTracker

frame = np.zeros((480, 640, 3), dtype=np.uint8)
for tracker_type in (FaceTracker, PoseTracker):
    tracker = tracker_type()
    try:
        tracker.detect(frame, 1)
    finally:
        tracker.close()
PY
    set -- -m reachy_interview.demo_check
    if $cpu; then set -- "$@" --cpu; fi
    "$python" "$@"
    if $simulation; then
        start_simulator
        "$python" - <<'PY'
from interview.motion import create_motion

motion = create_motion("reachy")
try:
    motion.play("nod")
finally:
    motion.rest()
PY
    fi
    echo "Automated checks passed. See README for live acceptance checks."
    exit 0
fi

set -- main.py --resume samples/resume.txt --job samples/job.txt --voice local --stt-cpu --llm qwen --camera "$camera"
if $cpu; then set -- "$@" --llm-cpu; fi
if ! $vision; then set -- "$@" --no-vision; fi
if $simulation; then
    start_simulator
    set -- "$@" --motion reachy
fi
"$python" "$@"
