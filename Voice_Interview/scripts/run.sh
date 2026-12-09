#!/usr/bin/env bash
# macOS version of run.ps1. Options: --simulation, --llm-cpu
set -euo pipefail
voice_root="$(cd "$(dirname "$0")/.." && pwd)"
export REACHY_VOICE_HOME="${REACHY_VOICE_HOME:-$voice_root}"
export PYTHONPATH="$voice_root/src"
python="$REACHY_VOICE_HOME/.venv/bin/python"
[ -x "$python" ] || { echo "Create the voice virtual environment first. See Voice_Interview/README.md." >&2; exit 1; }
options=()
for arg in "$@"; do
    case "$arg" in
        --simulation) "$voice_root/scripts/start_sim.sh" ;;
        --llm-cpu) options+=(--llm-cpu) ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done
exec "$python" -m reachy_interview.interview_demo ${options[@]+"${options[@]}"}
