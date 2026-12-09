#!/usr/bin/env bash
# macOS version of start_sim.ps1. The MuJoCo viewer needs mjpython on macOS, so the daemon
# runs as "mjpython -m reachy_mini.daemon.app.main". Set REACHY_SIM_PYTHON to the mjpython of the
# environment where reachy-mini is installed if it is not on PATH.
set -euo pipefail
url='http://127.0.0.1:8000/api/daemon/status'
status() { curl -fsS --max-time 1 "$url" 2>/dev/null || true; }
ready() {  # daemon answers, is running and is the MuJoCo simulation
    status | python3 -c 'import json, sys; s = json.load(sys.stdin); sys.exit(not (s.get("state") == "running" and s.get("simulation_enabled") is True))' 2>/dev/null
}

if [ -z "$(status)" ]; then
    mjpython="${REACHY_SIM_PYTHON:-$(command -v mjpython || true)}"
    [ -n "$mjpython" ] && [ -x "$mjpython" ] || { echo 'Install "reachy-mini[mujoco]" or set REACHY_SIM_PYTHON to its mjpython.' >&2; exit 1; }
    log="$(cd "$(dirname "$0")/.." && pwd)/runtime/sim.log"
    mkdir -p "$(dirname "$log")"
    "$mjpython" -m reachy_mini.daemon.app.main --sim --no-media --fastapi-host 127.0.0.1 --fastapi-port 8000 \
        --no-preload-datasets --no-goto-sleep-on-stop >"$log" 2>&1 &
    for _ in $(seq 60); do
        ready && break
        kill -0 $! 2>/dev/null || break
        sleep 0.4
    done
fi
ready || { echo 'MuJoCo simulator is not ready on local port 8000. See runtime/sim.log.' >&2; exit 1; }
