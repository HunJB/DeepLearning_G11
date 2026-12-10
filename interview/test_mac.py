"""macOS 분기 시험. 이 컴퓨터가 맥이 아니어도 sys.platform을 바꿔 맥에서 고르는 명령·경로를 확인한다."""
import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

VOICE_SRC = Path(__file__).resolve().parent.parent / "Voice_Interview" / "src"
if str(VOICE_SRC) not in sys.path:
    sys.path.append(str(VOICE_SRC))

from reachy_interview import settings, tts  # noqa: E402

SAY_VOICES = """Albert              en_US    # Hello! My name is Albert.
Eddy (한국어(대한민국)) ko_KR    # 안녕하세요. 제 이름은 Eddy입니다.
Yuna                ko_KR    # 안녕하세요. 제 이름은 유나입니다.
"""


@pytest.fixture
def mac(monkeypatch):
    """settings를 macOS로 다시 불러온다. 끝나면 원래 운영체제로 되돌린다."""
    monkeypatch.setattr(sys, "platform", "darwin")
    yield importlib.reload(settings)
    monkeypatch.undo()
    importlib.reload(settings)


def test_settings_on_mac(mac):
    assert mac.MAC and mac.NO_WINDOW == {} and mac.LLAMA_SERVER == "llama-server"
    assert mac.TTS_PYTHON.parts[-3:] == (".venv-tts", "bin", "python") and mac.WHISPER_DEVICE == "cpu"


def run_recorder(monkeypatch, voices=SAY_VOICES):
    calls = []

    def run(command, **kw):
        calls.append((command, kw))
        out = voices if command[:3] == ["say", "-v", "?"] else ""
        return subprocess.CompletedProcess(command, 0, out, "")
    monkeypatch.setattr(tts.subprocess, "run", run)
    return calls


def test_system_voice_on_mac_uses_say_with_korean_voice(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "MAC", True)
    monkeypatch.setattr(tts, "NO_WINDOW", {})
    calls = run_recorder(monkeypatch)
    tts.synthesize("GPU 사용률 30%", tmp_path / "out.wav", "macOS 한국어")
    command, kw = calls[-1]
    assert command[:3] == ["say", "-v", "Yuna"] and "--data-format=LEI16@22050" in command
    assert command[command.index("-o") + 1] == str(tmp_path / "out.wav") and "creationflags" not in kw


def test_mac_voice_without_yuna_takes_any_korean_voice_or_explains(monkeypatch):
    run_recorder(monkeypatch, voices=SAY_VOICES.replace("Yuna", "Sora"))
    assert tts.mac_voice() == "Eddy (한국어(대한민국))"
    run_recorder(monkeypatch, voices="Albert              en_US    # Hello!\n")
    with pytest.raises(RuntimeError, match="No Korean macOS voice"):
        tts.mac_voice()


def test_llama_server_on_mac_comes_from_path_and_uses_metal(monkeypatch, tmp_path):
    pytest.importorskip("langchain_core")
    from reachy_interview import llm
    model = tmp_path / "models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"")
    started = []

    class Process:
        def __init__(self, args, **kw):
            started.append((args, kw))

        def poll(self):
            return 1  # 바로 끝난 것으로 해 서버를 기다리지 않는다

    monkeypatch.setattr(llm, "MAC", True)
    monkeypatch.setattr(llm, "NO_WINDOW", {})
    monkeypatch.setattr(llm, "LLAMA_SERVER", "llama-server")
    monkeypatch.setattr(llm, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(llm, "RUNTIME_ROOT", tmp_path / "runtime")
    monkeypatch.setattr(llm.shutil, "which", lambda name: f"/opt/homebrew/bin/{name}")
    monkeypatch.setattr(llm.subprocess, "Popen", Process)
    with pytest.raises(RuntimeError, match="server.log"):
        llm.LocalLlm().start()
    args, kw = started[0]
    assert args[0] == "/opt/homebrew/bin/llama-server" and "--device" not in args and "creationflags" not in kw
    assert args[args.index("-ngl") + 1] == "99"


def test_mac_sim_turns_off_eye_camera_stream(tmp_path):
    """맥 시뮬레이터 실행기는 눈 카메라 송출만 끄고, 인자는 그대로 데몬에 넘긴다(가짜 reachy_mini로 확인)."""
    files = {
        "reachy_mini/daemon/backend/mujoco/backend.py":
            "class MujocoBackend:\n"
            "    def rendering_loop(self, camera_name, port):\n"
            "        raise SystemExit('눈 카메라 송출')\n",
        "reachy_mini/daemon/app/main.py":
            "import sys\n"
            "from reachy_mini.daemon.backend.mujoco.backend import MujocoBackend\n"
            "if __name__ == '__main__':\n"
            "    MujocoBackend().rendering_loop('eye_camera', 5005)\n"
            "    print(sys.argv[1:])\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    script = Path(__file__).resolve().parent / "mac_sim.py"
    out = subprocess.run([sys.executable, str(script), "--sim", "--no-media"], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(tmp_path)}, check=True).stdout
    assert out.strip() == "['--sim', '--no-media']"
