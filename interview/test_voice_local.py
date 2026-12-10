"""voice_local.py(음성 모듈 연결) 시험. Whisper·마이크·스피커·tkinter 없이 가짜 모듈로 돈다."""
import importlib
import io
import sys
import threading
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

RATE = 16000
BLOCK = RATE // 20  # 0.05초


class FakeStream:
    def __init__(self, callback, **kw):
        self.callback, self.kw, self.closed = callback, kw, False
        FakeSd.streams.append(self)

    def start(self):
        pass

    def close(self):
        self.closed = True

    def feed(self, level, seconds):
        for _ in range(int(seconds * 20)):
            self.callback(np.full((BLOCK, 1), level, np.float32), BLOCK, None, None)


class FakeSd(types.ModuleType):
    streams = []

    def __init__(self, inputs=1):
        super().__init__("sounddevice")
        self.inputs, self.played, self.level = inputs, [], 0.01
        self.InputStream = FakeStream

    def query_devices(self, device=None, kind=None):
        if kind == "input":
            return {"default_samplerate": float(RATE)}
        return [{"max_input_channels": self.inputs}, {"max_input_channels": 0}]

    def rec(self, frames, samplerate, channels, device, blocking):
        return np.full((frames, channels), self.level, np.float32)

    def play(self, data, rate):
        self.played.append((data.shape, rate))

    def wait(self):
        pass


@pytest.fixture
def vl(monkeypatch, tmp_path):
    """가짜 sounddevice·faster_whisper·tkinter·scipy로 voice_local을 불러온다."""
    sd = FakeSd()
    stubs = {"sounddevice": sd, "tkinter": types.ModuleType("tkinter"), "tkinter.ttk": types.ModuleType("ttk"),
             "tkinter.scrolledtext": types.ModuleType("scrolledtext"),
             "faster_whisper": types.ModuleType("faster_whisper"), "faster_whisper.vad": types.ModuleType("vad"),
             "scipy": types.ModuleType("scipy"), "scipy.signal": types.ModuleType("signal")}
    stubs["tkinter.scrolledtext"].ScrolledText = object
    stubs["faster_whisper"].WhisperModel = object
    stubs["faster_whisper.vad"].VadOptions = stubs["faster_whisper.vad"].get_speech_timestamps = object
    stubs["scipy.signal"].resample_poly = None
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    for name in ("interview.voice_local", "reachy_interview.live_stt"):
        sys.modules.pop(name, None)
    FakeSd.streams = []
    mod = importlib.import_module("interview.voice_local")
    monkeypatch.setattr(mod, "ASSET_ROOT", tmp_path)
    monkeypatch.setattr(mod, "TTS_PYTHON", tmp_path / "python")
    monkeypatch.setattr(mod, "MAC", False)
    yield mod
    for name in ("interview.voice_local", "reachy_interview.live_stt"):
        sys.modules.pop(name, None)


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


def test_vad_pause_and_long_silence(vl):
    calls = []
    vad = vl.Vad(lambda: calls.append("pause"), lambda: calls.append("long"))
    for level, sec in [(0.1, 1), (0.001, 1), (0.1, 0.5), (0.001, 6)]:  # 처음부터 말해도 말로 본다
        for _ in range(int(sec * 20)):
            vad.update(level, 0.05)
    assert calls == ["pause", "pause", "long"]  # 말 멈춤마다 한 번, 긴 침묵 한 번
    quiet = []
    vad = vl.Vad(lambda: quiet.append("pause"), None)
    for _ in range(100):
        vad.update(0.001, 0.05)
    assert quiet == []  # 말하지 않았으면 멈춤도 없다


def test_recording_transcribes_in_chunks_and_drops_paused_audio(vl, monkeypatch):
    monkeypatch.setattr(vl, "STT_CHUNK_S", 1)
    v = vl.LocalVoice(log=lambda m: None)
    v.rate, v.decode = RATE, lambda samples: f"{len(samples)}"
    pauses = []
    v.start_recording(on_pause=lambda: pauses.append(1))
    stream = FakeSd.streams[-1]
    stream.feed(0.1, 1.0)
    stream.feed(0.001, 1.0)
    assert wait_for(lambda: pauses)              # 말하다 멈추면 맞장구
    v.pause_recording()
    stream.feed(0.5, 1.0)                        # 안내 멘트 동안의 소리는 버린다
    v.resume_recording()
    stream.feed(0.1, 0.5)
    rec = v.stop_recording()
    assert stream.closed and rec.duration_s == pytest.approx(2.5)
    assert rec.transcript == "16000 16000 8000"  # 1초씩 받아쓰고 남은 0.5초를 마지막에
    with wave.open(io.BytesIO(rec.audio)) as w:
        assert (w.getframerate(), w.getnframes()) == (RATE, int(2.5 * RATE))


def test_stt_failure_gives_no_transcript(vl):
    logs = []
    v = vl.LocalVoice(log=logs.append)
    v.rate = RATE

    def broken(samples):
        raise RuntimeError("CUDA out of memory")
    v.decode = broken
    v.start_recording()
    FakeSd.streams[-1].feed(0.1, 1.0)
    rec = v.stop_recording()
    assert rec.transcript is None and any("받아쓰기 실패" in m for m in logs)


def test_cpu_transcribes_before_enter_and_splits_at_a_pause(vl):
    samples_per_chunk = RATE * vl.STT_CPU_CHUNK_S
    voice = vl.LocalVoice(stt_device="cpu", log=lambda _: None)
    received = []

    def decode(samples):
        received.append(samples.copy())
        return str(samples.size)

    voice.rate, voice.decode = RATE, decode
    voice.start_recording()
    stream = FakeSd.streams[-1]
    stream.feed(0.1, 13.0)
    stream.feed(0.0, 0.6)
    stream.feed(0.1, 1.4)
    assert wait_for(lambda: bool(received))
    assert RATE * 13 < received[0].size < RATE * 13.6 < samples_per_chunk
    stream.feed(0.2, 2)
    recording = voice.stop_recording()
    expected = np.concatenate((np.full(RATE * 13, 0.1), np.zeros(int(RATE * 0.6)),
                               np.full(int(RATE * 1.4), 0.1), np.full(RATE * 2, 0.2)))
    np.testing.assert_allclose(np.concatenate(received), expected)
    assert recording.duration_s == 17


def test_cpu_chunk_search_with_and_without_a_pause(vl):
    size = RATE * vl.STT_CPU_CHUNK_S
    assert vl.cpu_chunk_end(np.full(size, 0.1, dtype=np.float32), RATE) == size
    assert vl.cpu_chunk_end(np.zeros(size, dtype=np.float32), RATE) == size - int(RATE * 0.15)


def test_stt_skips_digital_silence_and_preserves_quiet_audio(vl):
    chunks = []
    logs = []
    voice = vl.LocalVoice(stt_device="cpu", log=logs.append)

    def decode(samples):
        chunks.append(samples)
        return "작은 목소리"

    voice.rate, voice.decode = RATE, decode
    voice.start_recording()
    stream = FakeSd.streams[-1]
    stream.feed(0.0, vl.STT_CPU_CHUNK_S)
    stream.feed(0.001, 1.0)
    recording = voice.stop_recording()
    assert len(chunks) == 1 and np.any(chunks[0] == np.float32(0.001))
    assert recording.transcript == "작은 목소리"
    assert voice.result["processed"] == int(recording.duration_s * RATE)
    assert "(녹음 16.0초 · 종료 시 미처리 " in logs[-1]


def test_recording_shutdown_signals_stt_even_if_closing_stream_fails(vl, monkeypatch):
    voice = vl.LocalVoice(log=lambda _: None)
    voice.rate, voice.decode = RATE, lambda samples: ""
    voice.start_recording()
    with pytest.raises(RuntimeError, match="이미 녹음"):
        voice.start_recording()

    def fail_close():
        raise OSError("device disconnected")

    monkeypatch.setattr(voice.stream, "close", fail_close)
    with pytest.raises(OSError, match="device disconnected"):
        voice.stop_recording()
    voice.stt.join(1)
    assert not voice.stt.is_alive()


def test_late_stt_thread_does_not_take_next_answer(vl, monkeypatch):
    """받아쓰기가 STT_WAIT_S를 넘겨 이전 스레드가 남아도, 다음 답변의 소리·글은 다음 답변 것이다."""
    monkeypatch.setattr(vl, "STT_CHUNK_S", 1)
    monkeypatch.setattr(vl, "STT_WAIT_S", 0.2)
    logs = []
    v = vl.LocalVoice(log=logs.append)
    gate, calls = threading.Event(), []

    def decode(samples):
        calls.append(1)
        if len(calls) == 1:
            gate.wait(2)                         # 첫 받아쓰기만 오래 걸린다(예: GPU 메모리 부족)
        return f"{len(samples)}"
    v.rate, v.decode = RATE, decode
    v.start_recording()
    FakeSd.streams[-1].feed(0.1, 1.0)
    v.stop_recording()                           # 0.2초 기다리다 돌아온다. 이전 스레드는 아직 받아쓰는 중
    assert "지금까지의 글을 씁니다. (녹음 1.0초 · 종료 시 미처리 1.0초)" in logs[-1]
    old = v.stt
    v.start_recording()
    gate.set()                                   # 이전 스레드가 깨어나 다음 녹음 중에 돈다
    FakeSd.streams[-1].feed(0.1, 3.0)
    rec = v.stop_recording()
    old.join(2)
    assert not old.is_alive()
    assert rec.transcript == "16000 16000 16000" and rec.duration_s == pytest.approx(3.0)


def write_wav(path, seconds=0.5, rate=22050):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.zeros(int(seconds * rate), "<i2").tobytes())


def test_say_falls_back_to_system_voice_and_waits(vl, monkeypatch):
    engines = []

    def fake_synth(text, path, engine):
        engines.append(engine)
        write_wav(path)

    class BrokenMelo:
        def synthesize(self, text, path):
            raise TimeoutError("MeloTTS 응답 시간이 초과되었습니다.")
    monkeypatch.setattr(vl, "synthesize", fake_synth)
    v = vl.LocalVoice(log=lambda m: None)
    v.melo = BrokenMelo()
    v.say("안녕하세요.")
    assert engines == [vl.SYSTEM_VOICE] and sys.modules["sounddevice"].played == [((11025, 1), 22050)]


def test_macos_plays_generated_wav_with_afplay(vl, monkeypatch):
    played = []

    def run(command, *, check):
        assert command[0] == "/usr/bin/afplay" and check
        path = Path(command[1])
        with wave.open(str(path), "rb") as audio:
            assert audio.getnframes() > 0
        assert not FakeSd.streams
        played.append(path)

    monkeypatch.setattr(vl, "MAC", True)
    monkeypatch.setattr(vl, "synthesize", lambda text, path, engine: write_wav(path))
    monkeypatch.setattr(vl.subprocess, "run", run)
    vl.LocalVoice().say("안녕하세요.")
    assert len(played) == 1 and not played[0].exists()
    assert not sys.modules["sounddevice"].played


def test_macos_afplay_failure_uses_existing_playback(vl, monkeypatch):
    logs = []

    def fail_playback(command, *, check):
        raise vl.subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(vl, "MAC", True)
    monkeypatch.setattr(vl, "synthesize", lambda text, path, engine: write_wav(path))
    monkeypatch.setattr(vl.subprocess, "run", fail_playback)
    vl.LocalVoice(log=logs.append).say("안녕하세요.")
    assert sys.modules["sounddevice"].played == [((11025, 1), 22050)]
    assert any("afplay 실패" in log for log in logs)


def test_check(vl, monkeypatch):
    monkeypatch.setattr(vl, "load_whisper_model", lambda model, device: ("모델", device.upper()))
    monkeypatch.setattr(vl, "synthesize", lambda text, path, engine: write_wav(path))
    logs = []
    v = vl.LocalVoice(stt_device="cpu", log=logs.append)
    assert v.check() is None and v.rate == RATE and v.decode is not None
    assert any("Whisper small · CPU" in m for m in logs)
    sys.modules["sounddevice"].level = 0.0  # macOS에서 마이크 권한이 없을 때처럼 0만 들어온다
    assert "마이크에서 소리가 들어오지 않습니다" in v.check()
    sys.modules["sounddevice"].inputs = 0
    assert v.check() == "마이크를 찾을 수 없습니다."


def test_whisper_gets_a_filler_hint(vl, monkeypatch):
    """Whisper가 군말을 지우지 않도록 군말 섞인 힌트를 준다. 음성 모듈 설정에 힌트가 있으면 그것을 쓴다."""
    from interview.llm import count_fillers
    from reachy_interview.settings import WhisperSettings

    calls = []
    monkeypatch.setattr(vl, "load_whisper_model", lambda model, device: ("모델", "CPU"))
    monkeypatch.setattr(vl, "transcribe_whisper", lambda model, samples, options: calls.append(options) or "음 네")
    monkeypatch.setattr(vl, "synthesize", lambda text, path, engine: write_wav(path))
    v = vl.LocalVoice(stt_device="cpu", log=lambda m: None)
    assert v.check() is None and v.decode(np.zeros(RATE, np.float32)) == "음 네"
    assert calls[-1].hotwords == vl.FILLER_HINT and len(count_fillers(vl.FILLER_HINT)) >= 3
    monkeypatch.setattr(vl, "load_settings", lambda: (WhisperSettings(hotwords="팀 힌트"), None))
    v.check()
    v.decode(np.zeros(RATE, np.float32))
    assert calls[-1].hotwords == "팀 힌트"


def test_registered_as_local_voice(vl):
    from interview.voice import create_voice
    assert isinstance(create_voice("local", None), vl.LocalVoice)
    assert create_voice("local", None, stt_device="cpu").stt_device == "cpu"


def test_full_interview_with_local_voice(vl, tmp_path, monkeypatch):
    """통합 흐름(Interview.run)에 음성 모듈 연결을 끼워 면접 끝까지 돈다. 답변마다 3초 말하고 Enter."""
    from interview.flow import Interview
    from interview.llm import MockLLM, SafeLLM
    from interview.test_interview import FakeKeys, FakeMotion, FakeVision

    monkeypatch.setattr(vl, "synthesize", lambda text, path, engine: write_wav(path, 0.1))
    monkeypatch.setattr(FakeStream, "start", lambda self: self.feed(0.1, 3.0))
    logs = []
    voice = vl.LocalVoice(log=logs.append)
    voice.rate, voice.decode = RATE, lambda samples: "프로젝트에서 실패를 겪었지만 팀과 함께 해결했습니다"
    iv = Interview(SafeLLM(MockLLM(), log=logs.append), voice, FakeVision(), FakeMotion(), FakeKeys([""] * 9),
                   resume="자소서", job="공고", out_dir=tmp_path, log=logs.append)
    iv.run()
    assert iv.report_path is not None and len(iv.answers) == 6       # 질문 3개 + 꼬리질문 3개
    a = iv.answers[0]
    assert a["duration_s"] == 3.0 and a["transcript"].startswith("프로젝트에서") and a["emotion"] == "공감"
    assert a["syllables_per_min"] == pytest.approx(23 / 3 * 60)  # 한글 23음절 ÷ 3초
    assert all(s.closed for s in FakeSd.streams)                      # 답변마다 마이크를 열고 닫았다
