"""음성 모듈 연결 (Voice_Interview/, --voice local)

음성 담당이 만든 Voice_Interview의 부품을 Voice 인터페이스(voice.py)에 맞춰 감싼다. Voice_Interview 코드는 운영체제 분기(macOS 지원) 말고는 고치지 않는다.
  - 받아쓰기 : Whisper small로 녹음 중에 구간별로 받아쓰고, 끝나면 남은 부분만 처리한다.
               군말이 섞인 예시 문장을 힌트로 줘서 Whisper가 '음', '어'를 지우지 않게 한다(군말 피드백용).
  - TTS      : MeloTTS 워커 또는 운영체제의 한국어 음성(tts.synthesize)
  - VAD 맞장구: 녹음 소리의 크기(RMS)로 말 멈춤·긴 침묵을 알린다(평가에 쓰지 않는 끄덕임용이라 단순하게)
음성 모듈과 같은 환경(Voice_Interview의 .venv)에서 돌린다.
"""
import io
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread

import numpy as np

from .voice import Recording

VOICE_SRC = Path(__file__).resolve().parent.parent / "Voice_Interview" / "src"
if str(VOICE_SRC) not in sys.path:
    sys.path.append(str(VOICE_SRC))

import sounddevice as sd  # noqa: E402
from reachy_interview.live_stt import load_whisper_model, transcribe, transcribe_whisper  # noqa: E402
from reachy_interview.melo_worker import MeloWorker  # noqa: E402
from reachy_interview.settings import ASSET_ROOT, MAC, TTS_PYTHON, load_settings  # noqa: E402
from reachy_interview.tts import MELO_ENTRYPOINT, SYSTEM_VOICE, spoken_text, synthesize  # noqa: E402

WHISPER_MODEL = "small"   # 음성 모듈 데모와 같은 모델
# Whisper는 '음', '어'를 지우고 매끈하게 받아쓰는 버릇이 있다. 군말이 섞인 문장을 앞 문맥으로 주면 군말도 받아쓴다.
# 음성 모듈 설정(config의 hotwords)에 값이 있으면 그것을 쓴다
FILLER_HINT = "음, 저는 어, 그 프로젝트에서 음… 데이터를 어, 정리하는 일을 맡았습니다."
BLOCK_S = 0.05            # 마이크 콜백 한 번의 길이
MIN_SPEECH_RMS = 0.01     # 이보다 작은 소리는 말로 보지 않는다(소음 바닥이 더 크면 그 3배)
PAUSE_S = 0.7             # 말하다 이만큼 조용하면 짧은 멈춤 → on_pause(맞장구 끄덕임). 초깃값
LONG_SILENCE_S = 5.0      # 이만큼 말이 없으면 긴 침묵 → on_long_silence(안테나). 초깃값
STT_CHUNK_S = 25         # 녹음 중 이 길이가 찰 때마다 받아쓴다(음성 모듈과 같다)
STT_CPU_CHUNK_S = 15     # CPU에서는 녹음 중에 더 일찍 받아쓰기를 시작한다
STT_BOUNDARY_LOOKBACK_S = 3.0
STT_BOUNDARY_PAUSE_S = 0.3
STT_WAIT_S = 60.0         # 답변이 끝난 뒤 남은 받아쓰기를 기다리는 최대 시간
MIC_TEST_S = 0.3          # 장치 점검 때 이만큼 녹음해 소리가 들어오는지 본다


class Vad:
    """소리 크기로 말 멈춤·긴 침묵을 알린다. 블록마다 update(rms, 블록 길이)를 부른다."""

    def __init__(self, on_pause=None, on_long_silence=None):
        self.on_pause, self.on_long_silence = on_pause, on_long_silence
        self.noise = 0.0         # 소음 바닥(말이 아닌 블록의 이동 평균). 첫 블록으로 잡으면 바로 말할 때 말소리가 바닥이 된다
        self.spoke = False       # 마지막 멈춤 뒤에 말했는지
        self.quiet_s = 0.0       # 마지막 말 이후 조용한 시간

    def update(self, rms, dt):
        speech = rms > max(MIN_SPEECH_RMS, 3 * self.noise)
        if speech:
            self.spoke, self.quiet_s = True, 0.0
            return
        self.noise = 0.95 * self.noise + 0.05 * rms
        before, self.quiet_s = self.quiet_s, self.quiet_s + dt
        if self.spoke and before < PAUSE_S <= self.quiet_s:
            self.spoke = False
            if self.on_pause:
                self.on_pause()
        if before < LONG_SILENCE_S <= self.quiet_s and self.on_long_silence:
            self.on_long_silence()


def wav_bytes(samples, rate):
    """float32 모노 → 16비트 WAV 바이트(LLM 오디오 입력용). 마이크 속도 그대로 둔다(WAV 머리에 적히고, 오디오를 받는 LLM이 맞춰 읽는다)."""
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def cpu_chunk_end(samples, rate):
    """Prefer the middle of a quiet interval in the last three seconds of a CPU chunk."""
    frame_size = max(1, int(rate * BLOCK_S))
    pause_frames = round(STT_BOUNDARY_PAUSE_S / BLOCK_S)
    frames = min(samples.size // frame_size, round(STT_BOUNDARY_LOOKBACK_S / BLOCK_S))
    if frames < pause_frames:
        return samples.size
    onset = samples.size - frames * frame_size
    tail = samples[onset:].reshape(frames, frame_size)
    quiet = np.mean(tail ** 2, axis=1) < MIN_SPEECH_RMS ** 2
    quiet_frames = np.convolve(quiet.astype(int), np.ones(pause_frames, dtype=int), mode="valid")
    gaps = np.flatnonzero(quiet_frames == pause_frames)
    if not gaps.size:
        return samples.size
    return max(frame_size, onset + (int(gaps[-1]) + pause_frames // 2) * frame_size)


class LocalVoice:
    def __init__(self, mic=None, whisper_model=WHISPER_MODEL, stt_device="auto", log=print):
        self.mic = mic                    # 입력 장치 번호. None이면 기본 마이크
        self.whisper_model = whisper_model
        self.stt_device = stt_device
        self.cpu_stt = stt_device == "cpu"
        self.log = log
        self.decode = None                # check()에서 Whisper를 불러온다(첫 답변이 느려지지 않게)
        self.has_melo = TTS_PYTHON.is_file()
        self.melo = MeloWorker(ASSET_ROOT, MELO_ENTRYPOINT) if self.has_melo else None
        self.stream = None
        self.paused = False

    # --- 장치 점검 ---

    def check(self):
        if not any(d["max_input_channels"] for d in sd.query_devices()):
            return "마이크를 찾을 수 없습니다."
        self.rate = int(sd.query_devices(self.mic, "input")["default_samplerate"])
        # macOS는 마이크 권한이 없으면 오류 없이 0만 보낸다. 실제 마이크는 0만 나오는 일이 없다
        test = sd.rec(int(self.rate * MIC_TEST_S), samplerate=self.rate, channels=1, device=self.mic, blocking=True)
        if not np.any(test):
            return ("마이크에서 소리가 들어오지 않습니다. macOS면 시스템 설정 > 개인정보 보호 및 보안 > 마이크에서 "
                    "터미널(또는 실행 중인 앱)의 권한을 켜 주세요. 마이크 음소거도 확인하세요.")
        device = self.stt_device
        if device == "auto":
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
        self.cpu_stt = device == "cpu"
        model, processor = load_whisper_model(self.whisper_model, device)
        options = load_settings()[0]
        options = replace(options, hotwords=options.hotwords or FILLER_HINT)
        self.decode = lambda samples: transcribe_whisper(model, samples, options)
        self.log(f"[음성] Whisper {self.whisper_model} · {processor} 준비")
        with tempfile.TemporaryDirectory(prefix="interview_tts_") as temp:
            engine = self._synthesize("안녕하세요.", Path(temp) / "check.wav")  # TTS도 미리 불러 둔다
        self.log(f"[음성] TTS {engine} 준비")
        return None

    # --- TTS ---

    def _synthesize(self, text, path):
        """WAV를 만들고 사용한 엔진 이름을 반환한다."""
        if self.melo is not None:
            try:
                self.melo.synthesize(spoken_text(text), path)
                return "MeloTTS"
            except Exception as exc:
                self.log(f"[음성] MeloTTS 실패, {SYSTEM_VOICE} 음성 사용: {exc}")
        synthesize(text, path, SYSTEM_VOICE)
        return SYSTEM_VOICE

    def say(self, text):
        print(f"[로봇] {text}", flush=True)
        with tempfile.TemporaryDirectory(prefix="interview_tts_") as temp:
            path = Path(temp) / "say.wav"
            self._synthesize(text, path)
            if MAC:
                try:
                    subprocess.run(["/usr/bin/afplay", str(path)], check=True)
                except (OSError, subprocess.CalledProcessError) as exc:
                    self.log(f"[음성] afplay 실패, 기본 재생 사용: {exc}")
                else:
                    return
            with wave.open(str(path), "rb") as w:
                rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
                data = np.frombuffer(w.readframes(w.getnframes()), dtype={1: np.uint8, 2: "<i2", 4: "<i4"}[width])
        sd.play(data.reshape(-1, ch), rate)
        sd.wait()  # 끝날 때까지 기다린다(인터페이스 규칙)

    # --- 녹음 ---

    def start_recording(self, on_pause=None, on_long_silence=None):
        if self.stream is not None:
            raise RuntimeError("이미 녹음 중입니다.")
        rate = self.rate
        decode, cpu_stt = self.decode, self.cpu_stt
        chunk = rate * (STT_CPU_CHUNK_S if cpu_stt else STT_CHUNK_S)
        # 이 녹음의 버퍼는 스레드가 지역 변수로 붙잡는다. self의 것을 읽으면, 받아쓰기가 늦어 남은 스레드가
        # 다음 녹음의 소리를 가져가고 글을 덮어쓴다
        chunks, pending, stopped, result = [], SimpleQueue(), Event(), {"text": "", "processed": 0}
        self.chunks, self.stopped, self.result, self.paused = chunks, stopped, result, False
        self.stt_pending = pending
        blocks = SimpleQueue()
        vad = Vad(on_pause, on_long_silence)

        def capture(indata, frames, time_info, status):
            if self.paused:
                return  # 안내 멘트 동안의 소리는 버린다
            mono = indata[:, 0].copy()
            chunks.append(mono)
            pending.put(mono)
            blocks.put(mono)

        def run_vad():  # 맞장구 콜백은 오디오 스레드가 아닌 곳에서 부른다
            while not stopped.is_set():
                try:
                    b = blocks.get(timeout=0.1)
                except Empty:
                    continue
                vad.update(float(np.sqrt(np.mean(b ** 2))) if b.size else 0.0, b.size / rate)

        def run_stt():
            held, n, parts = [], 0, []

            def decode_chunk(samples):
                # Skip digital silence. The configured Whisper VAD handles weak speech and noise.
                if np.any(samples):
                    parts.append(transcribe(decode, samples, rate) or "")
                    result["text"] = " ".join(" ".join(parts).split())
                result["processed"] += samples.size

            try:
                while True:
                    b = pending.get()
                    if b is None:
                        break
                    held.append(b)
                    n += b.size
                    if n >= chunk:
                        buf = np.concatenate(held)
                        while buf.size >= chunk:
                            end = cpu_chunk_end(buf[:chunk], rate) if cpu_stt else chunk
                            decode_chunk(buf[:end])
                            buf = buf[end:]
                        held, n = [buf], buf.size
                if n >= rate // 4:
                    decode_chunk(np.concatenate(held))
            except Exception as exc:
                self.log(f"[음성] 받아쓰기 실패: {type(exc).__name__}: {exc}")
                result["text"] = None

        self.stream = sd.InputStream(device=self.mic, channels=1, samplerate=rate, dtype="float32",
                                     blocksize=int(rate * BLOCK_S), callback=capture)
        self.stream.start()
        self.stt = Thread(target=run_stt, name="stt", daemon=True)
        self.vad = Thread(target=run_vad, name="vad", daemon=True)
        self.stt.start()
        self.vad.start()
        print("  (답변이 끝나면 Enter. q+Enter는 면접 종료)", flush=True)

    def pause_recording(self):
        self.paused = True

    def resume_recording(self):
        self.paused = False

    def stop_recording(self):
        if self.stream is None:
            return Recording(duration_s=0.0)
        t0 = time.monotonic()
        duration_samples, remaining = self.finish_capture()
        self.stt.join(STT_WAIT_S)
        if self.stt.is_alive():
            message = f"받아쓰기가 {STT_WAIT_S:.0f}초 안에 끝나지 않아 지금까지의 글을 씁니다."
        else:
            message = f"받아쓰기 마무리 {time.monotonic() - t0:.1f}초"
        self.log(f"[음성] {message} (녹음 {duration_samples / self.rate:.1f}초 · 종료 시 미처리 {remaining:.1f}초)")
        samples = np.concatenate(self.chunks) if self.chunks else np.empty(0, np.float32)
        return Recording(duration_s=samples.size / self.rate, audio=wav_bytes(samples, self.rate),
                         transcript=self.result["text"])

    def finish_capture(self):
        try:
            self.stream.close()
            duration_samples = sum(block.size for block in self.chunks)
            remaining = max(0, duration_samples - self.result["processed"]) / self.rate
            return duration_samples, remaining
        finally:
            self.stream = None
            self.stopped.set()
            self.stt_pending.put(None)

    def close(self):
        if self.stream is not None:
            self.finish_capture()
        if self.melo is not None:
            self.melo.close()
