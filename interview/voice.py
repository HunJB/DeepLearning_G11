"""음성 연동부

음성 모듈(음성 담당)이 아래 Voice 인터페이스를 구현하면 통합 흐름(flow.py)에 그대로 붙는다.
구현한 클래스는 create_voice()에 이름을 붙여 등록한다.
  - console: 콘솔 대역(화면 출력·키보드 입력)
  - local  : 음성 담당의 Voice_Interview(Whisper·MeloTTS). voice_local.py

규칙(기획안 P0):
  - say()는 재생이 끝날 때까지 기다린다. 통합 흐름은 say() 중에 녹음하지 않는다(TTS가 녹음·VAD에 섞이지 않게)
  - 녹음 중 짧은 말 멈춤은 on_pause(), 긴 침묵은 on_long_silence()로 알린다(VAD 맞장구용). 다른 스레드에서 불러도 된다
  - 답변이 3분을 넘으면 통합 흐름이 pause_recording() → 안내 멘트 → resume_recording()을 부른다
"""
import time
from dataclasses import dataclass
from typing import Callable, Protocol


@dataclass
class Recording:
    """답변 하나의 녹음."""
    duration_s: float
    audio: bytes | None = None       # WAV 바이트. LLM이 오디오를 직접 받는 경우(예: Gemini 오디오 입력) 쓴다
    transcript: str | None = None    # 음성 모듈이 직접 받아쓴 경우(예: Whisper). 군말을 지우지 않은 그대로


class Voice(Protocol):
    def check(self) -> str | None:
        """장치 점검. 문제가 없으면 None, 있으면 화면에 보여 줄 원인(예: '마이크를 찾을 수 없습니다')."""

    def say(self, text: str) -> None:
        """TTS로 말한다. 끝날 때까지 기다린다."""

    def start_recording(self, on_pause: Callable[[], None] | None = None,
                        on_long_silence: Callable[[], None] | None = None) -> None:
        """답변 녹음을 시작한다. 기다리지 않고 바로 돌아온다."""

    def pause_recording(self) -> None:
        """녹음을 잠시 멈춘다(그동안의 소리는 버린다)."""

    def resume_recording(self) -> None:
        """멈춘 녹음을 이어 간다."""

    def stop_recording(self) -> Recording:
        """녹음을 끝내고 결과를 돌려준다."""

    def close(self) -> None:
        """마이크·스피커를 놓는다."""


class ConsoleVoice:
    """음성 모듈 없이 흐름을 확인하는 대역. 로봇 말은 화면에 찍고, 답변은 키보드로 친 줄을 받아쓴 것으로 본다."""

    def __init__(self, keys):
        self.keys = keys
        self.t0 = None

    def check(self):
        return None

    def say(self, text):
        print(f"[로봇] {text}", flush=True)

    def start_recording(self, on_pause=None, on_long_silence=None):
        self.t0 = time.monotonic()
        self.keys.last_line = ""
        print("  (답변을 입력하고 Enter. q+Enter는 면접 종료)", flush=True)

    def pause_recording(self):
        pass

    def resume_recording(self):
        pass

    def stop_recording(self):
        dur = time.monotonic() - self.t0 if self.t0 is not None else 0.0
        self.t0 = None
        return Recording(duration_s=dur, transcript=self.keys.last_line)

    def close(self):
        pass


def _local_voice(keys, *, stt_device="auto"):
    from .voice_local import LocalVoice  # Whisper·sounddevice는 이 음성을 고를 때만 불러온다
    return LocalVoice(stt_device=stt_device)


VOICES = {"console": lambda keys: ConsoleVoice(keys), "local": _local_voice}  # local: Voice_Interview(음성 담당)


def create_voice(name, keys, *, stt_device="auto"):
    if name not in VOICES:
        raise ValueError(f"등록되지 않은 음성 모듈: {name} (등록된 것: {', '.join(VOICES)})")
    if name == "local":
        return _local_voice(keys, stt_device=stt_device)
    return VOICES[name](keys)
