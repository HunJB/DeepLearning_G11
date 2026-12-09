"""Compare STT backends or Whisper VAD settings on identical audio."""
import argparse
from dataclasses import replace
import gc
import importlib.util
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from faster_whisper.audio import decode_audio

from .live_stt import QWEN, WHISPER, load_backend, load_whisper_model, transcribe_whisper
from .settings import WHISPER_DEVICE, load_settings


def compare_vad(paths, device):
    settings = load_settings()[0]
    baseline = replace(settings, vad_filter=True, vad_threshold=0.5,
                       min_silence_ms=2000, speech_pad_ms=400)
    presets = (
        ("기준값", baseline),
        ("VAD 끄기", replace(baseline, vad_filter=False)),
        ("약한 발화 보존", replace(baseline, vad_threshold=0.4, speech_pad_ms=600)),
    )
    model, processor = load_whisper_model("small", device)
    print(f"Whisper small · {processor}")
    for path in paths:
        audio = decode_audio(str(path), sampling_rate=16000)
        print(f"\n{path.name} · {len(audio) / 16000:.1f}초", flush=True)
        for label, preset in presets:
            transcript = transcribe_whisper(model, audio, preset)
            print(f"  {label} | {transcript or '(인식된 문장 없음)'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--vad", action="store_true", help="Whisper VAD 설정 세 가지 비교")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=WHISPER_DEVICE)
    args = parser.parse_args()
    for path in args.audio:
        if not path.is_file():
            parser.error(f"오디오 파일을 찾을 수 없습니다. {path}")
    if args.vad:
        return compare_vad(args.audio, args.device)
    if len(args.audio) != 1:
        parser.error("여러 파일을 비교하려면 --vad를 지정하세요.")
    audio_path = args.audio[0]
    torch = importlib.util.find_spec("torch")
    if torch is not None and torch.origin is not None:
        libraries = Path(torch.origin).parent / "lib"
        os.environ["PATH"] = str(libraries) + os.pathsep + os.environ["PATH"]
    audio = decode_audio(str(audio_path), sampling_rate=16000)
    print(f"파일: {audio_path.name} · {len(audio) / 16000:.1f}초", flush=True)
    failures = 0
    for name, model in ((WHISPER, "small"), (QWEN, "base")):
        decode = None
        try:
            decode, device = load_backend(name, model, args.device)
            decode(audio[: 16000 * 3])
            times = []
            for _ in range(3):
                started = perf_counter()
                transcript = decode(audio)
                times.append(perf_counter() - started)
            label = f"{name} {model}" if name == WHISPER else name
            print(f"\n{label} · {device} · 전사 시간 중앙값 {median(times):.2f}초\n{transcript}", flush=True)
        except Exception as exc:
            failures += 1
            print(f"\n{name} 실행 실패: {exc}", flush=True)
        finally:
            del decode
            gc.collect()
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
