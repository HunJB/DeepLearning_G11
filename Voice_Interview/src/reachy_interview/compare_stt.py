"""Compare both STT backends on exactly the same audio file."""
import argparse
import gc
import importlib.util
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from faster_whisper.audio import decode_audio

from .live_stt import QWEN, WHISPER, load_backend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error("오디오 파일을 찾을 수 없습니다.")
    torch = importlib.util.find_spec("torch")
    if torch is not None and torch.origin is not None:
        libraries = Path(torch.origin).parent / "lib"
        os.environ["PATH"] = str(libraries) + os.pathsep + os.environ["PATH"]
    audio = decode_audio(str(args.audio), sampling_rate=16000)
    print(f"파일: {args.audio.name} · {len(audio) / 16000:.1f}초", flush=True)
    failures = 0
    for name, model in ((WHISPER, "small"), (QWEN, "base")):
        decode = None
        try:
            decode, device = load_backend(name, model, "cuda")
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
