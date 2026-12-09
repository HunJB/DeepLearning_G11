import argparse
from importlib.util import find_spec
from math import gcd
from pathlib import Path
from queue import Empty, SimpleQueue
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from scipy.signal import resample_poly

from .settings import MACOS, MODEL_ROOT, load_settings


WHISPER = "Whisper"
QWEN = "Qwen3-ASR-0.6B"


def load_qwen_class():
    import os

    os.environ.setdefault("USE_TF", "0")
    nagisa = find_spec("nagisa")
    if sys.platform == "win32" and nagisa and nagisa.origin and not nagisa.origin.isascii():
        # DyNet opens Nagisa's data through a narrow Windows path.
        # Load the Japanese tokenizer once from an ASCII path; this app uses Korean ASR only.
        with TemporaryDirectory(prefix="reachy_qwen_") as temp:
            copytree(Path(nagisa.origin).parent, Path(temp) / "nagisa")
            sys.path.insert(0, temp)
            try:
                from qwen_asr import Qwen3ASRModel
            finally:
                sys.path.remove(temp)
    else:
        from qwen_asr import Qwen3ASRModel
    return Qwen3ASRModel


def load_backend(name, whisper_model, device):
    if name == QWEN:
        import torch

        Qwen3ASRModel = load_qwen_class()
        use_gpu = device != "cpu" and torch.cuda.is_available()
        if device == "cuda" and not use_gpu:
            raise RuntimeError("PyTorch에서 NVIDIA GPU를 찾을 수 없습니다.")
        model_dir = MODEL_ROOT / QWEN
        model_source = str(model_dir) if (model_dir / "model.safetensors").is_file() else "Qwen/Qwen3-ASR-0.6B"
        model = Qwen3ASRModel.from_pretrained(
            model_source,
            dtype=torch.bfloat16 if use_gpu else torch.float32,
            device_map="cuda:0" if use_gpu else "cpu",
            max_inference_batch_size=1, max_new_tokens=256,
        )

        def decode(samples):
            if not get_speech_timestamps(samples, VadOptions(min_silence_duration_ms=300)):
                return ""
            return model.transcribe(audio=(samples, 16000), language="Korean")[0].text.strip()

        return decode, "GPU" if use_gpu else "CPU"

    model, processor = load_whisper_model(whisper_model, device)
    settings = load_settings()[0]

    def decode(samples):
        return transcribe_whisper(model, samples, settings)

    return decode, processor


def load_whisper_model(whisper_model, device):
    use_gpu = device == "cuda"
    if use_gpu and sys.platform == "win32":
        import os

        torch = find_spec("torch")
        if torch is not None and torch.origin is not None:
            libraries = str(Path(torch.origin).parent / "lib")
            paths = os.environ["PATH"].split(os.pathsep)
            if libraries not in paths:
                os.environ["PATH"] = libraries + os.pathsep + os.environ["PATH"]
    compute_type = "auto" if MACOS else ("float16" if use_gpu else "int8")
    model = WhisperModel(whisper_model, device="cuda" if use_gpu else "cpu", compute_type=compute_type)

    return model, "GPU" if use_gpu else "CPU"


def transcribe_whisper(model, samples, settings):
    segments, _ = model.transcribe(
        samples, language="ko", beam_size=settings.beam_size, vad_filter=settings.vad_filter,
        vad_parameters={"threshold": settings.vad_threshold,
                        "min_silence_duration_ms": settings.min_silence_ms,
                        "speech_pad_ms": settings.speech_pad_ms},
        hotwords=settings.hotwords,
        condition_on_previous_text=False, without_timestamps=True,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def transcribe(decode, samples, rate):
    if rate != 16000:
        divisor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, rate // divisor)
    return decode(samples)


def listen(model, pending, stopped, rate, emit):
    frames = np.empty(0, dtype=np.float32)
    confirmed = []
    last_size = 0
    last_update = monotonic()
    chunk = rate * 25
    while True:
        try:
            frames = np.concatenate((frames, pending.get(timeout=0.15)))
        except Empty:
            pass
        while frames.size >= chunk:
            text = transcribe(model, frames[:chunk], rate)
            if text:
                confirmed.append(text)
            frames = frames[chunk:]
            last_size = 0
            emit("text", "\n".join(confirmed))
        ending = stopped.is_set() and pending.empty()
        should_update = not stopped.is_set() and frames.size - last_size >= rate and monotonic() - last_update >= 1.2
        if ending or should_update:
            last_size = frames.size
            last_update = monotonic()
            text = transcribe(model, frames, rate) if frames.size >= rate // 4 else ""
            emit("text", "\n".join([*confirmed, *([text] if text else [])]))
            if ending:
                return


class App:
    def __init__(self, root, model_name, whisper_model, device):
        import tkinter as tk
        from tkinter import ttk
        from tkinter.scrolledtext import ScrolledText

        self.root = root
        self.model = None
        self.stream = None
        self.events = SimpleQueue()
        self.whisper_model = whisper_model
        self.run_device = device
        self.devices = {
            f"{index} · {dev['name']} ({sd.query_hostapis(dev['hostapi'])['name']})": index
            for index, dev in enumerate(sd.query_devices()) if dev["max_input_channels"]
        }
        root.title("Reachy Mini | 한국어 STT 테스트")
        root.geometry("820x480")
        outer = ttk.Frame(root, padding=16)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="한국어 실시간 음성 인식", font=("맑은 고딕", 17, "bold")).pack(anchor="w")
        ttk.Label(outer, text="마이크로 말하면 아래에 전사문이 표시됩니다. 녹음 중에는 문장이 바뀔 수 있습니다.").pack(anchor="w", pady=(4, 14))
        model_bar = ttk.Frame(outer)
        model_bar.pack(fill="x", pady=(0, 8))
        ttk.Label(model_bar, text="STT 모델").pack(side="left", padx=(0, 8))
        self.model_picker = ttk.Combobox(model_bar, values=(WHISPER, QWEN), state="readonly", width=28)
        self.model_picker.set(model_name)
        self.model_picker.pack(side="left")
        self.model_picker.bind("<<ComboboxSelected>>", lambda _: self.load_model())
        bar = ttk.Frame(outer)
        bar.pack(fill="x")
        self.device = ttk.Combobox(bar, values=list(self.devices), state="readonly", width=49)
        self.device.pack(side="left", fill="x", expand=True)
        default = sd.default.device[0]
        for name, index in self.devices.items():
            if index == default:
                self.device.set(name)
                break
        if not self.device.get() and self.devices:
            self.device.current(0)
        self.start_button = ttk.Button(bar, text="녹음 시작", command=self.start, state="disabled")
        self.start_button.pack(side="left", padx=(8, 0))
        self.stop_button = ttk.Button(bar, text="중지", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=(6, 0))
        self.box = ScrolledText(outer, wrap="word", font=("맑은 고딕", 13), padx=10, pady=10, state="disabled")
        self.box.pack(fill="both", expand=True, pady=12)
        ttk.Button(outer, text="전사문 복사", command=self.copy).pack(side="right")
        self.status = tk.StringVar()
        ttk.Label(outer, textvariable=self.status, wraplength=640).pack(side="left", fill="x", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)
        self.load_model()

    def load_model(self):
        name = self.model_picker.get()
        self.model = None
        self.model_picker.configure(state="disabled")
        self.start_button.configure(state="disabled")
        self.status.set(f"{name} 불러오는 중… 처음 실행할 때는 모델을 다운로드합니다.")
        def load():
            try:
                self.events.put(("ready", load_backend(name, self.whisper_model, self.run_device)))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        Thread(target=load, daemon=True).start()

    def show(self, text):
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        self.box.insert("1.0", text)
        self.box.see("end")
        self.box.configure(state="disabled")

    def start(self):
        index = self.devices[self.device.get()]
        rate = int(sd.query_devices(index, "input")["default_samplerate"])
        pending = SimpleQueue()
        stopped = Event()

        def capture(indata, frames, time_info, status):
            pending.put(indata[:, 0].copy())

        try:
            self.stream = sd.InputStream(device=index, channels=1, samplerate=rate, dtype="float32", callback=capture)
            self.stream.start()
        except sd.PortAudioError as exc:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.status.set(f"마이크를 열 수 없습니다. {exc}")
            return
        self.stopped = stopped
        self.show("")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.device.configure(state="disabled")
        self.model_picker.configure(state="disabled")
        self.status.set(f"듣는 중 · {rate} Hz")

        def worker():
            try:
                listen(self.model, pending, stopped, rate, lambda k, v: self.events.put((k, v)))
                self.events.put(("done", "전사 완료"))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        Thread(target=worker, daemon=True).start()

    def stop(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
            self.stopped.set()
            self.stop_button.configure(state="disabled")
            self.status.set("마지막 구간 전사 중…")

    def close(self):
        self.stop()
        self.root.destroy()

    def copy(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.box.get("1.0", "end-1c"))

    def handle_custom_event(self, kind, value):
        return False

    def poll(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if self.handle_custom_event(kind, value):
                continue
            if kind == "text":
                self.show(value)
                continue
            if kind == "ready":
                self.model, processor = value
                value = f"{self.model_picker.get()} · {processor} · 준비 완료" if self.devices else "사용 가능한 마이크가 없습니다."
            if kind == "error":
                self.stop()
                value = f"오류 · {value}"
            self.stop_button.configure(state="disabled")
            self.status.set(value)
            self.device.configure(state="readonly")
            self.model_picker.configure(state="readonly")
            if self.model is not None and self.devices:
                self.start_button.configure(state="normal")
        self.root.after(100, self.poll)


def main():
    parser = argparse.ArgumentParser(description="Reachy Korean speech recognition test")
    parser.add_argument("--model", default="base")
    parser.add_argument("--backend", choices=("whisper", "qwen"), default="whisper")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--file", help="Transcribe an audio file without opening the microphone")
    args = parser.parse_args()
    name = QWEN if args.backend == "qwen" else WHISPER
    if args.file:
        from faster_whisper.audio import decode_audio

        decode, processor = load_backend(name, args.model, args.device)
        print(f"{name} | {processor}")
        print(decode(decode_audio(args.file, sampling_rate=16000)))
        return
    import tkinter as tk

    root = tk.Tk()
    App(root, name, args.model, args.device)
    root.mainloop()


if __name__ == "__main__":
    main()
