import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
import time

import sounddevice as sd
from scipy.io import wavfile

from .live_stt import App, WHISPER
from .llm import LocalLlm
from .melo_worker import MeloWorker
from .rag import Search
from .settings import ASSET_ROOT, MACOS
from .sim_motion import SimMotion
from .tts import MELO_ENTRYPOINT, SYSTEM_TTS, spoken_text, synthesize


FIRST_QUESTION = "이번 프로젝트에서 맡은 역할을 설명해 주세요."
SAMPLE_DOCUMENTS = """자기소개서
3인 팀에서 한국어 모의면접 로봇을 개발했다. 음성 인식과 재생을 맡아 Whisper와 Qwen3-ASR을 같은 녹음으로 비교했다.

채용공고
음성 AI 인턴은 한국어 음성 인식 모델의 오류와 지연을 측정하고, 결과를 서비스에 적용한다."""


def play_question(path, cancelled, on_start):
    rate, samples = wavfile.read(path)
    if samples.ndim == 1:
        samples = samples[:, None]
    position = 0
    finished = Event()

    def output(buffer, frames, timing, status):
        nonlocal position
        if cancelled.is_set():
            raise sd.CallbackAbort
        chunk = samples[position:position + frames]
        buffer[:len(chunk)] = chunk
        buffer[len(chunk):] = 0
        position += len(chunk)
        if position == len(samples):
            raise sd.CallbackStop

    if cancelled.is_set():
        return
    with sd.OutputStream(samplerate=rate, channels=samples.shape[1], dtype=samples.dtype.name,
                         callback=output, finished_callback=finished.set) as stream:
        on_start()
        while not finished.is_set():
            if cancelled.wait(0.02):
                stream.abort()
                return


class Demo(App):
    def __init__(self, root, cpu):
        import tkinter as tk
        from tkinter import ttk

        super().__init__(root, WHISPER, "small", "cpu" if MACOS else "cuda")
        self.llm = LocalLlm(cpu)
        self.melo = MeloWorker(ASSET_ROOT, MELO_ENTRYPOINT)
        self.motion = SimMotion()
        self.search = Search()
        self.question = FIRST_QUESTION
        self.busy = False
        self.turn = None
        self.turn_lock = Lock()
        self.discard_recording = False
        self.advance_callback = None
        self.passages = []
        self.auto_interview = False
        self.completed_turns = 0
        self.history = []
        self.answers = []
        self.answer_ended_at = None
        self.stt_finished_at = None
        root.title("Reachy Mini | 로컬 면접 데모")
        root.geometry("850x770")
        panel = ttk.Frame(root, padding=(16, 0, 16, 16))
        panel.pack(fill="x", side="bottom")
        doc_bar = ttk.Frame(panel)
        doc_bar.pack(fill="x")
        ttk.Label(doc_bar, text="자소서·채용공고 · 문단별로 줄을 나눠 붙여넣기").pack(side="left")
        ttk.Button(doc_bar, text="샘플 자료 넣기", command=self.add_sample).pack(side="right")
        self.docs = tk.Text(panel, height=5, wrap="word")
        self.docs.pack(fill="x", pady=(4, 8))
        self.output = tk.StringVar(value=FIRST_QUESTION)
        ttk.Label(panel, textvariable=self.output, wraplength=785,
                  font=("맑은 고딕", 12, "bold")).pack(anchor="w")
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x", pady=(8, 0))
        has_melo = not MACOS and (ASSET_ROOT / ".venv-tts/Scripts/python.exe").is_file()
        self.engine = tk.StringVar(value="MeloTTS" if has_melo else SYSTEM_TTS)
        engines = (SYSTEM_TTS,) if MACOS else (SYSTEM_TTS, "MeloTTS")
        ttk.Combobox(buttons, textvariable=self.engine, values=engines,
                     state="readonly", width=16).pack(side="left")
        self.ask_button = ttk.Button(buttons, text="질문 생성 및 재생", command=lambda: self.run_turn(True))
        self.ask_button.pack(side="left", padx=8)
        self.play_button = ttk.Button(buttons, text="현재 질문 읽기", command=lambda: self.run_turn(False))
        self.play_button.pack(side="left")
        ttk.Button(buttons, text="참고 문단", command=self.show_passages).pack(side="left", padx=8)
        self.session_button = ttk.Button(buttons, text="5턴 면접 시작", command=self.start_interview)
        self.session_button.pack(side="right")
        self.info = tk.StringVar(value="MeloTTS 준비 중…" if has_melo else f"{SYSTEM_TTS} 음성 사용")
        ttk.Label(panel, textvariable=self.info, wraplength=790).pack(anchor="w", pady=(5, 0))
        if has_melo:
            Thread(target=self.warm_melo, daemon=True).start()
        root.bind("<Return>", self.finish_answer)

    def start_interview(self):
        if self.busy or self.stream is not None or str(self.device["state"]) == "disabled":
            return
        if self.model is None or not self.devices:
            self.info.set("STT가 준비된 뒤 마이크를 선택해 주세요.")
            return
        self.auto_interview = True
        self.completed_turns = 0
        self.history = []
        self.answers = []
        self.answer_ended_at = None
        self.stt_finished_at = None
        self.question = FIRST_QUESTION
        self.output.set(self.question)
        self.show("")
        self.session_button.configure(text="자동 면접 종료", command=self.end_interview)
        self.run_turn(False)

    def end_interview(self):
        self.auto_interview = False
        self.answer_ended_at = None
        if self.advance_callback is not None:
            self.root.after_cancel(self.advance_callback)
            self.advance_callback = None
        if self.turn is not None:
            self.turn.set()
            self.turn = None
            self.busy = False
            self.restore_turn_controls()
            self.info.set("자동 면접을 종료했어요.")
        if str(self.device["state"]) == "disabled":
            self.discard_recording = True
            self.info.set("자동 면접을 종료했어요.")
        if self.stream is not None:
            self.stop()
        self.session_button.configure(text="5턴 면접 시작", command=self.start_interview)
        if not self.busy:
            self.ask_button.configure(state="normal")
            self.play_button.configure(state="normal")
        self.motion.set("idle")

    def restore_turn_controls(self):
        self.ask_button.configure(state="normal")
        self.play_button.configure(state="normal")
        self.model_picker.configure(state="readonly")
        if self.model is not None and self.devices:
            self.start_button.configure(state="normal")

    def start(self):
        super().start()
        if self.stream is not None:
            self.motion.set("listening")

    def finish_answer(self, event):
        if self.auto_interview and self.stream is not None and event.widget != self.docs:
            self.stop()
            return "break"
        return None

    def stop(self):
        was_recording = self.stream is not None
        if self.auto_interview and self.stream is not None:
            self.answer_ended_at = time.monotonic()
            self.stt_finished_at = None
        super().stop()
        if was_recording:
            self.motion.set("thinking")

    def warm_melo(self):
        try:
            with TemporaryDirectory(prefix="reachy_warmup_") as temp:
                self.melo.synthesize("안녕하세요.", Path(temp) / "warmup.wav")
            message = "MeloTTS 준비 완료"
        except Exception as exc:
            message = f"MeloTTS 준비 실패 · {exc}"
        self.events.put(("melo_status", message))

    def add_sample(self):
        if not self.docs.get("1.0", "end-1c").strip():
            self.docs.insert("1.0", SAMPLE_DOCUMENTS)
        else:
            self.info.set("기존 자료를 지운 뒤 샘플을 넣을 수 있습니다.")

    def show_passages(self):
        from tkinter import messagebox
        messagebox.showinfo("참고 문단", "\n\n".join(self.passages) or "아직 검색한 문단이 없습니다.",
                            parent=self.root)

    def begin_turn(self, status):
        self.turn = Event()
        self.busy = True
        self.motion.set("thinking")
        self.info.set(status)
        for control in (self.start_button, self.model_picker, self.ask_button, self.play_button):
            control.configure(state="disabled")
        return self.turn

    def run_turn(self, generate):
        if self.busy or self.stream is not None or str(self.device["state"]) == "disabled":
            self.info.set("녹음을 중지하고 전사가 끝난 뒤 다시 눌러 주세요.")
            return
        answer = self.box.get("1.0", "end-1c").strip()
        docs = self.docs.get("1.0", "end-1c")
        previous, engine = self.question, self.engine.get()
        history = tuple(self.history[:-2][-4:]) if self.auto_interview else ()
        ended_at = self.answer_ended_at
        stt_finished_at = self.stt_finished_at
        turn = self.begin_turn("자료 검색 및 질문 생성 중…" if generate else "음성 합성 중…")

        def emit(kind, value=None):
            self.events.put((kind, (turn, value)))

        def render_turn():
            question = previous
            timings = {}
            if ended_at is not None and stt_finished_at is not None:
                timings["STT 마무리"] = stt_finished_at - ended_at
            if generate:
                started_at = time.monotonic()
                if self.llm.process is None or self.llm.process.poll() is not None:
                    self.llm.start()
                startup = time.monotonic() - started_at
                if turn.is_set():
                    return
                started_at = time.monotonic()
                passages = self.search.retrieve(docs, (previous + " " + answer) if answer else "지원자의 주요 경험과 채용 직무")
                timings["RAG"] = time.monotonic() - started_at
                if turn.is_set():
                    return
                started_at = time.monotonic()
                question = self.llm.question(previous if answer else "", answer, passages, history)
                timings["LLM"] = startup + time.monotonic() - started_at
                if turn.is_set():
                    return
                emit("question", (question, passages))
            actual_engine = engine
            with TemporaryDirectory(prefix="reachy_question_") as temp:
                wav = Path(temp) / "question.wav"
                started_at = time.monotonic()
                try:
                    if engine == "MeloTTS":
                        self.melo.synthesize(spoken_text(question), wav)
                    else:
                        synthesize(question, wav, engine)
                except (RuntimeError, OSError, subprocess.TimeoutExpired):
                    if turn.is_set():
                        return
                    if engine != "MeloTTS":
                        raise
                    actual_engine = SYSTEM_TTS
                    synthesize(question, wav, actual_engine)
                if turn.is_set():
                    return
                timings["TTS"] = time.monotonic() - started_at

                def on_playback_start():
                    if ended_at is not None:
                        timings["답변 종료 → 출력 시작"] = time.monotonic() - ended_at
                    emit("speaking")

                play_question(wav, turn, on_playback_start)
            detail = f"재생 완료 · {actual_engine}"
            detail += " · " + " / ".join(f"{name} {seconds:.2f}초" for name, seconds in timings.items())
            emit("turn_done", (True, detail))

        def worker():
            try:
                with self.turn_lock:
                    if not turn.is_set():
                        render_turn()
            except Exception as exc:
                emit("turn_done", (False, f"오류 · {exc}"))
        Thread(target=worker, daemon=True).start()

    def run_feedback(self, closing_status):
        answers = tuple(self.answers)
        turn = self.begin_turn("답변을 바탕으로 종합 피드백 작성 중…")

        def worker():
            try:
                with self.turn_lock:
                    if turn.is_set():
                        return
                    if self.llm.process is None or self.llm.process.poll() is not None:
                        self.llm.start()
                    if turn.is_set():
                        return
                    strength, improvement = self.llm.feedback(answers)
                result = "\n\n".join(
                    f"{label} · {number}번 답변 ‘{quote}’\n{comment}"
                    for label, (number, quote, comment) in (("잘한 점", strength), ("보완할 점", improvement))
                )
            except Exception:
                result = None
            self.events.put(("feedback_done", (turn, (result, closing_status))))

        Thread(target=worker, daemon=True).start()

    def handle_custom_event(self, kind, value):
        if self.discard_recording:
            if kind == "text":
                return True
            if kind in ("done", "error"):
                self.discard_recording = False
        if kind == "done" and self.auto_interview:
            self.stt_finished_at = time.monotonic()
            # Let the base handler restore the audio controls before starting the next phase.
            self.advance_callback = self.root.after_idle(self.advance_interview)
            return False
        if kind == "done":
            self.motion.set("idle")
        if kind == "error" and self.auto_interview:
            self.end_interview()
            self.discard_recording = False
            self.info.set("음성 인식 오류 · 자동 진행을 멈췄어요.")
            return False
        if kind == "melo_status":
            if not self.busy and self.engine.get() == "MeloTTS":
                self.info.set(value)
            return True
        if kind in ("question", "speaking", "turn_done", "feedback_done"):
            turn, value = value
            if turn is not self.turn:
                return True
        if kind == "speaking":
            self.motion.set("speaking")
            return True
        if kind == "question":
            self.question, self.passages = value
            self.output.set(self.question)
            self.info.set(f"RAG 문단 {len(self.passages)}개 참고 · 음성 합성 중…")
            return True
        if kind == "feedback_done":
            result, closing_status = value
            self.turn = None
            self.busy = False
            self.restore_turn_controls()
            self.end_interview()
            if result is not None:
                self.output.set(result)
            else:
                closing_status = f"종합 피드백 생성 실패 · {closing_status}"
            self.info.set(f"5턴 면접 완료 · {closing_status}")
            return True
        if kind == "turn_done":
            success, detail = value
            self.turn = None
            self.busy = False
            self.info.set(detail)
            if success:
                print(detail, flush=True)
            self.restore_turn_controls()
            if self.auto_interview:
                if self.completed_turns >= 5:
                    self.run_feedback(detail)
                elif not success:
                    self.end_interview()
                else:
                    self.start()
                    if self.stream is None:
                        self.end_interview()
                    else:
                        self.ask_button.configure(state="disabled")
                        self.play_button.configure(state="disabled")
                        self.info.set(f"{self.completed_turns + 1}/5 · 답변 후 Enter · {detail}")
            else:
                self.motion.set("idle")
            return True
        return False

    def advance_interview(self):
        self.advance_callback = None
        if not self.auto_interview or self.busy:
            return
        if not self.box.get("1.0", "end-1c").strip():
            self.answer_ended_at = None
            self.start()
            if self.stream is not None:
                self.info.set("전사된 답변이 없어요. 다시 말씀한 뒤 Enter를 누르세요.")
            else:
                self.end_interview()
            return
        self.completed_turns += 1
        answer = self.box.get("1.0", "end-1c").strip()
        self.answers.append((self.question, answer))
        self.history.extend((("ai", self.question), ("human", answer[:350])))
        if self.completed_turns == 5:
            self.question = "수고하셨습니다. 면접은 여기까지입니다."
            self.output.set(self.question)
            self.run_turn(False)
        else:
            self.run_turn(True)

    def close(self):
        self.end_interview()
        self.llm.close()
        self.melo.close()
        super().close()
        self.motion.close()


if __name__ == "__main__":
    import tkinter as tk

    parser = argparse.ArgumentParser()
    parser.add_argument("--llm-cpu", action="store_true", help="Run the local LLM on CPU")
    args = parser.parse_args()
    root = tk.Tk()
    Demo(root, args.llm_cpu)
    root.mainloop()
