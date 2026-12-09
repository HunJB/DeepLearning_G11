"""Keep the Korean voice loaded in its isolated Python environment."""
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Event, Lock, Thread

from .settings import NO_WINDOW, VENV_PYTHON


class MeloWorker:
    def __init__(self, root, entrypoint):
        self.root = Path(root)
        self.entrypoint = Path(entrypoint)
        self.process = None
        self.lock = Lock()
        self.closed = Event()

    def _reply(self, expected, timeout):
        try:
            line = self.replies.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError("MeloTTS 응답 시간이 초과되었습니다.") from exc
        if line is None:
            raise RuntimeError("MeloTTS가 종료되었습니다. runtime/melo.log를 확인하세요.")
        response = json.loads(line)
        if response["status"] != expected:
            raise RuntimeError(response.get("message", "MeloTTS 응답 오류"))

    def _start(self):
        if self.closed.is_set():
            raise RuntimeError("음성 합성기가 닫혔습니다.")
        if self.process is not None and self.process.poll() is None:
            return
        runtime = self.root / "runtime"
        runtime.mkdir(exist_ok=True)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8",
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        with (runtime / "melo.log").open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(
                [str(self.root / ".venv-tts" / VENV_PYTHON),
                 str(self.entrypoint), "--worker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                encoding="utf-8", env=env, **NO_WINDOW,
            )
        process = self.process
        if self.closed.is_set():
            self._terminate()
            raise RuntimeError("음성 합성기가 닫혔습니다.")
        replies = self.replies = Queue()

        def read():
            try:
                for line in process.stdout:
                    replies.put(line)
            finally:
                process.stdout.close()
                replies.put(None)

        Thread(target=read, daemon=True).start()
        self._reply("ready", 90)

    def _terminate(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()

    def synthesize(self, text, path):
        with self.lock:
            try:
                self._start()
                self.process.stdin.write(json.dumps({"text": text, "path": str(path)}) + "\n")
                self.process.stdin.flush()
                self._reply("ok", 30)
            except Exception:
                self._terminate()
                raise

    def close(self):
        self.closed.set()
        self._terminate()
