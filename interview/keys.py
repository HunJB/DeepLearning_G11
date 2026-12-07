"""콘솔 입력: Enter = 답변 종료, q = 면접 종료(기획안 P1 종료 키).

입력은 별도 스레드가 읽는다. 그래야 '3분 동안 Enter를 기다리다 시간이 지나면 안내'처럼 시간 제한을 둘 수 있다.
"""
import queue
import sys
import threading


class Quit(Exception):
    """사용자가 q로 면접을 끝냈다(또는 입력이 닫혔다)."""


class Keyboard:
    def __init__(self, stream=None):
        self.lines = queue.Queue()
        self.last_line = ""   # 마지막으로 받은 줄(콘솔 음성 대역은 이것을 답변 내용으로 쓴다)
        threading.Thread(target=self._read, args=(stream or sys.stdin,), daemon=True).start()

    def _read(self, stream):
        for line in stream:
            self.lines.put(line.rstrip("\r\n"))
        self.lines.put(None)  # 입력이 닫혔다

    def _take(self, line):
        if line is None or line.strip().lower() == "q":
            raise Quit
        self.last_line = line
        return line

    def wait(self, timeout=None):
        """줄 하나를 기다려 돌려준다. timeout초가 지나면 None. q를 받으면 Quit."""
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            return None
        return self._take(line)

    def clear(self):
        """로봇이 말하는 동안 미리 친 입력을 버린다(다음 답변이 바로 끝나지 않게). q가 있었으면 Quit."""
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return
            self._take(line)
