"""모션 연동부 (기획안 5절: motion.play(id, speed="normal"|"slow"))

모션 ID 7종은 기획안 모션 시나리오 표의 '모션 ID' 열과 1:1로 대응한다.
MotionPlayer가 별도 스레드에서 재생한다(기획안 P0):
  - 모션이 실패하거나 늦어도 대화는 계속한다(예외는 기록만 하고 버린다)
  - 이벤트 모션(질문·답변 반응·피드백 등)은 차례대로 재생한다. 대기 중인 맞장구는 버리고 그 자리를 차지한다
  - 다른 모션이 재생 중이거나 대기 중이면 맞장구(backchannel=True)는 버린다

백엔드:
  - NullMotion  : 로봇 없이 화면에 모션 이름만 찍는다
  - ReachyMotion: Reachy Mini 데몬(REST, 기본 http://127.0.0.1:8000)에 자세를 보낸다. 시뮬레이터(--sim)도 같다.
                  아래 KEYFRAMES의 각도는 흐름 확인용 임시값이다. 실제 동작은 모션 담당이 정해 이 표를 바꾼다
"""
import json
import math
import threading
import time
from collections import deque
from urllib.request import Request, urlopen

MOTIONS = ("greet", "attention", "nod", "antenna_wiggle", "think", "praise", "concern")
SLOW = 2.0       # speed="slow"면 각 동작 시간을 이만큼 늘린다
MAX_QUEUE = 3    # 대기할 수 있는 이벤트 모션 수. 넘치면 가장 오래된 것을 버린다(로봇이 늦어져도 밀리지 않게)

# (머리 pitch, 머리 roll, 머리 yaw, 오른쪽 안테나, 왼쪽 안테나, 몸통 yaw, 걸리는 시간 s). 각도는 도.
# 하드웨어 범위: 머리 pitch/roll ±40도, 머리-몸통 yaw 차이 65도 이하(기획안).
_N = (0, 0, 0, 0, 0, 0)  # 기본 자세
KEYFRAMES = {
    "greet": [(0, 0, 0, -30, 30, 20, 0.6), (12, 0, 0, -30, 30, 20, 0.3), (0, 0, 0, 0, 0, 0, 0.6)],
    "attention": [(-3, 0, 0, -25, 25, 0, 0.4)],                       # 정면, 안테나 세움(유지)
    "nod": [(12, 0, 0, 0, 0, 0, 0.25), (-2, 0, 0, 0, 0, 0, 0.25), (0, 0, 0, 0, 0, 0, 0.25)],
    "antenna_wiggle": [(0, 0, 0, -20, 20, 0, 0.4), (0, 0, 0, 20, -20, 0, 0.4), (*_N, 0.4)],
    "think": [(-5, 15, 0, -10, 10, 0, 0.5)],                          # 고개 기울이고 유지
    "praise": [(0, 0, 0, -35, 35, 0, 0.3), (12, 0, 0, -35, 35, 0, 0.25), (0, 0, 0, -35, 35, 0, 0.25), (*_N, 0.4)],
    "concern": [(5, -12, 0, 10, -10, 0, 0.8), (*_N, 0.6)],
}


class NullMotion:
    def check(self):
        return None

    def play(self, motion_id, speed="normal"):
        print(f"  [모션] {motion_id}" + (" (slow)" if speed == "slow" else ""), flush=True)

    def rest(self):
        pass

    def close(self):
        pass


class ReachyMotion:
    def __init__(self, url="http://127.0.0.1:8000"):
        self.api = url.rstrip("/") + "/api/"

    def _request(self, path, payload=None, timeout=1.0):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = Request(self.api + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout) as resp:
            return json.load(resp)

    def check(self):
        try:
            state = self._request("daemon/status").get("state")
        except Exception as exc:
            return f"Reachy Mini 데몬에 연결할 수 없습니다({self.api}): {exc}. reachy-mini-daemon --sim을 먼저 띄우세요."
        return None if state == "running" else f"Reachy Mini 데몬 상태가 running이 아닙니다: {state}"

    def _goto(self, pitch, roll, yaw, ant_r, ant_l, body_yaw, duration):
        r = math.radians
        self._request("move/goto", {
            "head_pose": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": r(roll), "pitch": r(pitch), "yaw": r(yaw)},
            "antennas": [r(ant_r), r(ant_l)], "body_yaw": r(body_yaw), "duration": duration,
        })
        time.sleep(duration)  # 데몬은 바로 돌아오므로 동작이 끝날 때까지 기다린다

    def play(self, motion_id, speed="normal"):
        k = SLOW if speed == "slow" else 1.0
        for *pose, duration in KEYFRAMES[motion_id]:
            self._goto(*pose, duration * k)

    def rest(self):
        self._goto(*_N, 0.6)

    def close(self):
        pass


class MotionPlayer:
    """모션을 별도 스레드에서 재생한다. 통합 흐름은 이것만 쓴다."""

    def __init__(self, backend, log=print):
        self.backend = backend
        self.log = log
        self.cond = threading.Condition()
        self.queue = deque()  # 대기 중인 모션 (motion_id, speed, backchannel)
        self.busy = False
        self.closed = False
        self.thread = threading.Thread(target=self._run, name="motion", daemon=True)
        self.thread.start()

    def check(self):
        try:
            return self.backend.check()
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    def play(self, motion_id, speed="normal", backchannel=False):
        if motion_id not in MOTIONS:
            raise ValueError(f"모르는 모션: {motion_id}")
        with self.cond:
            if self.closed:
                return
            if backchannel:
                if self.busy or self.queue:
                    return  # 다른 모션 중이면 맞장구는 버린다
            else:
                if self.queue and self.queue[0][2]:
                    self.queue.clear()  # 대기 중인 맞장구는 이벤트에 자리를 내준다
                if len(self.queue) >= MAX_QUEUE:
                    self.queue.popleft()
            self.queue.append((motion_id, speed, backchannel))
            self.cond.notify()

    def wait_idle(self, timeout=10.0):
        """대기·재생 중인 모션이 끝날 때까지 기다린다(시험·종료용)."""
        end = time.monotonic() + timeout
        with self.cond:
            while (self.busy or self.queue) and time.monotonic() < end:
                self.cond.wait(0.05)

    def _run(self):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.queue or self.closed)
                if self.closed:
                    return
                motion_id, speed, _ = self.queue.popleft()
                self.busy = True
            try:
                self.backend.play(motion_id, speed)
            except Exception as exc:  # 모션 실패는 대화를 멈추지 않는다
                self.log(f"[모션] {motion_id} 실패(무시): {type(exc).__name__}: {exc}")
            with self.cond:
                self.busy = False
                self.cond.notify_all()

    def close(self):
        """대기 중인 모션을 버리고, 재생 중인 것이 끝나면 기본 자세로 돌린다(기획안: 종료 시 기본 자세 복귀)."""
        with self.cond:
            self.queue.clear()
            self.closed = True
            self.cond.notify_all()
        self.thread.join(timeout=5)
        try:
            self.backend.rest()
        except Exception as exc:
            self.log(f"[모션] 기본 자세 복귀 실패(무시): {type(exc).__name__}: {exc}")
        self.backend.close()


def create_motion(name, url="http://127.0.0.1:8000"):
    if name == "none":
        return NullMotion()
    if name == "reachy":
        return ReachyMotion(url)
    raise ValueError(f"모르는 모션 백엔드: {name} (none, reachy)")
