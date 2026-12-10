"""Send interview state poses to the loopback MuJoCo simulator."""
import json
from math import radians
from threading import Condition, Thread
import time
from urllib.request import Request, urlopen


POSES = {
    "idle": (0, 0, 0, 0),
    "listening": (5, 0, -9, 9),
    "thinking": (-3, 13, -20, 5),
    "speaking": (0, -5, -20, 20),
}


def request(path, payload=None):
    address = "http://127.0.0.1:8000/api/" + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(address, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=0.8) as response:
        return json.load(response)


def move_to(state):
    status = request("daemon/status")
    if status.get("state") != "running" or status.get("simulation_enabled") is not True:
        return None
    pitch, roll, right, left = POSES[state]
    return request("move/goto", {
        "head_pose": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": radians(roll),
                      "pitch": radians(pitch), "yaw": 0.0},
        "antennas": [radians(right), radians(left)], "duration": 0.30,
    })


class SimMotion:
    def __init__(self):
        self.condition = Condition()
        self.pending = None
        self.closed = False
        Thread(target=self._run, daemon=True).start()

    def set(self, state):
        with self.condition:
            if not self.closed:
                self.pending = state
                self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.closed)
                if self.closed:
                    return
                state, self.pending = self.pending, None
            try:
                if move_to(state) is not None:
                    time.sleep(0.31)
            except (OSError, ValueError):
                pass

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
