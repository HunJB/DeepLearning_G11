"""6순위: 오탐 막기 (F8)

회의록의 실패담("1초에 한 번씩 경고")을 막는다. 프레임 하나의 판정을 그대로 쓰지 않는다.
  - Smoother    : 지표를 최근 SMOOTH_S초 이동 평균으로 바꾼다(평활화)
  - Episodes    : 조건이 min_s 이상 이어져야 사건으로 센다(지속 시간). 사건이 되는 순간 "start", 끝나는 순간 "end"
  - ReactionGate: 같은 종류는 COOLDOWN_S 동안 다시 리액션하지 않고, 1분에 MAX_PER_MIN회까지만 한다
들어감/나옴 문턱 분리는 각 판정(gaze.classify, posture.classify)이 직전 상태를 받아 처리한다.
무효 구간: 얼굴·몸이 안 보이거나 로봇이 움직이는 프레임은 None으로 넘겨 판정하지 않는다.

사건(Episodes)은 리액션 제한과 상관없이 모두 기록한다. 발표 후 요약에는 실제 횟수가 들어가야 하기 때문이다.
"""
import copy
from collections import deque

import numpy as np

# 초깃값(문서 F8 표). 녹화 시험(문서 6장)으로 조정한다.
SMOOTH_S = 1.0       # 이동 평균 길이
COOLDOWN_S = 20.0    # 같은 종류 리액션 사이 최소 간격
MAX_PER_MIN = 2      # 1분에 할 수 있는 리액션 수(종류 합계)


class Smoother:
    """객체의 fields 값을 최근 window_s초 이동 평균으로 바꾼 사본을 돌려준다."""

    def __init__(self, fields, window_s=SMOOTH_S):
        self.fields = fields
        self.window_s = window_s
        self.buf = deque()  # (t, [값...])

    def update(self, obj, t):
        """obj가 None이면 None(평균에 넣지 않는다). 오래된 값은 시간이 지나면 빠진다."""
        while self.buf and self.buf[0][0] <= t - self.window_s:
            self.buf.popleft()
        if obj is None:
            return None
        self.buf.append((t, [getattr(obj, f) for f in self.fields]))
        mean = np.mean([v for _, v in self.buf], axis=0)
        out = copy.copy(obj)
        for f, m in zip(self.fields, mean):
            setattr(out, f, float(m))
        return out


class Episodes:
    """조건이 min_s 이상 이어진 구간을 (시작, 지속)으로 모은다. 조건이 끊기거나 안 보이면 구간이 끝난다."""

    def __init__(self, min_s):
        self.min_s = min_s
        self.since = None
        self.fired = False
        self.done = []

    def update(self, on, t):
        """구간이 min_s를 처음 넘은 프레임에서 "start", 사건이 된 구간이 끝난 프레임에서 "end", 그 밖에는 None.
        끝난 구간은 done[-1]에 (시작, 지속)으로 있다."""
        if on:
            if self.since is None:
                self.since = t
            if not self.fired and t - self.since >= self.min_s:
                self.fired = True
                return "start"
        elif self.since is not None:
            counted = t - self.since >= self.min_s
            if counted:
                self.done.append((self.since, t - self.since))
            self.since, self.fired = None, False
            if counted:
                return "end"
        return None

    def all(self, t_last):
        """끝난 구간 + 아직 이어지는 구간(min_s 이상이면)."""
        if self.since is not None and t_last - self.since >= self.min_s:
            return self.done + [(self.since, t_last - self.since)]
        return list(self.done)


class ReactionGate:
    """사건이 시작될 때 로봇이 리액션해도 되는지 정한다."""

    def __init__(self, cooldown_s=COOLDOWN_S, max_per_min=MAX_PER_MIN):
        self.cooldown_s = cooldown_s
        self.max_per_min = max_per_min
        self.last = {}        # 종류 → 마지막 리액션 시각
        self.recent = deque()  # 최근 1분의 리액션 시각

    def allow(self, kind, t):
        while self.recent and self.recent[0] <= t - 60.0:
            self.recent.popleft()
        if kind in self.last and t - self.last[kind] < self.cooldown_s:
            return False
        if len(self.recent) >= self.max_per_min:
            return False
        self.last[kind] = t
        self.recent.append(t)
        return True
