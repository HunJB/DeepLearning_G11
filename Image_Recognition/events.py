"""6순위: 오탐 막기 (F8)

프레임 하나의 판정을 그대로 쓰지 않는다. 회의록의 실패담("1초에 한 번씩 졸지 말라는 경고")을 막는 장치다.
  1. 나쁨 정도(level): 지표를 판정 문턱으로 나눠 1.0 = 문턱이 되게 맞춘다(posture.py, gaze.py의 문턱을 그대로 쓴다)
  2. 평활화: 최근 SMOOTH_S초 이동 평균. 한두 프레임 튀는 값이나 잠깐 얼굴을 놓친 프레임을 흡수한다
  3. 지속 시간 + 들어감/나옴 문턱: 평균이 ENTER 이상으로 HOLD_S초 이어지면 시작, LEAVE 이하로 내려가야 끝
     (문턱 근처에서 시작·끝이 깜빡이지 않는다)
  4. 리액션 제한: 같은 종류는 COOLDOWN_S초 안에 다시 리액션하지 않고, 모든 종류를 합쳐 1분에 MAX_PER_MIN회까지.
     이벤트 자체는 모두 기록한다. 발표 후 요약에는 다 들어가야 한다
얼굴·몸이 SMOOTH_S초 넘게 안 보이면 판정하지 않고, 지속 시간도 처음부터 다시 잰다.

이벤트 종류: slouch(구부정), tilt(기울어짐), head_down(고개 숙임·원고 보기), look_away(좌우로 시선 이탈)
"""
from collections import deque

from gaze import DOWN_PITCH_DEG, EYE_CONTACT_YAW_DEG, PITCH_DOWN_SIGN
from posture import SLOUCH_DROP, TILT_ABS_DEG, TILT_DELTA_DEG

# 초깃값(문서 F8). 녹화 시험(문서 6장)으로 조정한다.
SMOOTH_S = 1.0
ENTER, LEAVE = 1.0, 0.6  # 문서의 들어감 −15% / 나옴 −8%와 비슷한 비율(약 0.55)
HOLD_S = {"slouch": 3.0, "tilt": 3.0, "head_down": 3.0, "look_away": 2.0}  # 문서: 구부정·숙임 3초, 시선 이탈 2초
COOLDOWN_S = 20.0
MAX_PER_MIN = 2


def levels(face, posture, base):
    """이번 프레임의 종류별 나쁨 정도(1.0 = 문턱). face: FaceResult, posture: PostureState, base: Baseline.
    안 보이는 쪽(None)의 종류는 None."""
    out = dict.fromkeys(HOLD_S)
    if posture is not None:
        out["slouch"] = posture.slouch_drop / SLOUCH_DROP
        tilt = posture.tilt_delta + base.shoulder_tilt  # 기준과 상관없는 절대 기울기
        out["tilt"] = max(abs(posture.tilt_delta) / TILT_DELTA_DEG, abs(tilt) / TILT_ABS_DEG)
    if face is not None:
        out["head_down"] = (face.pitch - base.pitch) * PITCH_DOWN_SIGN / DOWN_PITCH_DEG
        out["look_away"] = abs(face.yaw - base.yaw) / EYE_CONTACT_YAW_DEG
    return out


class MovingAverage:
    def __init__(self, window_s=SMOOTH_S):
        self.window = window_s
        self.items = deque()

    def update(self, x, t):
        """x가 None(안 보임)이면 넣지 않는다. 창 안에 값이 하나도 없으면 None."""
        if x is not None:
            self.items.append((t, x))
        while self.items and self.items[0][0] <= t - self.window:
            self.items.popleft()
        return sum(v for _, v in self.items) / len(self.items) if self.items else None


class EventDetector:
    """지속 시간 + 들어감/나옴 문턱(문서 5장). 쿨다운은 리액션에만 걸도록 ReactionGate로 뺐다."""

    def __init__(self, hold_s, enter=ENTER, leave=LEAVE):
        self.hold, self.enter, self.leave = hold_s, enter, leave
        self.since = None    # 문턱을 넘은 시각
        self.active = False
        self.start_t = None  # 진행 중이거나 마지막으로 끝난 이벤트의 시작 시각

    def update(self, level, t):
        """level: 평활화한 나쁨 정도 또는 None(안 보임). 'start', 'end' 또는 None을 돌려준다."""
        if level is None:
            if not self.active:
                self.since = None
            return None
        if not self.active:
            if level < self.enter:
                self.since = None
                return None
            if self.since is None:
                self.since = t
            if t - self.since >= self.hold:
                self.active, self.start_t = True, self.since
                return "start"
        elif level <= self.leave:
            self.active, self.since = False, None
            return "end"
        return None


class ReactionGate:
    """로봇 리액션 제한: 같은 종류 쿨다운 + 전체 분당 상한."""

    def __init__(self, cooldown_s=COOLDOWN_S, max_per_min=MAX_PER_MIN):
        self.cooldown, self.max_per_min = cooldown_s, max_per_min
        self.last = {}         # 종류별 마지막 리액션 시각
        self.recent = deque()  # 최근 60초의 리액션 시각

    def allow(self, kind, t):
        while self.recent and self.recent[0] <= t - 60.0:
            self.recent.popleft()
        if kind in self.last and t - self.last[kind] < self.cooldown:
            return False
        if len(self.recent) >= self.max_per_min:
            return False
        self.last[kind] = t
        self.recent.append(t)
        return True


class EventMonitor:
    def __init__(self, base):
        self.base = base
        self.smooth = {k: MovingAverage() for k in HOLD_S}
        self.detectors = {k: EventDetector(h) for k, h in HOLD_S.items()}
        self.gate = ReactionGate()
        self.level = dict.fromkeys(HOLD_S)  # 종류별 최근 평활화 값(화면 표시용)
        self.events = []                    # 끝난 이벤트 {"type", "t", "dur"}. 발표 후 요약(7순위)의 재료

    def update(self, face, posture, t):
        """이번 프레임에 일어난 일의 목록.
        시작: {"type", "phase": "start", "t": 시작 시각, "react": 로봇이 리액션할지}
        끝  : {"type", "phase": "end", "t": 시작 시각, "dur": 지속 시간}"""
        out = []
        for kind, x in levels(face, posture, self.base).items():
            lv = self.level[kind] = self.smooth[kind].update(x, t)
            det = self.detectors[kind]
            r = det.update(lv, t)
            if r == "start":
                out.append({"type": kind, "phase": "start", "t": round(det.start_t, 1),
                            "react": self.gate.allow(kind, t)})
            elif r == "end":
                ev = {"type": kind, "t": round(det.start_t, 1), "dur": round(t - det.start_t, 1)}
                self.events.append(ev)
                out.append({**ev, "phase": "end"})
        return out

    def active(self):
        """지금 진행 중인 이벤트 종류."""
        return [k for k, d in self.detectors.items() if d.active]

    def finish(self, t):
        """발표가 끝날 때 부른다. 진행 중인 이벤트를 t에 끝난 것으로 기록한다."""
        for kind, det in self.detectors.items():
            if det.active:
                self.events.append({"type": kind, "t": round(det.start_t, 1), "dur": round(t - det.start_t, 1)})
                det.active, det.since = False, None
