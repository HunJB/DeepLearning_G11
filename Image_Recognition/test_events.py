"""events.py(6순위 오탐 막기) 시험. 합성 시계열로 각 장치가 의도대로 동작하는지 본다.
실행: python test_events.py
실제 사람·카메라 값으로 한 시험이 아니다. 문턱 조정은 녹화 시험(문서 6장)으로 한다.
"""
from types import SimpleNamespace

import numpy as np

from baseline import Baseline
from events import (ENTER, LEAVE, EventDetector, EventMonitor, MovingAverage, ReactionGate)
from posture import SLOUCH_DROP

FPS = 20


def run(levels_fn, duration_s, hold_s=3.0):
    """levels_fn(t) → 이번 프레임의 나쁨 정도(None = 안 보임). (phase, 발생 시각, 시작 시각) 목록."""
    ma, det, out = MovingAverage(), EventDetector(hold_s), []
    for i in range(int(duration_s * FPS)):
        t = i / FPS
        r = det.update(ma.update(levels_fn(t), t), t)
        if r:
            out.append((r, t, det.start_t))
    return out


def test_noise_and_spikes_make_no_event():
    # 바른 자세 2분: 프레임마다 흔들리고(일부 프레임은 문턱을 넘는다), 3초마다 한 프레임씩 크게 튀고, 가끔 0.3초 놓친다
    rng = np.random.default_rng(0)
    noise = rng.normal(0.3, 0.35, 120 * FPS)

    def lv(t):
        i = int(round(t * FPS))
        if i % (3 * FPS) == 0:
            return 3.0
        if i % (10 * FPS) < 6:
            return None
        return noise[i]
    frames_over = sum(1 for i in range(120 * FPS) if (lv(i / FPS) or 0) >= ENTER)
    events = run(lv, 120)
    print(f"  바른 자세 2분: 문턱을 넘은 프레임 {frames_over}개 → 이벤트 {len(events)}개")
    assert frames_over > 50  # 프레임 하나로 판정했다면 오탐이 많았을 조건이다
    assert events == []


def test_sustained_bad_fires_within_hold_plus_1s():
    events = run(lambda t: 1.5 if 10 <= t < 16 else 0.2, 25)
    (p1, fire, start), (p2, end, _) = events
    print(f"  10~16초 나쁜 자세: 시작 판정 {fire:.2f}초(시작 시각 {start:.2f}), 끝 판정 {end:.2f}초")
    assert p1 == "start" and p2 == "end"
    assert 13.0 <= fire <= 14.0  # 문서 기준: 지속 시간(3초) + 1초 이내
    assert 16.0 <= end <= 17.0


def test_shorter_than_hold_makes_no_event():
    assert run(lambda t: 1.5 if 10 <= t < 12.5 else 0.2, 20) == []


def test_hysteresis_keeps_event_between_leave_and_enter():
    # 시작한 뒤 문턱 사이(LEAVE < 0.8 < ENTER)에 있으면 끝나지 않고, LEAVE 아래로 가야 끝난다
    assert LEAVE < 0.8 < ENTER
    events = run(lambda t: 1.5 if 5 <= t < 10 else (0.8 if t < 15 else 0.2), 20)
    assert [p for p, _, _ in events] == ["start", "end"]
    assert events[1][1] >= 15.0


def test_lost_view_restarts_hold():
    # 나쁜 자세 2초 → 1.5초 안 보임 → 나쁜 자세 2초: 이어서 3초가 안 되므로 이벤트 없음
    def lv(t):
        if 5 <= t < 7 or 8.5 <= t < 10.5:
            return 1.5
        if 7 <= t < 8.5:
            return None
        return 0.2
    assert run(lv, 15) == []


def test_reaction_gate():
    g = ReactionGate(cooldown_s=20, max_per_min=2)
    assert g.allow("slouch", 0)
    assert not g.allow("slouch", 10)     # 같은 종류 쿨다운
    assert g.allow("tilt", 11)
    assert not g.allow("head_down", 12)  # 1분에 2회 상한
    assert g.allow("head_down", 61)      # 첫 리액션이 1분 창을 벗어남
    assert g.allow("slouch", 75)         # 쿨다운도 끝남


def test_monitor_end_to_end():
    # 기준 등록 → 바른 자세 2분(잡음) → 구부정 5초(귀-어깨 비율 20% 감소) → 바른 자세
    base = Baseline(pitch=0.0, yaw=0.0, shoulder_tilt=0.0, neck_ratio=0.6)
    rng = np.random.default_rng(1)
    mon, got = EventMonitor(base), []
    for i in range(130 * FPS):
        t = i / FPS
        drop = 0.20 if 120 <= t < 125 else rng.normal(0.0, 0.05)
        posture = SimpleNamespace(slouch_drop=drop, tilt_delta=rng.normal(0, 2.0))
        face = SimpleNamespace(pitch=rng.normal(0, 4.0), yaw=rng.normal(0, 5.0))
        got += mon.update(face, posture, t)
    print(f"  통합: {got}")
    assert [(e["type"], e["phase"]) for e in got] == [("slouch", "start"), ("slouch", "end")]
    assert got[0]["react"] is True
    assert mon.events == [{"type": "slouch", "t": got[0]["t"], "dur": got[1]["dur"]}]
    assert 0.20 / SLOUCH_DROP >= ENTER


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(fn.__name__)
        fn()
    print(f"통과 {len(tests)}/{len(tests)}")
