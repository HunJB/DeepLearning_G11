"""events.py(오탐 막기, F8) 시험. 실행: pytest test_events.py (웹캠 불필요)"""
from types import SimpleNamespace

import pytest

import gaze
from baseline import Baseline
from events import Episodes, ReactionGate, Smoother
from gaze import AWAY, DOWN, ROBOT, GazeJudge

FPS = 15


def test_smoother_moving_average_and_window():
    sm = Smoother(("a",), window_s=1.0)
    obj = SimpleNamespace(a=0.0, b="keep")
    assert sm.update(obj, 0.0).a == 0.0
    out = sm.update(SimpleNamespace(a=10.0, b="keep"), 0.5)
    assert out.a == 5.0 and out.b == "keep"
    assert sm.update(None, 0.7) is None                     # 안 보인 프레임은 평균에 넣지 않는다
    assert sm.update(SimpleNamespace(a=20.0, b=""), 1.2).a == 15.0  # 0.0초 값은 1초가 지나 빠진다
    assert obj.a == 0.0                                     # 원본은 바꾸지 않는다


def test_episodes_count_only_long_enough():
    ep = Episodes(min_s=3.0)
    out = [ep.update(on, t) for t, on in [(0, True), (2.0, False), (5, True), (8, True), (8.5, True), (9, False), (10, True)]]
    assert out == [None, None, None, "start", None, "end", None]  # 3초를 넘은 순간 한 번, 끝날 때 한 번(2초 구간은 없음)
    assert ep.done == [(5, 4)]
    assert ep.all(12.0) == [(5, 4)]
    assert ep.all(13.5) == [(5, 4), (10, 3.5)]


def test_gate_cooldown_per_kind():
    g = ReactionGate(cooldown_s=20, max_per_min=10)
    assert g.allow("slouch", 0)
    assert not g.allow("slouch", 19.9)
    assert g.allow("tilt", 5)  # 다른 종류는 쿨다운과 상관없다
    assert g.allow("slouch", 20)


def test_gate_max_per_minute():
    g = ReactionGate(cooldown_s=0, max_per_min=2)
    assert g.allow("a", 0) and g.allow("b", 10)
    assert not g.allow("c", 30)   # 1분 안에 3번째
    assert g.allow("c", 60.0)     # 0초 리액션이 1분 지나 빠진다
    assert not g.allow("d", 65)


def test_blocked_reaction_does_not_start_cooldown():
    g = ReactionGate(cooldown_s=20, max_per_min=1)
    assert g.allow("a", 0)
    assert not g.allow("b", 10)   # 분당 상한으로 막힘
    assert g.allow("b", 61)       # 막힌 것은 쿨다운을 시작하지 않는다


# --- 시선 판정에 붙은 F8 ---

def face(pitch=0.0, yaw=0.0):
    return SimpleNamespace(pitch=pitch, yaw=yaw, iod_px=30.0)


def test_gaze_hysteresis():
    base = Baseline()
    assert gaze.classify(face(yaw=16), base) == AWAY
    assert gaze.classify(face(yaw=16), base, prev=ROBOT) == ROBOT        # 나가려면 18도를 넘어야 한다
    assert gaze.classify(face(yaw=19), base, prev=ROBOT) == AWAY
    assert gaze.classify(face(pitch=13 * gaze.PITCH_DOWN_SIGN), base, prev=DOWN) == DOWN
    assert gaze.classify(face(pitch=11 * gaze.PITCH_DOWN_SIGN), base, prev=DOWN) == ROBOT


def test_gaze_away_episode_and_started():
    # 5초 로봇 → 1초 딴 데(짧아서 안 셈) → 5초 로봇 → 4초 딴 데 → 로봇
    yaws = [0] * (5 * FPS) + [40] * FPS + [0] * (5 * FPS) + [40] * (4 * FPS) + [0] * (3 * FPS)
    judge, started = GazeJudge(), []
    for k, y in enumerate(yaws):
        judge.update(face(yaw=y), k / FPS)
        started += judge.started
    s = judge.summary()
    assert s["away_count"] == 1 and s["away_total_s"] == pytest.approx(4.0, abs=0.5)
    assert started == [AWAY]


def test_episodes_short_gap_keeps_episode():
    # 안 보이는 프레임(None)이 1초 이하로 끼어도 구간은 하나다(놓친 프레임 때문에 여러 번 세지 않는다)
    ep = Episodes(min_s=3.0, gap_s=1.0)
    out = [ep.update(on, t) for t, on in [(0, True), (1, True), (1.5, None), (2, True), (3, True), (3.5, None), (4, True), (6, False)]]
    assert out == [None, None, None, None, "start", None, None, "end"]
    assert ep.done == [(0, 6)]


def test_episodes_long_gap_ends_at_last_seen():
    # 1초 넘게 안 보이면 마지막으로 보인 시각에 끝난 것으로 본다
    ep = Episodes(min_s=3.0, gap_s=1.0)
    out = [ep.update(on, t) for t, on in [(0, True), (4, True), (4.5, None), (5.5, None), (6, True)]]
    assert out == [None, "start", None, "end", None]
    assert ep.done == [(0, 4)] and ep.since == 6
