"""session.py 시험: 문서 0-1의 6순위 완료 기준(바른 자세 구간에서 잘못된 리액션 2분에 1회 이하).
실행: pytest test_session.py (웹캠 불필요, 가짜 값 사용)"""
from types import SimpleNamespace

import numpy as np
import pytest

import gaze
import posture
from baseline import Baseline
from session import Session

FPS = 15
BASE = Baseline(pitch=-8.0, yaw=3.0, shoulder_tilt=1.0, neck_ratio=0.60)


def face(pitch, yaw):
    return SimpleNamespace(pitch=pitch, yaw=yaw, iod_px=30.0)


def pose(tilt, neck):
    return SimpleNamespace(shoulder_tilt=tilt, neck_ratio=neck)


def upright_2min(seed):
    """바른 자세로 로봇을 보며 발표하는 2분. 실제로 생길 만한 흔들림을 넣는다:
    - 머리 각도 흔들림(표준편차 3도), 어깨선 1.5도, 귀-어깨 비율 4%
    - 특징점 튐: 2% 프레임에서 값이 크게 튄다(한 프레임)
    - 자연스러운 짧은 시선 이동: 20초마다 1초 옆을 봄, 원고를 1.5초 봄 2회
    - 1% 프레임에서 얼굴·몸을 놓침"""
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(120 * FPS):
        t = k / FPS
        p = BASE.pitch + rng.normal(0, 3)
        y = BASE.yaw + rng.normal(0, 3)
        if t % 20 < 1:
            y += 30                                   # 1초 옆을 봄
        if 40 <= t < 41.5 or 90 <= t < 91.5:
            p += 25 * gaze.PITCH_DOWN_SIGN            # 원고를 잠깐 봄
        tilt = BASE.shoulder_tilt + rng.normal(0, 1.5)
        neck = BASE.neck_ratio * (1 + rng.normal(0, 0.04))
        if rng.random() < 0.02:
            p, y, tilt, neck = p + 25, y - 25, tilt + 12, neck * 0.7  # 특징점 튐
        f = None if rng.random() < 0.01 else face(p, y)
        b = None if rng.random() < 0.01 else pose(tilt, neck)
        frames.append((t, f, b))
    return frames


def reacts(msgs):
    """메시지 중 로봇이 리액션할 사건 종류."""
    return [m["type"] for m in msgs if m.get("react")]


def naive_warnings(frames):
    """F8 없이 프레임마다 판정해 나쁜 상태로 바뀔 때마다 경고했다면 몇 번인지(비교용)."""
    count, prev_bad = 0, False
    for _, f, b in frames:
        bad = (f is not None and gaze.classify(f, BASE) != gaze.ROBOT) or \
              (b is not None and bool(posture.classify(b, BASE)))
        count += bad and not prev_bad
        prev_bad = bad
    return count


def test_upright_2min_at_most_one_false_reaction():
    for seed in range(5):
        frames = upright_2min(seed)
        s = Session(BASE)
        reactions = [kind for t, f, b in frames for kind in reacts(s.update(f, b, t))]
        assert len(reactions) <= 1, (seed, s.events)
        assert naive_warnings(frames) > 20  # F8이 없으면 같은 입력에서 몇 초마다 경고가 난다(약 40∼50회)


def test_long_slouch_reacts_once():
    s = Session(BASE)
    msgs = []
    for k in range(90 * FPS):  # 10초 바름 → 60초 구부정 → 20초 바름
        t = k / FPS
        neck = 0.45 if 10 <= t < 70 else 0.60
        msgs += [(t, m) for m in s.update(face(BASE.pitch, BASE.yaw), pose(1.0, neck), t)]
    assert reacts(m for _, m in msgs) == ["slouch"]
    assert s.summary()["posture"]["slouch"]["count"] == 1
    # start는 3초가 지난 순간, end는 끝난 순간 나온다. t는 문제가 시작된 시각(이동 평균 때문에 1초 안에서 늦음)
    (t1, start), (t2, end) = msgs
    assert start["event"] == "start" and start["dur"] == 3.0 and 10 <= start["t"] < 11 and t1 == pytest.approx(start["t"] + 3, abs=0.1)
    assert end["event"] == "end" and end["t"] == start["t"] and end["dur"] == pytest.approx(60, abs=1) and 70 <= t2 < 71
    assert "react" not in end


def test_reactions_capped_per_minute_but_all_events_recorded():
    s = Session(BASE)
    reactions = []
    for k in range(60 * FPS):  # 1분 안에 원고 보기, 시선 이탈, 구부정, 기울어짐이 차례로 나온다
        t = k / FPS
        p, y, tilt, neck = BASE.pitch, BASE.yaw, 1.0, 0.60
        if 5 <= t < 10:
            p += 25 * gaze.PITCH_DOWN_SIGN
        elif 15 <= t < 20:
            y += 40
        elif 25 <= t < 30:
            neck = 0.45
        elif 35 <= t < 40:
            tilt = 15.0
        reactions += reacts(s.update(face(p, y), pose(tilt, neck), t))
    assert [m["type"] for m in s.events] == ["down", "away", "slouch", "tilt"]
    assert reactions == ["down", "away"]  # 분당 2회 상한
    summary = s.summary()
    assert summary["reaction_count"] == 2
    # 리액션이 막힌 사건도 요약에는 모두 들어간다
    assert [summary["gaze"]["down"]["count"], summary["gaze"]["away"]["count"],
            summary["posture"]["slouch"]["count"], summary["posture"]["tilt"]["count"]] == [1, 1, 1, 1]


def test_robot_moving_frames_not_judged():
    s = Session(BASE)
    reactions = []
    for k in range(20 * FPS):  # 5~15초 고개를 돌렸지만 그동안 로봇이 움직이는 중
        t = k / FPS
        moving = 5 <= t < 15
        y = BASE.yaw + (40 if moving else 0)
        reactions += s.update(face(BASE.pitch, y), pose(1.0, 0.60), t, robot_moving=moving)
    assert reactions == [] and s.events == []


def test_times_are_from_presentation_start():
    s = Session(BASE)
    for k in range(20 * FPS):  # 발표가 프로그램 시작 100초 뒤에 시작, 5~10초 구부정
        t = k / FPS
        s.update(face(BASE.pitch, BASE.yaw), pose(1.0, 0.45 if 5 <= t < 10 else 0.60), 100 + t)
    summary = s.summary()
    assert summary["duration_s"] == pytest.approx(20, abs=0.2)  # 첫 프레임부터 마지막 프레임까지
    assert 5 <= summary["posture"]["slouch"]["times"][0]["t"] < 6


def test_dropped_frames_do_not_split_events():
    # 10% 프레임에서 얼굴·몸을 놓쳐도 60초 구부정은 1회, 리액션 1회다(고치기 전에는 1%만 놓쳐도 3∼8회로 셌다)
    rng = np.random.default_rng(0)
    s = Session(BASE)
    reactions = []
    for k in range(90 * FPS):
        t = k / FPS
        neck = 0.45 if 10 <= t < 70 else 0.60
        f = None if rng.random() < 0.1 else face(BASE.pitch, BASE.yaw)
        b = None if rng.random() < 0.1 else pose(1.0, neck)
        reactions += reacts(s.update(f, b, t))
    slouch = s.summary()["posture"]["slouch"]
    assert reactions == ["slouch"] and slouch["count"] == 1
    assert slouch["total_s"] == pytest.approx(60, abs=1)
