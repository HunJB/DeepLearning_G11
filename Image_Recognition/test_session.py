"""session.py 시험: 문서 0-1의 6순위 완료 기준(바른 자세 구간에서 잘못된 리액션 2분에 1회 이하).
실행: pytest test_session.py (웹캠 불필요, 가짜 값 사용)"""
from types import SimpleNamespace

import numpy as np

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
        reactions = [kind for t, f, b in frames for kind in s.update(f, b, t)]
        assert len(reactions) <= 1, (seed, s.events)
        assert naive_warnings(frames) > 20  # F8이 없으면 같은 입력에서 몇 초마다 경고가 난다(약 40∼50회)


def test_long_slouch_reacts_once():
    s = Session(BASE)
    reactions = []
    for k in range(90 * FPS):  # 10초 바름 → 60초 구부정 → 20초 바름
        t = k / FPS
        neck = 0.45 if 10 <= t < 70 else 0.60
        reactions += s.update(face(BASE.pitch, BASE.yaw), pose(1.0, neck), t)
    assert reactions == ["slouch"]
    assert s.summary()["posture"]["slouch_count"] == 1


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
        reactions += s.update(face(p, y), pose(tilt, neck), t)
    events = s.summary()["events"]
    assert [e["type"] for e in events] == ["down", "away", "slouch", "tilt"]
    assert reactions == ["down", "away"]  # 분당 2회 상한
    assert s.summary()["reaction_count"] == 2


def test_robot_moving_frames_not_judged():
    s = Session(BASE)
    reactions = []
    for k in range(20 * FPS):  # 5~15초 고개를 돌렸지만 그동안 로봇이 움직이는 중
        t = k / FPS
        moving = 5 <= t < 15
        y = BASE.yaw + (40 if moving else 0)
        reactions += s.update(face(BASE.pitch, y), pose(1.0, 0.60), t, robot_moving=moving)
    assert reactions == [] and s.events == []
