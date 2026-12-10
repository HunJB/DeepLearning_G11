"""pose_tracker.py 계산, baseline.py 자세 등록, posture.py 판정 시험. 실행: pytest test_posture.py (웹캠 불필요)"""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from baseline import Baseline, BaselineRecorder, REGISTER_S
from pose_tracker import neck_ratio, shoulder_tilt_deg
from posture import SLOUCH, TILT, PostureJudge, classify

FPS = 15
N = int(REGISTER_S * FPS) + 1
BASE = Baseline(shoulder_tilt=1.0, neck_ratio=0.60)


def face():
    return SimpleNamespace(pitch=0.0, yaw=0.0, iod_px=30.0)


def pose(tilt=1.0, neck=0.60):
    return SimpleNamespace(shoulder_tilt=tilt, neck_ratio=neck)


def rotate(p, deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ p


# --- pose_tracker 계산 ---

def test_shoulder_tilt_same_for_mirrored_order():
    a, b = np.array([100.0, 200.0]), np.array([300.0, 220.0])  # 화면 오른쪽 어깨가 20px 낮다
    assert shoulder_tilt_deg(a, b) == shoulder_tilt_deg(b, a) == pytest.approx(math.degrees(math.atan2(20, 200)))


def test_neck_ratio_ignores_body_rotation():
    ls, rs = np.array([300.0, 400.0]), np.array([100.0, 400.0])  # 어깨너비 200
    le, re = np.array([250.0, 280.0]), np.array([150.0, 280.0])  # 어깨보다 120 위
    assert neck_ratio(ls, rs, le, re) == pytest.approx(0.6)
    r = [rotate(p, 20) for p in (ls, rs, le, re)]  # 몸 전체를 20도 기울여도 같다
    assert neck_ratio(*r) == pytest.approx(0.6)


# --- 판정 ---

def test_classify_thresholds():
    assert classify(pose(), BASE) == set()
    assert classify(pose(neck=0.60 * 0.90), BASE) == set()      # 10% 감소는 흔들림 범위
    assert classify(pose(neck=0.60 * 0.84), BASE) == {SLOUCH}   # 16% 감소
    assert classify(pose(tilt=1.0 + 7.0), BASE) == set()
    assert classify(pose(tilt=1.0 - 9.0, neck=0.45), BASE) == {SLOUCH, TILT}


def run(judge, poses):
    return [judge.update(p, k / FPS) for k, p in enumerate(poses)]


def test_upright_30s_no_false_event():
    rng = np.random.default_rng(0)
    poses = [pose(1.0 + rng.normal(0, 1.0), 0.60 * (1 + rng.normal(0, 0.03))) for _ in range(30 * FPS)]
    judge = PostureJudge(BASE)
    run(judge, poses)
    s = judge.summary()
    assert s["slouch_count"] == 0 and s["tilt_count"] == 0
    assert s["good_ratio"] == 1.0 and s["mean_tilt_deg"] < 2.0


def test_slouch_and_tilt_episodes():
    # 10초 바름 → 5초 구부정 → 5초 바름 → 2초 기울어짐(짧아서 안 셈) → 5초 바름 → 몸이 안 보임 1초
    seq = [pose()] * (10 * FPS) + [pose(neck=0.45)] * (5 * FPS) + [pose()] * (5 * FPS) \
        + [pose(tilt=12.0)] * (2 * FPS) + [pose()] * (5 * FPS) + [None] * FPS
    judge = PostureJudge(BASE)
    started = []
    for k, p in enumerate(seq):
        judge.update(p, k / FPS)
        started += [(kind, k / FPS) for kind in judge.started]
    s = judge.summary()
    # 1초 이동 평균 때문에 시작은 1초 안에서 늦어지고, 길이는 거의 그대로다
    assert s["slouch_count"] == 1
    assert 10.0 <= s["slouch_events"][0]["t"] < 11.0 and s["slouch_events"][0]["dur"] == pytest.approx(5.0, abs=0.5)
    assert s["tilt_count"] == 0
    assert s["visible_s"] == pytest.approx(27.0)
    assert s["good_ratio"] == pytest.approx(20 / 27, abs=0.03)
    # 리액션 후보는 구부정이 3초를 넘은 순간 한 번만 나온다
    assert len(started) == 1 and started[0][0] == SLOUCH
    assert started[0][1] == pytest.approx(s["slouch_events"][0]["t"] + 3.0, abs=0.1)


def test_hysteresis_keeps_one_episode_near_threshold():
    # 구부정 문턱(15% 감소) 근처에서 값이 오르내려도(감소 11~19%) 한 번 들어가면 나옴 문턱(8%) 전까지 이어진다
    rng = np.random.default_rng(2)
    seq = [pose()] * (5 * FPS) + [pose(neck=0.60 * (1 - 0.15 + rng.uniform(-0.04, 0.04))) for _ in range(20 * FPS)]
    judge = PostureJudge(BASE)
    run(judge, seq)
    assert judge.summary()["slouch_count"] == 1


def test_classify_leave_threshold():
    assert classify(pose(neck=0.60 * 0.90), BASE, prev={SLOUCH}) == {SLOUCH}   # 10% 감소: 나오지 않음
    assert classify(pose(neck=0.60 * 0.95), BASE, prev={SLOUCH}) == set()      # 5% 감소: 나옴
    assert classify(pose(tilt=1.0 + 6.0), BASE, prev={TILT}) == {TILT}
    assert classify(pose(tilt=1.0 + 4.0), BASE, prev={TILT}) == set()


def test_judge_requires_pose_baseline():
    with pytest.raises(ValueError):
        PostureJudge(Baseline())


# --- 기준 자세 등록(자세 포함) ---

def record(poses, with_pose=True):
    rec = BaselineRecorder(with_pose=with_pose)
    for k, p in enumerate(poses):
        if rec.update(face(), k / FPS, p):
            return rec.result()
    raise AssertionError("등록 시간이 끝나지 않았다")


def test_register_pose_baseline():
    base, err = record([pose(tilt=2.0, neck=0.62)] * N)
    assert err is None and base.shoulder_tilt == 2.0 and base.neck_ratio == 0.62


def test_register_accepts_small_tilt():
    base, err = record([pose(tilt=4.5)] * N)
    assert err is None and base.shoulder_tilt == 4.5


def test_register_tilt_limit_below_judgment_threshold():
    # 등록이 받아 주는 가장 기울어진 자세에서 반대로 기울지 않고 바르게(0도) 앉으면 기울어짐이 아니어야 한다
    import baseline
    import posture
    assert baseline.MAX_BASE_TILT_DEG < posture.TILT_DEG
    assert classify(pose(tilt=0.0), Baseline(shoulder_tilt=baseline.MAX_BASE_TILT_DEG, neck_ratio=0.60)) == set()


def test_register_without_pose_ignores_body():
    base, err = record([None] * N, with_pose=False)
    assert err is None and base.neck_ratio is None


@pytest.mark.parametrize("poses, reason", [
    ([None] * N, "shoulders not visible: move back (0.8-1 m)"),
    ([pose(neck=n) for n in np.linspace(0.5, 0.7, N)], "body moved: hold still"),
    ([pose(tilt=10.0)] * N, "shoulders tilted: sit straight"),
    ([pose(tilt=-6.0)] * N, "shoulders tilted: sit straight"),  # 5도 넘으면 다시 등록
])
def test_register_pose_failures(poses, reason):
    assert record(poses) == (None, reason)
