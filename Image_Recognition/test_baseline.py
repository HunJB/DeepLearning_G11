"""baseline.py 시험. 실행: pytest test_baseline.py (웹캠 불필요, 가짜 얼굴값 사용)"""
from types import SimpleNamespace

import numpy as np

from baseline import BaselineRecorder, REGISTER_S
from gaze import GazeJudge, ROBOT

FPS = 15


def face(pitch, yaw, iod=30.0):
    return SimpleNamespace(pitch=pitch, yaw=yaw, iod_px=iod)


def record(faces):
    """faces를 FPS로 넣어 등록하고 result()를 돌려준다."""
    rec = BaselineRecorder()
    for k, f in enumerate(faces):
        if rec.update(f, k / FPS):
            break
    else:
        raise AssertionError("등록 시간이 끝나지 않았다")
    return rec.result()


def steady(n, pitch=0.0, yaw=0.0, jitter=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return [face(pitch + rng.normal(0, jitter), yaw + rng.normal(0, jitter)) for _ in range(n)]


N = int(REGISTER_S * FPS) + 1


def test_baseline_is_median_angle():
    # 카메라가 아래에서 올려다봐 바른 자세의 pitch가 -10도로 나오는 상황
    base, err = record(steady(N, pitch=-10.0, yaw=4.0))
    assert err is None
    assert abs(base.pitch + 10.0) < 1.0 and abs(base.yaw - 4.0) < 1.0


def test_fails_when_face_missing():
    faces = steady(N)
    for k in range(0, N, 3):  # 1/3 프레임에서 얼굴이 안 보임
        faces[k] = None
    assert record(faces) == (None, "face not visible: face the laptop, within ~1 m")


def test_fails_when_too_far():
    assert record([face(0, 0, iod=10.0)] * N) == (None, "too far from camera")


def test_fails_when_head_moves():
    faces = [face(0.0, yaw) for yaw in np.linspace(-15, 15, N)]  # 등록 중 고개를 돌림
    assert record(faces) == (None, "head moved: hold still")


def test_upright_30s_after_registration_no_false_judgment():
    # 문서 0-1의 완료 기준: 등록 직후 바른 자세 30초 동안 잘못된 판정 0회.
    # 기준(0, 0)이었다면 pitch -10, yaw 4에 흔들림이 더해져 away로 나올 수 있는 상황
    base, err = record(steady(N, pitch=-10.0, yaw=4.0))
    assert err is None
    judge = GazeJudge(base)
    states = [judge.update(f, k / FPS) for k, f in enumerate(steady(30 * FPS, pitch=-10.0, yaw=4.0, jitter=2.0, seed=1))]
    assert all(s == ROBOT for s in states)
    assert judge.summary()["script_read_count"] == 0
