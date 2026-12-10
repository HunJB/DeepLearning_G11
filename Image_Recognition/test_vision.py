"""vision.py(면접 통합용 비전 모듈) 시험. 웹캠 없이 가짜 얼굴·몸 값을 feed()로 넣는다."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

import vision
from vision import Vision, calibration_hint, union_s

FPS = 15


def face(yaw=0.0, pitch=0.0):
    return SimpleNamespace(pitch=pitch, yaw=yaw, iod_px=30.0)


def pose(tilt=0.0, neck=0.5):
    return SimpleNamespace(shoulder_tilt=tilt, neck_ratio=neck)


def run(v, frames, t0):
    """frames: [(face, pose)] 를 FPS로 넣는다. 다음 시각을 돌려준다."""
    for k, (f, p) in enumerate(frames):
        v.feed(f, p, t0 + k / FPS)
    return t0 + len(frames) / FPS


def calibrate(v, frames, allow_gaze_only=False):
    v.begin_calibration()
    run(v, frames, 0.0)
    return v.finish_calibration(allow_gaze_only)


def still(seconds, f=None, p=None):
    return [(f if f is not None else face(), p if p is not None else pose())] * int(seconds * FPS)


def test_union_s():
    assert union_s([]) == 0
    assert union_s([(0, 5), (3, 4)]) == 7          # 0~7
    assert union_s([(10, 2), (0, 3), (1, 1)]) == 5  # 0~3, 10~12


def test_calibration_drops_first_second():
    v = Vision()
    moving = [(face(yaw=30 * (k % 2)), pose()) for k in range(FPS)]  # 처음 1초는 자세를 잡느라 움직인다
    r = calibrate(v, moving + still(5))
    assert r == {"ok": True, "posture": True, "reason": None}
    assert v.base.yaw == 0 and v.base.neck_ratio == 0.5


def test_calibration_fails_when_moving_after_first_second():
    v = Vision()
    r = calibrate(v, still(1) + [(face(yaw=30 * (k % 2)), pose()) for k in range(5 * FPS)])
    assert not r["ok"] and r["reason"] == "head moved: hold still" and v.base is None


def test_retry_tolerates_small_head_movement():
    """말하며 고개를 조금 움직이면(표준편차 4도) 1차는 실패, 재측정은 받는다. 크게 움직이면 재측정도 실패."""
    v = Vision()
    nodding = still(1) + [(face(pitch=4.0 * (-1) ** k), pose()) for k in range(5 * FPS)]
    assert calibrate(v, nodding)["reason"] == "head moved: hold still"
    assert calibrate(v, nodding, allow_gaze_only=True) == {"ok": True, "posture": True, "reason": None}
    shaking = still(1) + [(face(yaw=12.0 * (-1) ** k), pose()) for k in range(5 * FPS)]
    assert calibrate(Vision(), shaking, allow_gaze_only=True)["reason"] == "head moved: hold still"


def test_calibration_hint():
    assert calibration_hint("too far from camera").startswith("카메라에 조금 더 가까이")
    assert calibration_hint("shoulders not visible: move back (0.8-1 m)").startswith("어깨까지 보이도록")
    assert calibration_hint("no camera frames").startswith("다시 한번")
    assert calibration_hint("vision stopped: CameraError: x") is None


def test_retry_falls_back_to_gaze_only():
    v = Vision()
    no_body = still(6, p=None)
    no_body = [(f, None) for f, _ in no_body]
    assert not calibrate(v, no_body)["ok"]                      # 1차: 어깨가 안 보여 실패
    r = calibrate(v, no_body, allow_gaze_only=True)             # 재측정: 시선만으로 진행
    assert r["ok"] and not r["posture"] and "shoulders" in r["reason"]
    v.begin_answer(1)
    run(v, still(5), 100.0)
    a = v.end_answer()
    assert a["front_ratio"] == 1.0 and a["posture_off_seconds"] is None
    assert v.summary()["posture_enabled"] is False


def test_retry_fails_without_face():
    v = Vision()
    r = calibrate(v, [(None, pose())] * (6 * FPS), allow_gaze_only=True)
    assert r == {"ok": False, "posture": False, "reason": "face not visible: face the laptop, within ~1 m"}


def test_calibration_without_frames():
    v = Vision()
    v.begin_calibration()
    assert v.finish_calibration()["reason"] == "no camera frames"


def calibrated():
    v = Vision()
    assert calibrate(v, still(6))["ok"]
    return v


def test_answer_metrics():
    v = calibrated()
    v.begin_answer(1)
    t = run(v, still(10), 100.0)                                # 10초 정면
    t = run(v, still(5, f=face(yaw=40)), t)                     # 5초 딴 데
    t = run(v, [(None, pose())] * (5 * FPS), t)                 # 5초 화면 이탈(얼굴 없음)
    a = v.end_answer()
    assert a["index"] == 1 and a["duration_s"] == pytest.approx(20, abs=0.2)
    assert a["front_ratio"] == pytest.approx(10 / 15, abs=0.05)  # 얼굴이 보인 15초 중 10초
    assert a["off_screen_s"] == pytest.approx(5, abs=0.2)
    assert a["posture_off_seconds"] == 0
    assert v.last_fps == pytest.approx(FPS, abs=0.5)


def test_posture_off_counts_overlap_once():
    v = calibrated()
    v.begin_answer(1)
    t = run(v, still(5), 0.0)
    t = run(v, still(6, p=pose(neck=0.4)), t)                   # 구부정 6초
    t = run(v, still(4, p=pose(neck=0.4, tilt=12)), t)          # 구부정 + 기울어짐 4초(겹침)
    t = run(v, still(1, p=pose(tilt=12)), t)                    # 기울어짐만 1초
    t = run(v, still(5), t)
    a = v.end_answer()
    # 구부정 약 10초, 기울어짐 약 5초인데 4초가 겹친다 → 약 11초(평활화 때문에 앞뒤 1초 안쪽 오차)
    assert a["posture_off_seconds"] == pytest.approx(11, abs=1.0)


def test_between_answers_not_measured_and_summary():
    v = calibrated()
    v.begin_answer(1)
    t = run(v, still(10), 0.0)
    v.end_answer()
    t = run(v, still(10, f=face(yaw=40)), t)                    # 질문 읽는 동안 딴 데를 봐도 세지 않는다
    v.begin_answer(2)
    t = run(v, still(10, f=face(yaw=40)) + still(10), t)
    b = v.end_answer()
    assert b["index"] == 2 and b["front_ratio"] == pytest.approx(0.5, abs=0.05)
    s = v.summary()
    assert [a["index"] for a in s["answers"]] == [1, 2]
    assert s["duration_s"] == pytest.approx(30, abs=0.5)
    assert s["front_ratio"] == pytest.approx(20 / 30, abs=0.05)  # 보인 시간으로 가중 평균
    assert s["posture_enabled"] is True and s["error"] is None


def test_forget_answer_keeps_numbering():
    v = calibrated()
    for i, f in ((1, face()), (2, face(yaw=40)), (2, face())):   # 2번 첫 구간은 답변이 아니었다(다시 측정)
        v.begin_answer(i)
        run(v, still(5, f=f), 10.0 * len(v.answers))
        v.end_answer()
        if f.yaw:
            v.forget_answer(2)
    s = v.summary()
    assert [a["index"] for a in s["answers"]] == [1, 2] and s["front_ratio"] == 1.0


def test_metrics_none_without_calibration():
    v = Vision()
    v.begin_answer(1)
    run(v, still(5), 0.0)
    a = v.end_answer()
    assert a["front_ratio"] is None and a["off_screen_s"] is None and a["posture_off_seconds"] is None
    s = v.summary()
    assert s["front_ratio"] is None and s["posture_off_seconds"] is None
    assert v.end_answer() is None                               # 진행 중인 답변이 없다


def test_error_makes_metrics_none():
    v = calibrated()
    v.begin_answer(1)
    run(v, still(5), 0.0)
    v.error = "CameraError: 웹캠 영상이 끊겼습니다."
    a = v.end_answer()
    assert a["front_ratio"] is None and a["posture_off_seconds"] is None
    assert v.calibrate()["reason"].startswith("vision stopped")


def test_snapshot_jpeg():
    v = Vision()
    assert v.snapshot() is None
    v.frame = np.zeros((72, 128, 3), np.uint8)
    assert v.snapshot()[:2] == b"\xff\xd8"


def test_thread_with_fake_camera(monkeypatch):
    """스레드 경로: 가짜 웹캠·가짜 인식기로 calibrate → 답변까지 실제로 돈다(답변 사이에는 인식기를 부르지 않는다)."""
    frame = np.zeros((72, 128, 3), np.uint8)

    class Cap:
        def read(self):
            time.sleep(0.005)
            return True, frame

        def release(self):
            pass

    calls = []

    class Tracker:
        def __init__(self, result):
            self.result = result

        def detect(self, frame, ms, image=None):
            calls.append(ms)
            return self.result

        def close(self):
            pass

    monkeypatch.setattr(vision, "open_camera", lambda index: (Cap(), (128, 72)))
    monkeypatch.setattr(vision, "FaceTracker", lambda: Tracker(face()))
    monkeypatch.setattr(vision, "PoseTracker", lambda: Tracker(pose()))
    monkeypatch.setattr(vision, "CALIB_S", 0.4)
    monkeypatch.setattr(vision, "CALIB_DROP_S", 0.1)
    v = Vision()
    v.start()
    try:
        assert v.snapshot() is None or v.snapshot()[:2] == b"\xff\xd8"
        assert v.calibrate() == {"ok": True, "posture": True, "reason": None}
        n = len(calls)
        time.sleep(0.1)
        assert len(calls) == n                                  # 답변 사이에는 분석하지 않는다
        v.begin_answer(1)
        time.sleep(0.3)
        a = v.end_answer()
        assert a["front_ratio"] == 1.0 and a["duration_s"] > 0.1
        face_ms = calls[::2]                                    # 얼굴·몸 인식기가 번갈아 부른다
        assert all(a < b for a, b in zip(face_ms, face_ms[1:]))  # 시각이 계속 커진다
    finally:
        v.stop()
