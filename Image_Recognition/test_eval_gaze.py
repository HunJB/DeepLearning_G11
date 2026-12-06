"""eval_gaze.py 지표 계산 시험. 실행: pytest test_eval_gaze.py (영상 불필요)"""
from eval_gaze import evaluate, load_segments
from gaze import AWAY, DOWN, ROBOT

FPS = 10
SEGS = [(0, 20, ROBOT), (20, 25, DOWN), (25, 30, AWAY), (30, 32, DOWN), (32, 40, ROBOT)]


def frames(pred, t_end=40):
    """pred(t) → 판정. 0.1초 간격 프레임."""
    return [(k / FPS, pred(k / FPS)) for k in range(int(t_end * FPS))]


def truth(t):
    return next(label for s, e, label in SEGS if s <= t < e)


def test_perfect_prediction():
    r = evaluate(frames(truth), [(20.0, 5.0)], SEGS, t_from=0)
    assert r["ratio_err"] == 0 and r["true_robot_ratio"] == 28 / 40
    assert all(v["acc"] == 1 for v in r["per_label"].values())
    # 2초짜리 down(30~32)은 원고 보기 정답에서 빠진다
    assert (r["script_true"], r["script_caught"], r["script_false"]) == (1, 1, 0)


def test_missed_and_false_script_read():
    r = evaluate(frames(truth), [(5.0, 4.0)], SEGS, t_from=0)  # robot 구간에서 원고 보기라고 함
    assert (r["script_caught"], r["script_recall"], r["script_false"]) == (0, 0, 1)


def test_ratio_error_and_face_missing():
    # 0~10초는 robot인데 away로 판정, 32~40초는 얼굴이 안 보임
    def pred(t):
        if t >= 32:
            return None
        return AWAY if t < 10 else truth(t)
    r = evaluate(frames(pred), [], SEGS, t_from=0)
    assert r["visible_ratio"] == 32 / 40
    assert r["true_robot_ratio"] == 20 / 32 and r["pred_robot_ratio"] == 10 / 32
    assert abs(r["ratio_err"] - 10 / 32) < 1e-9


def test_before_t_from_is_excluded():
    r = evaluate(frames(lambda t: AWAY if t < 3 else truth(t)), [], SEGS, t_from=3)
    assert r["ratio_err"] == 0


def test_unlabeled_time_is_excluded():
    segs = [(0, 10, ROBOT), (20, 30, AWAY)]  # 10~20초는 정답 없음
    r = evaluate(frames(lambda t: DOWN if 10 <= t < 20 else (ROBOT if t < 10 else AWAY), 30), [], segs, 0)
    assert r["ratio_err"] == 0 and DOWN not in r["per_label"]


def test_load_segments(tmp_path):
    p = tmp_path / "labels.csv"
    p.write_text("start,end,label\n0,30,robot\n30,40.5, down\n", encoding="utf-8")
    assert load_segments(p) == [(0.0, 30.0, ROBOT), (30.0, 40.5, DOWN)]
