"""3순위 검증: 녹화 영상으로 시선 판정 평가 (문서 0-1의 완료 기준, 6장 녹화 시험)

사용:
  python eval_gaze.py 녹화.mp4 정답.csv [--baseline-at 초]

정답.csv: 신호 시각에 맞춘 구간(초). 머리글은 start,end,label, label은 robot / down / away.
  start,end,label
  0,30,robot
  30,40,down
  40,50,away
정답에 없는 시간(구부정 시험 구간 등)은 평가에서 뺀다.

기준 자세는 영상의 --baseline-at초부터 REGISTER_S초 동안 등록한다.
그 구간에서는 바른 자세로 로봇을 보고 있어야 한다. 등록이 끝나기 전 시간은 평가에서 뺀다.

완료 기준:
  - 로봇을 본 비율의 오차 MAX_RATIO_ERR 이하
  - SCRIPT_MIN_S초 이상인 정답 down 구간을 MIN_SCRIPT_RECALL 이상 잡는다
비율은 정답이 있고 얼굴이 보인 프레임으로 계산한다. 얼굴이 안 보인 프레임 비율도 함께 보고한다.
영상은 읽기만 하고 아무것도 저장하지 않는다(F10).
"""
import argparse
import csv
import time

import cv2

from baseline import BaselineRecorder
from face_tracker import FaceTracker
from gaze import AWAY, DOWN, ROBOT, SCRIPT_MIN_S, GazeJudge

MAX_RATIO_ERR = 0.10      # 10%p
MIN_SCRIPT_RECALL = 0.80  # 80%
LABELS = (ROBOT, DOWN, AWAY)


def load_segments(path):
    """정답 CSV → [(start, end, label)]"""
    with open(path, newline="", encoding="utf-8") as f:
        segs = [(float(r["start"]), float(r["end"]), r["label"].strip()) for r in csv.DictReader(f)]
    for s, e, label in segs:
        if label not in LABELS or e <= s:
            raise SystemExit(f"정답 파일 오류: {s},{e},{label}")
    return segs


def label_at(segs, t):
    for s, e, label in segs:
        if s <= t < e:
            return label
    return None


def overlaps(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


def evaluate(states, script_reads, segs, t_from):
    """states: [(t, 판정 또는 None)], script_reads: [(시작, 지속)], t_from: 평가 시작 시각(등록 끝)."""
    labeled = [(label_at(segs, t), s) for t, s in states if t >= t_from]
    labeled = [(g, s) for g, s in labeled if g is not None]
    visible = [(g, s) for g, s in labeled if s is not None]

    per_label = {}
    for label in LABELS:
        preds = [s for g, s in visible if g == label]
        if preds:
            per_label[label] = {"frames": len(preds), "acc": sum(p == label for p in preds) / len(preds)}

    true_ratio = pred_ratio = None
    if visible:
        true_ratio = sum(g == ROBOT for g, _ in visible) / len(visible)
        pred_ratio = sum(s == ROBOT for _, s in visible) / len(visible)

    reads = [(s, s + d) for s, d in script_reads]
    true_downs = [(s, e) for s, e, label in segs if label == DOWN and e - s >= SCRIPT_MIN_S and s >= t_from]
    caught = sum(any(overlaps(s, e, rs, re) for rs, re in reads) for s, e in true_downs)
    downs = [(s, e) for s, e, label in segs if label == DOWN]
    false_reads = sum(not any(overlaps(rs, re, s, e) for s, e in downs) for rs, re in reads)

    return {
        "visible_ratio": len(visible) / len(labeled) if labeled else None,
        "true_robot_ratio": true_ratio,
        "pred_robot_ratio": pred_ratio,
        "ratio_err": None if true_ratio is None else abs(pred_ratio - true_ratio),
        "per_label": per_label,
        "script_true": len(true_downs),
        "script_caught": caught,
        "script_recall": caught / len(true_downs) if true_downs else None,
        "script_false": false_reads,
    }


def run(video_path, baseline_at):
    """영상으로 등록·판정을 돌려 (states, script_reads, 평가 시작 시각, 처리 fps)를 돌려준다."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise SystemExit(f"영상을 열 수 없습니다: {video_path}")
    tracker, recorder, judge = FaceTracker(), BaselineRecorder(), None
    states, t_from, k, t0 = [], None, 0, time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = k / fps  # 영상 시각. 정답 CSV와 같은 기준
            k += 1
            face = tracker.detect(frame, t * 1000)
            if judge is None:
                if t >= baseline_at and recorder.update(face, t):
                    base, err = recorder.result()
                    if base is None:
                        raise SystemExit(f"기준 자세 등록 실패({t:.1f}s): {err}")
                    print(f"기준 자세: pitch {base.pitch:+.1f}, yaw {base.yaw:+.1f} ({t:.1f}s에 등록)")
                    judge, t_from = GazeJudge(base), t
                continue
            states.append((t, judge.update(face, t)))
    finally:
        cap.release()
        tracker.close()
    if judge is None:
        raise SystemExit("영상이 기준 자세 등록 전에 끝났습니다.")
    reads = [(r["t"], r["dur"]) for r in judge.summary()["script_reads"]]
    return states, reads, t_from, k / max(time.monotonic() - t0, 1e-6)


def pct(x):
    return "-" if x is None else f"{x * 100:.0f}%"


def main():
    ap = argparse.ArgumentParser(description="녹화 영상으로 시선 판정 평가")
    ap.add_argument("video")
    ap.add_argument("labels", help="정답 CSV (start,end,label)")
    ap.add_argument("--baseline-at", type=float, default=0.0, help="기준 자세 등록을 시작할 영상 시각(초)")
    args = ap.parse_args()

    segs = load_segments(args.labels)
    states, reads, t_from, proc_fps = run(args.video, args.baseline_at)
    r = evaluate(states, reads, segs, t_from)

    print(f"처리 속도 {proc_fps:.1f} fps, 얼굴이 보인 프레임 {pct(r['visible_ratio'])}")
    for label, v in r["per_label"].items():
        print(f"  정답 {label:5s}: {v['frames']}프레임, 맞게 판정 {pct(v['acc'])}")
    ok_ratio = r["ratio_err"] is not None and r["ratio_err"] <= MAX_RATIO_ERR
    print(f"로봇을 본 비율: 정답 {pct(r['true_robot_ratio'])}, 판정 {pct(r['pred_robot_ratio'])}, "
          f"오차 {pct(r['ratio_err'])}p -> {'통과' if ok_ratio else '미달'} (기준 {MAX_RATIO_ERR * 100:.0f}%p 이하)")
    if r["script_recall"] is None:
        print(f"원고 보기: 정답에 {SCRIPT_MIN_S:.0f}초 이상인 down 구간이 없어 평가하지 않음")
    else:
        ok_script = r["script_recall"] >= MIN_SCRIPT_RECALL
        print(f"원고 보기: {r['script_true']}회 중 {r['script_caught']}회 잡음({pct(r['script_recall'])}) -> "
              f"{'통과' if ok_script else '미달'} (기준 {MIN_SCRIPT_RECALL * 100:.0f}% 이상)")
    print(f"원고 보기 오탐(정답 down과 겹치지 않음): {r['script_false']}회")
    for s, d in reads:
        print(f"  원고 보기 {s:6.1f}s부터 {d:.1f}s")


if __name__ == "__main__":
    main()
