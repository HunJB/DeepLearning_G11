"""report.py(7순위 결과 내보내기) 시험. 합성 발표 하나를 끝까지 돌려 파일과 요약을 확인한다.
실행: python test_report.py
"""
import json
import tempfile
from types import SimpleNamespace

from baseline import Baseline
from events import EventMonitor
from gaze import GazeJudge
from report import SessionReport, to_llm_text

FPS = 10


def run_session(out_dir):
    """65초 발표: 10~16초 구부정, 30~35초 고개 숙임, 40~45초 얼굴 안 보임, 60초부터 끝까지 기울어짐(진행 중에 끝남)."""
    base = Baseline(pitch=0.0, yaw=0.0, shoulder_tilt=0.0, neck_ratio=0.6)
    gaze, mon, rep = GazeJudge(base), EventMonitor(base), SessionReport(base, out_dir)
    for i in range(65 * FPS + 1):
        s = i / FPS
        posture = SimpleNamespace(slouch_drop=0.20 if 10 <= s < 16 else 0.0,
                                  tilt_delta=12.0 if s >= 60 else 1.0)
        face = None if 40 <= s < 45 else SimpleNamespace(pitch=25.0 if 30 <= s < 35 else 0.0, yaw=0.0)
        happened = mon.update(face, posture, s)
        gaze.update(face, s)
        rep.update(posture, happened, s)
    return rep, rep.finish(mon, gaze, 65.0)


def test_summary_and_files():
    with tempfile.TemporaryDirectory() as d:
        rep, summary = run_session(d)

        lines = [json.loads(x) for x in rep.events_path.read_text(encoding="utf-8").splitlines()]
        print("  events.jsonl:", lines)
        assert [(e["type"], e["phase"]) for e in lines] == [
            ("slouch", "start"), ("slouch", "end"), ("head_down", "start"), ("head_down", "end"), ("tilt", "start")]
        # 기울어짐 리액션(63초)은 1분 안에 세 번째라 분당 상한(2회)에 걸린다. 이벤트 자체는 기록된다
        assert [e["react"] for e in lines if e["phase"] == "start"] == [True, True, False]

        saved = json.loads(rep.summary_path.read_text(encoding="utf-8"))
        assert saved == summary

    assert summary["duration_s"] == 65.0
    assert summary["visible_s"] == {"face": 60.0, "body": 65.0}
    assert summary["posture"]["slouch"]["count"] == 1
    assert summary["gaze"]["head_down"]["count"] == 1
    assert summary["gaze"]["look_away"]["count"] == 0
    # 발표가 끝날 때 진행 중이던 기울어짐도 요약에 들어간다
    tilt = [e for e in summary["timeline"] if e["type"] == "tilt"]
    assert len(tilt) == 1 and tilt[0]["t"] >= 60.0 and abs(tilt[0]["t"] + tilt[0]["dur"] - 65.0) < 0.15
    # 로봇을 본 비율: 얼굴이 보인 60초 중 고개 숙인 5초를 뺀 55초
    assert abs(summary["gaze"]["robot_ratio"] - 55 / 60) < 0.01
    print("  llm_text:\n" + "\n".join("    " + x for x in summary["llm_text"].splitlines()))
    assert "로봇을 본 비율 92%" in summary["llm_text"]
    assert "구부정한 자세 1회" in summary["llm_text"]
    assert "좌우로 시선 돌림 없음" in summary["llm_text"]


def test_no_files_when_out_dir_none():
    rep, summary = run_session(None)
    assert rep.events_path is None and rep.summary_path is None
    assert summary["posture"]["slouch"]["count"] == 1


def test_text_without_face():
    s = {"duration_s": 10.0, "visible_s": {"face": 0.0, "body": 0.0},
         "gaze": {"robot_ratio": None, "head_down": {"count": 0, "total_s": 0}, "look_away": {"count": 0, "total_s": 0}},
         "posture": {"slouch": {"count": 0, "total_s": 0}, "tilt": {"count": 0, "total_s": 0}, "tilt_mean_deg": None},
         "timeline": []}
    text = to_llm_text(s)
    assert "측정하지 못함" in text and "평균" not in text


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(fn.__name__)
        fn()
    print(f"통과 {len(tests)}/{len(tests)}")
