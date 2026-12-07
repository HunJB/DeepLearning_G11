"""export.py(결과 내보내기, F9) 시험. 실행: pytest test_export.py"""
import json

from export import event_message, interview_text, llm_text, mmss, summary_json

GAZE = {"robot_ratio": 0.6234, "visible_s": 290.0,
        "script_reads": [{"t": 132.4, "dur": 4.1}, {"t": 250.0, "dur": 36.9}], "aways": []}
POSTURE = {"good_ratio": 0.8, "visible_s": 200.0, "mean_tilt_deg": 2.96,
           "slouch_events": [{"t": 233.0, "dur": 5.0}], "tilt_events": []}


def test_event_message():
    assert event_message("start", "slouch", 129.43, 3.0, True) == \
        {"event": "start", "type": "slouch", "t": 129.4, "dur": 3.0, "react": True}
    assert "react" not in event_message("end", "slouch", 129.4, 4.1)


def test_summary_json_times_from_start_and_serializable():
    s = summary_json(GAZE, POSTURE, 3, t_start=100.0, t_end=400.0)
    assert s["duration_s"] == 300.0
    assert s["gaze"]["robot_ratio"] == 0.62
    assert s["gaze"]["down"] == {"count": 2, "total_s": 41.0,
                                 "times": [{"t": 32.4, "dur": 4.1}, {"t": 150.0, "dur": 36.9}]}
    assert s["posture"]["slouch"]["times"] == [{"t": 133.0, "dur": 5.0}]
    assert s["posture"]["mean_tilt_deg"] == 3.0
    json.dumps(s)  # 숫자·글자만 있어 JSON으로 바로 보낼 수 있다(F10: 영상·좌표 없음)


def test_llm_text():
    text = llm_text(summary_json(GAZE, POSTURE, 3, 100.0, 400.0))
    assert "발표 시간 5:00" in text
    assert "로봇을 본 비율 62%" in text
    assert "원고 보기(고개 숙임) 2회(합 41초: 0:32, 2:30)" in text
    assert "시선 이탈 0회" in text
    assert "구부정한 자세 1회(합 5초: 2:13)" in text
    assert "어깨 기울기 평균 3도" in text
    # 몸이 보인 시간이 200/300초(67%)라 신뢰도가 낮다고 적고, 얼굴(97%)은 적지 않는다
    assert "몸이 보인 시간이 발표의 67%뿐" in text and "얼굴이 보인 시간이 발표의" not in text


def test_llm_text_nothing_measured():
    g = dict(GAZE, robot_ratio=None, visible_s=0.0, script_reads=[])
    p = dict(POSTURE, good_ratio=None, visible_s=0.0, mean_tilt_deg=None, slouch_events=[])
    text = llm_text(summary_json(g, p, 0, 0.0, 60.0))
    assert "로봇을 본 비율 측정 안 됨" in text and "바른 자세 비율 측정 안 됨" in text
    assert "어깨 기울기 평균" not in text


def test_mmss():
    assert [mmss(0), mmss(59.9), mmss(133), mmss(600)] == ["0:00", "0:59", "2:13", "10:00"]


# --- 면접 종합 피드백용 글 ---

def vision_summary(**kw):
    a1 = {"index": 1, "duration_s": 42.0, "front_ratio": 0.9, "off_screen_s": 0.0, "posture_off_seconds": 0.0}
    a2 = {"index": 2, "duration_s": 30.0, "front_ratio": 0.5, "off_screen_s": 3.0, "posture_off_seconds": 8.0}
    s = {"duration_s": 72.0, "front_ratio": 0.73, "off_screen_s": 3.0, "posture_off_seconds": 8.0,
         "posture_enabled": True, "error": None, "answers": [a1, a2]}
    s.update(kw)
    return s


def test_interview_text():
    text = interview_text(vision_summary())
    assert "답변 2개, 답변 시간 합계 1:12" in text
    assert "정면(면접관 로봇)을 본 비율 73%" in text
    assert "보이지 않은 시간 3초" in text
    assert "합계 8초(답변 시간의 11%)" in text
    assert "- 답변 1(0:42): 정면 90%, 화면 이탈 0초, 자세 흐트러짐 0초" in text
    assert "- 답변 2(0:30): 정면 50%, 화면 이탈 3초, 자세 흐트러짐 8초" in text
    assert "신뢰도" not in text and "None" not in text


def test_interview_text_rounds_answer_time():
    a = {"index": 1, "duration_s": 29.9, "front_ratio": 0.8, "off_screen_s": 0.0, "posture_off_seconds": 0.0}
    assert "- 답변 1(0:30)" in interview_text(vision_summary(duration_s=29.9, answers=[a]))


def test_interview_text_posture_disabled():
    a = {"index": 1, "duration_s": 30.0, "front_ratio": 0.8, "off_screen_s": 0.0, "posture_off_seconds": None}
    text = interview_text(vision_summary(posture_off_seconds=None, posture_enabled=False, answers=[a]))
    assert "자세: 이번 면접에서는 분석하지 않았다" in text
    assert "자세 흐트러짐" not in text and "None" not in text


def test_interview_text_low_visibility_and_error():
    text = interview_text(vision_summary(off_screen_s=30.0, error="CameraError: 끊김"))
    assert "얼굴이 보인 비율이 58%뿐이라" in text
    assert "카메라가 끊겨" in text


def test_interview_text_nothing_measured():
    a = {"index": 1, "duration_s": 30.0, "front_ratio": None, "off_screen_s": None, "posture_off_seconds": None}
    text = interview_text(vision_summary(front_ratio=None, off_screen_s=None, posture_off_seconds=None,
                                         posture_enabled=False, answers=[a]))
    assert "시선·자세 측정값이 없다." in text and "정면" not in text
    assert interview_text(vision_summary(answers=[])) == ""
