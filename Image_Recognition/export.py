"""7순위: 결과 내보내기 (F9)

형식은 문서 F9의 예시를 따랐다. 리액션 담당·LLM 담당과 형식을 정하면 이 파일만 고친다.

1. 발표 중 이벤트(로봇 리액션용), JSON 한 줄씩:
   {"event": "start", "type": "slouch", "t": 129.4, "dur": 3.0, "react": true}
   {"event": "end",   "type": "slouch", "t": 129.4, "dur": 4.1}
   - start: 문제가 사건이 된 순간(지속 시간을 넘긴 순간) 보낸다. react는 리액션 제한(F8)을 통과했는지
   - end  : 사건이 끝난 순간 보낸다
   - t: 문제가 시작된 시각(발표 시작부터 초), dur: start는 그때까지, end는 전체 지속 시간
   - type: down(원고 보기) / away(시선 이탈) / slouch(구부정) / tilt(어깨 기울어짐)
2. 발표 후 요약(LLM 종합 피드백용): summary_json()은 숫자 요약, llm_text()는 그것을 LLM에 넣을 글로 바꾼 것
3. 면접 종합 피드백용 글: interview_text()는 vision.Vision.summary()를 피드백 프롬프트에 넣을 글로 바꾼다(면접 모드)

숫자만 내보낸다. 영상·사진·특징점 좌표는 내보내지 않는다(F10).
"""
EVENT_NAMES = {"down": "원고 보기(고개 숙임)", "away": "시선 이탈", "slouch": "구부정한 자세", "tilt": "어깨 기울어짐"}
LOW_VISIBLE_RATIO = 0.8  # 발표 시간 중 얼굴·몸이 보인 비율이 이보다 낮으면 요약 글에 신뢰도가 낮다고 적는다


def event_message(phase, kind, t, dur, react=None):
    m = {"event": phase, "type": kind, "t": round(t, 1), "dur": round(dur, 1)}
    if react is not None:
        m["react"] = react
    return m


def _r(x, nd):
    return None if x is None else round(x, nd)


def _episodes(events, t0):
    """judge summary의 [{"t", "dur"}] → 횟수, 합계, 시간표(발표 시작 기준)."""
    times = [{"t": round(e["t"] - t0, 1), "dur": e["dur"]} for e in events]
    return {"count": len(times), "total_s": round(sum(e["dur"] for e in times), 1), "times": times}


def summary_json(gaze_summary, posture_summary, reaction_count, t_start, t_end):
    """판정기 요약 → 발표 후 요약. 시각은 발표 시작(t_start) 기준 초."""
    g, p = gaze_summary, posture_summary
    return {
        "duration_s": round(t_end - t_start, 1),
        "gaze": {
            "visible_s": round(g["visible_s"], 1),
            "robot_ratio": _r(g["robot_ratio"], 2),
            "down": _episodes(g["script_reads"], t_start),
            "away": _episodes(g["aways"], t_start),
        },
        "posture": {
            "visible_s": round(p["visible_s"], 1),
            "good_ratio": _r(p["good_ratio"], 2),
            "mean_tilt_deg": _r(p["mean_tilt_deg"], 1),
            "slouch": _episodes(p["slouch_events"], t_start),
            "tilt": _episodes(p["tilt_events"], t_start),
        },
        "reaction_count": reaction_count,
    }


def mmss(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def _pct(x):
    return "측정 안 됨" if x is None else f"{x * 100:.0f}%"


def _eps_text(kind, e):
    if not e["count"]:
        return f"{EVENT_NAMES[kind]} 0회"
    return f"{EVENT_NAMES[kind]} {e['count']}회(합 {e['total_s']:.0f}초: {', '.join(mmss(x['t']) for x in e['times'])})"


def llm_text(summary):
    """발표 후 요약 → LLM 종합 피드백에 넣을 글."""
    d, g, p = summary["duration_s"], summary["gaze"], summary["posture"]
    lines = [
        f"발표 시간 {mmss(d)} (얼굴이 보인 시간 {mmss(g['visible_s'])}, 몸이 보인 시간 {mmss(p['visible_s'])})",
        f"시선: 로봇을 본 비율 {_pct(g['robot_ratio'])}. {_eps_text('down', g['down'])}. {_eps_text('away', g['away'])}.",
        f"자세: 바른 자세 비율 {_pct(p['good_ratio'])}. {_eps_text('slouch', p['slouch'])}. {_eps_text('tilt', p['tilt'])}."
        + ("" if p["mean_tilt_deg"] is None else f" 어깨 기울기 평균 {p['mean_tilt_deg']:.0f}도(등록한 바른 자세 대비)."),
    ]
    for name, part in (("얼굴", g), ("몸", p)):
        if d > 0 and part["visible_s"] / d < LOW_VISIBLE_RATIO:
            lines.append(f"참고: {name}이 보인 시간이 발표의 {part['visible_s'] / d * 100:.0f}%뿐이라 이 부분은 신뢰도가 낮다.")
    lines.append("참고: 카메라 영상으로 자동 측정한 값이라 오차가 있을 수 있다. 시각은 발표 시작부터 분:초.")
    return "\n".join(lines)


def interview_text(summary):
    """면접 비전 요약(vision.Vision.summary()) → 종합 피드백·자유 질의 프롬프트에 넣을 글.
    값이 없는(None) 지표는 쓰지 않는다(기획안: 숫자 날조 방지). 자세 분석을 껐으면 그렇다고 적는다(기획안 P1).
    측정한 답변이 없으면 빈 문자열."""
    answers = summary["answers"]
    if not answers:
        return ""
    d, front, off, post = (summary[k] for k in ("duration_s", "front_ratio", "off_screen_s", "posture_off_seconds"))
    lines = [f"카메라 측정 결과(답변 {len(answers)}개, 답변 시간 합계 {mmss(round(d))}):"]
    if front is None and off is None and post is None:
        lines.append("- 이번 면접에서는 시선·자세 측정값이 없다" + (" (카메라 오류)." if summary["error"] else "."))
        return "\n".join(lines)
    if front is not None:
        lines.append(f"- 시선: 얼굴이 보인 시간 중 정면(면접관 로봇)을 본 비율 {_pct(front)}")
    if off is not None:
        lines.append(f"- 화면 이탈: 얼굴이 카메라에 보이지 않은 시간 {off:.0f}초")
    if post is not None:
        share = f"(답변 시간의 {post / d * 100:.0f}%)" if d > 0 else ""
        lines.append(f"- 자세: 구부정하거나 어깨가 기울어진 상태가 3초 이상 이어진 시간 합계 {post:.0f}초{share}")
    elif not summary["posture_enabled"]:
        lines.append("- 자세: 이번 면접에서는 분석하지 않았다(기준 자세 측정 실패)")
    else:
        lines.append("- 자세: 어깨가 카메라에 보이지 않아 측정하지 못했다")

    lines.append("답변별:")
    for a in answers:
        parts = []
        if a["front_ratio"] is not None:
            parts.append(f"정면 {_pct(a['front_ratio'])}")
        if a["off_screen_s"] is not None:
            parts.append(f"화면 이탈 {a['off_screen_s']:.0f}초")
        if a["posture_off_seconds"] is not None:
            parts.append(f"자세 흐트러짐 {a['posture_off_seconds']:.0f}초")
        lines.append(f"- 답변 {a['index']}({mmss(round(a['duration_s']))}): {', '.join(parts) or '측정값 없음'}")

    if front is not None and off is not None and d > 0 and (d - off) / d < LOW_VISIBLE_RATIO:
        lines.append(f"참고: 답변 시간 중 얼굴이 보인 비율이 {(d - off) / d * 100:.0f}%뿐이라 시선 값의 신뢰도가 낮다.")
    if summary["error"]:
        lines.append("참고: 면접 도중 카메라가 끊겨 그 뒤 답변은 측정하지 못했다.")
    lines.append("참고: 카메라 영상으로 자동 측정한 값이라 오차가 있을 수 있다. 답변 시간은 분:초.")
    return "\n".join(lines)
