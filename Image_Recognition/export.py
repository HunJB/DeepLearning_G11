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
