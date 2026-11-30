"""7순위: 결과 내보내기 (F9)

이미지 인식 결과를 밖으로 넘기는 출구다. 영상은 넘기지 않고 숫자만 넘긴다(F10).
  1. 발표 중 이벤트 → 로봇 리액션: 이벤트가 생길 때마다 <시각>_events.jsonl에 한 줄씩 쓴다
       {"type": "slouch", "phase": "start", "t": 132.4, "react": true}
       {"type": "slouch", "phase": "end",   "t": 132.4, "dur": 4.1}
     react가 true일 때만 리액션한다(쿨다운·분당 상한은 events.py에서 이미 걸렀다).
  2. 발표 후 요약 → LLM 종합 피드백: 발표가 끝나면 <시각>_summary.json에 쓴다.
     비율·횟수·시간표(JSON)와, 그대로 LLM 프롬프트에 넣을 수 있는 문장(llm_text)을 함께 담는다.
시각(t)은 모두 발표 시작(기준 자세 등록이 끝난 순간)부터의 초다.

형식은 리액션 담당·LLM 담당과 정하기 전의 1판(FORMAT_VERSION)이다. 바뀌면 이 파일만 고친다.
"""
import json
import time
from pathlib import Path

from events import HOLD_S

FORMAT_VERSION = 1
OUT_DIR = Path(__file__).parent / "sessions"
NAMES = {  # LLM 문장에 쓰는 이름
    "head_down": "고개 숙임(원고 보기)",
    "look_away": "좌우로 시선 돌림",
    "slouch": "구부정한 자세",
    "tilt": "어깨·몸 기울어짐",
}
MAX_TIMES_IN_TEXT = 5  # 문장에 시각을 이만큼까지만 나열한다


def mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


class SessionReport:
    def __init__(self, base, out_dir=OUT_DIR):
        """base: Baseline. out_dir가 None이면 파일을 쓰지 않는다(시험용)."""
        self.base = base
        self.last_t = None
        self.prev = None     # 직전 프레임의 PostureState
        self.body_s = 0.0    # 상체가 보인 시간
        self.tilt_sum = 0.0  # |기준 대비 어깨선 각도| × 시간
        self.drop_sum = 0.0  # 귀-어깨 비율 감소율 × 시간
        self.events_path = self.summary_path = None
        self._events_file = None
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.events_path = out_dir / f"{stamp}_events.jsonl"
            self.summary_path = out_dir / f"{stamp}_summary.json"
            self._events_file = open(self.events_path, "w", encoding="utf-8")

    def update(self, posture, happened, t):
        """매 프레임 부른다. posture: PostureState 또는 None, happened: EventMonitor.update()의 결과, t: 발표 시작부터의 초."""
        if self.prev is not None:  # 직전 프레임부터 지금까지의 시간을 직전 값에 넣는다
            dt = t - self.last_t
            self.body_s += dt
            self.tilt_sum += abs(self.prev.tilt_delta) * dt
            self.drop_sum += self.prev.slouch_drop * dt
        self.prev, self.last_t = posture, t
        if self._events_file is not None:
            for e in happened:
                self._events_file.write(json.dumps(e, ensure_ascii=False) + "\n")
            if happened:
                self._events_file.flush()  # 리액션 쪽이 바로 읽을 수 있게

    def finish(self, monitor, gaze, t):
        """발표가 끝나면 부른다. monitor: EventMonitor, gaze: GazeJudge, t: 발표 시작부터의 초. 요약 dict를 돌려준다."""
        monitor.finish(t)
        g = gaze.summary()
        timeline = sorted(monitor.events, key=lambda e: e["t"])

        def stat(kind):
            evs = [e for e in timeline if e["type"] == kind]
            return {"count": len(evs), "total_s": round(sum(e["dur"] for e in evs), 1)}

        summary = {
            "version": FORMAT_VERSION,
            "duration_s": round(t, 1),
            "visible_s": {"face": round(g["visible_s"], 1), "body": round(self.body_s, 1)},
            "gaze": {
                "robot_ratio": None if g["robot_ratio"] is None else round(g["robot_ratio"], 3),
                "head_down": stat("head_down"),
                "look_away": stat("look_away"),
            },
            "posture": {
                "slouch": stat("slouch"),
                "tilt": stat("tilt"),
                "tilt_mean_deg": round(self.tilt_sum / self.body_s, 1) if self.body_s else None,
                "slouch_drop_mean": round(self.drop_sum / self.body_s, 3) if self.body_s else None,
            },
            "timeline": timeline,
            "baseline": {k: round(v, 3) for k, v in vars(self.base).items()},
        }
        summary["llm_text"] = to_llm_text(summary)

        if self._events_file is not None:
            self._events_file.close()
            self._events_file = None
            with open(self.summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary


def _describe(kind, summary):
    st = summary["gaze"].get(kind) or summary["posture"].get(kind)
    if st["count"] == 0:
        return f"{NAMES[kind]} 없음."
    times = [mmss(e["t"]) for e in summary["timeline"] if e["type"] == kind]
    shown = ", ".join(times[:MAX_TIMES_IN_TEXT]) + (f" 외 {len(times) - MAX_TIMES_IN_TEXT}회" if len(times) > MAX_TIMES_IN_TEXT else "")
    return f"{NAMES[kind]} {st['count']}회, 합 {st['total_s']:.0f}초({shown})."


def to_llm_text(summary):
    """발표 후 요약을 LLM 프롬프트에 넣을 문장으로 바꾼다. 수치만 담고 해석은 LLM 쪽에 맡긴다."""
    d = summary["duration_s"]
    vis = summary["visible_s"]
    r = summary["gaze"]["robot_ratio"]
    tilt_mean = summary["posture"]["tilt_mean_deg"]
    lines = [
        f"발표 시간 {mmss(d)}. 카메라에 얼굴이 잡힌 시간 {vis['face'] / d * 100:.0f}%, 상체가 잡힌 시간 {vis['body'] / d * 100:.0f}%."
        if d > 0 else "발표 시간 0초.",
        "시선: " + ("얼굴이 잡히지 않아 측정하지 못함." if r is None else f"로봇을 본 비율 {r * 100:.0f}%.")
        + " " + _describe("head_down", summary) + " " + _describe("look_away", summary),
        "자세: " + _describe("slouch", summary) + " " + _describe("tilt", summary)
        + ("" if tilt_mean is None else f" 발표 시작 때 자세 대비 어깨선 기울기 평균 {tilt_mean:.1f}도."),
        "참고: 모든 값은 카메라 영상에서 자동으로 잰 것이라 오차가 있을 수 있다. 횟수는 "
        + ", ".join(f"{NAMES[k]} {s:g}초" for k, s in HOLD_S.items()) + " 이상 이어진 것만 셌다.",
    ]
    return "\n".join(lines)
