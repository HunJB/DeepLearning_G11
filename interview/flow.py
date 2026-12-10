"""면접 흐름 (기획안 'MVP 사용자 흐름' 1∼10단계)

  1. 사전 입력(자소서·채용공고)      → main.py가 읽어 넘긴다
  2. 준비: 질문 3개 사전 생성(think) → "준비됐습니다" + 인사(greet)
  3. 캘리브레이션: 카운트다운 → 5초 측정 → 흔들리면 1회 재측정 → 끄덕임(nod)
  4. 복장 점검: 사진 한 장 → LLM → 양호(praise) / 지적(concern)
  5. 면접(면접관): 질문(attention) → 답변(녹음·영상, VAD 맞장구) → 분석 대기(think)
                  → 답변 내용 감정 반응 → 꼬리질문 1회
  6. 마지막 질문: "궁금한 점 있으세요?" → 답변
  7. 면접 종료 멘트(nod slow) → 페르소나를 코치로 바꾼다
  8. 종합 피드백(코치): 항목별 칭찬(praise) / 아쉬움(concern) + 텍스트 리포트 저장
  9. 자유 질의 최대 2회
 10. 세션 종료 인사(greet)

이 파일은 네 연동부(llm.SafeLLM, voice.Voice, image.Vision, motion.MotionPlayer)와 keys.Keyboard만 부른다.
LLM·음성 모듈을 바꿔도 이 파일은 그대로 둔다.
"""
import json
import math
import re
import threading
import time
from datetime import datetime
from pathlib import Path

from .image import CameraError, calibration_hint, interview_text
from .keys import Quit

N_QUESTIONS = 3        # 사전 생성 질문 수
MAX_ANSWER_S = 180.0   # 답변 최대 3분. 넘으면 "답변 정리해 주시겠어요?"(기획안 P0)
WRAP_UP_S = 30.0       # 안내 후 이 시간이 지나면 답변을 자동으로 끝낸다
MIN_ANSWER_S = 3.0     # 이보다 짧거나 받아쓰기가 비면 "조금 더 말씀해 주시겠어요?" 1회(기획안 P1)
NOD_GAP_S = 5.0        # 맞장구 끄덕임 최소 간격(기획안 모션 표)
REACT_WAIT_S = 6.0     # 답변 반응 모션이 끝날 때까지 기다리는 최대 시간(반응을 보여 준 뒤 다음 질문)
MAX_FREE_QUESTIONS = 2  # 피드백 후 자유 질의 최대 횟수
MIN_VISION_FPS = 10.0  # 이미지 분석 속도가 이보다 낮으면 시선·자세 판정이 둔해진다(로그로 알린다)
EMOTION_MOTIONS = {"공감": ("nod", "slow"), "흥미": ("praise", "normal"), "의아": ("think", "normal")}  # 중립은 없음
TONE_MOTIONS = {"praise": "praise", "concern": "concern"}


def speech_rate(transcript, duration_s):
    """발화 속도(분당 음절): 받아쓰기의 한글 음절 수 ÷ 녹음 길이(기획안). 짧거나 비면 None."""
    n = len(re.findall(r"[가-힣]", transcript or ""))
    if n == 0 or duration_s < MIN_ANSWER_S:
        return None
    return round(n / duration_s * 60, 1)


def _join(thread):
    """스레드가 끝날 때까지 기다린다. 짧게 나눠 기다려야 그동안 Ctrl+C가 바로 먹는다(Windows 포함)."""
    while thread.is_alive():
        thread.join(0.2)


def check_devices(llm, voice, vision, motion):
    """시작 전 장치 점검(기획안). 문제 목록을 돌려준다. 비어 있으면 시작해도 된다. 카메라는 여기서 켠다.
    서로 기다릴 이유가 없어 동시에 한다(모델 불러오기·LLM 서버 시작 등 가장 느린 것만큼만 걸린다).
    점검 스레드는 데몬이라, 점검 중 Ctrl+C로 끝내면 남은 점검을 기다리지 않는다(켠 것은 main.py가 끈다).
    카메라만은 부른 스레드(메인)에서 연다: macOS의 OpenCV는 카메라 권한을 메인 스레드에서만 물을 수 있어,
    처음 실행할 때 다른 스레드에서 열면 권한 창 없이 실패한다."""
    def start_vision():
        try:
            vision.start()
        except CameraError as exc:
            return str(exc)

    parts = (("카메라", start_vision), ("마이크·스피커", voice.check), ("로봇", motion.check), ("LLM", llm.check))
    results = {}

    def run(name, fn):
        try:
            results[name] = fn()
        except Exception as exc:
            results[name] = f"{type(exc).__name__}: {exc}"

    threads = [threading.Thread(target=run, args=part, name=f"check-{part[0]}", daemon=True) for part in parts[1:]]
    for t in threads:
        t.start()
    run(*parts[0])  # 카메라(위 설명)
    for t in threads:
        _join(t)
    return [f"{name}: {results[name]}" for name, _ in parts if results[name]]


class Interview:
    def __init__(self, llm, voice, vision, motion, keys, resume, job="", out_dir="sessions", log=print):
        self.llm, self.voice, self.vision, self.motion, self.keys = llm, voice, vision, motion, keys
        self.resume, self.job = resume, job
        self.out_dir = Path(out_dir)
        self.log = log
        self.max_answer_s, self.wrap_up_s = MAX_ANSWER_S, WRAP_UP_S
        self.persona = "interviewer"
        self.questions = []
        self.answers = []          # 평가할 답변(질문별 1개, 꼬리질문 포함). 번호는 vision 측정 번호와 같다
        self.calibration = None
        self.outfit_result = None
        self.feedback_result = None
        self.report_path = None
        self._nod_t = -math.inf
        self._wiggled = False
        self._vision_error_logged = False

    # --- 전체 실행 ---

    def run(self):
        """1∼10단계를 차례로 진행한다. q로 끝내면 정리하고 돌아온다."""
        try:
            self.prepare()
            self.calibrate()
            self.check_outfit()
            self.interview()
            self.last_question()
            self.close_interview()
            self.give_feedback()
            self.free_questions()
            self.goodbye()
        except Quit:
            self.log("[진행] 종료 키로 면접을 끝냈습니다.")
        finally:
            self.motion.close()   # 기본 자세로 돌린다
            self.vision.stop()
            self.voice.close()
            if hasattr(self.llm, "close"):
                self.llm.close()  # 로컬 LLM 서버 등을 끈다

    def say(self, text):
        self.voice.say(text)

    # --- 2. 준비 ---

    def prepare(self):
        self.motion.play("think")
        made = {}  # 안내 멘트를 말하는 동안 질문을 만든다(SafeLLM은 예외를 내지 않는다)
        worker = threading.Thread(target=lambda: made.update(
            questions=self.llm.generate_questions(self.resume, self.job, N_QUESTIONS)), name="questions", daemon=True)
        worker.start()
        self.say("면접을 준비하고 있습니다. 잠시만 기다려 주세요.")
        _join(worker)  # 데몬 스레드라 Ctrl+C면 생성이 끝나기를 기다리지 않고 run()의 정리로 넘어간다
        self.questions = made["questions"]
        self.motion.play("greet")
        self.say("준비됐습니다. 안녕하세요, 오늘 면접을 진행할 면접관입니다.")

    # --- 3. 캘리브레이션 ---

    def calibrate(self):
        if not getattr(self.vision, "enabled", True):
            self.log("[진행] 카메라 없이 진행합니다(--no-vision). 캘리브레이션을 건너뜁니다.")
            return
        self.say("먼저 자세를 확인하겠습니다. 바르게 앉아서 화면 속 저를 봐 주세요. 셋, 둘, 하나.")
        r = self.vision.calibrate()
        if not r["ok"]:
            self.log(f"[진행] 캘리브레이션 실패: {r['reason']}")
            hint = calibration_hint(r["reason"])  # 실패 이유에 맞는 안내. None이면 비전이 멈춰 재측정해도 소용없다
            if hint:
                self.say(f"{hint} 다시 측정합니다. 셋, 둘, 하나.")
                r = self.vision.calibrate(allow_gaze_only=True)
        self.calibration = r
        if r["ok"]:
            self.motion.play("nod")
            self.say("좋습니다.")
            if not r["posture"]:
                self.log(f"[진행] 자세 분석을 끕니다: {r['reason']}")
        else:
            self.log(f"[진행] 시선·자세 분석 없이 진행합니다: {r['reason']}")
            self.say("자세 확인은 건너뛰고 진행하겠습니다.")

    # --- 4. 복장 점검 ---

    def check_outfit(self):
        if not getattr(self.vision, "enabled", True):
            return
        if not getattr(self.llm, "sees_images", True):  # 사진을 못 보는 모델: 매번 '확인하지 못했다'고 말하지 않게 건너뛴다
            self.log("[진행] 사진을 볼 수 없는 LLM이라 복장 점검을 건너뜁니다.")
            return
        self.say("면접 전에 복장을 한번 볼게요.")
        jpeg = self.vision.snapshot()
        self.outfit_result = self.llm.check_outfit(jpeg) if jpeg else None
        if self.outfit_result is None:
            self.say("복장은 확인하지 못했습니다. 바로 면접을 시작하겠습니다.")
            return
        self.motion.play("praise" if self.outfit_result["ok"] else "concern")
        self.say(self.outfit_result["comment"])

    # --- 5. 면접 ---

    def interview(self):
        for q in self.questions:
            a = self.exchange(q, "main")
            self.react(a)
            if a["intent"] == "answer" and a["follow_up"]:
                self.react(self.exchange(a["follow_up"], "follow_up"))

    def exchange(self, question, kind):
        """질문하고 답을 받아 분석한다. 다시 말해 달라면 질문을 1번 다시 읽고, 너무 짧으면 1번 더 말해 달라고 한다."""
        prompt, repeated, extended = question, False, False
        while True:
            self.motion.play("attention")
            self.say(prompt)
            index = len(self.answers) + 1
            rec, _ = self.listen(index)
            self.motion.play("think")  # 분석 대기(LLM 지연을 가린다)
            a = self.llm.analyze_answer(question, rec, self.context())
            if a["intent"] == "repeat" and not repeated:
                repeated, prompt = True, question
            elif a["intent"] == "answer" and not extended and (rec.duration_s < MIN_ANSWER_S or not a["transcript"]):
                extended, prompt = True, "조금 더 말씀해 주시겠어요?"
            else:
                break
            self.vision.forget_answer(index)  # 답변이 아니었던 구간은 시선·자세 집계에서 뺀다
        record = {"index": index, "kind": kind, "question": question, "duration_s": round(rec.duration_s, 1),
                  "syllables_per_min": speech_rate(a["transcript"], rec.duration_s), **a}
        self.answers.append(record)
        return record

    def listen(self, index=None):
        """답변 하나를 받는다. index가 있으면 시선·자세도 측정한다. Enter로 끝나고, 3분이 지나면 정리를 부탁한다."""
        self.keys.clear()
        if index is not None:
            self.vision.begin_answer(index)
        self._nod_t, self._wiggled = -math.inf, False
        self.voice.start_recording(on_pause=self._on_pause, on_long_silence=self._on_long_silence)
        if self.keys.wait(self.max_answer_s) is None:
            self.voice.pause_recording()  # TTS가 녹음에 섞이지 않게(기획안 P0)
            self.say("답변 정리해 주시겠어요?")
            self.voice.resume_recording()
            self.keys.wait(self.wrap_up_s)
        rec = self.voice.stop_recording()
        metrics = self.vision.end_answer() if index is not None else None
        fps, error = getattr(self.vision, "last_fps", None), getattr(self.vision, "error", None)
        if metrics is not None and fps is not None and fps < MIN_VISION_FPS:
            self.log(f"[이미지] 분석 속도가 {fps:.1f} fps로 낮아 시선·자세 판정이 둔해질 수 있습니다.")
        if error and not self._vision_error_logged:  # 면접은 계속하고(기획안 P0) 원인만 한 번 남긴다
            self._vision_error_logged = True
            self.log(f"[이미지] 카메라 분석이 멈췄습니다. 이후 시선·자세 지표는 없습니다: {error}")
        return rec, metrics

    def _on_pause(self):
        """VAD: 짧은 말 멈춤 → 맞장구 끄덕임(최소 5초 간격, 평가 의미 없음). 음성 모듈 스레드에서 불린다."""
        now = time.monotonic()
        if now - self._nod_t >= NOD_GAP_S:
            self._nod_t = now
            self.motion.play("nod", backchannel=True)

    def _on_long_silence(self):
        """VAD: 긴 침묵 → 안테나 한 번(답변당 1회)."""
        if not self._wiggled:
            self._wiggled = True
            self.motion.play("antenna_wiggle", backchannel=True)

    def react(self, a):
        """답변 내용 감정 반응(기획안 ② 핵심 장면). 넘어가기면 중립 반응 후 다음 질문."""
        if a["intent"] == "skip":
            self.say("네, 다음 질문으로 넘어가겠습니다.")
            return
        if a["emotion"] in EMOTION_MOTIONS:
            motion_id, speed = EMOTION_MOTIONS[a["emotion"]]
            self.motion.play(motion_id, speed)
            self.motion.wait_idle(REACT_WAIT_S)  # 반응을 보여 준 뒤 다음 질문으로

    # --- 6·7. 마지막 질문, 면접 종료 ---

    def last_question(self):
        self.motion.play("attention")
        self.say("마지막으로 궁금한 점 있으세요?")
        rec, _ = self.listen()
        self.motion.play("think")
        self.say(self.llm.answer_candidate(rec, self.context()))

    def close_interview(self):
        self.motion.play("nod", "slow")
        self.say("수고하셨습니다. 면접은 여기까지입니다.")
        self.persona = "coach"  # 면접관 → 코치 전환점

    # --- 8. 종합 피드백 ---

    def feedback_input(self):
        """종합 피드백 LLM에 넘길 값. 계산된 지표만 넣고, 없는 값은 None으로 둔다(기획안 P0 숫자 날조 방지)."""
        summary = self.vision.summary()
        by_index = {m["index"]: m for m in summary["answers"]}
        keys = ("index", "kind", "question", "transcript", "duration_s", "filler_count", "fillers",
                "syllables_per_min", "tone_notes")
        answers = []
        for a in self.answers:
            v = by_index.get(a["index"], {})
            answers.append({**{k: a[k] for k in keys},
                            **{k: v.get(k) for k in ("front_ratio", "off_screen_s", "posture_off_seconds")}})
        return {
            "answers": answers,
            "vision": {k: summary[k] for k in ("front_ratio", "off_screen_s", "posture_off_seconds", "posture_enabled")},
            "vision_text": interview_text(summary) if getattr(self.vision, "enabled", True) else "",
            "outfit": self.outfit_result,
        }

    def give_feedback(self):
        self.say("이제 코치로서 오늘 면접을 돌아볼게요.")
        self.motion.play("think")
        report = self.feedback_input()
        self.feedback_result = self.llm.feedback(report)
        if self.feedback_result is None:
            self.say("피드백을 만들지 못했어요. 측정한 값은 리포트로 남겨 둘게요.")
        else:
            for item in self.feedback_result["items"]:
                if item["tone"] in TONE_MOTIONS:
                    self.motion.play(TONE_MOTIONS[item["tone"]])
                self.say(item["text"])
        self.save_report(report)

    def save_report(self, report):
        """텍스트 리포트와 피드백 입력값을 sessions/ 아래에 저장한다(.gitignore로 레포에 올라가지 않는다).
        받아쓰기가 들어 있으니 다른 곳에 올리지 않는다. 영상·사진·음성은 저장하지 않는다."""
        folder = self.out_dir / datetime.now().strftime("interview_%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        fb = self.feedback_result
        text = fb["report"] if fb and fb["report"] else ""
        text = "\n\n".join(t for t in (text, report["vision_text"]) if t) or "측정값이 없습니다."
        (folder / "report.txt").write_text(text + "\n", encoding="utf-8")
        with open(folder / "result.json", "w", encoding="utf-8") as f:
            json.dump({"feedback_input": report, "feedback": fb, "calibration": self.calibration},
                      f, ensure_ascii=False, indent=2)
        self.report_path = folder / "report.txt"
        self.log(f"[진행] 리포트 저장: {self.report_path}")

    # --- 9·10. 자유 질의, 종료 인사 ---

    def free_questions(self):
        for k in range(MAX_FREE_QUESTIONS):
            self.motion.play("attention")
            self.say("피드백에 대해 궁금한 점이 있으면 말씀해 주세요. 없으면 없다고 해 주세요." if k == 0
                     else "또 궁금한 점 있으세요?")
            rec, _ = self.listen()
            self.motion.play("think")
            r = self.llm.free_answer(rec, self.context())
            self.say(r["answer"])
            if r["end"]:
                return

    def goodbye(self):
        self.motion.play("greet")
        self.say("오늘 정말 수고 많으셨습니다. 다음에 또 연습해요.")
        self.motion.wait_idle(REACT_WAIT_S)  # 정리(motion.close)가 대기 중인 인사를 버리지 않게 끝까지 보여 준다

    # --- LLM에 넘기는 맥락 ---

    def context(self):
        return {
            "persona": self.persona, "resume": self.resume, "job": self.job, "questions": list(self.questions),
            "history": [{"question": a["question"], "transcript": a["transcript"], "kind": a["kind"]}
                        for a in self.answers],
            "feedback": self.feedback_result,
        }
