"""LLM 연동부

어떤 LLM을 쓸지(Gemini, 로컬 모델 등) 아직 정하지 않았다. 통합 흐름은 아래 LLM 인터페이스만 부르므로,
LLM을 정하면 이 인터페이스를 구현한 클래스를 만들어 create_llm()에 등록하면 된다. 프롬프트는 그 클래스 안에 둔다.

통합 흐름은 LLM을 그대로 부르지 않고 SafeLLM으로 감싸 부른다(기획안 P0 예외 처리):
  - 실패(예외)하면 1회 다시 부른다
  - 응답 모양을 검사하고, 틀리면 정해진 대체값을 쓴다
    질문 생성 실패 → 기본 질문 3개 / 답변 분석 실패 → 감정 중립, 꼬리질문 생략 / emotion이 4개 값이 아니면 중립
그래서 각 LLM 클래스는 '정상 응답'만 신경 쓰면 된다. 구조화 출력(응답 스키마 지정)을 쓰기를 권한다.

등록된 LLM:
  - mock : 흐름 확인용 모의 LLM(MockLLM). 실제 LLM을 부르지 않고 낱말 규칙으로 정해진 값을 돌려준다
  - qwen : 음성 모듈의 로컬 Qwen3 4B(llm_local.py)
"""
import re
from typing import Protocol

from .voice import Recording

EMOTIONS = ("공감", "흥미", "의아", "중립")   # 답변 반응 감정(기획안 모션 시나리오 표)
INTENTS = ("answer", "repeat", "skip")       # 답변 / 질문 다시 듣기 / 넘어가기(기획안 P1)
TONES = ("praise", "concern")                # 피드백 항목: 칭찬 / 아쉬움
DEFAULT_QUESTIONS = [                        # 질문 생성 실패 시 대체(기획안 P0)
    "간단하게 자기소개 부탁드립니다.",
    "이 직무에 지원하신 동기가 무엇인가요?",
    "본인의 강점과 약점을 하나씩 말씀해 주세요.",
]


class LLM(Protocol):
    """실제 LLM 어댑터가 구현할 메서드. context는 flow.Interview.context()가 만든다:
      {"persona": "interviewer" | "coach", "resume": str, "job": str, "questions": [str],
       "history": [{"question", "transcript", "kind"}], "feedback": dict | None}
    persona는 면접 종료 멘트 전까지 interviewer, 그 뒤로 coach다(기획안: 구간별 페르소나)."""

    def check(self) -> str | None:
        """장치 점검: 짧은 호출로 API 키·서버를 확인한다. 문제가 없으면 None, 있으면 원인."""

    def generate_questions(self, resume: str, job: str, n: int) -> list[str]:
        """자소서·채용공고(job은 빈 문자열일 수 있다)로 면접 질문 n개."""

    def analyze_answer(self, question: str, recording: Recording, context: dict) -> dict:
        """답변 분석. 돌려줄 값:
          transcript   : 군말을 지우지 않은 받아쓰기(recording.transcript가 있으면 그것을 써도 된다)
          filler_count : 군말 수(int), fillers: 군말 목록([str]), tone_notes: 어투 한두 문장
          emotion      : EMOTIONS 중 하나(답변 내용에 대한 로봇의 감정 반응)
          intent       : INTENTS 중 하나
          follow_up    : 꼬리질문 한 문장. context["questions"]의 남은 질문과 겹치지 않게. 없으면 빈 문자열"""

    def check_outfit(self, jpeg: bytes) -> dict:
        """복장 점검. {"ok": bool, "comment": 로봇이 말할 한두 문장}. 복장(옷차림·단정함)만 본다. 애매하면 ok."""

    def answer_candidate(self, recording: Recording, context: dict) -> str:
        """면접 마지막 '궁금한 점 있으세요?'에 대한 지원자 질문에 답한다.
        채용공고·자소서에 있는 내용만 답하고, 없으면 확인이 어렵다고 답한다. 질문이 없다고 하면 짧게 인사."""

    def feedback(self, report: dict) -> dict:
        """종합 피드백(코치). report는 flow.Interview.feedback_input()이 만든다(값이 None인 지표는 언급하지 않는다).
        돌려줄 값: {"items": [{"text": 로봇이 말할 문장, "tone": "praise" | "concern"}], "report": 텍스트 리포트}"""

    def free_answer(self, recording: Recording, context: dict) -> dict:
        """피드백 후 자유 질의. {"answer": 로봇이 말할 문장, "end": 사용자가 더 묻지 않겠다고 했으면 True}"""

    # 선택: close()가 있으면 면접이 끝날 때 부른다(로컬 LLM 서버 끄기 등)
    # 선택: sees_images = False면 사진을 볼 수 없는 모델이라 통합 흐름이 복장 점검을 말없이 건너뛴다


FILLER_RE = re.compile(r"(?<![가-힣])(음+|어+|그+|약간)(?![가-힣])")  # 낱말로 따로 쓴 군말
# 질문으로 끝나는 말(받아쓰기에 물음표가 없을 수 있어 어미로도 본다). '하니까' 같은 이유의 '니까'는 빼려고 높임 어미만 본다
QUESTION_RE = re.compile(r"\?|궁금|(?:나요|까요|가요|[습입됩합십]니까)(?![가-힣])")
NO_MORE_RE = re.compile(r"없습니다|없어요|없음|없네요|괜찮습니다|괜찮아요|됐습니다|됐어요|그만")  # 더 묻지 않겠다는 말


def count_fillers(text):
    """받아쓰기에서 군말(음·어·그·약간) 목록. LLM에 맡기지 않고 세는 기본 규칙."""
    return FILLER_RE.findall(text or "")


def says_no_more(text):
    """더 궁금한 점이 없다는 말(또는 아무 말도 없음)."""
    t = (text or "").strip()
    return not t or bool(NO_MORE_RE.search(t))


def is_question(text):
    """질문인가. '궁금한 점은 없습니다'처럼 더 묻지 않겠다는 말은 질문이 아니다."""
    return bool(QUESTION_RE.search(text or "")) and not says_no_more(text)


def _call(fn, *args):
    """한 번 실패하면 한 번 더 부른다. 두 번 다 실패하면 예외를 그대로 낸다."""
    try:
        return fn(*args)
    except Exception:
        return fn(*args)


def _text(x):
    return x.strip() if isinstance(x, str) else ""


class SafeLLM:
    """LLM 호출을 감싸 재시도·응답 검사·대체값을 처리한다. 통합 흐름은 이것만 쓴다."""

    def __init__(self, llm, log=print):
        self.llm = llm
        self.log = log
        self.sees_images = getattr(llm, "sees_images", True)

    def _fail(self, what, exc):
        self.log(f"[LLM] {what} 실패, 대체값 사용: {type(exc).__name__}: {exc}")

    def check(self):
        try:
            return self.llm.check()
        except Exception as exc:
            return f"{type(exc).__name__}: {exc}"

    def close(self):
        close = getattr(self.llm, "close", None)
        if close is not None:
            try:
                close()
            except Exception as exc:
                self.log(f"[LLM] 종료 실패: {type(exc).__name__}: {exc}")

    def generate_questions(self, resume, job, n):
        try:
            qs = [_text(q) for q in _call(self.llm.generate_questions, resume, job, n)]
            qs = [q for q in qs if q]
            if len(qs) < n:
                raise ValueError(f"질문 {len(qs)}개만 받음")
            return qs[:n]
        except Exception as exc:
            self._fail("질문 생성", exc)
            return DEFAULT_QUESTIONS[:n]

    def analyze_answer(self, question, recording, context):
        fallback = {"transcript": recording.transcript or "", "filler_count": None, "fillers": [],
                    "tone_notes": "", "emotion": "중립", "intent": "answer", "follow_up": "", "failed": True}
        try:
            a = _call(self.llm.analyze_answer, question, recording, context)
            if not isinstance(a, dict):
                raise ValueError("dict가 아님")
        except Exception as exc:
            self._fail("답변 분석", exc)  # 기획안: 감정 중립, 꼬리질문 생략
            return fallback
        fc = a.get("filler_count")
        fillers = a.get("fillers")
        return {
            "transcript": _text(a.get("transcript")) or recording.transcript or "",
            "filler_count": fc if isinstance(fc, int) and not isinstance(fc, bool) and fc >= 0 else None,
            "fillers": [f for f in fillers if isinstance(f, str)] if isinstance(fillers, list) else [],
            "tone_notes": _text(a.get("tone_notes")),
            "emotion": a.get("emotion") if a.get("emotion") in EMOTIONS else "중립",
            "intent": a.get("intent") if a.get("intent") in INTENTS else "answer",
            "follow_up": _text(a.get("follow_up")),
            "failed": False,
        }

    def check_outfit(self, jpeg):
        """None이면 복장 점검을 못 했다."""
        try:
            r = _call(self.llm.check_outfit, jpeg)
            if not isinstance(r, dict) or not _text(r.get("comment")):
                raise ValueError("comment가 없음")
            return {"ok": bool(r.get("ok", True)), "comment": _text(r["comment"])}
        except Exception as exc:
            self._fail("복장 점검", exc)
            return None

    def answer_candidate(self, recording, context):
        try:
            text = _text(_call(self.llm.answer_candidate, recording, context))
            if not text:
                raise ValueError("빈 답")
            return text
        except Exception as exc:
            self._fail("마지막 질문 답변", exc)
            if is_question(recording.transcript):
                return "좋은 질문 감사합니다. 지금은 정확히 답변드리기 어려워서, 채용 담당자께 확인해 보시면 좋겠습니다."
            return "말씀 감사합니다. 좋은 결과 있으시길 바랍니다."  # 포부·인사처럼 질문이 아닌 마지막 한마디

    def feedback(self, report):
        """None이면 피드백 생성에 실패했다(통합 흐름이 측정값만 안내한다)."""
        try:
            r = _call(self.llm.feedback, report)
            items = [{"text": _text(i.get("text")), "tone": i.get("tone") if i.get("tone") in TONES else None}
                     for i in r.get("items", []) if isinstance(i, dict)]
            items = [i for i in items if i["text"]]
            if not items:
                raise ValueError("피드백 항목이 없음")
            return {"items": items, "report": _text(r.get("report"))}
        except Exception as exc:
            self._fail("종합 피드백", exc)
            return None

    def free_answer(self, recording, context):
        try:
            r = _call(self.llm.free_answer, recording, context)
            if not isinstance(r, dict) or not _text(r.get("answer")):
                raise ValueError("answer가 없음")
            # 끝낼지는 사용자 말로도 확인한다. LLM이 질문에 답하면서 end를 켜면 다음 질문을 못 받는다
            t = recording.transcript
            end = says_no_more(t) or (bool(r.get("end", False)) and not is_question(t))
            return {"answer": _text(r["answer"]), "end": end}
        except Exception as exc:
            self._fail("자유 질의", exc)
            return {"answer": "죄송합니다, 지금은 답변을 만들지 못했어요.", "end": True}


class MockLLM:
    """흐름 확인용 모의 LLM. 실제 LLM을 부르지 않는다. 감정·의도는 단순한 낱말 규칙으로 정한다."""

    def check(self):
        return None

    def generate_questions(self, resume, job, n):
        return DEFAULT_QUESTIONS[:n]

    def analyze_answer(self, question, recording, context):
        t = recording.transcript or ""
        fillers = count_fillers(t)
        if "다시" in t and "말씀" in t:
            intent = "repeat"
        elif "넘어가" in t or "모르겠" in t:
            intent = "skip"
        else:
            intent = "answer"
        if re.search(r"실패|어려|힘들", t):
            emotion = "공감"
        elif re.search(r"\d", t):
            emotion = "흥미"
        elif len(t) < 15:
            emotion = "의아"
        else:
            emotion = "중립"
        return {"transcript": t, "filler_count": len(fillers), "fillers": fillers, "tone_notes": "(모의) 차분한 어투",
                "emotion": emotion, "intent": intent, "follow_up": "그 경험에서 가장 크게 배운 점은 무엇인가요?"}

    def check_outfit(self, jpeg):
        return {"ok": True, "comment": "(모의) 단정한 복장입니다. 좋습니다."}

    def answer_candidate(self, recording, context):
        t = recording.transcript or ""
        if re.search(r"없습니다|없어요|없음", t):
            return "네, 알겠습니다."
        return "(모의) 그 부분은 채용공고에 나와 있지 않아 확인이 어렵습니다."

    def feedback(self, report):
        items = []
        for a in report["answers"]:
            if a["filler_count"]:
                items.append({"text": f"(모의) {a['index']}번 답변에서 군말이 {a['filler_count']}번 나왔어요.",
                              "tone": "concern"})
        v = report["vision"]
        if v["front_ratio"] is not None:
            items.append({"text": f"(모의) 답변 중 정면을 본 비율은 {v['front_ratio'] * 100:.0f}%였어요.",
                          "tone": "praise" if v["front_ratio"] >= 0.7 else "concern"})
        items.append({"text": "(모의) 끝까지 성실하게 답변해 주셨어요.", "tone": "praise"})
        return {"items": items, "report": "(모의 리포트)\n" + "\n".join(i["text"] for i in items)}

    def free_answer(self, recording, context):
        t = recording.transcript or ""
        if not t.strip() or re.search(r"없습니다|없어요|끝", t):
            return {"answer": "네, 알겠습니다.", "end": True}
        return {"answer": "(모의) 좋은 질문이에요. 다음 연습에서 그 부분을 더 신경 써 보세요.", "end": False}


def _qwen_llm(cpu=False):
    from .llm_local import QwenLLM  # 음성 모듈 패키지는 이 LLM을 고를 때만 불러온다
    return QwenLLM(cpu)


LLMS = {  # LLM을 정하면 여기에 등록한다. 예: "gemini": lambda cpu: GeminiLLM()
    "mock": lambda cpu=False: MockLLM(),
    "qwen": _qwen_llm,   # 음성 모듈의 로컬 Qwen3 4B(llama.cpp). cpu=True면 GPU 없이
}


def create_llm(name, cpu=False):
    if name not in LLMS:
        raise ValueError(f"등록되지 않은 LLM: {name} (등록된 것: {', '.join(LLMS)})")
    return LLMS[name](cpu)
