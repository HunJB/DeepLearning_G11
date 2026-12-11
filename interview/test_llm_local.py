"""llm_local.py(음성 모듈 로컬 Qwen 연결) 시험. llama.cpp 서버·검색 모델 없이 가짜 LocalLlm·Search로 돈다."""
import json
import sys
import types

import pytest

from interview.llm import SafeLLM, create_llm
from interview.llm_local import FEEDBACK_SCHEMA, QUESTION_SCHEMA, QUESTION_TOPICS, REACT_SCHEMA, QwenLLM
from interview.voice import Recording

QUESTIONS = ["경험을 말해 주세요.", "지원 동기는요?", "협업은요?"]


class FakeLocalLlm:
    """음성 모듈 LocalLlm과 같은 메서드. 부른 내용을 남긴다."""

    def __init__(self, react=None, feedback=None, replies=()):
        self.react = react or {"emotion": "흥미", "intent": "answer"}
        self.findings = feedback
        self.replies = list(replies)  # 서버가 돌려줄 원문(JSON이 아닌 답 시험용). 다 쓰면 complete()의 결과를 쓴다
        self.calls, self.bodies, self.closed, self.started = [], [], False, False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True

    def question(self, previous, answer, passages, history=()):
        self.calls.append(("question", previous, answer, list(passages), list(history)))
        return f"질문{len([c for c in self.calls if c[0] == 'question'])}?"

    def complete(self, messages, schema, max_tokens):
        self.calls.append(("complete", messages, schema))
        if schema is REACT_SCHEMA:
            return self.react
        if schema is QUESTION_SCHEMA:
            return {"question": QUESTIONS[len(question_requests(self)) - 1]}
        if schema is FEEDBACK_SCHEMA:
            if self.findings is None:
                raise TimeoutError("서버가 답하지 않음")
            return finding_reply(self.findings)
        return {"answer": "공고에는 나와 있지 않아 확인이 어렵습니다."}

    def request(self, suffix, body=None, timeout=3):
        """llama.cpp 서버의 chat completions 응답 모양으로 돌려준다."""
        self.bodies.append(body)
        if self.replies:
            content = self.replies.pop(0)
        else:
            content = json.dumps(self.complete(body["messages"], body["response_format"]["schema"], body["max_tokens"]),
                                 ensure_ascii=False)
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


class FakeSearch:
    def __init__(self):
        self.queries = []

    def retrieve(self, documents, query):
        self.queries.append((documents, query))
        return [f"[D001] {query}"]


def make(**kw):
    llm, search = FakeLocalLlm(**kw), FakeSearch()
    return QwenLLM(llm=llm, search=search, log=lambda m: None), llm, search


def context(history=()):
    return {"persona": "interviewer", "resume": "자소서", "job": "공고", "questions": QUESTIONS,
            "history": list(history)}


def test_check_starts_server_and_close_stops_it():
    q, llm, search = make()
    assert q.check() is None and llm.started and search.queries  # 검색 모델도 미리 불러 둔다
    SafeLLM(q).close()
    assert llm.closed


def finding_reply(findings):
    """[(답변 번호, 발췌문, 설명)] 잘한 점·보완할 점을 피드백 스키마 모양으로."""
    return {key: {"turn": n, "quote": quote, "comment": comment}
            for key, (n, quote, comment) in zip(("strength", "improvement"), findings)}


def question_requests(llm):
    """질문 생성 요청마다 Qwen에게 넘긴 자료(JSON)."""
    return [json.loads(b["messages"][1]["content"]) for b in llm.bodies
            if b["response_format"]["schema"] is QUESTION_SCHEMA]


def test_generate_questions_tells_qwen_the_topic():
    q, llm, search = make()
    assert q.generate_questions("자소서", "공고", 3) == QUESTIONS
    topics = [t for t, _ in QUESTION_TOPICS]
    sent = question_requests(llm)
    assert [d["topic"] for d in sent] == topics  # 주제가 검색뿐 아니라 프롬프트에도 들어간다
    assert [d["asked"] for d in sent] == [[], QUESTIONS[:1], QUESTIONS[:2]]  # 이미 만든 질문을 넘긴다
    assert search.queries == [("자소서\n공고", t) for t in topics]


# 4차 시연에서 같은 주제로 겹친 질문들
SEEN = "사용자 경험 설계 경험에서 가장 성공적인 사례는 무엇이었고, 그 과정에서 AI와의 상호작용을 어떻게 고려했나요?"
TWIN = "경험 설계에서 AI를 활용한 사례 중, 가장 성공적인 프로젝트는 무엇이었고, 그 과정에서 어떤 문제를 해결했나요?"


def test_similar_question_is_made_again_then_replaced():
    q, llm, _ = make(replies=[json.dumps({"question": t}, ensure_ascii=False) for t in
                              [SEEN, TWIN, "이 직무에 지원하게 된 계기는 무엇인가요?", SEEN, TWIN]])
    logs = []
    q.log = logs.append
    assert q.generate_questions("자소서", "공고", 3) == [SEEN, "이 직무에 지원하게 된 계기는 무엇인가요?",
                                                        QUESTION_TOPICS[2][1]]
    sent = question_requests(llm)
    assert len(sent) == 5 and "too_similar" not in sent[1] and sent[2]["too_similar"] == SEEN
    assert sent[4]["too_similar"] == SEEN and len(logs) == 1


def test_different_questions_are_kept():
    q, llm, _ = make(replies=[json.dumps({"question": t}, ensure_ascii=False) for t in
                              [SEEN, "팀 프로젝트에서 의견이 갈렸을 때 어떻게 결정하셨나요?", "", ""]])
    assert q.generate_questions("자소서", "공고", 3) == [  # 빈 질문은 한 번 더 받고, 또 비면 그 주제의 기본 질문
        SEEN, "팀 프로젝트에서 의견이 갈렸을 때 어떻게 결정하셨나요?", QUESTION_TOPICS[2][1]]


def test_analyze_main_answer_makes_follow_up_from_recent_history():
    q, llm, search = make()
    hist = [{"question": "Q0", "transcript": "가" * 400, "kind": "main"}]
    a = q.analyze_answer(QUESTIONS[0], Recording(10.0, transcript="음 지연을 30% 줄였습니다"), context(hist))
    assert a["emotion"] == "흥미" and a["intent"] == "answer" and a["follow_up"] == "질문1?"
    assert a["filler_count"] == 1 and a["fillers"] == ["음"]
    _, previous, answer, passages, history = llm.calls[-1]
    assert (previous, answer) == (QUESTIONS[0], "음 지연을 30% 줄였습니다")
    assert history == [("ai", "Q0"), ("human", "가" * 350)]                # 이전 답변은 350자까지
    assert search.queries[-1] == ("자소서\n공고", f"{QUESTIONS[0]} 음 지연을 30% 줄였습니다")


def test_analyze_skips_follow_up_when_not_needed():
    q, llm, _ = make()
    q.analyze_answer("꼬리질문?", Recording(10.0, transcript="네 그렇습니다"), context())   # 꼬리질문의 답
    q, llm2, _ = make(react={"emotion": "중립", "intent": "repeat"})
    a = q.analyze_answer(QUESTIONS[0], Recording(10.0, transcript="다시 말씀해 주세요"), context())
    assert a["intent"] == "repeat" and a["follow_up"] == ""
    assert not [c for c in llm.calls + llm2.calls if c[0] == "question"]
    q, llm3, _ = make()
    a = q.analyze_answer(QUESTIONS[0], Recording(1.0, transcript=None), context())     # 받아쓴 말이 없다
    assert a["transcript"] == "" and llm3.calls == []


def test_safe_llm_falls_back_on_bad_label():
    q, _, _ = make(react={"emotion": "분노", "intent": "answer"})
    a = SafeLLM(q).analyze_answer("꼬리질문?", Recording(10.0, transcript="네 그렇습니다"), context())
    assert a["emotion"] == "중립" and not a["failed"]


def test_outfit_check_is_skipped():
    logs = []
    q, _, _ = make()
    assert SafeLLM(q, log=logs.append).check_outfit(b"jpeg") is None  # 불려도 실패로 알린다(통합 흐름은 sees_images를 보고 먼저 건너뛴다)
    assert "사진을 볼 수 없어" in logs[0]


def report(front=0.9, posture=0.0, fillers=(0, 2)):
    answers = [{"index": i + 1, "kind": "main", "question": f"Q{i + 1}", "transcript": f"답변 {i + 1}",
                "duration_s": 30.0, "filler_count": f, "fillers": [], "syllables_per_min": 300.0, "tone_notes": "",
                "front_ratio": front, "off_screen_s": 0.0, "posture_off_seconds": posture / 2}
               for i, f in enumerate(fillers)]
    return {"answers": answers, "vision_text": "",
            "vision": {"front_ratio": front, "off_screen_s": 0.0, "posture_off_seconds": posture, "posture_enabled": True},
            "outfit": None}


def test_feedback_combines_content_and_measured_items():
    q, llm, _ = make(feedback=[(1, "답변 1", "구체적이에요."), (2, "답변 2", "예를 더해 보세요.")])
    r = SafeLLM(q).feedback(report(front=0.5, posture=20.0))
    texts = [i["text"] for i in r["items"]]
    assert [i["tone"] for i in r["items"]] == ["praise", "concern", "concern", "concern", "concern"]
    assert texts[:2] == ["잘한 점은 1번 답변이에요. 구체적이에요.", "보완할 점은 2번 답변이에요. 예를 더해 보세요."]
    assert "군말이 2번" in texts[2] and "50%" in texts[3] and "20초" in texts[4]
    sent = json.loads(llm.bodies[0]["messages"][1]["content"])
    assert [(t["turn"], t["question"], t["excerpts"]) for t in sent] == [(1, "Q1", ["답변 1"]), (2, "Q2", ["답변 2"])]
    assert llm.bodies[0]["max_tokens"] == 768  # 한국어 발췌문·설명 둘이 384토큰을 넘어 JSON이 잘렸다(5차 시연)
    assert "분당 약 300음절" in r["report"]
    assert "(근거) 잘한 점: 1번 답변의 ‘답변 1’" in r["report"]  # 발췌문은 읽지 않고 리포트에만 남긴다
    assert "(근거) 보완할 점: 2번 답변의 ‘답변 2’" in r["report"]


def test_feedback_quote_without_fillers_is_accepted():
    """4차 시연: 받아쓰기에 군말이 있고 Qwen은 군말을 빼고 인용해 발췌문 확인에서 피드백 전체가 버려졌다."""
    quote = "저는 프로젝트에서 데이터를 정리하는 일을 맡았습니다"
    q, llm, _ = make(feedback=[(1, quote, "역할이 분명해요."), (1, quote, "결과를 더해 보세요.")])
    rep = report(fillers=(4,))
    rep["answers"][0]["transcript"] = "음, 저는 어, 그 프로젝트에서 음… 데이터를 어, 정리하는 일을 맡았습니다."
    r = SafeLLM(q).feedback(rep)
    assert r["items"][0]["text"] == "잘한 점은 1번 답변이에요. 역할이 분명해요."
    assert json.loads(llm.bodies[0]["messages"][1]["content"])[0]["excerpts"] == [quote + "."]  # 군말을 빼고 넘긴다
    assert f"(근거) 잘한 점: 1번 답변의 ‘{quote}’" in r["report"]


def test_feedback_quote_ignores_spacing_and_punctuation():
    q, _, _ = make(feedback=[(1, "지연을30% 줄였습니다", "수치가 분명해요."), (2, "협업 과정", "예를 더해 보세요.")])
    rep = report()
    rep["answers"][0]["transcript"] = "그래서 지연을 30%, 줄였습니다."
    r = SafeLLM(q).feedback(rep)
    assert "(근거) 잘한 점: 1번 답변의 ‘지연을30% 줄였습니다’" in r["report"]


def test_feedback_keeps_comment_when_quote_is_not_found():
    """발췌문을 답변에서 못 찾으면 근거 줄만 빼고 설명은 말한다(발췌문은 원래 소리로 읽지 않는다)."""
    logs = []
    q, _, _ = make(feedback=[(1, "없는 구절", "구체적이에요."), (2, "답변 2", "예를 더해 보세요.")])
    q.log = logs.append
    r = SafeLLM(q).feedback(report())
    assert [i["text"] for i in r["items"][:2]] == ["잘한 점은 1번 답변이에요. 구체적이에요.",
                                                   "보완할 점은 2번 답변이에요. 예를 더해 보세요."]
    assert "(근거) 잘한 점" not in r["report"] and "(근거) 보완할 점: 2번 답변의 ‘답변 2’" in r["report"]
    assert "근거 줄만 뺍니다: 없는 구절" in logs[0]


def test_feedback_with_wrong_turn_is_dropped():
    q, _, _ = make(feedback=[(5, "답변 1", "구체적이에요."), (2, "답변 2", "예를 더해 보세요.")])
    texts = [i["text"] for i in SafeLLM(q).feedback(report(fillers=(0, 0)))["items"]]
    assert not any("번 답변이에요" in t for t in texts)


def test_cut_off_feedback_is_asked_again():
    """5차 시연: 피드백 JSON이 출력 한도에서 잘렸다. 한도를 늘리고 발췌문 길이를 묶고, 잘리면 한 번 더 받는다."""
    good = json.dumps(finding_reply([(1, "답변 1", "구체적이에요."), (2, "답변 2", "예를 더해 보세요.")]),
                      ensure_ascii=False)
    q, llm, _ = make(replies=['{"strength": {"turn": 1, "quote": "답변', good])
    r = SafeLLM(q).feedback(report())
    assert r["items"][0]["text"] == "잘한 점은 1번 답변이에요. 구체적이에요."
    assert [b["temperature"] for b in llm.bodies] == [0, 0.3]
    assert FEEDBACK_SCHEMA["properties"]["strength"]["properties"]["quote"]["maxLength"] == 40


def test_feedback_does_not_praise_and_criticize_the_same_quote():
    quote = "91%의 정확도를 달성했습니다"
    q, _, _ = make(feedback=[(2, quote, "지표가 구체적이에요."), (2, quote, "사용자 경험과 이어 보세요.")])
    rep = report(fillers=(0, 0))
    rep["answers"][1]["transcript"] = f"모델을 바꿔 {quote}."
    texts = [i["text"] for i in SafeLLM(q).feedback(rep)["items"]]
    assert texts[:2] == ["잘한 점은 2번 답변이에요. 지표가 구체적이에요.",
                         "다만 같은 답변에서 보완하면 좋을 점도 있어요. 사용자 경험과 이어 보세요."]
    assert not any(quote in t for t in texts)


def test_feedback_without_content_still_gives_measured_items():
    q, _, _ = make(feedback=None)                      # 내용 피드백 요청 실패
    r = SafeLLM(q).feedback(report(fillers=(0, 0)))
    assert [i["text"] for i in r["items"]] == ["답변하는 동안 정면을 본 비율은 90%였어요. 시선 처리가 안정적이었어요.",
                                               "자세는 끝까지 바르게 유지하셨어요."]
    rep = report(fillers=(0, 0))
    rep["vision"].update(front_ratio=None, posture_off_seconds=None)  # 측정값이 없으면 언급하지 않는다
    assert SafeLLM(q, log=lambda m: None).feedback(rep) is None       # 할 말이 없으면 통합 흐름이 대체 멘트를 한다


def test_candidate_answer():
    q, llm, search = make()
    assert q.answer_candidate(Recording(5.0, transcript="연봉은요?"), context()).startswith("공고에는")
    assert search.queries[-1] == ("자소서\n공고", "연봉은요?")


def test_non_json_reply_is_logged_and_retried_warmer():
    """온도 0에서 같은 요청은 같은 답을 내므로, 다시 받을 때는 온도를 올린다. 받은 글은 원인 확인용으로 로그에 남긴다."""
    logs = []
    llm = FakeLocalLlm(replies=[""])
    q = QwenLLM(llm=llm, search=FakeSearch(), log=logs.append)
    assert q.answer_candidate(Recording(5.0, transcript="연봉은요?"), context()).startswith("공고에는")
    assert [b["temperature"] for b in llm.bodies] == [0, 0.3]
    assert "JSON이 아닌 응답(온도 0, 끝난 이유 stop): ''" in logs[0]


def test_last_question_fallback_fits_a_closing_remark():
    """마지막 질문에 포부를 말했는데 LLM이 실패하면, 질문을 전제한 대체 문구를 쓰지 않는다."""
    llm = FakeLocalLlm(replies=[""] * 8)  # 두 번 부르고, 부를 때마다 SafeLLM 재시도 1회·온도 재시도 1회
    safe = SafeLLM(QwenLLM(llm=llm, search=FakeSearch(), log=lambda m: None), log=lambda m: None)
    remark = safe.answer_candidate(Recording(5.0, transcript="뽑아주신다면 열심히 하겠습니다"), context())
    question = safe.answer_candidate(Recording(5.0, transcript="입사하면 어떤 일을 하게 되나요"), context())
    assert remark == "말씀 감사합니다. 좋은 결과 있으시길 바랍니다."
    assert question.startswith("좋은 질문 감사합니다")


def test_prompt_covers_closing_remarks():
    from interview.llm_local import CANDIDATE_SYSTEM
    assert "포부" in CANDIDATE_SYSTEM


def test_qwen_cannot_see_images():
    q, _, _ = make()
    assert SafeLLM(q).sees_images is False


def test_registered_as_qwen(monkeypatch):
    """create_llm("qwen", cpu=True)가 음성 모듈 LocalLlm(cpu=True)·Search로 QwenLLM을 만든다."""
    made = {}
    llm_mod, rag_mod = types.ModuleType("reachy_interview.llm"), types.ModuleType("reachy_interview.rag")

    def local_llm(cpu):
        made["cpu"] = cpu
        return FakeLocalLlm()
    llm_mod.LocalLlm = local_llm
    rag_mod.Search = FakeSearch
    monkeypatch.setitem(sys.modules, "reachy_interview.llm", llm_mod)
    monkeypatch.setitem(sys.modules, "reachy_interview.rag", rag_mod)
    q = create_llm("qwen", cpu=True)
    assert isinstance(q, QwenLLM) and made["cpu"] is True


def test_full_interview_with_qwen(tmp_path):
    """통합 흐름 전체를 QwenLLM(가짜 서버)으로 돌린다. 끝나면 LLM 서버를 끈다."""
    from interview.flow import Interview
    from interview.test_interview import FakeKeys, FakeMotion, FakeVision, FakeVoice

    q, llm, _ = make(feedback=[(1, "프로젝트", "좋아요."), (2, "프로젝트", "더 구체적으로.")])
    keys = FakeKeys(["프로젝트에서 지연을 줄였습니다"] * 9 + ["없습니다"])
    iv = Interview(SafeLLM(q, log=lambda m: None), FakeVoice(keys), FakeVision(), FakeMotion(), keys,
                   resume="자소서", job="공고", out_dir=tmp_path, log=lambda m: None)
    iv.run()
    assert iv.questions == QUESTIONS and iv.report_path is not None
    assert [a["kind"] for a in iv.answers] == ["main", "follow_up"] * 3
    assert "잘한 점: 1번 답변의 ‘프로젝트’" in iv.report_path.read_text(encoding="utf-8")
    assert llm.closed


HANJA = "사람과 AI가 상호작용할 때 가장 중요한 요소를 하나举해주시고, 실제 프로젝트에 어떻게 적용했는지 설명해 주세요."


def test_question_with_hanja_is_made_again():
    """5차 시연: 온도 0이라 첫 질문에 매번 같은 한자가 섞였다. 그 질문을 알려 한 번 다시 만들게 한다."""
    fixed = "사람과 AI가 상호작용할 때 가장 중요한 요소를 하나 예로 들어 설명해 주세요."
    q, llm, _ = make(replies=[json.dumps({"question": t}, ensure_ascii=False) for t in [HANJA, fixed] + QUESTIONS[1:]])
    assert q.generate_questions("자소서", "공고", 3) == [fixed] + QUESTIONS[1:]
    sent = question_requests(llm)
    assert "not_korean" not in sent[0] and sent[1]["not_korean"] == HANJA


def test_question_with_hanja_twice_becomes_the_topic_question():
    """그래도 한자가 섞이면 공통 기본 질문(자기소개)이 아니라 그 주제의 기본 질문을 쓴다."""
    q, _, _ = make(replies=[json.dumps({"question": t}, ensure_ascii=False) for t in [HANJA, HANJA] + QUESTIONS[1:]])
    assert SafeLLM(q).generate_questions("자소서", "공고", 3) == [QUESTION_TOPICS[0][1]] + QUESTIONS[1:]


OFF_TOPIC = "저는 주말마다 등산을 하는데 산 정상에서 먹는 김밥이 정말 맛있습니다."


def test_skip_without_skip_words_is_an_off_topic_answer():
    """5차 시연: 일부러 어긋난 답을 skip으로 분류해 의아 반응·꼬리질문이 빠졌다. 넘어가자는 말이 없으면 답변으로 본다."""
    logs = []
    q, _, _ = make(react={"emotion": "중립", "intent": "skip"})
    q.log = logs.append
    a = SafeLLM(q).analyze_answer(QUESTIONS[2], Recording(20.0, transcript=OFF_TOPIC), context())
    assert a["intent"] == "answer" and a["emotion"] == "의아" and a["follow_up"]
    assert "답변으로 봅니다" in logs[0]


def test_real_skip_and_repeat_are_kept():
    for intent, text in [("skip", "잘 모르겠습니다. 넘어갈게요."), ("repeat", "죄송한데 질문을 다시 말씀해 주시겠어요?")]:
        q, _, _ = make(react={"emotion": "중립", "intent": intent})
        a = SafeLLM(q).analyze_answer(QUESTIONS[0], Recording(5.0, transcript=text), context())
        assert a["intent"] == intent and a["emotion"] == "중립" and not a["follow_up"]


def test_repeat_without_asking_again_is_an_answer():
    q, _, _ = make(react={"emotion": "흥미", "intent": "repeat"})
    a = SafeLLM(q).analyze_answer(QUESTIONS[0], Recording(20.0, transcript="지연 시간을 10초에서 3초로 줄였습니다."),
                                  context())
    assert a["intent"] == "answer" and a["emotion"] == "흥미"
