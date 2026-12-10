import json
from unittest import TestCase
from unittest.mock import patch

from reachy_interview.llm import LocalLlm


class FeedbackTests(TestCase):
    def test_feedback_accepts_exact_excerpts_and_keeps_the_end_of_long_answers(self):
        llm = LocalLlm()
        findings = {
            "strength": {"turn": 1, "quote": "오류율을 측정했습니다", "comment": "기준이 구체적입니다."},
            "improvement": {"turn": 2, "quote": "이 방식으로 비교했습니다", "comment": "비교 조건을 덧붙여 보세요."},
        }
        with patch.object(llm, "complete", return_value=findings) as complete:
            result = llm.feedback([("기준은?", "오류율을 측정했습니다."),
                                   ("어떻게 비교했나요?", "앞부분 " * 110 + "이 방식으로 비교했습니다.")])
        self.assertEqual(result[1], (2, "이 방식으로 비교했습니다", "비교 조건을 덧붙여 보세요."))
        payload = json.loads(complete.call_args.args[0][-1]["content"])
        self.assertEqual([len(excerpt) for excerpt in payload[1]["excerpts"]], [280, 120])

    def test_feedback_rejects_a_quote_from_a_different_turn(self):
        llm = LocalLlm()
        findings = {"strength": {"turn": 2, "quote": "GPU로 검증했습니다", "comment": "환경을 설명했습니다."}}
        with patch.object(llm, "complete", return_value=findings), self.assertRaises(ValueError):
            llm.feedback([("환경은?", "GPU로 검증했습니다."), ("결과는?", "지연을 줄였습니다.")])
