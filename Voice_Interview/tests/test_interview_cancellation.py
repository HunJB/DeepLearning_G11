from queue import SimpleQueue
from threading import Event, Lock
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from reachy_interview import interview_demo


class InterviewCancellationTests(TestCase):
    def setUp(self):
        demo = self.demo = interview_demo.Demo.__new__(interview_demo.Demo)
        for name in ("root", "box", "docs", "engine", "motion", "info", "output",
                     "session_button", "start_button", "model_picker", "ask_button", "play_button",
                     "show", "llm", "search"):
            setattr(demo, name, Mock())
        demo.device = {"state": "readonly"}
        demo.box.get.return_value = "음성 인식을 맡았습니다."
        demo.docs.get.return_value = "채용공고"
        demo.engine.get.return_value = "Windows 한국어"
        demo.llm.process.poll.return_value = None
        demo.search.retrieve.return_value = []
        demo.question = interview_demo.FIRST_QUESTION
        demo.history = []
        demo.answers = []
        demo.devices = {"mic": 0}
        demo.model = object()
        demo.stream = None
        demo.auto_interview = True
        demo.answer_ended_at = None
        demo.stt_finished_at = None
        demo.busy = False
        demo.turn = None
        demo.turn_lock = Lock()
        demo.discard_recording = False
        demo.advance_callback = None
        demo.events = SimpleQueue()

    def test_ending_during_generation_skips_synthesis(self):
        def answer_after_stop(*args):
            self.demo.end_interview()
            return "이미 종료된 질문"

        self.demo.llm.question.side_effect = answer_after_stop
        with patch.object(interview_demo, "Thread") as thread, patch.object(interview_demo, "synthesize") as synthesize:
            self.demo.run_turn(True)
            worker = thread.call_args.kwargs["target"]
            worker()

        synthesize.assert_not_called()
        self.assertTrue(self.demo.events.empty())
        self.assertFalse(self.demo.busy)

    def test_restart_ignores_events_from_previous_turn(self):
        with patch.object(interview_demo, "Thread"):
            self.demo.run_turn(True)
            old_turn = self.demo.turn
            self.demo.end_interview()
            self.demo.start_interview()

        self.assertTrue(old_turn.is_set())
        self.assertTrue(self.demo.auto_interview)
        self.assertTrue(self.demo.busy)
        self.demo.handle_custom_event("question", (old_turn, ("이전 질문", [])))
        self.demo.handle_custom_event("speaking", (old_turn, None))
        self.demo.handle_custom_event("turn_done", (old_turn, (True, "이전 턴 완료")))
        self.assertEqual(self.demo.question, interview_demo.FIRST_QUESTION)
        self.assertEqual(self.demo.completed_turns, 0)
        self.assertTrue(self.demo.busy)
        self.assertEqual(self.demo.motion.set.call_args.args, ("thinking",))

    def test_ending_cancels_pending_auto_advance(self):
        self.demo.root.after_idle.return_value = "advance"
        self.demo.handle_custom_event("done", "전사 완료")
        self.demo.end_interview()
        self.demo.root.after_cancel.assert_called_once_with("advance")

    def test_ending_suppresses_late_recording_text(self):
        self.demo.device["state"] = "disabled"
        self.demo.end_interview()
        self.assertTrue(self.demo.handle_custom_event("text", "이전 전사"))
        self.assertFalse(self.demo.handle_custom_event("done", "전사 완료"))
        self.assertFalse(self.demo.discard_recording)

    def test_recording_error_does_not_discard_next_interview_transcript(self):
        self.demo.device["state"] = "disabled"
        self.assertFalse(self.demo.handle_custom_event("error", "음성 인식 실패"))
        self.assertFalse(self.demo.auto_interview)
        self.assertFalse(self.demo.handle_custom_event("text", "새 면접 전사"))

    def test_cancelling_playback_aborts_the_output_stream(self):
        cancelled = Event()
        with (
            patch.object(interview_demo.wavfile, "read", return_value=(16000, np.zeros(32, dtype=np.int16))),
            patch.object(interview_demo.sd, "OutputStream") as output,
        ):
            stream = output.return_value.__enter__.return_value
            interview_demo.play_question("question.wav", cancelled, cancelled.set)
        stream.abort.assert_called_once_with()

    def test_timing_breakdown_includes_startup_and_excludes_playback_duration(self):
        self.demo.answer_ended_at = 10.0
        self.demo.stt_finished_at = 10.5
        self.demo.llm.process = None
        self.demo.llm.question.return_value = "어떻게 검증했나요?"

        def playback(path, turn, on_start):
            on_start()

        with (
            patch.object(interview_demo, "Thread") as thread,
            patch.object(interview_demo, "synthesize"),
            patch.object(interview_demo, "play_question", side_effect=playback),
            patch.object(interview_demo.time, "monotonic", side_effect=[11, 13, 13, 14, 14, 16, 16, 19, 20]),
        ):
            self.demo.run_turn(True)
            thread.call_args.kwargs["target"]()

        self.assertEqual(self.demo.events.get_nowait()[0], "question")
        self.assertEqual(self.demo.events.get_nowait()[0], "speaking")
        kind, (_, (success, detail)) = self.demo.events.get_nowait()
        self.assertEqual(kind, "turn_done")
        self.assertTrue(success)
        for measurement in ("STT 마무리 0.50초", "RAG 1.00초", "LLM 4.00초", "TTS 3.00초",
                            "답변 종료 → 출력 시작 10.00초"):
            self.assertIn(measurement, detail)

    def test_fifth_turn_generates_feedback_from_complete_answers(self):
        self.demo.completed_turns = 4
        self.demo.answers = [("이전 질문", "이전 답변")] * 4
        final_answer = "마지막 답변입니다. " * 40
        self.demo.box.get.return_value = final_answer
        self.demo.llm.feedback.return_value = ((1, "이전 답변", "잘한 점입니다."), (5, "마지막 답변", "더 설명해 보세요."))
        with patch.object(interview_demo, "Thread") as thread:
            self.demo.advance_interview()
            closing_turn = self.demo.turn
            self.demo.handle_custom_event("turn_done", (closing_turn, (True, "재생 완료")))
            thread.call_args.kwargs["target"]()

        self.demo.llm.feedback.assert_called_once()
        self.assertEqual(self.demo.llm.feedback.call_args.args[0][-1][1], final_answer.strip())
        self.assertEqual(len(self.demo.history[-1][1]), 350)
        self.assertTrue(self.demo.handle_custom_event(*self.demo.events.get_nowait()))
        self.assertFalse(self.demo.auto_interview)
        self.assertIn("5번 답변 ‘마지막 답변’", self.demo.output.set.call_args.args[0])

    def test_ending_during_feedback_ignores_late_result(self):
        self.demo.answers = [("질문", "답변")] * 5
        with patch.object(interview_demo, "Thread"):
            self.demo.run_feedback("재생 완료")
        old_turn = self.demo.turn
        self.demo.end_interview()
        self.assertTrue(self.demo.handle_custom_event("feedback_done", (old_turn, ("이전 피드백", "재생 완료"))))
        self.demo.output.set.assert_not_called()
