"""통합 모듈 시험. 웹캠·마이크·로봇·LLM 없이 가짜 부품으로 면접 전체 흐름을 돌린다.
실행(레포 최상위에서): python -m pytest -q interview
"""
import _thread
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from interview import motion as motion_mod
from interview.flow import Interview, check_devices, speech_rate
from interview.image import CameraError, NullVision
from interview.keys import Keyboard, Quit
from interview.llm import DEFAULT_QUESTIONS, MockLLM, SafeLLM
from interview.motion import MotionPlayer, ReachyMotion
from interview.voice import ConsoleVoice, Recording

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = object()  # FakeKeys: Enter 없이 시간이 지난 경우


class FakeKeys:
    def __init__(self, lines):
        self.lines = list(lines)
        self.last_line = ""

    def wait(self, timeout=None):
        line = self.lines.pop(0) if self.lines else "q"
        if line is TIMEOUT:
            return None
        if line == "q":
            raise Quit
        self.last_line = line
        return line

    def clear(self):
        pass


class FakeVoice:
    def __init__(self, keys, durations=()):
        self.keys, self.durations = keys, list(durations)
        self.said, self.events, self.closed = [], [], False

    def check(self):
        return None

    def say(self, text):
        self.said.append(text)

    def start_recording(self, on_pause=None, on_long_silence=None):
        self.events.append("start")
        self.keys.last_line = ""

    def pause_recording(self):
        self.events.append("pause")

    def resume_recording(self):
        self.events.append("resume")

    def stop_recording(self):
        self.events.append("stop")
        return Recording(self.durations.pop(0) if self.durations else 10.0, transcript=self.keys.last_line)

    def close(self):
        self.closed = True


class FakeVision(NullVision):
    enabled = True

    def __init__(self, calibrations=None):
        super().__init__()
        self.calibrations = list(calibrations or [{"ok": True, "posture": True, "reason": None}])
        self.calls, self.stopped = [], False
        self.last_fps = 15.0

    def calibrate(self, allow_gaze_only=False):
        self.calls.append(("calibrate", allow_gaze_only))
        return self.calibrations.pop(0)

    def snapshot(self, quality=90):
        return b"\xff\xd8jpeg"

    def begin_answer(self, index):
        self.calls.append(("begin", index))
        super().begin_answer(index)

    def end_answer(self):
        m = super().end_answer()
        m.update(duration_s=10.0, front_ratio=0.8, off_screen_s=0.0, posture_off_seconds=2.0)
        return m

    def forget_answer(self, index):
        self.calls.append(("forget", index))
        super().forget_answer(index)

    def summary(self):
        s = super().summary()
        s.update(duration_s=10.0 * len(self.answers), front_ratio=0.8 if self.answers else None,
                 off_screen_s=0.0, posture_off_seconds=2.0 * len(self.answers), posture_enabled=True)
        return s

    def stop(self):
        self.stopped = True


class FakeMotion:
    def __init__(self):
        self.plays, self.closed = [], False

    def check(self):
        return None

    def play(self, motion_id, speed="normal", backchannel=False):
        self.plays.append((motion_id, speed, backchannel))

    def wait_idle(self, timeout=10.0):
        self.plays.append(("wait", None, None))

    def close(self):
        self.closed = True


def make(lines, llm=None, durations=(), calibrations=None, tmp_path=None):
    keys = FakeKeys(lines)
    logs = []
    voice, vision, motion = FakeVoice(keys, durations), FakeVision(calibrations), FakeMotion()
    iv = Interview(SafeLLM(llm or MockLLM(), log=logs.append), voice, vision, motion, keys,
                   resume="자소서", job="공고", out_dir=tmp_path or "unused", log=logs.append)
    return iv, voice, vision, motion, logs


FULL_RUN = [
    "프로젝트에서 실패를 겪었지만 팀과 함께 끝까지 해결했습니다",  # 1번 질문 → 공감
    "응답 속도를 30퍼센트 줄였습니다, 음 그렇게 했습니다",        # 꼬리질문 → 흥미
    "다시 말씀해 주시겠어요",                                     # 2번 질문 → 다시 읽기
    "회사의 비전에 공감해서 지원하게 되었습니다 정말로요",          # 2번 질문 답 → 중립
    "네 맞습니다",                                               # 꼬리질문 → 의아(짧음)
    "잘 모르겠습니다 넘어갈게요",                                 # 3번 질문 → 넘어가기(꼬리질문 없음)
    "연봉은 얼마인가요",                                         # 마지막 질문
]


def test_full_interview(tmp_path):
    iv, voice, vision, motion, logs = make(FULL_RUN, tmp_path=tmp_path)
    iv.run()
    said = voice.said
    assert said[0].startswith("면접을 준비") and said[-1].startswith("오늘 정말 수고")
    assert said.count(DEFAULT_QUESTIONS[1]) == 2                    # 다시 말해 달래서 한 번 더 읽었다
    assert said.count("그 경험에서 가장 크게 배운 점은 무엇인가요?") == 2  # 꼬리질문은 1·2번 질문에만
    assert "네, 다음 질문으로 넘어가겠습니다." in said
    i_end = said.index("수고하셨습니다. 면접은 여기까지입니다.")
    assert said.index("마지막으로 궁금한 점 있으세요?") < i_end < said.index("이제 코치로서 오늘 면접을 돌아볼게요.")
    assert not any("궁금한 점이 있으면" in t for t in said)          # 피드백 뒤에는 질문을 받지 않고 끝인사로 넘어간다

    assert [(a["index"], a["kind"]) for a in iv.answers] == [
        (1, "main"), (2, "follow_up"), (3, "main"), (4, "follow_up"), (5, "main")]
    assert [a["emotion"] for a in iv.answers][:2] == ["공감", "흥미"] and iv.answers[3]["emotion"] == "의아"
    assert iv.answers[4]["intent"] == "skip"
    # 시선·자세: 평가할 답변만 측정하고, 다시 말해 달라는 구간은 뺐다. 마지막 질문은 측정하지 않는다
    assert [c for c in vision.calls if c[0] != "calibrate"] == [
        ("begin", 1), ("begin", 2), ("begin", 3), ("forget", 3), ("begin", 3), ("begin", 4), ("begin", 5)]
    assert [a["index"] for a in vision.summary()["answers"]] == [1, 2, 3, 4, 5]

    plays = [(m, s) for m, s, _ in motion.plays]
    assert plays[:2] == [("think", "normal"), ("greet", "normal")]
    i = plays.index(("nod", "slow"))                                  # 공감 반응을 보여 준 뒤 다음 질문
    assert plays[i + 1] == ("wait", None) and ("praise", "normal") in plays  # 흥미 반응
    assert motion.closed and vision.stopped and voice.closed
    assert iv.persona == "coach" and iv.context()["persona"] == "coach"

    data = json.loads((iv.report_path.parent / "result.json").read_text(encoding="utf-8"))
    first = data["feedback_input"]["answers"][0]
    assert first["front_ratio"] == 0.8 and first["syllables_per_min"] is not None
    report = iv.report_path.read_text(encoding="utf-8")
    assert report.count("카메라 측정 결과(답변 5개") == 1 and report.startswith("(모의 리포트)")


def test_no_vision_skips_camera_steps(tmp_path):
    keys = FakeKeys(["답변입니다 충분히 길게"] * 6 + ["없습니다"])
    voice = FakeVoice(keys)
    iv = Interview(SafeLLM(MockLLM()), voice, NullVision(), FakeMotion(), keys, "자소서", out_dir=tmp_path,
                   log=lambda m: None)
    iv.run()
    assert not any("자세" in t or "복장" in t for t in voice.said)       # 캘리브레이션·복장 점검을 건너뛴다
    assert iv.feedback_input()["vision_text"] == ""
    assert "카메라 측정" not in iv.report_path.read_text(encoding="utf-8")


class BrokenLLM(MockLLM):
    def generate_questions(self, resume, job, n):
        raise TimeoutError("429")

    def analyze_answer(self, question, recording, context):
        raise TimeoutError("timeout")

    def check_outfit(self, jpeg):
        return {"ok": True}                    # comment 없음

    def answer_candidate(self, recording, context):
        return ""

    def feedback(self, report):
        raise ValueError("JSON 깨짐")


def test_llm_failures_use_fallbacks(tmp_path):
    iv, voice, vision, motion, logs = make(["답1 입니다", "답2 입니다", "답3 입니다", "질문 있어요"],
                                          llm=BrokenLLM(), tmp_path=tmp_path)
    iv.run()
    assert iv.questions == DEFAULT_QUESTIONS
    assert len(iv.answers) == 3 and all(a["emotion"] == "중립" and a["failed"] for a in iv.answers)
    assert iv.answers[0]["transcript"] == "답1 입니다"             # 받아쓰기는 음성 모듈 것을 쓴다
    assert "복장은 확인하지 못했습니다. 바로 면접을 시작하겠습니다." in voice.said
    assert "피드백을 만들지 못했어요. 측정한 값은 리포트로 남겨 둘게요." in voice.said
    assert voice.said[-1].startswith("오늘 정말 수고")              # 끝까지 진행했다
    assert iv.report_path.exists()
    assert any("질문 생성 실패" in m for m in logs)


def test_question_detection():
    from interview.llm import is_question, says_no_more
    for text in ("연봉은 얼마인가요", "입사하면 무슨 일을 하나요", "어떻게 고치면 될까요", "그 부분이 궁금합니다",
                 "몇 명입니까", "고치려면 뭘 해야 하죠?"):
        assert is_question(text), text
    for text in ("뽑아주신다면 열심히 하겠습니다", "좋아하니까 지원했습니다", "궁금한 점은 없습니다", ""):
        assert not is_question(text), text
    assert says_no_more("딱히 없어요") and says_no_more("") and not says_no_more("하나 더 있어요")


def test_outfit_check_is_skipped_quietly_when_llm_cannot_see(tmp_path):
    class Blind(MockLLM):
        sees_images = False

    iv, voice, vision, motion, logs = make(["q"], llm=Blind(), tmp_path=tmp_path)
    iv.check_outfit()
    assert voice.said == [] and any("복장 점검을 건너뜁니다" in m for m in logs)


def test_safe_llm_retries_once_and_validates():
    calls = []

    class Flaky(MockLLM):
        def generate_questions(self, resume, job, n):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError
            return ["질문 A", " ", "질문 B", "질문 C", "질문 D"]

        def analyze_answer(self, question, recording, context):
            return {"transcript": "", "filler_count": True, "fillers": "음", "emotion": "화남", "intent": "?"}

    llm = SafeLLM(Flaky(), log=lambda m: None)
    assert llm.generate_questions("", "", 3) == ["질문 A", "질문 B", "질문 C"] and len(calls) == 2
    a = llm.analyze_answer("q", Recording(5.0, transcript="원래 받아쓰기"), {})
    assert a["emotion"] == "중립" and a["intent"] == "answer" and a["filler_count"] is None
    assert a["fillers"] == [] and a["transcript"] == "원래 받아쓰기" and not a["failed"]


def test_short_answer_asks_once_more():
    iv, voice, vision, *_ = make(["네", "더 길게 말씀드리면 이렇습니다"], durations=[1.0, 10.0])
    a = iv.exchange("질문", "main")
    assert voice.said == ["질문", "조금 더 말씀해 주시겠어요?"]
    assert a["transcript"] == "더 길게 말씀드리면 이렇습니다" and ("forget", 1) in vision.calls


def test_answer_time_limit():
    iv, voice, *_ = make([TIMEOUT, TIMEOUT])
    iv.max_answer_s = iv.wrap_up_s = 0.0
    rec, metrics = iv.listen(1)
    assert voice.events == ["start", "pause", "resume", "stop"]   # 안내 멘트 동안 녹음을 멈췄다
    assert voice.said == ["답변 정리해 주시겠어요?"] and metrics["index"] == 1


def test_vision_problems_are_logged():
    iv, _, vision, _, logs = make(["답변입니다"] * 4)
    iv.listen(1)
    assert not any("분석 속도" in m for m in logs)
    vision.last_fps = 6.0
    iv.listen(2)
    assert any("분석 속도가 6.0 fps" in m for m in logs)
    vision.error = "CameraError: 웹캠 영상이 끊겼습니다."
    iv.listen(3)
    iv.listen(4)
    assert sum("카메라 분석이 멈췄습니다" in m for m in logs) == 1  # 한 번만 알린다


def test_quit_cleans_up():
    iv, voice, vision, motion, logs = make(["q"])
    iv.run()
    assert motion.closed and vision.stopped and voice.closed and iv.report_path is None
    assert any("종료 키" in m for m in logs)


def test_calibration_retry_and_skip():
    fail = {"ok": False, "posture": False, "reason": "head moved: hold still"}
    iv, voice, vision, motion, _ = make([], calibrations=[fail, {"ok": True, "posture": False, "reason": "x"}])
    iv.calibrate()
    assert vision.calls == [("calibrate", False), ("calibrate", True)]
    assert any(s.startswith("조금만 더 가만히") for s in voice.said) and ("nod", "normal", False) in motion.plays

    iv, voice, *_ = make([], calibrations=[fail, fail])
    iv.calibrate()
    assert voice.said[-1] == "자세 확인은 건너뛰고 진행하겠습니다."

    far = {"ok": False, "posture": False, "reason": "face not visible: face the laptop, within ~1 m"}
    iv, voice, vision, *_ = make([], calibrations=[far, fail])
    iv.calibrate()
    assert voice.said[1].startswith("얼굴이 화면에 잘 보이도록")  # 실패 이유에 맞춰 안내한다

    stopped = {"ok": False, "posture": False, "reason": "vision stopped: CameraError: 끊김"}
    iv, voice, vision, *_ = make([], calibrations=[stopped])
    iv.calibrate()
    assert vision.calls == [("calibrate", False)]  # 비전이 멈췄으면 재측정하지 않는다
    assert voice.said[-1] == "자세 확인은 건너뛰고 진행하겠습니다."


def test_backchannel_rate_limits():
    iv, _, _, motion, _ = make([])
    for _ in range(3):
        iv._on_pause()
        iv._on_long_silence()
    assert motion.plays == [("nod", "normal", True), ("antenna_wiggle", "normal", True)]


def test_speech_rate():
    assert speech_rate("안녕하세요 반갑습니다", 6.0) == 100.0   # 10음절 / 6초
    assert speech_rate("", 10.0) is None and speech_rate("네", 1.0) is None


def test_check_devices():
    class BadVision(NullVision):
        def start(self):
            raise CameraError("웹캠을 열 수 없습니다.")

    class BadMotion(FakeMotion):
        def check(self):
            return "데몬 없음"

    class BadLLM(MockLLM):
        def check(self):
            raise PermissionError("API 키")

    problems = check_devices(SafeLLM(BadLLM()), FakeVoice(FakeKeys([])), BadVision(), BadMotion())
    assert problems == ["카메라: 웹캠을 열 수 없습니다.", "로봇: 데몬 없음", "LLM: PermissionError: API 키"]


def test_check_devices_runs_checks_at_the_same_time():
    """네 점검이 서로 기다리지 않는다: 모두 동시에 들어와야 넘어가는 장벽을 통과한다."""
    barrier = threading.Barrier(4, timeout=2)

    class WaitVision(NullVision):
        def start(self):
            barrier.wait()

    class WaitMotion(FakeMotion):
        def check(self):
            barrier.wait()
            return None

    class WaitLLM(MockLLM):
        def check(self):
            barrier.wait()
            return None

    voice = FakeVoice(FakeKeys([]))
    voice.check = lambda: (barrier.wait(), None)[1]
    assert check_devices(SafeLLM(WaitLLM()), voice, WaitVision(), WaitMotion()) == []


def test_check_devices_opens_camera_on_calling_thread():
    """macOS OpenCV는 카메라 권한을 메인 스레드에서만 물을 수 있다. 카메라는 점검을 부른 스레드에서 연다."""
    opened_on = []

    class ThreadVision(NullVision):
        def start(self):
            opened_on.append(threading.current_thread())

    assert check_devices(SafeLLM(MockLLM()), FakeVoice(FakeKeys([])), ThreadVision(), FakeMotion()) == []
    assert opened_on == [threading.current_thread()]


def ctrl_c_after(seconds):
    """seconds초 뒤 메인 스레드에 Ctrl+C(KeyboardInterrupt)를 보낸다. 끝나면 cancel()."""
    timer = threading.Timer(seconds, _thread.interrupt_main)
    timer.start()
    return timer


def test_ctrl_c_during_startup_stops_at_once_and_closes_llm(monkeypatch, tmp_path):
    """장치 점검 중(로컬 LLM 서버 준비 중) Ctrl+C: 남은 점검을 기다리지 않고 끝나며, 켜 둔 LLM 서버를 끈다."""
    import main
    closed = threading.Event()

    class SlowLLM(MockLLM):
        def check(self):
            closed.wait(30)          # LocalLlm.start처럼 서버가 준비되거나 닫힐 때까지 기다린다

        def close(self):
            closed.set()

    monkeypatch.setitem(main.LLMS, "slow", lambda cpu=False: SlowLLM())
    resume = tmp_path / "resume.txt"
    resume.write_text("자기소개서 " * 30, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["main.py", "--resume", str(resume), "--no-vision", "--llm", "slow"])
    monkeypatch.setattr(main, "Keyboard", lambda: FakeKeys([]))
    t0, timer = time.monotonic(), ctrl_c_after(0.3)
    try:
        with pytest.raises(KeyboardInterrupt):
            main.main()
    finally:
        timer.cancel()
    assert time.monotonic() - t0 < 5 and closed.is_set()


def test_ctrl_c_while_preparing_does_not_wait_for_questions(tmp_path):
    """준비 멘트 중 Ctrl+C: 질문 생성이 끝나기를 기다리지 않고 정리한다(LLM을 꺼서 생성도 멈춘다)."""
    closed = threading.Event()

    class SlowQuestions(MockLLM):
        def generate_questions(self, resume, job, n):
            closed.wait(30)
            return DEFAULT_QUESTIONS[:n]

        def close(self):
            closed.set()

    iv, voice, vision, motion, _ = make([], llm=SlowQuestions(), tmp_path=tmp_path)
    t0, timer = time.monotonic(), ctrl_c_after(0.3)
    try:
        with pytest.raises(KeyboardInterrupt):
            iv.run()
    finally:
        timer.cancel()
    assert time.monotonic() - t0 < 5 and closed.is_set() and motion.closed and voice.closed


# --- 모션 연동 ---

class SlowBackend:
    def __init__(self):
        self.played, self.rested, self.release = [], False, threading.Event()

    def check(self):
        return None

    def play(self, motion_id, speed="normal"):
        self.played.append(motion_id)
        if motion_id == "think":
            self.release.wait(2)
        if motion_id == "concern":
            raise ConnectionError("데몬 끊김")

    def rest(self):
        self.rested = True

    def close(self):
        pass


def test_motion_player_priority_and_failures():
    backend, logs = SlowBackend(), []
    player = MotionPlayer(backend, log=logs.append)
    player.play("think")
    time.sleep(0.1)                                 # think 재생 중
    player.play("nod", backchannel=True)            # 재생 중이라 버린다
    player.play("attention")                        # 이벤트는 차례대로 대기
    player.play("nod", backchannel=True)            # 대기 중인 것이 있어 버린다
    player.play("praise")
    backend.release.set()
    player.wait_idle()
    player.play("concern")                          # 실패해도 예외가 밖으로 나오지 않는다
    player.wait_idle()
    assert backend.played == ["think", "attention", "praise", "concern"]

    backend.release.clear()
    player.play("think")
    time.sleep(0.1)
    for m in ("greet", "attention", "nod", "praise"):  # 대기는 3개까지, 넘치면 가장 오래된 것을 버린다
        player.play(m)
    backend.release.set()
    player.wait_idle()
    player.close()
    assert backend.played[4:] == ["think", "attention", "nod", "praise"]
    assert any("concern 실패" in m for m in logs) and backend.rested
    with pytest.raises(ValueError):
        player.play("dance")


def test_reachy_motion_payload(monkeypatch):
    sent = []
    m = ReachyMotion("http://127.0.0.1:8000/")
    monkeypatch.setattr(m, "_request", lambda path, payload=None, timeout=1.0:
                        sent.append((path, payload)) or {"state": "running"})
    monkeypatch.setattr(motion_mod.time, "sleep", lambda s: None)
    assert m.check() is None and m.api == "http://127.0.0.1:8000/api/"
    m.play("nod", "slow")
    gotos = [p for path, p in sent if path == "move/goto"]
    assert len(gotos) == 3 and gotos[0]["duration"] == pytest.approx(0.5)
    assert gotos[0]["head_pose"]["pitch"] == pytest.approx(0.2094, abs=1e-3)   # 12도 → 라디안


# --- 입력과 콘솔 음성 ---

def test_keyboard():
    keys = Keyboard(io.StringIO("첫 답변\nq\n"))
    assert keys.wait(1) == "첫 답변" and keys.last_line == "첫 답변"
    with pytest.raises(Quit):
        keys.wait(1)

    keys = Keyboard(io.StringIO(""))                # 입력이 닫히면 종료
    with pytest.raises(Quit):
        keys.wait(1)

    class Never:
        def __iter__(self):
            time.sleep(5)
            return iter(())

    assert Keyboard(Never()).wait(0.05) is None       # 시간이 지나면 None

    def typed_then_open():                            # 두 줄을 미리 치고 입력은 열려 있다
        yield "미리 친 줄\n"
        yield "또 친 줄\n"
        time.sleep(5)

    keys = Keyboard(typed_then_open())
    time.sleep(0.05)
    keys.clear()                                      # 로봇이 말하는 동안 친 입력은 버린다
    assert keys.wait(0.05) is None


def test_goodbye_motion_is_played_before_closing(tmp_path):
    """끝인사 모션(greet)은 정리(motion.close)가 버리지 않고 끝까지 재생한다. 말하기가 바로 끝나는 콘솔 음성에서도."""
    class Backend:
        def __init__(self):
            self.played = []

        def check(self):
            return None

        def play(self, motion_id, speed):
            time.sleep(0.02)
            self.played.append(motion_id)

        def rest(self):
            pass

        def close(self):
            pass

    backend = Backend()
    keys = FakeKeys(FULL_RUN)
    iv = Interview(SafeLLM(MockLLM(), log=lambda m: None), FakeVoice(keys), FakeVision(), MotionPlayer(backend), keys,
                   resume="자소서", job="공고", out_dir=tmp_path, log=lambda m: None)
    iv.run()
    assert backend.played[0] == "think" and backend.played[-1] == "greet"


def test_console_voice(capsys):
    keys = FakeKeys(["타자로 친 답변"])
    voice = ConsoleVoice(keys)
    voice.say("질문입니다")
    voice.start_recording()
    keys.wait()
    rec = voice.stop_recording()
    assert rec.transcript == "타자로 친 답변" and rec.audio is None
    assert "[로봇] 질문입니다" in capsys.readouterr().out


def test_main_starts_and_quits(tmp_path):
    resume = tmp_path / "resume.txt"
    resume.write_text("저는 음성 인식 프로젝트에서 데이터 수집과 모델 평가를 맡았습니다. " * 5, encoding="utf-8")
    r = subprocess.run([sys.executable, "main.py", "--resume", str(resume), "--no-vision", "--out", str(tmp_path)],
                       cwd=ROOT, input="q\n", capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "[로봇] 면접을 준비하고 있습니다" in r.stdout and "종료 키" in r.stdout

    short = tmp_path / "short.txt"
    short.write_text("짧음", encoding="utf-8")
    r = subprocess.run([sys.executable, "main.py", "--resume", str(short), "--no-vision"],
                       cwd=ROOT, input="", capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "자소서가 너무 짧습니다" in r.stderr


def test_foreign_characters_are_not_read_aloud(tmp_path):
    """Qwen이 한국어 문장에 한자를 섞으면(맥북 시험의 "사례를 하나举해") 그 문장을 읽지 않고 대체 문장을 쓴다."""
    from interview.llm import FALLBACK_FOLLOW_UP

    class MixesHanzi(MockLLM):
        def generate_questions(self, resume, job, n):
            return ["첫 질문입니다?", "사례를 하나举해 주실 수 있나요?", "세 번째 질문입니다?"]

        def analyze_answer(self, question, recording, context):
            return {**super().analyze_answer(question, recording, context), "follow_up": "구체적인 사례를 하나举해 주세요?"}

        def answer_candidate(self, recording, context):
            return "업무는 서비스 개선입니다。私は"

    logs = []
    safe = SafeLLM(MixesHanzi(), log=logs.append)
    assert safe.generate_questions("자소서", "공고", 3) == ["첫 질문입니다?", DEFAULT_QUESTIONS[1], "세 번째 질문입니다?"]
    assert safe.analyze_answer("Q", Recording(5.0, transcript="프로젝트를 했습니다"), {})["follow_up"] == FALLBACK_FOLLOW_UP
    assert safe.answer_candidate(Recording(5.0, transcript="어떤 일을 하나요"), {}).startswith("좋은 질문 감사합니다")
    assert any("한국어가 아닌 글자" in m and "举" in m for m in logs)
    normal = SafeLLM(MockLLM()).analyze_answer("Q", Recording(5.0, transcript="프로젝트를 했습니다"), {})
    assert normal["follow_up"] == "그 경험에서 가장 크게 배운 점은 무엇인가요?"  # 한국어 꼬리질문은 그대로 둔다
