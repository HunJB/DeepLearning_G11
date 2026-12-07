"""면접 통합용 비전 모듈 (기획안 5절: Image → 통합)

통합 루프(음성·모션과 같은 Python 프로세스)가 부르는 API. 웹캠 읽기와 분석은 별도 스레드에서 돈다.
화면 창은 띄우지 않는다(macOS에서는 메인 스레드가 아닌 곳에서 창을 띄우면 멈춘다).

    vision = Vision()
    vision.start()                     # 장치 점검: 웹캠을 못 쓰면 CameraError(메시지를 화면에 그대로 보여 준다)
    r = vision.calibrate()             # 3·2·1 카운트다운이 끝난 뒤 부른다. 5초 측정, 끝날 때까지 기다린다
    if not r["ok"]:                    # "조금만 더 가만히 있어 주세요" 후 1회 재측정
        r = vision.calibrate(allow_gaze_only=True)  # 그래도 자세가 실패하면 자세 분석만 끄고 진행한다
    jpeg = vision.snapshot()           # 복장 점검용 사진 한 장(JPEG 바이트). 파일로 저장하지 않는다(F10)
    vision.begin_answer(1)             # 답변 녹음 시작과 함께
    a = vision.end_answer()            # Enter(답변 종료)와 함께 → 이 답변의 지표
    vision.forget_answer(1)            # 답변이 아니었으면(다시 말해 달라는 요청 등) 요약에서 뺀다
    s = vision.summary()               # 종합 피드백용 → 면접 전체 지표 + 답변별 목록
    text = export.interview_text(s)    # 위 요약을 피드백 프롬프트에 넣을 한국어 글로
    vision.stop()

지표(값이 없으면 None → 피드백 프롬프트에서 그 항목을 뺀다):
  front_ratio         : 얼굴이 보인 시간 중 정면(로봇)을 본 비율. 시선 기준이 없거나 얼굴이 한 번도 안 보였으면 None
  off_screen_s        : 얼굴이 안 보인 시간(화면 이탈). '정면 아님'과 따로 센다(기획안 P1). 시선 기준이 없으면 None
  posture_off_seconds : 구부정 또는 어깨 기울어짐이 3초 이상 이어진 시간의 합(겹친 시간은 한 번만).
                        자세 분석이 꺼졌거나 몸이 안 보였으면 None
  duration_s          : 측정한 시간
답변 사이(질문 읽기, 분석 대기)에는 분석하지 않는다. CPU를 음성·LLM에 양보하고, 지표에도 답변 중 값만 남긴다.
판정 자체(문턱, 1초 평활화, 3초 지속)는 gaze.py, posture.py, events.py를 그대로 쓴다.

직접 실행하면 콘솔에서 면접 흐름을 흉내 내 확인한다: python vision.py
"""
import json
import threading
import time

import cv2

from baseline import MAX_STD_DEG, RETRY_HEAD_STD_DEG, BaselineRecorder
from camera import DISTANCE_HINT, CameraError, open_camera
from export import interview_text
from face_tracker import FaceTracker, to_image
from gaze import GazeJudge
from pose_tracker import PoseTracker
from posture import PostureJudge

CALIB_S = 5.0          # 기준 자세 측정 시간(기획안: 카운트다운 후 5초)
CALIB_DROP_S = 1.0     # 그중 앞부분은 자세를 잡는 동작이라 버린다(기획안: 앞 1초)
CALIB_WAIT_S = 3.0     # 측정 시간보다 이만큼 더 기다려도 끝나지 않으면 실패(영상이 안 온다)
READ_FAIL_LIMIT = 30   # 프레임 읽기가 연달아 이만큼 실패하면 웹캠이 끊긴 것으로 본다


CALIB_HINTS = {  # 캘리브레이션 실패 이유(calibrate의 reason 앞부분) → 재측정 전에 로봇이 할 말
    "face not visible": "얼굴이 화면에 잘 보이도록 노트북 정면에 앉아 주세요.",
    "too far": "카메라에 조금 더 가까이 앉아 주세요.",
    "head moved": "조금만 더 가만히 있어 주세요.",
    "body moved": "조금만 더 가만히 있어 주세요.",
    "shoulders not visible": "어깨까지 보이도록 조금만 뒤로 앉아 주세요.",
    "shoulders tilted": "어깨를 펴고 바르게 앉아 주세요.",
}


def calibration_hint(reason):
    """calibrate 실패 이유 → 재측정 전에 사용자에게 할 안내(한국어). 비전이 멈춰 다시 해도 소용없으면 None."""
    if reason is None or reason.startswith("vision stopped"):
        return None
    return next((text for key, text in CALIB_HINTS.items() if reason.startswith(key)),
                "다시 한번 바르게 앉아서 화면 속 저를 봐 주세요.")


def union_s(intervals):
    """(시작, 지속) 구간들이 덮는 시간의 합. 겹친 부분은 한 번만 센다."""
    total, end = 0.0, None
    for s, d in sorted(intervals):
        if end is None or s >= end:
            total += d
            end = s + d
        elif s + d > end:
            total += s + d - end
            end = s + d
    return total


def rounded(d):
    """밖으로 내보낼 dict: 비율은 소수 셋째 자리, 초는 첫째 자리까지."""
    return {k: round(v, 3 if k.endswith("ratio") else 1) if isinstance(v, float) else v for k, v in d.items()}


class Answer:
    """답변 하나 동안의 시선·자세 판정."""

    def __init__(self, index, base, posture_on):
        self.index = index
        self.frames = 0               # 분석한 프레임 수(처리 속도 확인용)
        self.gaze = GazeJudge(base) if base is not None else None
        self.posture = PostureJudge(base) if posture_on else None
        self.t_first = self.t_last = None

    def update(self, face, pose, t):
        if self.t_first is None:
            self.t_first = t
        self.t_last = t
        self.frames += 1
        if self.gaze is not None:
            self.gaze.update(face, t)
        if self.posture is not None:
            self.posture.update(pose, t)

    def metrics(self):
        dur = 0.0 if self.t_first is None else self.t_last - self.t_first
        out = {"index": self.index, "duration_s": dur,
               "front_ratio": None, "off_screen_s": None, "posture_off_seconds": None}
        if self.gaze is not None and self.t_first is not None:
            out["front_ratio"] = self.gaze.summary()["robot_ratio"]
            out["off_screen_s"] = dur - self.gaze.visible_s
        if self.posture is not None and self.posture.visible_s > 0:
            eps = [e for ep in self.posture.episodes.values() for e in ep.all(self.t_last)]
            out["posture_off_seconds"] = union_s(eps)
        return out


class Vision:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.lock = threading.Lock()  # 분석 스레드와 통합 루프가 함께 쓰는 값을 지킨다
        self.base = None              # 시선(·자세) 기준. 등록 전에는 None → 지표도 None
        self.posture_on = False       # 자세 기준을 잡았는지
        self.recorder = None          # 측정 중인 기준 자세 등록
        self.cal_start = None
        self.cal_result = None        # 측정을 마친 등록(calibrate가 가져간다)
        self.cal_done = threading.Event()
        self.answer = None            # 진행 중인 답변
        self.answers = []             # 끝난 답변의 지표(반올림 전)
        self.last_fps = None          # 마지막 답변의 분석 속도(초당 프레임). 10보다 낮으면 판정이 둔해진다
        self.frame = None             # 최신 프레임(사진 한 장용)
        self.error = None             # 분석 스레드가 멈춘 이유
        self.running = False
        self.cap = self.thread = self.face_tracker = self.pose_tracker = None

    # --- 시작과 끝 ---

    def start(self):
        """웹캠과 분석 스레드를 켠다. 웹캠을 쓸 수 없으면 CameraError(장치 점검)."""
        self.cap, self.size = open_camera(self.camera_index)
        self.face_tracker, self.pose_tracker = FaceTracker(), PoseTracker()
        self.running = True
        self.thread = threading.Thread(target=self._run, name="vision", daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.cap is not None:
            self.cap.release()
        for tracker in (self.face_tracker, self.pose_tracker):
            if tracker is not None:
                tracker.close()

    def _run(self):
        t0, last_ms, fails = time.monotonic(), -1, 0
        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    fails += 1
                    if fails >= READ_FAIL_LIMIT:
                        raise CameraError("웹캠 영상이 끊겼습니다.")
                    continue
                fails = 0
                t = time.monotonic()
                with self.lock:
                    self.frame = frame
                    busy = self.recorder is not None or self.answer is not None
                if not busy:
                    continue  # 답변 사이에는 분석하지 않는다
                ms = max(int((t - t0) * 1000), last_ms + 1)  # MediaPipe VIDEO 모드는 시각이 계속 커져야 한다
                last_ms = ms
                image = to_image(frame)  # 얼굴·자세가 같은 입력을 나눠 쓴다
                face = self.face_tracker.detect(frame, ms, image)
                pose = self.pose_tracker.detect(frame, ms, image)
                with self.lock:
                    self.feed(face, pose, t)
        except Exception as exc:  # 비전이 멈춰도 면접은 계속한다(기획안 P0). 이후 지표는 None
            self.error = f"{type(exc).__name__}: {exc}"
            self.cal_done.set()   # 기다리는 calibrate를 깨운다

    def feed(self, face, pose, t):
        """프레임 하나의 분석 결과를 지금 단계(기준 측정 또는 답변)에 넣는다.
        분석 스레드가 lock을 잡고 부른다(시험에서는 직접 부른다)."""
        if self.recorder is not None:
            if self.cal_start is None:
                self.cal_start = t
            if t - self.cal_start >= CALIB_DROP_S and self.recorder.update(face, t, pose):
                self.cal_result, self.recorder = self.recorder, None
                self.cal_done.set()
        elif self.answer is not None:
            self.answer.update(face, pose, t)

    # --- 기준 자세(캘리브레이션) ---

    def calibrate(self, allow_gaze_only=False):
        """기준 자세를 CALIB_S초 측정한다(앞 CALIB_DROP_S초는 버린다). 끝날 때까지 기다린다.
        돌려주는 값 {"ok", "posture", "reason"}:
          ok      : 시선 기준을 잡았다. False면 이전 기준을 그대로 둔다(처음이면 지표가 None)
          posture : 자세 기준도 잡았다. False면 자세 분석을 끈다(posture_off_seconds = None)
          reason  : 실패했거나 자세를 끈 이유(영어, 로그·화면용). 성공이면 None
        allow_gaze_only=True(재측정)면 자세만 실패한 경우 시선만으로 진행한다(기획안 P1).
        재측정에서는 머리 흔들림 기준도 늦춘다(RETRY_HEAD_STD_DEG). 두 번 다 실패하면 면접 내내 시선 지표가 없어서다."""
        if self.error:
            return {"ok": False, "posture": False, "reason": f"vision stopped: {self.error}"}
        self.begin_calibration()
        self.cal_done.wait(CALIB_S + CALIB_WAIT_S)
        return self.finish_calibration(allow_gaze_only)

    def begin_calibration(self):
        with self.lock:
            self.answer = None
            self.recorder = BaselineRecorder(CALIB_S - CALIB_DROP_S, with_pose=True)
            self.cal_start = self.cal_result = None
            self.cal_done.clear()

    def finish_calibration(self, allow_gaze_only=False):
        with self.lock:
            rec, self.cal_result, self.recorder = self.cal_result, None, None
        if self.error:
            return {"ok": False, "posture": False, "reason": f"vision stopped: {self.error}"}
        if rec is None:
            return {"ok": False, "posture": False, "reason": "no camera frames"}
        head = RETRY_HEAD_STD_DEG if allow_gaze_only else MAX_STD_DEG  # 재측정은 마지막 기회라 조금 움직여도 받는다
        base, err = rec.result(max_head_std=head)
        if base is not None:
            self.base, self.posture_on = base, True
            return {"ok": True, "posture": True, "reason": None}
        if allow_gaze_only:
            gaze_base, _ = rec.result(with_pose=False, max_head_std=head)
            if gaze_base is not None:
                self.base, self.posture_on = gaze_base, False
                return {"ok": True, "posture": False, "reason": err}
        return {"ok": False, "posture": False, "reason": err}

    # --- 답변 ---

    def begin_answer(self, index):
        """답변 측정을 시작한다. index: 답변 번호(꼬리질문 답변도 각각 하나). 진행 중인 답변은 버린다."""
        with self.lock:
            self.answer = Answer(index, self.base, self.posture_on)

    def end_answer(self):
        """답변 측정을 끝내고 그 답변의 지표를 돌려준다. 진행 중인 답변이 없으면 None."""
        with self.lock:
            ans, self.answer = self.answer, None
        if ans is None:
            return None
        m = ans.metrics()
        self.last_fps = ans.frames / m["duration_s"] if m["duration_s"] > 0 else None
        if self.error:  # 중간에 끊긴 값은 믿지 않는다
            m.update(front_ratio=None, off_screen_s=None, posture_off_seconds=None)
        self.answers.append(m)
        return rounded(m)

    def forget_answer(self, index):
        """끝난 답변 하나를 요약에서 뺀다. 답변이 아니었던 구간(예: "다시 말씀해 주시겠어요?")에 쓴다.
        같은 번호로 다시 측정하면 답변 번호가 실제 답변 순서와 맞는다."""
        self.answers = [a for a in self.answers if a["index"] != index]

    def summary(self):
        """면접 전체 지표(답변들을 합친 값)와 답변별 목록. 종합 피드백·자유 질의의 재료."""
        ans = self.answers
        gaze = [a for a in ans if a["front_ratio"] is not None]
        visible = sum(a["duration_s"] - a["off_screen_s"] for a in gaze)
        front = sum(a["front_ratio"] * (a["duration_s"] - a["off_screen_s"]) for a in gaze) / visible if visible else None
        off = [a["off_screen_s"] for a in ans if a["off_screen_s"] is not None]
        post = [a["posture_off_seconds"] for a in ans if a["posture_off_seconds"] is not None]
        return rounded({
            "duration_s": float(sum(a["duration_s"] for a in ans)),
            "front_ratio": front,
            "off_screen_s": float(sum(off)) if off else None,
            "posture_off_seconds": float(sum(post)) if post else None,
            "posture_enabled": self.posture_on,
            "error": self.error,
            "answers": [rounded(a) for a in ans],
        })

    # --- 복장 점검 ---

    def snapshot(self, quality=90):
        """최신 프레임 한 장을 JPEG 바이트로 돌려준다(복장 점검용). 아직 프레임이 없으면 None."""
        with self.lock:
            frame = self.frame
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None


def main():
    """콘솔에서 면접 흐름을 흉내 낸다(통합 담당이 붙이는 순서와 같다). 창은 띄우지 않는다."""
    vision = Vision()
    try:
        vision.start()
    except CameraError as exc:
        raise SystemExit(f"장치 점검 실패: {exc}")
    try:
        print(f"카메라 {vision.size[0]}x{vision.size[1]}. {DISTANCE_HINT}")
        input("바르게 앉아 화면 속 로봇을 보고 Enter를 누르세요(5초 측정)...")
        r = vision.calibrate()
        print(r)
        if not r["ok"]:
            input(f"{calibration_hint(r['reason']) or ''} Enter를 누르면 다시 측정합니다...")
            r = vision.calibrate(allow_gaze_only=True)
            print(r)
        jpeg = vision.snapshot()
        print(f"복장 점검용 사진: {len(jpeg) if jpeg else 0} 바이트(저장하지 않음)")
        i = 0
        while input("Enter: 답변 시작, q+Enter: 끝 > ").strip().lower() != "q":
            i += 1
            vision.begin_answer(i)
            input(f"답변 {i} 측정 중... Enter로 답변 종료 ")
            print(json.dumps(vision.end_answer(), ensure_ascii=False))
            if vision.last_fps is not None:
                print(f"  분석 속도 {vision.last_fps:.1f} fps")
        summary = vision.summary()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\n[피드백 프롬프트에 넣을 글]\n" + interview_text(summary))
    finally:
        vision.stop()


if __name__ == "__main__":
    main()
