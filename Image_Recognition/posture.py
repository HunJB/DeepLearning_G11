"""4순위: 자세 판정 (F3 3a·3b)

pose_tracker.py의 값을 기준 자세(baseline.py, with_pose=True로 등록)와 비교해
프레임마다 자세 문제를 정한다. 두 문제가 함께 나올 수 있다.
  - slouch: 귀-어깨 비율이 기준보다 SLOUCH_DROP 이상 줄었다(3a, 구부정·거북목).
            구부정 상태에서 나오려면 SLOUCH_LEAVE_DROP 안으로 돌아와야 한다
  - tilt  : 어깨선 각도가 기준과 TILT_DEG 이상 다르다(3b, 어깨·몸 기울어짐).
            나오려면 TILT_LEAVE_DEG 안으로 돌아와야 한다
문제가 POSTURE_MIN_S 이상 이어지면 1회로 센다. 몸이 안 보이는 프레임은 판정하지 않는다.
오탐 막기(F8, events.py): 값은 1초 이동 평균으로 판정한다. 위의 들어감/나옴 문턱 분리도 F8이다.

정면 카메라는 앞뒤(깊이)를 못 보므로 구부정은 "기준 대비 변화"로만 판정한다(문서 F3).

이 파일을 직접 실행하면 노트북 웹캠으로 확인한다. 시작하자마자 기준 자세를 등록하고, 'b' 키로 다시 등록한다.
"""
import time

import cv2

from baseline import BaselineRecorder
from camera import DISTANCE_HINT, open_camera
from events import Episodes, Smoother
from face_tracker import FaceTracker
from pose_tracker import PoseTracker, draw

# 초깃값. 녹화 시험(문서 6장)으로 조정한다.
SLOUCH_DROP = 0.15    # 귀-어깨 비율이 기준보다 15% 이상 줄면 구부정(문서 3.2: 기울기만으로도 약 8% 흔들림)
SLOUCH_LEAVE_DROP = 0.08  # 구부정에서 나오는 문턱(문서 F8: 들어감 -15%, 나옴 -8%)
TILT_DEG = 8.0        # 어깨선이 기준과 이 각도 이상 다르면 기울어짐(측정 오차 약 2도)
TILT_LEAVE_DEG = 5.0  # 기울어짐에서 나오는 문턱
POSTURE_MIN_S = 3.0   # 이 시간 이상 이어진 문제만 1회로 센다(문서 F8: 구부정 3초)

SLOUCH, TILT = "slouch", "tilt"


def classify(pose, base, prev=frozenset()):
    """이번 프레임의 자세 문제 집합. 비어 있으면 바른 자세. prev: 직전 문제 집합(나옴 문턱에 쓴다)."""
    problems = set()
    drop = SLOUCH_LEAVE_DROP if SLOUCH in prev else SLOUCH_DROP
    if pose.neck_ratio <= base.neck_ratio * (1 - drop):
        problems.add(SLOUCH)
    if abs(pose.shoulder_tilt - base.shoulder_tilt) >= (TILT_LEAVE_DEG if TILT in prev else TILT_DEG):
        problems.add(TILT)
    return problems


class PostureJudge:
    def __init__(self, baseline):
        if baseline.neck_ratio is None:
            raise ValueError("자세 기준값이 없다. BaselineRecorder(with_pose=True)로 등록한다.")
        self.base = baseline
        self.problems = None     # 직전 프레임 문제 집합(None = 몸 안 보임)
        self.last_t = None
        self.visible_s = 0.0     # 몸이 보인 시간
        self.good_s = 0.0        # 그중 바른 자세 시간
        self.tilt_sum = 0.0      # 기준 대비 어깨선 각도 차이(절댓값) × 시간
        self.last_tilt = None
        self.smoother = Smoother(("shoulder_tilt", "neck_ratio"))
        self.prev = frozenset()  # 마지막으로 몸이 보였을 때의 문제 집합(문턱 분리용)
        self.episodes = {SLOUCH: Episodes(POSTURE_MIN_S), TILT: Episodes(POSTURE_MIN_S)}
        self.started = []        # 이번 프레임에 사건이 된 종류(리액션 후보)
        self.ended = []          # 이번 프레임에 끝난 사건 종류

    def update(self, pose, t):
        """pose: PoseResult 또는 None, t: 초. 이번 프레임의 문제 집합을 돌려준다(몸이 안 보이면 None).
        로봇이 움직이는 동안에는 None을 넘긴다(무효 구간)."""
        if self.problems is not None:  # 직전 프레임부터 지금까지의 시간을 직전 상태에 넣는다
            dt = t - self.last_t
            self.visible_s += dt
            self.tilt_sum += self.last_tilt * dt
            if not self.problems:
                self.good_s += dt

        pose = self.smoother.update(pose, t)
        problems = None if pose is None else classify(pose, self.base, self.prev)
        changes = {kind: ep.update(None if problems is None else kind in problems, t)
                   for kind, ep in self.episodes.items()}
        self.started = [kind for kind, c in changes.items() if c == "start"]
        self.ended = [kind for kind, c in changes.items() if c == "end"]

        self.problems, self.last_t = problems, t
        if problems is not None:
            self.prev = frozenset(problems)
        self.last_tilt = None if pose is None else abs(pose.shoulder_tilt - self.base.shoulder_tilt)
        return problems

    def summary(self):
        out = {
            "good_ratio": self.good_s / self.visible_s if self.visible_s else None,
            "visible_s": self.visible_s,
            "mean_tilt_deg": self.tilt_sum / self.visible_s if self.visible_s else None,
        }
        for kind, ep in self.episodes.items():
            eps = ep.all(self.last_t) if self.last_t is not None else []
            out[f"{kind}_count"] = len(eps)
            out[f"{kind}_total_s"] = sum(d for _, d in eps)
            out[f"{kind}_events"] = [{"t": round(s, 1), "dur": round(d, 1)} for s, d in eps]
        return out


def main():
    cap, _ = open_camera()  # 시연 입력: 노트북 웹캠(camera.py)
    face_tracker, pose_tracker = FaceTracker(), PoseTracker()  # 등록에 얼굴(시선 기준)도 쓴다
    judge, msg = None, ""
    recorder = BaselineRecorder(with_pose=True)  # 시작하자마자 기준 자세를 등록한다
    t0 = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - t0
            pose = pose_tracker.detect(frame, t * 1000)
            if pose is not None:
                draw(frame, pose)

            if recorder is not None:
                face = face_tracker.detect(frame, t * 1000)
                if judge is not None:
                    judge.update(None, t)  # 등록 중에는 판정하지 않는다
                if recorder.update(face, t, pose):
                    base, err = recorder.result()
                    if base is not None:
                        judge = PostureJudge(base)  # 등록 전 집계는 버린다
                        msg = f"baseline set: tilt {base.shoulder_tilt:+.1f} neck {base.neck_ratio:.3f}"
                    else:
                        msg = f"baseline failed: {err}"
                    recorder = None
                lines = [f"REGISTERING {recorder.remaining_s(t):.1f}s" if recorder else msg,
                         "sit straight, look at the robot", DISTANCE_HINT]
            elif judge is None:
                lines = [msg]
            else:
                problems = judge.update(pose, t)
                s = judge.summary()
                good = "-" if s["good_ratio"] is None else f"{s['good_ratio'] * 100:.0f}%"
                lines = ["state " + ("no body" if problems is None else (", ".join(sorted(problems)) or "good"))]
                if pose is not None:
                    lines.append(f"d_tilt {pose.shoulder_tilt - judge.base.shoulder_tilt:+5.1f}  "
                                 f"neck {pose.neck_ratio / judge.base.neck_ratio * 100:5.1f}% of base")
                lines += [f"good {good}", f"slouch {s['slouch_count']}  tilt {s['tilt_count']}", msg]
            lines.append("b: set baseline  q: quit")
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("posture (b: baseline, q: quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("b"):
                recorder = BaselineRecorder(with_pose=True)
            elif key == ord("q"):
                break
    finally:
        cap.release()
        face_tracker.close()
        pose_tracker.close()
        cv2.destroyAllWindows()
    if judge is not None:
        print(judge.summary())


if __name__ == "__main__":
    main()
