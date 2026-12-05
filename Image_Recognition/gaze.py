"""3순위: 시선 판정 (F5 5a·5b), 머리 방향 기반

2순위(face_tracker.py)의 머리 각도를 기준 방향(로봇을 볼 때의 각도)과 비교해
프레임마다 시선 상태를 정한다.
  - robot: 로봇을 본다 (5a, 아이컨택)
  - down : 고개를 숙였다 (5b, 원고 보기). SCRIPT_MIN_S 이상 이어지면 원고 보기 1회로 센다
  - away : 그 밖
얼굴이 안 보이는 프레임은 판정하지 않고, 비율 계산에서도 뺀다.

기준 방향은 5순위(baseline.py, 기준 자세 등록)에서 채운다. 등록 전에는 (0, 0)을 쓴다.
웹캠 확인용 실행에서는 시작하자마자 등록하고, 'b' 키로 다시 등록한다.
"""
import time

import cv2

from baseline import Baseline, BaselineRecorder
from face_tracker import FaceTracker

# 초깃값. 녹화 시험(문서 6장)으로 조정한다.
EYE_CONTACT_YAW_DEG = 15    # 기준 방향에서 좌우로 이 각도 안이면 로봇을 본다
EYE_CONTACT_PITCH_DEG = 12  # 기준 방향에서 위아래로 이 각도 안이면 로봇을 본다
DOWN_PITCH_DEG = 15         # 기준보다 이만큼 더 숙이면 down
SCRIPT_MIN_S = 3.0          # 이 시간 이상 이어진 down만 원고 보기로 센다
PITCH_DOWN_SIGN = +1        # 숙이면 pitch가 커진다(행렬 계산에서 추정). [확인 필요] 웹캠으로 반대면 -1

ROBOT, DOWN, AWAY = "robot", "down", "away"


def classify(face, base):
    dp = (face.pitch - base.pitch) * PITCH_DOWN_SIGN  # +면 기준보다 숙임
    dy = face.yaw - base.yaw
    if dp >= DOWN_PITCH_DEG:
        return DOWN
    if abs(dy) <= EYE_CONTACT_YAW_DEG and abs(dp) <= EYE_CONTACT_PITCH_DEG:
        return ROBOT
    return AWAY


class GazeJudge:
    def __init__(self, baseline=None):
        self.base = baseline or Baseline()
        self.state = None        # 직전 프레임 상태(None = 얼굴 없음)
        self.last_t = None
        self.visible_s = 0.0     # 얼굴이 보인 시간
        self.robot_s = 0.0       # 그중 로봇을 본 시간
        self.down_since = None
        self.script_reads = []   # (시작 시각, 지속 시간)

    def update(self, face, t):
        """face: FaceResult 또는 None, t: 초. 이번 프레임의 상태를 돌려준다(얼굴 없으면 None)."""
        if self.state is not None:  # 직전 프레임부터 지금까지의 시간을 직전 상태에 넣는다
            dt = t - self.last_t
            self.visible_s += dt
            if self.state == ROBOT:
                self.robot_s += dt

        state = None if face is None else classify(face, self.base)
        if state == DOWN and self.down_since is None:
            self.down_since = t
        elif state != DOWN and self.down_since is not None:
            if t - self.down_since >= SCRIPT_MIN_S:
                self.script_reads.append((self.down_since, t - self.down_since))
            self.down_since = None

        self.state, self.last_t = state, t
        return state

    def summary(self):
        reads = list(self.script_reads)
        if self.down_since is not None and self.last_t - self.down_since >= SCRIPT_MIN_S:
            reads.append((self.down_since, self.last_t - self.down_since))  # 아직 숙이고 있는 중
        return {
            "robot_ratio": self.robot_s / self.visible_s if self.visible_s else None,
            "visible_s": self.visible_s,
            "script_read_count": len(reads),
            "script_read_total_s": sum(d for _, d in reads),
            "script_reads": [{"t": round(s, 1), "dur": round(d, 1)} for s, d in reads],
        }


def main():
    cap = cv2.VideoCapture(0)  # 임시 입력: 노트북 웹캠
    if not cap.isOpened():
        raise SystemExit("웹캠을 열 수 없습니다.")
    tracker, judge = FaceTracker(), GazeJudge()
    t0 = time.monotonic()
    face = None
    recorder, msg = BaselineRecorder(), ""  # 시작하자마자 기준 자세를 등록한다
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - t0
            face = tracker.detect(frame, t * 1000)
            if recorder is not None:
                judge.update(None, t)  # 등록 중에는 판정하지 않는다
                if recorder.update(face, t):
                    base, err = recorder.result()
                    if base is not None:
                        judge = GazeJudge(base)  # 등록 전 집계는 버린다
                        msg = f"baseline set: pitch {base.pitch:+.1f} yaw {base.yaw:+.1f}"
                    else:
                        msg = f"baseline failed: {err}"
                    recorder = None
                else:
                    lines = [f"REGISTERING {recorder.remaining_s(t):.1f}s",
                             "sit straight, look at the robot"]
                    for k, text in enumerate(lines):
                        cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    cv2.imshow("gaze (b: baseline, q: quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue
            state = judge.update(face, t)

            s = judge.summary()
            ratio = "-" if s["robot_ratio"] is None else f"{s['robot_ratio'] * 100:.0f}%"
            lines = [f"state {state or 'no face'}"]
            if face is not None:
                lines.append(f"d_pitch {face.pitch - judge.base.pitch:+5.1f}  d_yaw {face.yaw - judge.base.yaw:+5.1f}")
            lines += [f"robot {ratio}", f"script reads {s['script_read_count']}", msg, "b: set baseline  q: quit"]
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("gaze (b: baseline, q: quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("b"):
                recorder = BaselineRecorder()
            elif key == ord("q"):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
    print(judge.summary())


if __name__ == "__main__":
    main()
