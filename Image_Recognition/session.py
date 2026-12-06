"""발표 세션: 기준 자세 등록(5) → 시선(3)·자세(4) 판정 → 리액션 제한(6, F8)

Session은 프레임마다 얼굴·몸 결과를 받아, 이번 프레임에 로봇이 리액션할 사건 종류를 돌려준다.
사건 종류: down(원고 보기 3초), away(시선 이탈 2초), slouch(구부정 3초), tilt(어깨 기울어짐 3초).
사건은 리액션 여부와 상관없이 모두 기록한다(발표 후 요약용).
로봇이 리액션으로 움직이는 동안은 robot_moving=True로 넘겨 판정하지 않는다(무효 구간).

이 파일을 직접 실행하면 노트북 웹캠으로 확인한다. 시작하자마자 기준 자세를 등록하고, 'b' 키로 다시 등록한다.
로봇 리액션 연결과 이벤트 JSON 내보내기는 7순위에서 한다.
"""
import time

import cv2

from baseline import BaselineRecorder
from events import ReactionGate
from face_tracker import FaceTracker
from gaze import GazeJudge
from pose_tracker import PoseTracker, draw
from posture import PostureJudge

REACT_SHOW_S = 2.0  # 웹캠 확인 화면에 리액션 표시를 띄워 두는 시간


class Session:
    def __init__(self, baseline):
        self.gaze = GazeJudge(baseline)
        self.posture = PostureJudge(baseline)
        self.gate = ReactionGate()
        self.events = []  # {"t", "type", "reacted"}

    def update(self, face, pose, t, robot_moving=False):
        """이번 프레임에 리액션할 사건 종류 목록."""
        if robot_moving:
            face = pose = None
        self.gaze.update(face, t)
        self.posture.update(pose, t)
        reactions = []
        for kind in self.gaze.started + self.posture.started:
            ok = self.gate.allow(kind, t)
            self.events.append({"t": round(t, 1), "type": kind, "reacted": ok})
            if ok:
                reactions.append(kind)
        return reactions

    def summary(self):
        return {
            "gaze": self.gaze.summary(),
            "posture": self.posture.summary(),
            "reaction_count": sum(e["reacted"] for e in self.events),
            "events": list(self.events),
        }


def main():
    cap = cv2.VideoCapture(0)  # 임시 입력: 노트북 웹캠
    if not cap.isOpened():
        raise SystemExit("웹캠을 열 수 없습니다.")
    face_tracker, pose_tracker = FaceTracker(), PoseTracker()
    session, msg, react, react_t = None, "", "", -1e9
    recorder = BaselineRecorder(with_pose=True)  # 시작하자마자 기준 자세를 등록한다
    t0 = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = time.monotonic() - t0
            face = face_tracker.detect(frame, t * 1000)
            pose = pose_tracker.detect(frame, t * 1000)
            if pose is not None:
                draw(frame, pose)

            if recorder is not None:
                if session is not None:
                    session.update(None, None, t)  # 등록 중에는 판정하지 않는다
                if recorder.update(face, t, pose):
                    base, err = recorder.result()
                    if base is not None:
                        session = Session(base)  # 등록 전 집계는 버린다
                        msg = "baseline set"
                    else:
                        msg = f"baseline failed: {err}"
                    recorder = None
                lines = [f"REGISTERING {recorder.remaining_s(t):.1f}s" if recorder else msg,
                         "sit straight, look at the robot"]
            elif session is None:
                lines = [msg]
            else:
                for kind in session.update(face, pose, t):
                    react, react_t = kind, t
                g, p = session.gaze, session.posture
                lines = [f"gaze {g.state or 'no face'}",
                         "posture " + ("no body" if p.problems is None else (", ".join(sorted(p.problems)) or "good")),
                         f"events {len(session.events)}  reactions {sum(e['reacted'] for e in session.events)}"]
                if t - react_t < REACT_SHOW_S:
                    lines.append(f"REACT: {react}")
            lines.append("b: set baseline  q: quit")
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("session (b: baseline, q: quit)", frame)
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
    if session is not None:
        print(session.summary())


if __name__ == "__main__":
    main()
