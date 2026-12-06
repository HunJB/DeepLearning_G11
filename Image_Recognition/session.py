"""발표 세션: 기준 자세 등록(5) → 시선(3)·자세(4) 판정 → 리액션 제한(6, F8)

Session은 프레임마다 얼굴·몸 결과를 받아, 이번 프레임의 이벤트 메시지(7순위, export.py 형식)를 돌려준다.
사건 종류: down(원고 보기 3초), away(시선 이탈 2초), slouch(구부정 3초), tilt(어깨 기울어짐 3초).
메시지의 react가 true인 start 메시지가 로봇 리액션의 방아쇠다.
사건은 리액션 여부와 상관없이 모두 기록한다(발표 후 요약용). 시각은 Session을 만든 뒤 첫 프레임(발표 시작) 기준이다.
로봇이 리액션으로 움직이는 동안은 robot_moving=True로 넘겨 판정하지 않는다(무효 구간).

이 파일을 직접 실행하면 노트북 웹캠으로 확인한다. 시작하자마자 기준 자세를 등록하고, 'b' 키로 다시 등록한다.
실행 중에는 이벤트를 JSON 한 줄씩 출력하고, 끝나면 발표 후 요약(JSON)과 LLM에 넣을 글을 출력한다.
--out 파일을 주면 요약과 글을 그 파일(JSON)에도 저장한다. 숫자만 저장한다(F10).
로봇에 이벤트를 보내는 방법(SDK, 소켓 등)은 리액션 담당과 정해 이 출력 자리에 붙인다.
"""
import argparse
import json
import time

import cv2

from baseline import BaselineRecorder
from camera import DISTANCE_HINT, open_camera
from events import ReactionGate
from export import event_message, llm_text, summary_json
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
        self.events = []      # 보낸 start 메시지(리액션 여부 포함)
        self.t_start = None   # 발표 시작(첫 프레임) 시각
        self.t_last = None

    def update(self, face, pose, t, robot_moving=False):
        """이번 프레임의 이벤트 메시지 목록(대부분 빈 목록)."""
        if self.t_start is None:
            self.t_start = t
        self.t_last = t
        if robot_moving:
            face = pose = None
        self.gaze.update(face, t)
        self.posture.update(pose, t)
        msgs = []
        for judge in (self.gaze, self.posture):
            for kind in judge.ended:
                start, dur = judge.episodes[kind].done[-1]
                msgs.append(event_message("end", kind, start - self.t_start, dur))
            for kind in judge.started:
                start = judge.episodes[kind].since
                m = event_message("start", kind, start - self.t_start, t - start, self.gate.allow(kind, t))
                self.events.append(m)
                msgs.append(m)
        return msgs

    def summary(self):
        """발표 후 요약(export.summary_json 형식)."""
        return summary_json(self.gaze.summary(), self.posture.summary(),
                            sum(m["react"] for m in self.events), self.t_start or 0.0, self.t_last or 0.0)


def main():
    ap = argparse.ArgumentParser(description="발표 세션(웹캠 확인용)")
    ap.add_argument("--out", help="발표 후 요약과 LLM 글을 저장할 JSON 파일")
    args = ap.parse_args()

    cap, _ = open_camera()  # 시연 입력: 노트북 웹캠(camera.py)
    face_tracker, pose_tracker = FaceTracker(), PoseTracker()
    session, msg, react, react_t = None, "", "", -1e9
    recorder = BaselineRecorder(with_pose=True)  # 시작하자마자 기준 자세를 등록한다
    t0 = prev_t = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            t, fps, prev_t = now - t0, 1.0 / max(now - prev_t, 1e-6), now  # 문서 0-1: 초당 10장 이상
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
                         "sit straight, look at the robot", DISTANCE_HINT]
            elif session is None:
                lines = [msg]
            else:
                for m in session.update(face, pose, t):
                    print(json.dumps(m, ensure_ascii=False), flush=True)  # 로봇 리액션 쪽으로 보낼 자리
                    if m.get("react"):
                        react, react_t = m["type"], t
                g, p = session.gaze, session.posture
                lines = [f"gaze {g.state or 'no face'}",
                         "posture " + ("no body" if p.problems is None else (", ".join(sorted(p.problems)) or "good")),
                         f"events {len(session.events)}  reactions {sum(m['react'] for m in session.events)}",
                         msg]  # 다시 등록이 실패하면 이전 기준으로 계속 판정한다는 것을 보여 준다
                if t - react_t < REACT_SHOW_S:
                    lines.append(f"REACT: {react}")
            lines += [f"fps {fps:4.1f}", "b: set baseline  q: quit"]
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
    if session is not None and session.t_start is not None:
        summary = session.summary()
        text = llm_text(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(text)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump({"summary": summary, "llm_text": text}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
