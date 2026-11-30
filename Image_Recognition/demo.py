"""시선·자세 통합 확인 (1순위 카메라 + 2 얼굴 + 5 기준 등록 + 3 시선 + 4 자세 + 6 오탐 막기)

흐름
  1. SPACE를 누르면 기준 자세를 등록한다(REGISTER_S초). 바른 자세로 앉아 카메라를 본다.
  2. 등록이 끝나면 프레임마다 시선(robot/down/away)과 자세(slouch/tilt)를 판정해 화면에 보여 준다.
     그 아래 EVENT 줄은 오탐 막기(events.py)를 거친 이벤트다. 시작·끝은 콘솔에도 찍는다.
  3. 등록 직후 CHECK_S초 동안은 "바른 자세 유지 확인" 구간이다. 이 동안 바른 자세로 카메라를 보고 있으면
     잘못된 판정이 나온 프레임 수와 이벤트 수를 센다
     (5순위 완료 기준: 등록 직후 바른 자세 30초 동안 잘못된 판정 0회 / 6순위: 바른 자세에서 이벤트 2분에 1회 이하).
  4. q로 끝내거나 SPACE로 다시 등록하면 그때까지를 발표 하나로 보고 요약을 만든다(report.py).
     sessions/ 폴더에 이벤트(JSONL)와 요약(JSON)을 쓰고, LLM에 넘길 문장을 콘솔에 찍는다.
키: SPACE 기준 등록(다시 등록), q 끝
영상·사진은 저장하지 않는다(F10). sessions/에는 숫자만 남는다.
"""
import cv2

from baseline import REGISTER_S, BaselineRecorder
from camera import Camera
from events import EventMonitor
from face_tracker import FaceTracker
from gaze import ROBOT, GazeJudge
from pose_tracker import L_EAR, L_SHOULDER, R_EAR, R_SHOULDER, PoseTracker
from posture import classify
from report import SessionReport

CHECK_S = 30.0
RED, GREEN, YELLOW = (0, 0, 255), (0, 200, 0), (0, 200, 255)


def put_lines(frame, lines):
    for k, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def end_session(report, monitor, gaze, s):
    """발표 하나를 끝내고 요약을 파일로 쓴다(7순위)."""
    summary = report.finish(monitor, gaze, s)
    print("\n=== 발표 후 요약(LLM에 넘길 문장) ===")
    print(summary["llm_text"])
    print(f"이벤트: {report.events_path}\n요약:   {report.summary_path}\n")


def main():
    cam = Camera()
    faces, poses = FaceTracker(), PoseTracker()
    recorder = None       # 등록 중이면 BaselineRecorder
    base = gaze = monitor = report = None  # 등록이 끝나면 채워진다
    t_start = s = None    # 발표 시작 시각(등록이 끝난 순간), 발표 시작부터의 초
    check_until = None
    check_frames = check_bad = check_events = 0
    message = "Press SPACE: sit straight, look at camera"
    t0 = prev = None
    try:
        while True:
            got = cam.read()
            if got is None:
                break
            frame, t_cam = got
            if t0 is None:
                t0 = t_cam
            t = t_cam - t0
            face = faces.detect(frame, t * 1000)
            pose = poses.detect(frame, t * 1000)
            fps = 0.0 if prev is None else 1.0 / max(t - prev, 1e-6)
            prev = t

            if pose is not None:
                for i in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER):
                    cv2.circle(frame, tuple(pose.landmarks[i].astype(int)), 5, GREEN, -1)
                cv2.line(frame, tuple(pose.landmarks[L_SHOULDER].astype(int)),
                         tuple(pose.landmarks[R_SHOULDER].astype(int)), GREEN, 2)

            lines = []
            if recorder is not None:
                done = recorder.update(face, pose, t)
                if done is None:
                    lines.append((f"REGISTERING... {recorder.remaining(t):.1f}s  hold still", YELLOW))
                else:
                    new_base, text = done
                    print(text)
                    recorder = None
                    if new_base is None:
                        message = "Registration failed (see console). Press SPACE to retry"
                    else:
                        base, gaze, monitor = new_base, GazeJudge(new_base), EventMonitor(new_base)
                        report, t_start = SessionReport(new_base), t
                        print(f"기준: 숙임 {base.pitch:+.1f}도, 돌림 {base.yaw:+.1f}도, "
                              f"어깨 {base.shoulder_tilt:+.1f}도, 귀-어깨 {base.neck_ratio:.3f}")
                        check_until, check_frames, check_bad, check_events = t + CHECK_S, 0, 0, 0
                        message = ""

            if base is not None and recorder is None:
                s = t - t_start
                g = gaze.update(face, s)
                p = classify(pose, base)
                if face is not None:
                    lines.append((f"gaze {g}  d_pitch {face.pitch - base.pitch:+5.1f}  d_yaw {face.yaw - base.yaw:+5.1f}",
                                  GREEN if g == ROBOT else RED))
                else:
                    lines.append(("gaze: no face", YELLOW))
                if p is not None:
                    lines.append((f"slouch {'YES' if p.slouch else 'no '}  drop {p.slouch_drop * 100:+5.1f}%",
                                  RED if p.slouch else GREEN))
                    lines.append((f"tilt   {'YES' if p.tilt else 'no '}  delta {p.tilt_delta:+5.1f} deg",
                                  RED if p.tilt else GREEN))
                else:
                    lines.append(("posture: body not visible", YELLOW))

                happened = monitor.update(face, p, s)
                report.update(p, happened, s)
                for e in happened:
                    print(e)
                active = monitor.active()
                lines.append((f"EVENT {', '.join(active) if active else '-'}", RED if active else GREEN))

                if check_until is not None:
                    if t < check_until:
                        if face is not None and p is not None:  # 판정한 프레임만 센다
                            check_frames += 1
                            check_bad += (g != ROBOT) or p.slouch or p.tilt
                        check_events += sum(e["phase"] == "start" for e in happened)
                        lines.append((f"CHECK {check_until - t:4.1f}s left  bad frames {check_bad}/{check_frames}"
                                      f"  events {check_events}", YELLOW))
                    else:
                        print(f"등록 직후 {CHECK_S:.0f}초 확인: 판정 {check_frames}프레임 중 잘못된 판정 {check_bad}프레임, "
                              f"이벤트 {check_events}개")
                        check_until = None

            if message:
                lines.append((message, YELLOW))
            lines.append((f"fps {fps:4.1f}   SPACE: register  q: quit", (255, 255, 255)))
            put_lines(frame, lines)

            cv2.imshow("demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if report is not None:  # 다시 등록하면 지금까지를 발표 하나로 끝낸다
                    end_session(report, monitor, gaze, s)
                    base = report = None
                recorder, check_until, message = BaselineRecorder(REGISTER_S), None, ""
            elif key == ord("q"):
                break
    finally:
        cam.close()
        faces.close()
        poses.close()
        cv2.destroyAllWindows()
        if report is not None:
            end_session(report, monitor, gaze, s)


if __name__ == "__main__":
    main()
