"""4순위(앞부분): 몸 특징점 인식 (F3)

MediaPipe Pose Landmarker로 몸 특징점 33개를 얻고, 자세 판정에 쓰는 지표 두 개를 구한다.
  - shoulder_tilt: 어깨선 각도(도). 3b 어깨·몸 기울어짐
  - neck_ratio   : 귀-어깨 높이 ÷ 어깨너비, 어깨선 기준. 3a 구부정·거북목(기준보다 줄면 구부정)
귀·어깨가 잘 안 보이거나 화면 밖에 있는 프레임은 판정하지 않는다(None).

이 파일을 직접 실행하면 노트북 웹캠으로 지표를 확인한다. 영상·사진은 저장하지 않는다(F10).

모델 파일: models/pose_landmarker_lite.task
"""
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from camera import Camera

MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 7, 8, 11, 12
MIN_VISIBILITY = 0.5  # 귀·어깨 점의 가시성 점수가 이보다 낮으면 판정하지 않는다


@dataclass
class PoseResult:
    shoulder_tilt: float   # 어깨선 각도(도). 0이면 수평
    neck_ratio: float      # 귀-어깨 높이 ÷ 어깨너비(어깨선 기준)
    landmarks: np.ndarray  # (33, 2) 픽셀 좌표
    shoulder_px: float     # 어깨너비(픽셀)


def shoulder_tilt_deg(ls, rs):
    """어깨선 각도. 좌우가 뒤집힌(거울) 영상이어도 같은 값이 나오도록 -90~90도로 맞춘다."""
    a = math.degrees(math.atan2(ls[1] - rs[1], ls[0] - rs[0]))
    if a > 90:
        a -= 180
    elif a < -90:
        a += 180
    return a


def neck_ratio(ls, rs, le, re):
    """귀-어깨 높이 ÷ 어깨너비. 높이는 어깨선에 수직인 방향으로 재서 몸 기울기 영향을 줄인다(문서 3.2)."""
    s, e = (ls + rs) / 2, (le + re) / 2
    sw = np.linalg.norm(ls - rs)
    u = (ls - rs) / sw
    n = np.array([u[1], -u[0]])
    if np.dot(e - s, n) < 0:
        n = -n
    return float(np.dot(e - s, n) / sw)


class PoseTracker:
    def __init__(self, model_path=MODEL_PATH):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr, t_ms):
        """frame_bgr: OpenCV(BGR) 프레임, t_ms: 계속 커지는 시각(ms). 사람이 없거나 귀·어깨가 안 보이면 None."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t_ms))
        if not result.pose_landmarks:
            return None

        lms = result.pose_landmarks[0]
        key = [lms[i] for i in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER)]
        if min(p.visibility for p in key) < MIN_VISIBILITY:
            return None
        # 화면 밖으로 나간 점도 위치를 추정해 채우고 가시성 점수가 높게 나올 때가 있다(웹캠에서 확인). 화면 안만 쓴다
        if not all(0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0 for p in key):
            return None
        pts = np.array([(p.x * w, p.y * h) for p in lms])
        ls, rs, le, re = pts[L_SHOULDER], pts[R_SHOULDER], pts[L_EAR], pts[R_EAR]
        return PoseResult(
            shoulder_tilt=shoulder_tilt_deg(ls, rs),
            neck_ratio=neck_ratio(ls, rs, le, re),
            landmarks=pts,
            shoulder_px=float(np.linalg.norm(ls - rs)),
        )

    def close(self):
        self._landmarker.close()


def main():
    cam = Camera()
    tracker = PoseTracker()
    prev = None
    try:
        while True:
            got = cam.read()
            if got is None:
                break
            frame, now = got
            pose = tracker.detect(frame, now * 1000)
            fps = 0.0 if prev is None else 1.0 / max(now - prev, 1e-6)
            prev = now

            if pose is None:
                lines = ["no pose (ears/shoulders not visible)"]
            else:
                for i in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER):
                    cv2.circle(frame, tuple(pose.landmarks[i].astype(int)), 5, (0, 255, 0), -1)
                cv2.line(frame, tuple(pose.landmarks[L_SHOULDER].astype(int)),
                         tuple(pose.landmarks[R_SHOULDER].astype(int)), (0, 255, 0), 2)
                lines = [f"tilt  {pose.shoulder_tilt:+6.1f} deg",
                         f"neck  {pose.neck_ratio:6.3f}",
                         f"shoulder {pose.shoulder_px:5.0f} px"]
            lines.append(f"fps   {fps:5.1f}")
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("pose_tracker (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cam.close()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
