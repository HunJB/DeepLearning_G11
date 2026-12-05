"""4순위: 몸 특징점 인식 (F3의 바탕)

MediaPipe Pose Landmarker(lite)로 몸 특징점 33개를 얻고,
어깨선 각도(3b)와 귀-어깨 높이 비율(3a, 구부정 지표)을 구한다.
여러 명이 보이면 어깨너비가 가장 큰 사람을 사용자로 고른다.
귀·어깨가 잘 안 보이면 None을 돌려준다(판정하지 않는다).

이 파일을 직접 실행하면 노트북 웹캠으로 확인한다. 영상·사진은 저장하지 않는다(F10).

모델 파일: models/pose_landmarker_lite.task
"""
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = Path(__file__).parent / "models" / "pose_landmarker_lite.task"
L_EAR, R_EAR, L_SHOULDER, R_SHOULDER = 7, 8, 11, 12
MIN_VISIBILITY = 0.5  # 귀·어깨의 visibility가 이보다 낮으면 판정하지 않는다


@dataclass
class PoseResult:
    shoulder_tilt: float   # 어깨선 각도(도). +면 화면 오른쪽 어깨가 낮다
    neck_ratio: float      # 귀-어깨 높이 ÷ 어깨너비(어깨선 기준). 구부정하면 줄어든다
    shoulder_px: float     # 어깨너비(픽셀)
    landmarks: np.ndarray  # (33, 2) 픽셀


def shoulder_tilt_deg(a, b):
    """두 어깨(픽셀) → 어깨선 각도. 화면 왼쪽 어깨에서 오른쪽 어깨로 잰다(좌우 반전 영상에도 같은 의미)."""
    left, right = (a, b) if a[0] <= b[0] else (b, a)
    return math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))


def neck_ratio(ls, rs, le, re):
    """귀-어깨 높이 ÷ 어깨너비, 어깨선에 수직인 방향으로 잰다(몸 기울기 보정, 문서 3.2)."""
    s, e = (ls + rs) / 2, (le + re) / 2
    sw = np.linalg.norm(ls - rs)
    u = (ls - rs) / sw
    n = np.array([u[1], -u[0]])
    if np.dot(e - s, n) < 0:
        n = -n
    return float(np.dot(e - s, n) / sw)


class PoseTracker:
    def __init__(self, model_path=MODEL_PATH, max_poses=3):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=max_poses,  # 여러 명 중 가장 큰 사람을 고르려고 1보다 크게 둔다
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

        people = [np.array([(p.x * w, p.y * h) for p in lms]) for lms in result.pose_landmarks]
        i = max(range(len(people)),
                key=lambda k: np.linalg.norm(people[k][L_SHOULDER] - people[k][R_SHOULDER]))
        if min(result.pose_landmarks[i][k].visibility for k in (L_EAR, R_EAR, L_SHOULDER, R_SHOULDER)) < MIN_VISIBILITY:
            return None
        pts = people[i]
        ls, rs, le, re = pts[L_SHOULDER], pts[R_SHOULDER], pts[L_EAR], pts[R_EAR]
        return PoseResult(
            shoulder_tilt=shoulder_tilt_deg(ls, rs),
            neck_ratio=neck_ratio(ls, rs, le, re),
            shoulder_px=float(np.linalg.norm(ls - rs)),
            landmarks=pts,
        )

    def close(self):
        self._landmarker.close()


def draw(frame, pose):
    """어깨선과 귀를 그린다."""
    p = pose.landmarks.astype(int)
    cv2.line(frame, tuple(p[L_SHOULDER]), tuple(p[R_SHOULDER]), (0, 255, 0), 2)
    for k in (L_EAR, R_EAR):
        cv2.circle(frame, tuple(p[k]), 4, (0, 255, 0), -1)


def main():
    cap = cv2.VideoCapture(0)  # 임시 입력: 노트북 웹캠. 1단계(로봇 카메라)가 되면 바꾼다
    if not cap.isOpened():
        raise SystemExit("웹캠을 열 수 없습니다.")
    tracker = PoseTracker()
    t0 = prev = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            pose = tracker.detect(frame, (now - t0) * 1000)
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now

            if pose is None:
                lines = ["no body (ears/shoulders)"]
            else:
                draw(frame, pose)
                lines = [f"shoulder tilt {pose.shoulder_tilt:+5.1f}",
                         f"neck ratio    {pose.neck_ratio:5.3f}",
                         f"shoulder      {pose.shoulder_px:5.0f} px"]
            lines.append(f"fps {fps:5.1f}")
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("pose_tracker (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
