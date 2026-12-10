"""2단계: 얼굴 특징점 인식 + 머리 방향 (F1, F4)

MediaPipe Face Landmarker로 얼굴 특징점 478개와 얼굴 변환 행렬을 얻고,
그 행렬에서 숙임(pitch)·좌우 돌림(yaw)·기울임(roll) 각도를 구한다.
여러 명이 보이면 가장 큰 얼굴을 사용자로 고른다.

이 파일을 직접 실행하면 노트북 웹캠(시연 입력, camera.py)으로 확인한다.
영상·사진은 저장하지 않는다(F10).

모델 파일: models/face_landmarker.task
"""
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from camera import open_camera

MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
LEFT_IRIS, RIGHT_IRIS = 468, 473  # 홍채 중심
MIN_IOD_FOR_ANGLES = 13           # 눈동자 사이가 이보다 작으면 각도가 틀어진다(문서 3.2)


@dataclass
class FaceResult:
    pitch: float           # 숙임(도)
    yaw: float             # 좌우 돌림(도)
    roll: float            # 기울임(도)
    landmarks: np.ndarray  # (478, 3). x, y는 픽셀, z는 MediaPipe 상대 깊이(x와 같은 단위)
    center: tuple          # 얼굴 중심 (x, y), 화면 크기로 나눈 0~1 값
    iod_px: float          # 눈동자 사이 거리(픽셀)


def to_image(frame_bgr):
    """OpenCV(BGR) 프레임 → MediaPipe 입력. 얼굴·자세 분석에 같은 프레임을 넣을 때 한 번만 만든다."""
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def head_angles(m):
    """Face Landmarker의 4x4 변환 행렬 → (숙임, 돌림, 기울임) 도 단위."""
    r = np.asarray(m)[:3, :3]
    return (math.degrees(math.atan2(-r[1, 2], r[2, 2])),
            math.degrees(math.asin(max(-1.0, min(1.0, r[0, 2])))),
            math.degrees(math.atan2(-r[0, 1], r[0, 0])))


class FaceTracker:
    def __init__(self, model_path=MODEL_PATH, max_faces=3):
        # Let Python open Unicode paths before passing the model to MediaPipe.
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,  # 여러 명 중 가장 큰 얼굴을 고르려고 1보다 크게 둔다
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr, t_ms, image=None):
        """frame_bgr: OpenCV(BGR) 프레임, t_ms: 계속 커지는 시각(ms). 얼굴이 없으면 None.
        image: 이 프레임의 to_image() 결과(자세 분석과 나눠 쓸 때). 없으면 여기서 만든다."""
        h, w = frame_bgr.shape[:2]
        result = self._landmarker.detect_for_video(image if image is not None else to_image(frame_bgr), int(t_ms))
        if not result.face_landmarks:
            return None

        faces = [np.array([(p.x * w, p.y * h, p.z * w) for p in lms]) for lms in result.face_landmarks]
        i = max(range(len(faces)), key=lambda k: np.ptp(faces[k][:, 0]))  # 가로 폭이 가장 큰 얼굴
        pts = faces[i]
        pitch, yaw, roll = head_angles(result.facial_transformation_matrixes[i])
        cx, cy = pts[:, :2].mean(axis=0)
        return FaceResult(
            pitch=pitch, yaw=yaw, roll=roll,
            landmarks=pts,
            center=(float(cx / w), float(cy / h)),
            iod_px=float(np.linalg.norm(pts[LEFT_IRIS, :2] - pts[RIGHT_IRIS, :2])),
        )

    def close(self):
        self._landmarker.close()


def main():
    cap, _ = open_camera()  # 시연 입력: 노트북 웹캠(camera.py)
    tracker = FaceTracker()
    t0 = prev = time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            face = tracker.detect(frame, (now - t0) * 1000)
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now

            if face is None:
                lines = ["no face"]
            else:
                for x, y in face.landmarks[::4, :2].astype(int):
                    cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)
                lines = [f"pitch {face.pitch:+6.1f}",
                         f"yaw   {face.yaw:+6.1f}",
                         f"roll  {face.roll:+6.1f}",
                         f"iod   {face.iod_px:5.1f} px"]
                if face.iod_px < MIN_IOD_FOR_ANGLES:
                    lines.append("too far: angles unreliable")
            lines.append(f"fps   {fps:5.1f}")
            for k, text in enumerate(lines):
                cv2.putText(frame, text, (10, 25 + 25 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            cv2.imshow("face_tracker (q: quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
