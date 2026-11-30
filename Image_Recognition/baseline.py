"""5순위: 기준 자세 등록 (F2)

발표 전에 사용자 본인의 바른 자세를 REGISTER_S초 동안 등록한다. 다른 사람의 모범 이미지보다 본인 기준이 맞다(문서 F2).
등록하는 동안 로봇(시연에서는 노트북 카메라)을 보게 해서 시선 기준도 함께 잡는다.
  - 시선 기준: 머리 숙임(pitch)·돌림(yaw)  → gaze.py
  - 자세 기준: 어깨선 각도, 귀-어깨 높이 비율 → posture.py
값은 프레임별 중앙값을 쓴다. 한두 프레임이 튀어도 기준이 흔들리지 않는다.
등록하는 동안 많이 움직였거나 얼굴·어깨가 잘 안 보였으면 등록 실패로 돌려주고 다시 하게 한다.
"""
from dataclasses import dataclass

import numpy as np

REGISTER_S = 4.0          # 문서 F2: 3~5초
MIN_FPS = 5               # 등록 시간 동안 얼굴·몸이 모두 보인 프레임이 초당 이만큼은 있어야 한다
MAX_ANGLE_STD_DEG = 3.0   # 머리 각도 표준편차가 이보다 크면 움직인 것으로 본다
MAX_NECK_STD_RATIO = 0.05 # 귀-어깨 비율의 표준편차가 중앙값의 5%보다 크면 움직인 것으로 본다


@dataclass
class Baseline:
    pitch: float          # 로봇을 볼 때의 머리 숙임(도)
    yaw: float            # 로봇을 볼 때의 머리 돌림(도)
    shoulder_tilt: float  # 바른 자세의 어깨선 각도(도)
    neck_ratio: float     # 바른 자세의 귀-어깨 높이 비율


class BaselineRecorder:
    def __init__(self, duration_s=REGISTER_S):
        self.duration = duration_s
        self.start = None
        self.samples = []  # (pitch, yaw, shoulder_tilt, neck_ratio)

    def remaining(self, t):
        return self.duration if self.start is None else max(0.0, self.duration - (t - self.start))

    def update(self, face, pose, t):
        """등록 중인 프레임을 넣는다. face: FaceResult 또는 None, pose: PoseResult 또는 None, t: 초.
        아직 진행 중이면 None, 끝나면 (Baseline 또는 실패 시 None, 안내 문구)를 돌려준다."""
        if self.start is None:
            self.start = t
        if face is not None and pose is not None:
            self.samples.append((face.pitch, face.yaw, pose.shoulder_tilt, pose.neck_ratio))
        if t - self.start < self.duration:
            return None
        return self._finish()

    def _finish(self):
        if len(self.samples) < MIN_FPS * self.duration:
            return None, f"얼굴·어깨가 충분히 보이지 않았습니다({len(self.samples)}프레임). 카메라에 상체가 들어오게 하고 다시 등록하세요."
        a = np.array(self.samples)
        std = a.std(axis=0)
        med = np.median(a, axis=0)
        if std[0] > MAX_ANGLE_STD_DEG or std[1] > MAX_ANGLE_STD_DEG:
            return None, f"등록 중 고개가 움직였습니다(표준편차 숙임 {std[0]:.1f}도, 돌림 {std[1]:.1f}도). 카메라를 보고 다시 등록하세요."
        if std[3] > MAX_NECK_STD_RATIO * med[3]:
            return None, "등록 중 몸이 움직였습니다. 바른 자세로 멈춘 채 다시 등록하세요."
        return Baseline(*map(float, med)), f"등록 완료({len(self.samples)}프레임)."
