"""5순위: 기준 자세 등록 (F2)

발표 시작 전에 사용자가 바른 자세로 로봇을 REGISTER_S초 동안 바라보게 하고,
그동안의 머리 각도 중앙값을 기준(Baseline)으로 삼는다.
시선 판정(gaze.py)은 이 기준과의 차이로 판정한다.

등록이 실패하는 경우(다시 등록해야 한다):
  - 얼굴이 보인 프레임이 MIN_VISIBLE_RATIO보다 적다
  - 너무 멀다(눈동자 사이가 MIN_IOD_FOR_ANGLES px 미만, 각도를 믿을 수 없다)
  - 등록 중 머리가 움직였다(각도 표준편차가 MAX_STD_DEG 초과)

자세(F3) 기준값은 4순위(Pose)를 만들 때 Baseline에 더한다.
"""
from dataclasses import dataclass

import numpy as np

from face_tracker import MIN_IOD_FOR_ANGLES

# 초깃값. 녹화 시험(문서 6장)으로 조정한다.
REGISTER_S = 3.0          # 등록 시간(문서: 3∼5초)
MIN_VISIBLE_RATIO = 0.8   # 등록 중 얼굴이 보여야 하는 프레임 비율
MAX_STD_DEG = 3.0         # 등록 중 숙임·돌림 각도의 표준편차 상한


@dataclass
class Baseline:
    """로봇을 바라볼 때의 머리 각도(도)."""
    pitch: float = 0.0
    yaw: float = 0.0


class BaselineRecorder:
    def __init__(self, duration_s=REGISTER_S):
        self.duration_s = duration_s
        self.start = None
        self.frames = 0
        self.faces = []

    def update(self, face, t):
        """프레임마다 부른다. face: FaceResult 또는 None, t: 초. 등록 시간이 다 차면 True."""
        if self.start is None:
            self.start = t
        self.frames += 1
        if face is not None:
            self.faces.append(face)
        return t - self.start >= self.duration_s

    def remaining_s(self, t):
        return 0.0 if self.start is None else max(0.0, self.duration_s - (t - self.start))

    def result(self):
        """(Baseline, None) 또는 (None, 실패 이유). 실패 이유는 화면 표시용 영어 문장."""
        if not self.frames or len(self.faces) / self.frames < MIN_VISIBLE_RATIO:
            return None, "face not visible enough"
        if np.median([f.iod_px for f in self.faces]) < MIN_IOD_FOR_ANGLES:
            return None, "too far from camera"
        pitch = np.array([f.pitch for f in self.faces])
        yaw = np.array([f.yaw for f in self.faces])
        if pitch.std() > MAX_STD_DEG or yaw.std() > MAX_STD_DEG:
            return None, "head moved: hold still"
        return Baseline(float(np.median(pitch)), float(np.median(yaw))), None
