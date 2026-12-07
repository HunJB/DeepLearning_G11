"""5순위: 기준 자세 등록 (F2)

발표 시작 전에 사용자가 바른 자세로 로봇을 REGISTER_S초 동안 바라보게 하고,
그동안의 머리 각도 중앙값을 기준(Baseline)으로 삼는다.
시선 판정(gaze.py)은 이 기준과의 차이로 판정한다.

등록이 실패하는 경우(다시 등록해야 한다):
  - 얼굴이 보인 프레임이 MIN_VISIBLE_RATIO보다 적다
  - 너무 멀다(눈동자 사이가 MIN_IOD_FOR_ANGLES px 미만, 각도를 믿을 수 없다)
  - 등록 중 머리가 움직였다(각도 표준편차가 MAX_STD_DEG 초과)
with_pose=True면 자세(F3) 기준값도 같은 시간에 잡고, 다음 경우에도 실패한다:
  - 귀·어깨가 보인 프레임이 MIN_VISIBLE_RATIO보다 적다
  - 등록 중 몸이 움직였다(어깨선 각도 표준편차 MAX_STD_DEG 초과, 귀-어깨 비율 변동 MAX_NECK_CV 초과)
  - 어깨가 이미 기울어 있다(MAX_BASE_TILT_DEG 초과). 문서 F2의 "등록 때 자세가 이미 나쁘면" 대응
"""
from dataclasses import dataclass

import numpy as np

from face_tracker import MIN_IOD_FOR_ANGLES

# 초깃값. 녹화 시험(문서 6장)으로 조정한다.
REGISTER_S = 3.0          # 등록 시간(문서: 3∼5초)
MIN_VISIBLE_RATIO = 0.8   # 등록 중 얼굴(자세 등록이면 귀·어깨도)이 보여야 하는 프레임 비율
MAX_STD_DEG = 3.0         # 등록 중 숙임·돌림·어깨선 각도의 표준편차 상한
RETRY_HEAD_STD_DEG = 5.0  # 재측정(마지막 기회)에서 쓰는 머리 각도 표준편차 상한. 말하며 조금 움직여도
                          # 중앙값 기준은 대개 5도 안쪽으로 맞아(공개 영상 시험) 시선 문턱(12∼15도)보다 충분히 작다
MAX_NECK_CV = 0.05        # 등록 중 귀-어깨 비율의 표준편차 ÷ 중앙값 상한
MAX_BASE_TILT_DEG = 5.0   # 등록 때 어깨선이 이보다 기울어 있으면 다시 등록.
                          # 판정 문턱(posture.TILT_DEG = 8도)보다 작아야 한다. 같으면 기울어진 채 등록한 뒤
                          # 바르게 앉아도 기울어짐으로 판정될 수 있다


@dataclass
class Baseline:
    """로봇을 바라볼 때의 머리 각도(도)와 바른 자세 값(자세를 등록하지 않았으면 None)."""
    pitch: float = 0.0
    yaw: float = 0.0
    shoulder_tilt: float | None = None  # 어깨선 각도(도)
    neck_ratio: float | None = None     # 귀-어깨 높이 ÷ 어깨너비


class BaselineRecorder:
    def __init__(self, duration_s=REGISTER_S, with_pose=False):
        self.duration_s = duration_s
        self.with_pose = with_pose
        self.start = None
        self.frames = 0
        self.faces = []
        self.poses = []

    def update(self, face, t, pose=None):
        """프레임마다 부른다. face: FaceResult 또는 None, t: 초, pose: PoseResult 또는 None.
        등록 시간이 다 차면 True."""
        if self.start is None:
            self.start = t
        self.frames += 1
        if face is not None:
            self.faces.append(face)
        if pose is not None:
            self.poses.append(pose)
        return t - self.start >= self.duration_s

    def remaining_s(self, t):
        return 0.0 if self.start is None else max(0.0, self.duration_s - (t - self.start))

    def result(self, with_pose=None, max_head_std=MAX_STD_DEG):
        """(Baseline, None) 또는 (None, 실패 이유). 실패 이유는 화면 표시용 영어 문장.
        with_pose=False면 자세 기준 없이 시선 기준만 본다(자세 등록이 실패했을 때 시선만이라도 쓰기).
        max_head_std: 머리 각도 표준편차 상한(재측정에서는 RETRY_HEAD_STD_DEG로 늦춘다)."""
        with_pose = self.with_pose if with_pose is None else with_pose
        if not self.frames or len(self.faces) / self.frames < MIN_VISIBLE_RATIO:
            return None, "face not visible: face the laptop, within ~1 m"
        if np.median([f.iod_px for f in self.faces]) < MIN_IOD_FOR_ANGLES:
            return None, "too far from camera"
        pitch = np.array([f.pitch for f in self.faces])
        yaw = np.array([f.yaw for f in self.faces])
        if pitch.std() > max_head_std or yaw.std() > max_head_std:
            return None, "head moved: hold still"
        base = Baseline(float(np.median(pitch)), float(np.median(yaw)))
        if not with_pose:
            return base, None

        if len(self.poses) / self.frames < MIN_VISIBLE_RATIO:
            return None, "shoulders not visible: move back (0.8-1 m)"
        tilt = np.array([p.shoulder_tilt for p in self.poses])
        neck = np.array([p.neck_ratio for p in self.poses])
        if tilt.std() > MAX_STD_DEG or neck.std() > MAX_NECK_CV * np.median(neck):
            return None, "body moved: hold still"
        if abs(np.median(tilt)) > MAX_BASE_TILT_DEG:
            return None, "shoulders tilted: sit straight"
        base.shoulder_tilt, base.neck_ratio = float(np.median(tilt)), float(np.median(neck))
        return base, None
