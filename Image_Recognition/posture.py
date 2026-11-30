"""4순위(뒷부분): 자세 판정 (F3 3a·3b)

pose_tracker.py의 지표를 기준 자세(baseline.py)와 비교해 프레임마다 자세를 판정한다.
  - slouch: 구부정·거북목(3a). 귀-어깨 높이 비율이 기준보다 SLOUCH_DROP 이상 줄었다
            정면 카메라는 앞뒤(깊이)를 못 보므로 "기준 대비 변화"로만 판정한다(문서 F3)
  - tilt  : 어깨·몸 기울어짐(3b). 어깨선이 기준보다 TILT_DELTA_DEG 이상 기울었거나,
            기준과 상관없이 TILT_ABS_DEG 이상 기울었다(등록할 때 이미 기울어 있던 경우 대비, 문서 F2 보조)
몸이 안 보이는 프레임은 판정하지 않는다.
프레임 하나의 판정이라 짧게 튈 수 있다. 지속 시간·쿨다운은 6순위(오탐 막기)에서 붙인다.
"""
from dataclasses import dataclass

# 초깃값. 녹화 시험(문서 6장)으로 조정한다.
SLOUCH_DROP = 0.12    # 문서 3.2: 몸 기울기만으로도 약 8% 흔들려서 10~15% 이상 줄어야 구부정으로 본다
TILT_DELTA_DEG = 6.0  # 측정 오차(1~2도)와 자연스러운 흔들림보다 충분히 크게
TILT_ABS_DEG = 10.0


@dataclass
class PostureState:
    slouch_drop: float  # 귀-어깨 높이 비율이 기준보다 줄어든 비율(0.12 = 12% 줄어듦). 6순위의 bad_level로 쓴다
    tilt_delta: float   # 어깨선 각도의 기준 대비 변화(도)
    slouch: bool
    tilt: bool


def classify(pose, base):
    """pose: PoseResult, base: Baseline. 몸이 안 보이면(pose가 None) None."""
    if pose is None:
        return None
    drop = 1.0 - pose.neck_ratio / base.neck_ratio
    delta = pose.shoulder_tilt - base.shoulder_tilt
    return PostureState(
        slouch_drop=drop,
        tilt_delta=delta,
        slouch=drop >= SLOUCH_DROP,
        tilt=abs(delta) >= TILT_DELTA_DEG or abs(pose.shoulder_tilt) >= TILT_ABS_DEG,
    )
