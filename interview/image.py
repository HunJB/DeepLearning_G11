"""이미지 모듈 연결 (Image_Recognition/vision.py)

Image_Recognition은 패키지가 아니라 파일끼리 바로 import하는 폴더라, 그 폴더를 import 경로에 더해 불러온다.
--no-vision(웹캠 없이 흐름만 확인)일 때는 같은 메서드를 가진 NullVision을 쓴다. 지표가 모두 None이 된다.
"""
import sys
from pathlib import Path

IMAGE_DIR = Path(__file__).resolve().parent.parent / "Image_Recognition"
if str(IMAGE_DIR) not in sys.path:
    sys.path.append(str(IMAGE_DIR))

from camera import CameraError  # noqa: E402
from export import interview_text  # noqa: E402
from vision import Vision, calibration_hint  # noqa: E402

__all__ = ["CameraError", "NullVision", "Vision", "calibration_hint", "create_vision", "interview_text"]


class NullVision:
    """카메라 없이 흐름만 확인할 때 쓰는 대역. vision.Vision과 같은 메서드, 지표는 모두 None."""
    enabled = False  # 통합 흐름은 이것을 보고 캘리브레이션·복장 점검을 건너뛴다

    def __init__(self):
        self.answers = []
        self.index = None

    def start(self):
        pass

    def stop(self):
        pass

    def calibrate(self, allow_gaze_only=False):
        return {"ok": False, "posture": False, "reason": "vision disabled"}

    def snapshot(self, quality=90):
        return None

    def begin_answer(self, index):
        self.index = index

    def end_answer(self):
        if self.index is None:
            return None
        m = {"index": self.index, "duration_s": 0.0, "front_ratio": None, "off_screen_s": None,
             "posture_off_seconds": None}
        self.answers.append(m)
        self.index = None
        return m

    def forget_answer(self, index):
        self.answers = [a for a in self.answers if a["index"] != index]

    def summary(self):
        return {"duration_s": 0.0, "front_ratio": None, "off_screen_s": None, "posture_off_seconds": None,
                "posture_enabled": False, "error": None, "answers": list(self.answers)}


def create_vision(enabled=True, camera_index=0):
    return Vision(camera_index) if enabled else NullVision()
