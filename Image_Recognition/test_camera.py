"""camera.py 시험. 가짜 웹캠으로 해상도 요청과 경고를 확인한다(실제 웹캠 불필요)."""
import cv2
import pytest

import camera


class FakeCap:
    """요청한 해상도 중 지원하는 것만 받아들이는 가짜 웹캠."""

    def __init__(self, max_size, opened=True, frames=True):
        self.max_w, self.max_h = max_size
        self.opened = opened
        self.frames = frames
        self.released = False
        self.props = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.props[prop] = min(value, self.max_w)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.props[prop] = min(value, self.max_h)
        return True

    def get(self, prop):
        return self.props.get(prop, 0)

    def read(self):
        return self.frames, None

    def release(self):
        self.released = True


def use(monkeypatch, cap):
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda index: cap)


def test_requests_720p(monkeypatch, capsys):
    use(monkeypatch, FakeCap((1920, 1080)))
    _, size = camera.open_camera()
    assert size == (1280, 720)
    assert "경고" not in capsys.readouterr().out


def test_warns_when_camera_gives_less(monkeypatch, capsys):
    use(monkeypatch, FakeCap((640, 480)))
    _, size = camera.open_camera()
    assert size == (640, 480)
    assert "경고" in capsys.readouterr().out


def test_error_when_camera_busy(monkeypatch):
    use(monkeypatch, FakeCap((1280, 720), opened=False))
    with pytest.raises(camera.CameraError):
        camera.open_camera()


def test_error_when_no_frames(monkeypatch):
    # macOS 권한이 없을 때처럼 열리기는 하지만 영상이 오지 않는다
    cap = FakeCap((1280, 720), frames=False)
    use(monkeypatch, cap)
    with pytest.raises(camera.CameraError, match="권한"):
        camera.open_camera()
    assert cap.released
