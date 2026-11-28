import cv2
import numpy as np
import pytest

import camera
from camera import Camera, CameraError, camera_backends, permission_hint


def test_windows_tries_directshow_first_then_falls_back():
    assert camera_backends("win32") == [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]


def test_macos_and_linux_backends():
    assert camera_backends("darwin") == [cv2.CAP_AVFOUNDATION]
    assert camera_backends("linux")[0] == cv2.CAP_V4L2


@pytest.mark.parametrize("platform, words", [
    ("win32", "Let desktop apps access your camera"),
    ("darwin", "System Settings > Privacy & Security > Camera"),
    ("linux", "/dev/video"),
])
def test_permission_hint_matches_os(platform, words):
    assert words in permission_hint(platform)


class FakeCapture:
    """Opens only for the backends in `working`; returns frames until `frames` run out."""

    working: set = set()
    frames: list = []
    opened_with: list = []

    def __init__(self, index, backend):
        self.backend = backend
        self.released = False
        FakeCapture.opened_with.append(backend)

    def isOpened(self):
        return self.backend in FakeCapture.working

    def set(self, *_):
        return True

    def read(self):
        if FakeCapture.frames:
            return True, FakeCapture.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


@pytest.fixture
def fake_cv(monkeypatch):
    FakeCapture.working, FakeCapture.frames, FakeCapture.opened_with = set(), [], []
    monkeypatch.setattr(camera.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(camera.sys, "platform", "win32")
    return FakeCapture


def test_open_falls_back_when_directshow_fails(fake_cv):
    fake_cv.working = {cv2.CAP_MSMF}
    with Camera(0) as cam:
        assert cam._cap.backend == cv2.CAP_MSMF
    assert fake_cv.opened_with == [cv2.CAP_DSHOW, cv2.CAP_MSMF]


def test_open_raises_with_windows_hint_when_nothing_opens(fake_cv):
    with pytest.raises(CameraError, match="Let desktop apps access your camera"):
        Camera(0).open()


def test_read_tolerates_misses_then_gives_up(fake_cv):
    fake_cv.working = {cv2.CAP_DSHOW}
    frame = np.zeros((4, 4, 3), np.uint8)
    fake_cv.frames = [frame]
    cam = Camera(0, max_failures=3).open()
    assert cam.read() is frame
    assert cam.read() is None and cam.read() is None
    with pytest.raises(CameraError):
        cam.read()
    cam.close()
