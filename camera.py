"""Thin wrapper around the OpenCV camera with clear errors and guaranteed release."""

from __future__ import annotations

import sys

import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


PERMISSION_HINT = (
    "Could not open the camera. On macOS, allow camera access for the app you run this from "
    "(Terminal, iTerm, VS Code...) in System Settings > Privacy & Security > Camera, "
    "then restart that app. Also check that no other app is using the camera "
    "and that --camera points at the right device."
)


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, max_failures: int = 30):
        self.index = index
        self.width = width
        self.height = height
        self.max_failures = max_failures
        self._cap: cv2.VideoCapture | None = None
        self._failures = 0

    def open(self) -> "Camera":
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.index, backend)
        if not cap.isOpened():
            cap.release()
            raise CameraError(PERMISSION_HINT)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap = cap
        return self

    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None for a transient miss.

        Raises CameraError if the camera keeps failing (unplugged, permission revoked).
        """
        if self._cap is None:
            raise CameraError("Camera is not open")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._failures += 1
            if self._failures >= self.max_failures:
                raise CameraError("The camera stopped delivering frames. " + PERMISSION_HINT)
            return None
        self._failures = 0
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()
