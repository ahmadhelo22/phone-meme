"""Runs the real YOLO models on the CPU, as on a machine without a graphics card."""

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

import main
from config import MODEL_PRESETS, MODELS_DIR
from detector import Detection, PhoneHoldDetector

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def cpu_detector():
    preset = MODEL_PRESETS["cpu"]
    return PhoneHoldDetector(
        phone_model=str(MODELS_DIR / preset["phone_model"]),
        pose_model=str(MODELS_DIR / preset["pose_model"]),
        phone_imgsz=preset["phone_imgsz"],
        device="cpu",
    )


@pytest.mark.parametrize("image", ["bus.jpg", "zidane.jpg"])
def test_detector_runs_on_cpu(cpu_detector, image):
    det = cpu_detector.detect(cv2.imread(str(ASSETS / image)))
    assert isinstance(det, Detection)
    assert not det.holding  # nobody holds a phone in these photos


def test_pose_finds_wrists_on_cpu(cpu_detector):
    xy, conf = cpu_detector._detect_poses(cv2.imread(str(ASSETS / "zidane.jpg")))
    assert xy.shape[1:] == (17, 2) and (conf[:, 9:11] > 0.3).any()


def test_full_run_with_real_models(monkeypatch, tmp_path, capsys):
    frames = iter([cv2.resize(cv2.imread(str(ASSETS / "zidane.jpg")), (1280, 720))] * 5)

    class OneShotCamera:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self):
            frame = next(frames, None)
            if frame is None:
                raise KeyboardInterrupt
            return frame

    monkeypatch.setattr(main, "Camera", OneShotCamera)
    monkeypatch.setattr(main.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(main.cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(main.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(main, "window_closed", lambda name: False)
    cfg = main.parse_args(["--models", "cpu"])
    cfg.cache_dir, cfg.device = tmp_path, "cpu"
    assert main.run(cfg) == 0
    out = capsys.readouterr().out
    assert "for cpu" in out and "Bye." in out
