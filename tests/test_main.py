"""End-to-end runs of the main loop with a fake camera and detector (no webcam needed)."""

import itertools

import cv2
import numpy as np
import pytest

import main
from config import MODEL_PRESETS, PROJECT_DIR
from detector import Detection


def test_parse_args_defaults_and_options():
    cfg = main.parse_args([])
    assert cfg.models == "auto" and cfg.show_preview and cfg.require_hand
    cfg = main.parse_args(["--models", "cpu", "--no-preview", "--any-phone", "--position", "left"])
    assert (cfg.models, cfg.show_preview, cfg.require_hand, cfg.video_position) == ("cpu", False, False, "left")


def test_parse_args_rejects_bad_size():
    with pytest.raises(SystemExit):
        main.parse_args(["--size", "3"])


@pytest.mark.parametrize("models, device, expected", [
    ("auto", "cpu", "cpu"), ("auto", "cuda", "gpu"), ("auto", "mps", "gpu"), ("gpu", "cpu", "gpu"),
])
def test_resolve_models(models, device, expected):
    assert main.resolve_models(models, device) == MODEL_PRESETS[expected]


class FakeCamera:
    """Yields `n` blank frames, then raises KeyboardInterrupt like Ctrl+C."""

    def __init__(self, n):
        self.n = n

    def __call__(self, *args, **kwargs):
        self.frames = iter(range(self.n))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def read(self):
        if next(self.frames, None) is None:
            raise KeyboardInterrupt
        return np.zeros((720, 1280, 3), np.uint8)


class FakeDetector:
    """Phone held for frames 5-39, not held otherwise."""

    device = "cpu"

    def __init__(self, **kwargs):
        self.i = 0

    def detect(self, frame):
        self.i += 1
        return Detection(holding=5 <= self.i < 40)


@pytest.fixture
def patched(monkeypatch, tmp_path):
    clock = itertools.count(0, 0.05)  # every frame is 50 ms later
    monkeypatch.setattr(main.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(main, "Camera", FakeCamera(80))
    monkeypatch.setattr(main, "PhoneHoldDetector", FakeDetector)
    shown = []
    monkeypatch.setattr(main.cv2, "imshow", lambda name, img: shown.append((name, img.shape)))
    monkeypatch.setattr(main.cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(main.cv2, "destroyWindow", lambda name: None)
    monkeypatch.setattr(main.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(main, "window_closed", lambda name: False)
    cfg = main.parse_args([])
    cfg.cache_dir = tmp_path
    cfg.device = "cpu"
    return cfg, shown


def test_run_with_preview_plays_then_stops_video(patched, capsys):
    cfg, shown = patched
    assert main.run(cfg) == 0
    out = capsys.readouterr().out
    assert "Phone detected, playing clip1.mp4." in out
    assert "Phone released, video stopped." in out
    assert out.strip().endswith("Bye.")
    assert len(shown) == 80 and all(name == main.WINDOW for name, _ in shown)


def test_run_without_preview_pops_up_video_window(patched, capsys):
    cfg, shown = patched
    cfg.show_preview = False
    assert main.run(cfg) == 0
    assert "Phone detected" in capsys.readouterr().out
    assert shown and all(name == main.MEME_WINDOW for name, _ in shown)
    assert len(shown) < 80  # only while the video is playing


def test_run_reports_missing_videos(tmp_path, capsys):
    cfg = main.parse_args(["--videos", str(tmp_path / "nope")])
    assert main.run(cfg) == 1
    assert "Video not found" in capsys.readouterr().err


def test_draw_overlay_on_real_clip_frame():
    cfg = main.parse_args([])
    frame = np.zeros((720, 1280, 3), np.uint8)
    clip = cv2.VideoCapture(str(PROJECT_DIR / "assets" / "videos" / "clip1.mp4"))
    ok, clip_frame = clip.read()
    clip.release()
    assert ok
    main.draw_overlay(frame, Detection(), main.State.ALERT, 30.0, clip_frame, cfg)
    assert frame[10, 10].tolist() == list(main.RED)  # banner
    assert frame[72:648, 900:1260].any()  # video drawn on the right
