import os
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ["SDL_AUDIODRIVER"] = "dummy"  # no real sound during tests

from media import ClipPlayer, MediaError, VideoClip, collect_videos, extract_audio, overlay_clip  # noqa: E402

VIDEOS_DIR = Path(__file__).resolve().parent.parent / "assets" / "videos"
FPS = 10


def make_video(path: Path, frames: int = 20, size=(64, 48)) -> Path:
    """Silent test video whose frame i is filled with gray level i * 10."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for i in range(frames):
        writer.write(np.full((h, w, 3), i * 10, dtype=np.uint8))
    writer.release()
    return path


def level(frame) -> int:
    return round(float(frame.mean()) / 10)


def test_collect_videos(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"")
    (tmp_path / "b.MOV").write_bytes(b"")
    (tmp_path / "notes.txt").write_text("hi")
    assert [p.name for p in collect_videos([tmp_path])] == ["a.mp4", "b.MOV"]
    with pytest.raises(MediaError):
        collect_videos([tmp_path / "missing.mp4"])
    with pytest.raises(MediaError):
        collect_videos([])


def test_frame_at_follows_time_and_skips(tmp_path):
    clip = VideoClip(make_video(tmp_path / "v.mp4"), audio=None)
    assert clip.duration == pytest.approx(2.0)
    assert level(clip.frame_at(0.0)) == 0
    assert level(clip.frame_at(0.55)) == 5  # skips frames 1-4
    assert level(clip.frame_at(0.55)) == 5  # same time, same frame
    assert level(clip.frame_at(1.95)) == 19
    assert level(clip.frame_at(0.1)) == 1  # going back rewinds
    clip.close()


def test_player_loops_and_stops(tmp_path):
    clip = VideoClip(make_video(tmp_path / "v.mp4"), audio=None)
    player = ClipPlayer([clip])
    try:
        assert player.frame(0.0) is None
        player.start(100.0)
        assert level(player.frame(100.5)) == 5
        # Past the 2 s end: video and sound restart together from frame 0 at that moment.
        assert level(player.frame(102.3)) == 0
        assert level(player.frame(102.8)) == 5
        player.stop()
        assert not player.playing and player.frame(103.0) is None
    finally:
        player.close()


def test_player_takes_turns(tmp_path):
    clips = [VideoClip(make_video(tmp_path / f"{i}.mp4"), audio=None) for i in range(2)]
    player = ClipPlayer(clips)
    try:
        order = []
        for _ in range(5):
            order.append(player.start(0.0).name)
            assert player.start(1.0).name == order[-1]  # same clip while still playing
            player.stop()
        assert order == ["0.mp4", "1.mp4", "0.mp4", "1.mp4", "0.mp4"]
    finally:
        player.close()


def test_extract_audio_real_and_silent(tmp_path):
    real = sorted(VIDEOS_DIR.glob("*.mp4"))[0]
    wav = extract_audio(real, tmp_path)
    assert wav is not None and wav.stat().st_size > 100_000
    assert extract_audio(real, tmp_path) == wav  # cached
    assert extract_audio(make_video(tmp_path / "silent.mp4"), tmp_path) is None


@pytest.mark.parametrize("position", ["right", "left", "center"])
def test_overlay_keeps_aspect_and_stays_inside(position):
    frame = np.zeros((720, 1280, 3), np.uint8)
    clip = np.full((854, 480, 3), 200, np.uint8)
    x, y, w, h = overlay_clip(frame, clip, height_ratio=0.8, position=position)
    assert h == 576 and abs(w / h - 480 / 854) < 0.01
    assert 0 <= x and x + w <= 1280 and 0 <= y and y + h <= 720
    assert frame[y + h // 2, x + w // 2].tolist() == [200, 200, 200]


def test_overlay_wide_clip_is_limited_by_width():
    frame = np.zeros((720, 1280, 3), np.uint8)
    x, y, w, h = overlay_clip(frame, np.zeros((100, 1000, 3), np.uint8), height_ratio=1.0)
    assert w == 1280 - 40 and x >= 0


def test_non_ascii_video_path(tmp_path):
    """Folder and file names with Arabic letters and spaces, common on Windows desktops."""
    folder = tmp_path / "مشروع تجربة"
    folder.mkdir()
    video = folder / "قوم اقرا.mp4"
    video.write_bytes((VIDEOS_DIR / "clip1.mp4").read_bytes())
    clip = VideoClip(video, extract_audio(video, folder / ".cache"))
    try:
        assert clip.audio is not None and clip.audio.exists()
        assert clip.frame_at(1.0) is not None
    finally:
        clip.close()
