"""Meme clips: a video shown inside the camera frame with its own sound, kept in sync and looped.

OpenCV decodes the picture and pygame plays the sound. The sound is pulled out of the video
once with ffmpeg and cached in assets/.cache/. Both are driven by the same clock: the video
frame is chosen from the time elapsed since the clip started, and at the end of the clip the
video and the sound restart together, so they never drift apart.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}


class MediaError(RuntimeError):
    pass


def collect_videos(paths: Iterable[Path]) -> list[Path]:
    """Expand files and folders into a sorted list of video files."""
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found.extend(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS)
        elif p.is_file():
            found.append(p)
        else:
            raise MediaError(f"Video not found: {p}")
    if not found:
        raise MediaError("No videos found. Put .mp4/.mov files in assets/videos/.")
    return sorted(set(found))


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001
        raise MediaError("ffmpeg is needed to read the sound from videos: pip install imageio-ffmpeg") from e


def extract_audio(video: Path, cache_dir: Path) -> Path | None:
    """Write the video's sound to a cached .wav. Returns None if the video has no sound."""
    out = cache_dir / f"{video.stem}.wav"
    if out.exists() and out.stat().st_mtime >= video.stat().st_mtime:
        return out
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".partial.wav")
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-i", str(video),
           "-map", "0:a:0?", "-vn", "-ac", "2", "-ar", "44100", str(tmp)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        if "does not contain any stream" in result.stderr:
            return None
        raise MediaError(f"Could not read the sound from {video.name}: {result.stderr.strip()}")
    tmp.replace(out)
    return out


class VideoClip:
    """Sequential frame access by time, cheap enough to call every camera frame."""

    def __init__(self, path: Path, audio: Path | None):
        self.path = Path(path)
        self.audio = audio
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise MediaError(f"Could not open video {self.path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.frame_count <= 0:
            raise MediaError(f"Video has no frames: {self.path}")
        self.duration = self.frame_count / self.fps
        self._next = 0  # index of the next frame grab() would return
        self._frame: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self.path.name

    def rewind(self) -> None:
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._next = 0
        self._frame = None

    def frame_at(self, t: float) -> np.ndarray | None:
        """The frame showing at `t` seconds. Skips frames if the caller is slower than the video."""
        target = min(max(int(t * self.fps), 0), self.frame_count - 1)
        if target < self._next - 1:
            self.rewind()
        grabbed = False
        while self._next <= target:
            if not self._cap.grab():
                break  # metadata frame count can be slightly off; keep the last good frame
            self._next += 1
            grabbed = True
        if grabbed:
            ok, frame = self._cap.retrieve()
            if ok:
                self._frame = frame
        return self._frame

    def close(self) -> None:
        self._cap.release()


class ClipPlayer:
    """Clips take turns: each start() plays the next clip in order (clip1, clip2, clip1, ...)
    with its sound, looping it until stop()."""

    def __init__(self, clips: list[VideoClip], volume: float = 1.0):
        if not clips:
            raise MediaError("No clips to play")
        self.clips = clips
        self._next_index = 0
        self.current: VideoClip | None = None
        self._t0 = 0.0
        try:
            pygame.mixer.init()
        except pygame.error as e:
            raise MediaError(f"Could not open the audio device: {e}") from e
        for clip in clips:  # fail at startup, not mid-meme, if a sound is broken
            if clip.audio is not None:
                try:
                    pygame.mixer.music.load(str(clip.audio))
                except pygame.error as e:
                    raise MediaError(f"Could not load the sound of {clip.name}: {e}") from e
        pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))

    @classmethod
    def from_paths(cls, paths: Iterable[Path], cache_dir: Path, volume: float = 1.0) -> "ClipPlayer":
        clips = [VideoClip(v, extract_audio(v, cache_dir)) for v in collect_videos(paths)]
        return cls(clips, volume)

    @property
    def playing(self) -> bool:
        return self.current is not None

    def start(self, now: float) -> VideoClip:
        """Start the next clip in turn. Does nothing if one is already playing."""
        if self.current is None:
            self.current = self.clips[self._next_index]
            self._next_index = (self._next_index + 1) % len(self.clips)
            self._restart(now)
        return self.current

    def _restart(self, now: float) -> None:
        self.current.rewind()
        if self.current.audio is not None:
            pygame.mixer.music.load(str(self.current.audio))
            pygame.mixer.music.play()
        else:
            pygame.mixer.music.stop()
        self._t0 = now

    def frame(self, now: float) -> np.ndarray | None:
        """The current video frame, looping video and sound together at the end of the clip."""
        if self.current is None:
            return None
        if now - self._t0 >= self.current.duration:
            self._restart(now)
        return self.current.frame_at(now - self._t0)

    def stop(self) -> None:
        if self.current is not None:
            pygame.mixer.music.stop()
            self.current = None

    def close(self) -> None:
        self.stop()
        for clip in self.clips:
            clip.close()
        if pygame.mixer.get_init():
            pygame.mixer.quit()


def overlay_clip(
    frame: np.ndarray,
    clip_frame: np.ndarray,
    height_ratio: float = 0.8,
    position: str = "right",
    margin: int = 20,
    border: int = 4,
) -> tuple[int, int, int, int]:
    """Draw `clip_frame` inside `frame` (in place), keeping its aspect ratio.

    Returns the (x, y, w, h) of the placed video.
    """
    fh, fw = frame.shape[:2]
    ch, cw = clip_frame.shape[:2]
    h = int(fh * height_ratio)
    w = int(cw * h / ch)
    max_w = fw - 2 * margin
    if w > max_w:
        w = max_w
        h = int(ch * w / cw)
    if position == "left":
        x = margin
    elif position == "center":
        x = (fw - w) // 2
    else:
        x = fw - w - margin
    y = (fh - h) // 2
    resized = cv2.resize(clip_frame, (w, h), interpolation=cv2.INTER_AREA)
    if border > 0:
        cv2.rectangle(frame, (x - border, y - border), (x + w + border - 1, y + h + border - 1),
                      (255, 255, 255), -1)
    frame[y:y + h, x:x + w] = resized
    return x, y, w, h
