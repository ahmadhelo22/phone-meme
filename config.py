"""All tunable settings in one place."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    # Camera
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    mirror: bool = True  # flip horizontally so the preview feels like a mirror

    # Models (downloaded automatically by ultralytics on first run)
    phone_model: str = "yolo11m.pt"  # medium model: much better on small, half-covered phones
    phone_imgsz: int = 960  # larger input size keeps the phone big enough to detect
    pose_model: str = "yolo11s-pose.pt"
    pose_imgsz: int = 640
    phone_conf: float = 0.25  # low on purpose: the debouncer filters out one-frame noise
    count_remote_as_phone: bool = True  # YOLO often calls a hand-held phone a "remote"
    max_phone_area: float = 0.25  # ignore "phones" bigger than this fraction of the frame
    wrist_conf: float = 0.3  # minimum confidence for elbow/wrist keypoints
    hand_extend: float = 0.35  # hand centre = wrist + this * (wrist - elbow)
    # A hand point counts as holding the phone if it lies inside the phone box grown by
    # this many phone-sizes on each side.
    hold_margin: float = 0.7
    require_hand: bool = True  # False: any visible phone triggers the sound

    # Debouncing
    on_window: float = 0.5  # seconds of history used to decide "started holding"
    on_ratio: float = 0.5  # fraction of frames in that window that must show holding
    off_delay: float = 1.5  # seconds without holding before the sound stops

    # Meme videos: the videos in these folders/files take turns in name order (clip1, clip2,
    # clip1, ...), each played with its own sound inside the camera frame.
    videos: list[Path] = field(default_factory=lambda: [PROJECT_DIR / "assets" / "videos"])
    cache_dir: Path = PROJECT_DIR / "assets" / ".cache"  # sound extracted from the videos
    video_height: float = 0.8  # fraction of the camera frame height
    video_position: str = "right"  # "right", "left" or "center"
    volume: float = 1.0

    # UI
    show_preview: bool = True
