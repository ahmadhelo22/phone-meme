"""Phone meme: plays a meme video (with its sound) inside the camera frame while you hold your phone.

Run (with the project's virtual environment active):
      python main.py          (press q or Esc in the window to quit)
      python main.py --help
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from camera import Camera, CameraError
from config import MODEL_PRESETS, MODELS_DIR, Config
from detector import COCO_CELL_PHONE, COCO_REMOTE, Detection, PhoneHoldDetector, pick_device
from media import ClipPlayer, MediaError, overlay_clip
from state import HoldDebouncer, State

WINDOW = "Phone Meme (q to quit)"
MEME_WINDOW = "Put the phone down"
RED, GREEN, GREY, WHITE = (40, 40, 230), (80, 200, 80), (160, 160, 160), (255, 255, 255)


def parse_args(argv: list[str] | None = None) -> Config:
    cfg = Config()
    p = argparse.ArgumentParser(description="Plays a meme video while you hold your phone.")
    p.add_argument("--camera", type=int, default=cfg.camera_index, help="camera index (default 0)")
    p.add_argument("--videos", type=Path, nargs="+", default=cfg.videos,
                   help="video files and/or folders; they take turns in name order "
                        "(default: assets/videos)")
    p.add_argument("--position", choices=["right", "left", "center"], default=cfg.video_position,
                   help="where the video sits inside the camera frame")
    p.add_argument("--size", type=float, default=cfg.video_height,
                   help="video height as a fraction of the camera frame (default 0.8)")
    p.add_argument("--volume", type=float, default=cfg.volume, help="0.0 to 1.0")
    p.add_argument("--off-delay", type=float, default=cfg.off_delay,
                   help="seconds without the phone before the video stops")
    p.add_argument("--any-phone", action="store_true",
                   help="trigger on any visible phone, even if no hand is near it")
    p.add_argument("--models", choices=["auto", *MODEL_PRESETS], default=cfg.models,
                   help="model size: 'gpu' (bigger, more accurate), 'cpu' (lighter, faster without "
                        "a graphics card) or 'auto' to pick from the hardware (default)")
    p.add_argument("--no-preview", action="store_true",
                   help="hide the camera window; the video pops up in its own window instead")
    a = p.parse_args(argv)
    if not 0.1 <= a.size <= 1.0:
        p.error("--size must be between 0.1 and 1.0")
    cfg.camera_index = a.camera
    cfg.videos = a.videos
    cfg.video_position = a.position
    cfg.video_height = a.size
    cfg.volume = a.volume
    cfg.off_delay = a.off_delay
    cfg.require_hand = not a.any_phone
    cfg.show_preview = not a.no_preview
    cfg.models = a.models
    return cfg


def resolve_models(models: str, device: str) -> dict:
    """The model preset to use: the requested one, or for 'auto' the one that fits the device."""
    if models == "auto":
        models = "cpu" if device == "cpu" else "gpu"
    return MODEL_PRESETS[models]


def draw_overlay(frame, det: Detection, state: State, fps: float, clip_frame, cfg: Config) -> None:
    for phone in det.phones:
        color = RED if phone is det.held_phone else GREY
        cv2.rectangle(frame, (int(phone.x1), int(phone.y1)), (int(phone.x2), int(phone.y2)), color, 3)
        cv2.putText(frame, f"phone {phone.conf:.2f}", (int(phone.x1), int(phone.y1) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    for x, y in det.hands:
        cv2.circle(frame, (int(x), int(y)), 8, GREEN, -1)

    if clip_frame is not None:
        overlay_clip(frame, clip_frame, cfg.video_height, cfg.video_position)

    alert = state is State.ALERT
    banner = "PUT THE PHONE DOWN!" if alert else "All good"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), RED if alert else (60, 60, 60), -1)
    cv2.putText(frame, banner, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, WHITE, 2)
    cv2.putText(frame, f"{fps:4.1f} fps", (frame.shape[1] - 130, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)


def window_closed(name: str) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run(cfg: Config) -> int:
    try:
        player = ClipPlayer.from_paths(cfg.videos, cfg.cache_dir, cfg.volume)
    except MediaError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(f"{len(player.clips)} video(s): " + ", ".join(c.name for c in player.clips))

    device = cfg.device or pick_device()
    preset = resolve_models(cfg.models, device)
    print(f"Loading models {preset['phone_model']} + {preset['pose_model']} for {device} "
          "(the first run downloads them)...")
    classes = (COCO_CELL_PHONE, COCO_REMOTE) if cfg.count_remote_as_phone else (COCO_CELL_PHONE,)
    detector = PhoneHoldDetector(
        phone_model=str(MODELS_DIR / preset["phone_model"]),
        pose_model=str(MODELS_DIR / preset["pose_model"]),
        phone_imgsz=preset["phone_imgsz"],
        pose_imgsz=cfg.pose_imgsz,
        device=device,
        phone_classes=classes,
        phone_conf=cfg.phone_conf,
        max_phone_area=cfg.max_phone_area,
        wrist_conf=cfg.wrist_conf,
        hand_extend=cfg.hand_extend,
        hold_margin=cfg.hold_margin,
        require_hand=cfg.require_hand,
    )
    debouncer = HoldDebouncer(cfg.on_window, cfg.on_ratio, cfg.off_delay)
    print(f"Running on {detector.device}. "
          + ("Press q or Esc in the window to quit." if cfg.show_preview else "Press Ctrl+C to quit."))

    fps, last = 0.0, time.monotonic()
    meme_window_open = False
    try:
        with Camera(cfg.camera_index, cfg.frame_width, cfg.frame_height) as cam:
            while True:
                frame = cam.read()
                if frame is None:
                    continue
                if cfg.mirror:
                    frame = cv2.flip(frame, 1)

                det = detector.detect(frame)  # always on the raw frame, before anything is drawn
                now = time.monotonic()
                previous = debouncer.state
                state = debouncer.update(det.holding, now)

                if state is not previous:
                    if state is State.ALERT:
                        clip = player.start(now)
                        print(f"Phone detected, playing {clip.name}.")
                    else:
                        player.stop()
                        print("Phone released, video stopped.")
                clip_frame = player.frame(now)

                dt = now - last
                last = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1 / dt) if fps else 1 / dt

                if cfg.show_preview:
                    draw_overlay(frame, det, state, fps, clip_frame, cfg)
                    cv2.imshow(WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27) or window_closed(WINDOW):
                        break
                else:
                    if clip_frame is not None:
                        cv2.imshow(MEME_WINDOW, clip_frame)
                        meme_window_open = True
                    elif meme_window_open:
                        cv2.destroyWindow(MEME_WINDOW)
                        meme_window_open = False
                    cv2.waitKey(1)
    except CameraError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        player.close()
        cv2.destroyAllWindows()
    print("Bye.")
    return 0


if __name__ == "__main__":
    # Video names may contain characters the Windows console code page can't print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    sys.exit(run(parse_args()))
