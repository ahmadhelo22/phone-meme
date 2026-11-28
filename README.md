# Phone Meme 📱🔊

[![tests](https://github.com/ahmadhelo22/phone-meme/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmadhelo22/phone-meme/actions/workflows/tests.yml)

Watches the camera and, while you hold your phone, plays a meme video (with its sound) inside
the camera frame, looped. The videos in `assets/videos/` take turns in name order (clip1, then
clip2 the next time, and so on). Put the phone down and it stops. Drop more `.mp4`/`.mov` files
in that folder to add them to the rotation.

Works on **Windows, macOS and Linux** (tested on all three with Python 3.12 and 3.13).

## Setup

Needs Python 3.10+ and a webcam.

**Windows** (PowerShell or Command Prompt):

```bat
git clone https://github.com/ahmadhelo22/phone-meme.git
cd phone-meme
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
git clone https://github.com/ahmadhelo22/phone-meme.git
cd phone-meme
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The detection models download into `models/` automatically the first time you run it.

## Run

With the virtual environment active (see Setup):

```bash
python main.py
```

Quit with `q` or `Esc` in the window (or `Ctrl+C` with `--no-preview`).

Options: `--camera 1`, `--videos a.mp4 some_folder/`, `--position left|center|right`, `--size 0.6`,
`--volume 0.5`, `--off-delay 2`, `--models auto|gpu|cpu`,
`--any-phone` (trigger even when no hand is near the phone), `--no-preview` (no camera window; the video pops up in its own window).
All other settings (confidence thresholds, debounce timing) live in `config.py`.

### Speed: GPU vs CPU

It picks the models for your hardware on its own (`--models auto`):

| Hardware | Models | |
|---|---|---|
| Mac with Apple Silicon, or NVIDIA GPU with CUDA | medium phone model at 960 px | more accurate on small phones |
| CPU only (most Windows laptops) | small phone model at 640 px | stays smooth without a GPU |

Windows users with an NVIDIA card can get the GPU version of PyTorch from
[pytorch.org](https://pytorch.org/get-started/locally/); without it, the CPU models are used.

## Camera permission

- **Windows:** Settings → Privacy & security → Camera → turn on *Let desktop apps access your camera*.
- **macOS:** System Settings → Privacy & Security → Camera → allow the app you run it from
  (Terminal, iTerm, VS Code...), then restart that app.
- **Linux:** your user needs access to `/dev/video*` (usually the `video` group).

## How it works

| File | Job |
|---|---|
| `camera.py` | Opens the camera with the best backend for the OS (DirectShow on Windows), reports permission problems clearly |
| `detector.py` | YOLO finds the phone; YOLO-pose finds wrists and estimates the hand from the forearm; a hand near the phone = holding |
| `state.py` | Debounces per-frame results so the video doesn't flicker on and off |
| `media.py` | Picks the next video in turn, plays it with its sound (extracted once with ffmpeg, cached in `assets/.cache/`), keeps both in sync, draws it inside the camera frame |
| `main.py` | Ties it together and draws the preview |

Everything runs locally; no frames are saved or sent anywhere.

## Tests

```bash
python -m pytest
```

They need no webcam: the camera and detector are faked for the end-to-end runs, and the
`models` tests run the real YOLO models on the CPU. GitHub Actions runs them on Windows, macOS
and Linux on every push.
