import os

# No real sound output during tests (CI machines have no audio device).
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
