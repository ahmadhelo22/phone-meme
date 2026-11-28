"""Debouncing state machine: turns noisy per-frame detections into a stable on/off signal.

Pure logic with no camera, model or audio, so it is easy to test. Timestamps are passed in
by the caller (seconds, monotonic).
"""

from __future__ import annotations

from collections import deque
from enum import Enum


class State(Enum):
    IDLE = "idle"
    ALERT = "alert"


class HoldDebouncer:
    """IDLE -> ALERT when the phone was held in at least `on_ratio` of the frames over the
    last `on_window` seconds. ALERT -> IDLE once no phone was held for `off_delay` seconds.
    """

    def __init__(self, on_window: float = 0.5, on_ratio: float = 0.6, off_delay: float = 1.5):
        if on_window <= 0:
            raise ValueError("on_window must be > 0")
        if not 0 < on_ratio <= 1:
            raise ValueError("on_ratio must be in (0, 1]")
        if off_delay <= 0:
            raise ValueError("off_delay must be > 0")
        self.on_window = on_window
        self.on_ratio = on_ratio
        self.off_delay = off_delay
        self.state = State.IDLE
        self._history: deque[tuple[float, bool]] = deque()
        self._last_held: float | None = None

    def reset(self) -> None:
        self.state = State.IDLE
        self._history.clear()
        self._last_held = None

    def update(self, holding: bool, now: float) -> State:
        self._history.append((now, holding))
        # Keep exactly one sample at or beyond the window edge so we know the window is full.
        while len(self._history) > 1 and now - self._history[1][0] >= self.on_window:
            self._history.popleft()
        if holding:
            self._last_held = now

        if self.state is State.IDLE:
            window_full = now - self._history[0][0] >= self.on_window
            if window_full:
                held = sum(1 for _, h in self._history if h)
                if held / len(self._history) >= self.on_ratio:
                    self.state = State.ALERT
        else:
            if self._last_held is None or now - self._last_held >= self.off_delay:
                self.state = State.IDLE
                self._history.clear()
        return self.state
