import pytest

from state import HoldDebouncer, State

FPS = 20
DT = 1 / FPS


def feed(d: HoldDebouncer, pattern, start: float = 0.0) -> tuple[State, float]:
    """Feed a sequence of booleans at FPS and return the final state and time."""
    t = start
    state = d.state
    for holding in pattern:
        state = d.update(holding, t)
        t += DT
    return state, t


def test_single_frame_does_not_trigger():
    d = HoldDebouncer()
    assert d.update(True, 0.0) is State.IDLE


def test_sustained_holding_triggers():
    d = HoldDebouncer(on_window=0.5)
    state, _ = feed(d, [True] * (FPS // 2 + 2))
    assert state is State.ALERT


def test_flicker_below_ratio_does_not_trigger():
    d = HoldDebouncer(on_window=0.5, on_ratio=0.6)
    # Held in 1 of every 3 frames (~33%) for 3 seconds.
    state, _ = feed(d, [True, False, False] * FPS)
    assert state is State.IDLE


def test_brief_dropout_keeps_alert():
    d = HoldDebouncer(off_delay=1.5)
    state, t = feed(d, [True] * FPS)
    assert state is State.ALERT
    # Phone missed for 1 second (less than off_delay), then seen again.
    state, t = feed(d, [False] * FPS, start=t)
    assert state is State.ALERT
    state, _ = feed(d, [True], start=t)
    assert state is State.ALERT


def test_releasing_phone_stops_after_off_delay():
    d = HoldDebouncer(off_delay=1.5)
    _, t = feed(d, [True] * FPS)
    state, t = feed(d, [False] * int(1.4 * FPS), start=t)
    assert state is State.ALERT
    state, _ = feed(d, [False] * int(0.2 * FPS), start=t)
    assert state is State.IDLE


def test_does_not_retrigger_immediately_after_release():
    d = HoldDebouncer()
    _, t = feed(d, [True] * FPS)
    _, t = feed(d, [False] * 2 * FPS, start=t)
    assert d.state is State.IDLE
    assert d.update(True, t) is State.IDLE


def test_reset():
    d = HoldDebouncer()
    feed(d, [True] * FPS)
    d.reset()
    assert d.state is State.IDLE


@pytest.mark.parametrize(
    "kwargs",
    [{"on_window": 0}, {"on_ratio": 0}, {"on_ratio": 1.5}, {"off_delay": -1}],
)
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        HoldDebouncer(**kwargs)
