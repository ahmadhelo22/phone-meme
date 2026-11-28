import numpy as np

from detector import Box, find_held_phone, hand_points


def test_wrist_just_below_phone_counts_as_holding():
    phone = Box(100, 100, 150, 200, 0.9)  # 50x100 phone
    assert find_held_phone([phone], [(125, 240)], margin=0.8) is phone


def test_far_wrist_does_not_count():
    phone = Box(100, 100, 150, 200, 0.9)
    assert find_held_phone([phone], [(600, 500)], margin=0.8) is None


def test_no_wrists_means_not_held():
    assert find_held_phone([Box(0, 0, 10, 10, 0.9)], [], margin=0.8) is None


def test_prefers_most_confident_held_phone():
    weak = Box(0, 0, 50, 100, 0.4)
    strong = Box(10, 10, 60, 110, 0.9)
    assert find_held_phone([weak, strong], [(30, 120)], margin=0.8) is strong



def _person(elbow=None, wrist=None, conf=0.9):
    xy = np.zeros((1, 17, 2))
    c = np.zeros((1, 17))
    if elbow:
        xy[0, 7] = elbow
        c[0, 7] = conf
    if wrist:
        xy[0, 9] = wrist
        c[0, 9] = conf
    return xy, c


def test_hand_point_extends_forearm_past_wrist():
    xy, c = _person(elbow=(100, 300), wrist=(100, 200))
    pts = hand_points(xy, c, min_conf=0.3, extend=0.35)
    assert pts == [(100.0, 200.0), (100.0, 165.0)]


def test_wrist_without_elbow_gives_only_wrist():
    xy, c = _person(wrist=(50, 60))
    assert hand_points(xy, c, min_conf=0.3, extend=0.35) == [(50.0, 60.0)]


def test_low_confidence_wrist_ignored():
    xy, c = _person(elbow=(0, 0), wrist=(10, 10), conf=0.1)
    assert hand_points(xy, c, min_conf=0.3, extend=0.35) == []


def test_extended_hand_point_reaches_phone_wrist_misses():
    # Phone held up above the wrist: the wrist alone is too far, the hand estimate is inside.
    phone = Box(80, 60, 120, 140, 0.8)  # 40x80
    # Zone reaches y=196; wrist at 250 misses it, hand estimate at 190.5 is inside.
    xy, c = _person(elbow=(100, 420), wrist=(100, 250))
    wrist_only = [(100.0, 250.0)]
    assert find_held_phone([phone], wrist_only, margin=0.7) is None
    assert find_held_phone([phone], hand_points(xy, c, 0.3, 0.35), margin=0.7) is phone
