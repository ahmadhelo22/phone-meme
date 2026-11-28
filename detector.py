"""Detects whether a phone is being held: a YOLO phone box near a hand found by YOLO-pose.

Accuracy notes:
- A medium detection model at a higher input size finds small, partly covered phones far
  better than the nano model at 640.
- YOLO often labels a phone held in a hand as "remote", so both classes count as a phone.
- Pose models give wrists, not hands. The hand is estimated by extending the forearm
  (elbow -> wrist) a bit past the wrist, which lands much closer to where the phone is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COCO_CELL_PHONE = 67
COCO_REMOTE = 65
LEFT_ELBOW, RIGHT_ELBOW = 7, 8  # COCO keypoint indices
LEFT_WRIST, RIGHT_WRIST = 9, 10
ARMS = ((LEFT_ELBOW, LEFT_WRIST), (RIGHT_ELBOW, RIGHT_WRIST))


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def expanded(self, margin: float) -> "Box":
        """Grow the box by `margin` times its larger side on every edge."""
        pad = max(self.x2 - self.x1, self.y2 - self.y1) * margin
        return Box(self.x1 - pad, self.y1 - pad, self.x2 + pad, self.y2 + pad, self.conf)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class Detection:
    phones: list[Box] = field(default_factory=list)
    hands: list[tuple[float, float]] = field(default_factory=list)  # wrists + estimated hand centres
    holding: bool = False
    held_phone: Box | None = None


def find_held_phone(phones: list[Box], hands: list[tuple[float, float]], margin: float) -> Box | None:
    """Return the most confident phone that has a hand point close to it, if any."""
    for phone in sorted(phones, key=lambda b: b.conf, reverse=True):
        zone = phone.expanded(margin)
        if any(zone.contains(x, y) for x, y in hands):
            return phone
    return None


def hand_points(
    xy: np.ndarray, conf: np.ndarray, min_conf: float, extend: float
) -> list[tuple[float, float]]:
    """Wrist points plus a hand-centre estimate per arm, for every person.

    xy: (people, 17, 2) keypoints, conf: (people, 17) keypoint confidences.
    """
    points: list[tuple[float, float]] = []
    for person_xy, person_conf in zip(xy, conf):
        for elbow, wrist in ARMS:
            if person_conf[wrist] < min_conf:
                continue
            wx, wy = map(float, person_xy[wrist])
            points.append((wx, wy))
            if person_conf[elbow] >= min_conf:
                ex, ey = map(float, person_xy[elbow])
                points.append((wx + (wx - ex) * extend, wy + (wy - ey) * extend))
    return points


def pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class PhoneHoldDetector:
    def __init__(
        self,
        phone_model: str = "yolo11m.pt",
        pose_model: str = "yolo11s-pose.pt",
        phone_imgsz: int = 960,
        pose_imgsz: int = 640,
        phone_classes: tuple[int, ...] = (COCO_CELL_PHONE, COCO_REMOTE),
        phone_conf: float = 0.25,
        max_phone_area: float = 0.25,
        wrist_conf: float = 0.3,
        hand_extend: float = 0.35,
        hold_margin: float = 0.7,
        require_hand: bool = True,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        self.phone_imgsz = phone_imgsz
        self.pose_imgsz = pose_imgsz
        self.phone_classes = list(phone_classes)
        self.phone_conf = phone_conf
        self.max_phone_area = max_phone_area
        self.wrist_conf = wrist_conf
        self.hand_extend = hand_extend
        self.hold_margin = hold_margin
        self.require_hand = require_hand
        self.device = device or pick_device()
        self._phone_model = YOLO(phone_model)
        self._pose_model = YOLO(pose_model) if require_hand else None

    def detect(self, frame: np.ndarray) -> Detection:
        phones = self._detect_phones(frame)
        if not self.require_hand:
            best = max(phones, key=lambda b: b.conf, default=None)
            return Detection(phones=phones, holding=best is not None, held_phone=best)
        if not phones:
            return Detection()  # skip the pose model when there is nothing to hold
        xy, conf = self._detect_poses(frame)
        hands = hand_points(xy, conf, self.wrist_conf, self.hand_extend)
        held = find_held_phone(phones, hands, self.hold_margin)
        return Detection(phones=phones, hands=hands, holding=held is not None, held_phone=held)

    def _detect_phones(self, frame: np.ndarray) -> list[Box]:
        result = self._phone_model.predict(
            frame,
            imgsz=self.phone_imgsz,
            classes=self.phone_classes,
            conf=self.phone_conf,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        frame_area = frame.shape[0] * frame.shape[1]
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        phones = [Box(*map(float, b), float(c)) for b, c in zip(xyxy, confs)]
        # A "phone" filling a quarter of the frame is almost always a misdetection (a laptop lid, a book).
        return [p for p in phones if p.area <= self.max_phone_area * frame_area]

    def _detect_poses(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keypoints (people, 17, 2) and their confidences (people, 17)."""
        result = self._pose_model.predict(frame, imgsz=self.pose_imgsz, device=self.device, verbose=False)[0]
        kps = result.keypoints
        if kps is None or kps.xy is None or len(kps.xy) == 0:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        xy = kps.xy.cpu().numpy()
        conf = kps.conf.cpu().numpy() if kps.conf is not None else np.ones(xy.shape[:2])
        return xy, conf
