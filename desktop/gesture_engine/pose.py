"""Landmark validation and static pose classification (open palm / fist)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .types import Pose

# (mcp, pip, dip, tip) landmark indices for index, middle, ring, pinky.
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
PALM_IDS = (0, 5, 9, 13, 17)
NUM_LANDMARKS = 21
EXTENDED_MARGIN = 0.15  # in palm lengths


def validate_landmarks(landmarks) -> Optional[np.ndarray]:
    """Return a float (21, N) array, or ``None`` if the data is unusable."""
    if landmarks is None:
        return None
    try:
        arr = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[0] != NUM_LANDMARKS or arr.shape[1] not in (2, 3):
        return None
    if not np.all(np.isfinite(arr)):
        return None
    xy = arr[:, :2]
    # MediaPipe may report points slightly outside the frame for partly visible hands.
    if xy.min() < -0.25 or xy.max() > 1.25:
        return None
    if palm_length(arr) < 0.01:  # degenerate / collapsed hand
        return None
    return arr


def palm_length(arr: np.ndarray) -> float:
    return float(np.hypot(*(arr[9, :2] - arr[0, :2])))


def palm_center(arr: np.ndarray) -> Tuple[float, float]:
    c = arr[list(PALM_IDS), :2].mean(axis=0)
    return float(c[0]), float(c[1])


def classify_pose(arr: np.ndarray) -> Pose:
    """Rotation-invariant: compares wrist distances of fingertip and PIP joint."""
    scale = palm_length(arr)
    wrist = arr[0, :2]
    extended = curled = 0
    for _mcp, pip, _dip, tip in FINGERS:
        d_tip = float(np.hypot(*(arr[tip, :2] - wrist)))
        d_pip = float(np.hypot(*(arr[pip, :2] - wrist)))
        if d_tip > d_pip + EXTENDED_MARGIN * scale:
            extended += 1
        elif d_tip < d_pip:
            curled += 1
    if extended == 4:
        return Pose.OPEN_PALM
    if curled == 4:
        return Pose.FIST
    return Pose.OTHER
