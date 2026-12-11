"""Plain data types shared by the gesture engine. No camera / ML imports here."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Tuple


class SwipeDirection(Enum):
    """Direction the *hand* moved in the camera image."""

    UP = "up"
    DOWN = "down"


class Pose(Enum):
    OPEN_PALM = "open_palm"
    FIST = "fist"
    OTHER = "other"
    UNKNOWN = "unknown"


class GestureState(Enum):
    NO_HAND = "no_hand"                    # nothing tracked
    TRACKING = "tracking"                  # armed and listening for a swipe
    COOLDOWN = "cooldown"                  # just fired / waiting for the hand to settle
    PAUSED = "paused"                      # paused by open-palm gesture
    PROXIMITY_PAUSED = "proximity_paused"  # gated by the proximity sensor policy
    SIGNAL_LOST = "signal_lost"            # short tracking dropout, holding state
    INVALID = "invalid"                    # landmarks were present but unusable


@dataclass(frozen=True)
class HandFrame:
    """One camera frame worth of hand data.

    ``landmarks`` is ``None`` when no hand was detected, otherwise a (21, 2|3)
    array of MediaPipe-style normalised image coordinates (y grows downwards).
    ``t`` is a monotonic timestamp in seconds.
    """

    t: float
    landmarks: Any = None


@dataclass(frozen=True)
class ScrollEvent:
    direction: SwipeDirection
    confidence: float
    travel: float
    speed: float
    t: float


@dataclass(frozen=True)
class GestureResult:
    state: GestureState
    pose: Pose = Pose.UNKNOWN
    confidence: float = 0.0
    event: Optional[ScrollEvent] = None
    active: bool = True
    hand_present: bool = False
    hand_left_frame: bool = False
    palm: Optional[Tuple[float, float]] = None
    pose_hold: float = 0.0   # 0..1 progress towards a pause/resume toggle
    reason: str = ""
