"""Tunable parameters for the gesture engine (shared spec: shared/gesture_spec)."""
from __future__ import annotations

from dataclasses import dataclass, fields, asdict
from enum import Enum
from typing import Any, Dict, Optional


class ProximityMode(Enum):
    DISABLED = "disabled"          # ignore the proximity sensor
    NEAR_PAUSES = "near_pauses"    # hand near sensor -> pause, hand leaves -> resume
    NEAR_ACTIVATES = "near_activates"  # hand near sensor -> active, hand leaves -> inactive


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# Defaults of the sensitivity mapping (frame heights / frame heights per second).
TRAVEL_LOW_SENS, TRAVEL_HIGH_SENS = 0.30, 0.08
SPEED_LOW_SENS, SPEED_HIGH_SENS = 0.80, 0.30
MODEL_THR_LOW_SENS, MODEL_THR_HIGH_SENS = 0.98, 0.80   # learned-model probability thresholds
TRAVEL_REF = 0.19                                       # = min_travel at sensitivity 0.5


@dataclass
class GestureConfig:
    # --- user facing -------------------------------------------------------
    sensitivity: float = 0.5          # 0 (strict) .. 1 (very sensitive)
    cooldown_s: float = 0.8           # minimum time between two scroll actions
    scroll_strength: int = 3          # desktop wheel notches per action (1..10)
    invert_direction: bool = False
    calibrated_travel: Optional[float] = None  # travel needed at sensitivity 0.5
    proximity_mode: ProximityMode = ProximityMode.DISABLED
    confirm_frames: int = 2           # learned model must agree on this many consecutive frames ...
    confirm_s: float = 0.03           # ... spanning at least this long (frame-rate independent)
    use_learned: bool = True          # learned motion model (falls back to rules if unavailable)

    # --- engine internals (rarely changed) ---------------------------------
    window_s: float = 0.5             # motion analysis window
    min_samples: int = 4              # frames needed inside a swipe
    min_duration_s: float = 0.08      # a swipe cannot be instantaneous (rejects jumps)
    min_consistency: float = 0.7      # share of motion going in the swipe direction
    dominance: float = 1.5            # vertical travel must beat horizontal travel by this
    min_confidence: float = 0.55
    smoothing_alpha: float = 0.5      # EMA factor for palm position (1 = no smoothing)
    loss_timeout_s: float = 0.30      # hand considered gone after this long without landmarks
    max_gap_s: float = 0.20           # never bridge motion across a gap longer than this
    rearm_still_s: float = 0.12       # hand must be calm this long after a swipe
    still_speed: float = 0.15         # frame-heights / s considered "still"
    pose_hold_s: float = 0.6          # time an open palm / fist must be held
    pose_max_speed: float = 0.25      # ... and how still the hand must be meanwhile

    # --- derived thresholds -------------------------------------------------
    def min_travel(self) -> float:
        base = _lerp(TRAVEL_LOW_SENS, TRAVEL_HIGH_SENS, self.sensitivity)
        if self.calibrated_travel is None:
            return base
        ref = _lerp(TRAVEL_LOW_SENS, TRAVEL_HIGH_SENS, 0.5)
        return _clamp(self.calibrated_travel * base / ref, 0.03, 0.5)

    def min_speed(self) -> float:
        base = _lerp(SPEED_LOW_SENS, SPEED_HIGH_SENS, self.sensitivity)
        if self.calibrated_travel is None:
            return base
        ref = _lerp(TRAVEL_LOW_SENS, TRAVEL_HIGH_SENS, 0.5)
        # a user with small swipes also moves proportionally slower in frame units
        return base * _clamp(self.calibrated_travel / ref, 0.4, 1.5)

    def model_threshold(self) -> float:
        return _lerp(MODEL_THR_LOW_SENS, MODEL_THR_HIGH_SENS, self.sensitivity)

    def spatial_scale(self) -> float:
        """Makes a user with small (or large) swipes look like the typical user to the learned model."""
        if self.calibrated_travel is None:
            return 1.0
        return _clamp(TRAVEL_REF / self.calibrated_travel, 0.6, 2.5)

    def validated(self) -> "GestureConfig":
        """Return a copy with every field forced into a sane range."""
        c = GestureConfig(**{f.name: getattr(self, f.name) for f in fields(self)})
        c.sensitivity = _clamp(float(c.sensitivity), 0.0, 1.0)
        c.cooldown_s = _clamp(float(c.cooldown_s), 0.2, 3.0)
        c.scroll_strength = int(_clamp(int(c.scroll_strength), 1, 10))
        c.smoothing_alpha = _clamp(float(c.smoothing_alpha), 0.1, 1.0)
        c.min_samples = max(2, int(c.min_samples))
        c.window_s = _clamp(float(c.window_s), 0.2, 1.5)
        if c.calibrated_travel is not None:
            c.calibrated_travel = _clamp(float(c.calibrated_travel), 0.03, 0.5)
        if not isinstance(c.proximity_mode, ProximityMode):
            c.proximity_mode = ProximityMode(c.proximity_mode)
        return c

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["proximity_mode"] = self.proximity_mode.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GestureConfig":
        if not isinstance(data, dict):
            return cls()
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        try:
            return cls(**clean).validated()
        except (TypeError, ValueError, AttributeError):
            return cls()
