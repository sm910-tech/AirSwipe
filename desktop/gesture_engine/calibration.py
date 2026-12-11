"""Manual calibration: measures hand jitter and the user's natural swipe size."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .config import GestureConfig
from .pose import palm_center, validate_landmarks
from .types import HandFrame

MIN_SAMPLES_PER_PHASE = 20


@dataclass(frozen=True)
class CalibrationResult:
    ok: bool
    jitter: float = 0.0
    typical_travel: float = 0.0
    calibrated_travel: Optional[float] = None
    message: str = ""


class Calibrator:
    """Phase 1 ``still``: hold the hand steady. Phase 2 ``swipe``: swipe up/down a few times."""

    def __init__(self, alpha: float = 0.5, window_s: float = 0.5):
        self.alpha, self.window_s = alpha, window_s
        self.phase = "still"
        self._raw_still: List[Tuple[float, float]] = []
        self._smooth_swipe: List[Tuple[float, float]] = []
        self._ema: Optional[float] = None

    def begin_swipes(self) -> None:
        self.phase = "swipe"
        self._ema = None

    def add(self, frame: HandFrame) -> None:
        lm = validate_landmarks(frame.landmarks)
        if lm is None:
            return
        y = palm_center(lm)[1]
        if self.phase == "still":
            self._raw_still.append((frame.t, y))
        else:
            self._ema = y if self._ema is None else self._ema + self.alpha * (y - self._ema)
            self._smooth_swipe.append((frame.t, self._ema))

    def result(self) -> CalibrationResult:
        if len(self._raw_still) < MIN_SAMPLES_PER_PHASE or len(self._smooth_swipe) < MIN_SAMPLES_PER_PHASE:
            return CalibrationResult(False, message="Not enough hand data. Keep your hand in view and try again.")
        ys = np.array([p[1] for p in self._raw_still])
        jitter = float(np.std(np.diff(ys)) / np.sqrt(2))
        ts = np.array([p[0] for p in self._smooth_swipe])
        sy = np.array([p[1] for p in self._smooth_swipe])
        ranges = np.empty(len(sy))
        lo = 0
        for i in range(len(sy)):
            while ts[i] - ts[lo] > self.window_s:
                lo += 1
            seg = sy[lo:i + 1]
            ranges[i] = seg.max() - seg.min()
        typical = float(np.percentile(ranges, 90))
        if typical < max(0.06, 8 * jitter):
            return CalibrationResult(False, jitter, typical,
                                     message="Swipes were too small or too shaky. Make larger, clearer movements.")
        travel = float(np.clip(max(0.5 * typical, 6 * jitter), 0.05, 0.35))
        return CalibrationResult(True, jitter, typical, travel,
                                 f"Calibrated: swipe size {typical:.2f}, noise {jitter:.4f}.")

    def apply(self, config: GestureConfig, result: CalibrationResult) -> GestureConfig:
        if not result.ok:
            return config
        new = GestureConfig.from_dict(config.to_dict())
        new.calibrated_travel = result.calibrated_travel
        return new.validated()
