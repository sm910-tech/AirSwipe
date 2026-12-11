"""Swipe candidate geometry + the feature vector used by the learned motion model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .types import SwipeDirection

FEATURE_NAMES = (
    "travel", "travel_rel", "duration", "speed", "consistency", "log_dominance",
    "end_speed_ratio", "peak_speed", "tortuosity", "pre_opposite", "x_range", "window_range",
)
N_FEATURES = len(FEATURE_NAMES)
REF_PALM = 0.12  # typical palm length (frame heights) the relative feature is scaled to


@dataclass(frozen=True)
class Candidate:
    direction: SwipeDirection
    start: int
    travel: float
    duration: float
    speed: float
    consistency: float
    dx: float
    dom_ratio: float
    seg_n: int


def segment_start(excursion: np.ndarray) -> int:
    """Latest sample within a small tolerance of the extreme (a still lead-in must not dilute speed)."""
    peak = float(excursion.max())
    eps = max(0.004, 0.03 * peak)
    return int(np.flatnonzero(excursion >= peak - eps)[-1])


def find_candidate(ts: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> Optional[Candidate]:
    n = len(ts)
    if n < 2:
        return None
    up = ys[:-1] - ys[-1]       # hand moved up (y decreased) since sample i
    down = ys[-1] - ys[:-1]
    iu, idn = segment_start(up), segment_start(down)
    if up[iu] >= down[idn]:
        direction, i, travel, sign = SwipeDirection.UP, iu, float(up[iu]), -1.0
    else:
        direction, i, travel, sign = SwipeDirection.DOWN, idn, float(down[idn]), 1.0
    if travel <= 0:
        return None
    duration = float(ts[-1] - ts[i])
    if duration <= 1e-6:
        return None
    steps = np.diff(ys[i:]) * sign
    total = float(np.abs(steps).sum())
    consistency = float(steps[steps > 0].sum() / total) if total > 1e-9 else 0.0
    dx = abs(float(xs[-1] - xs[i]))
    return Candidate(direction, i, travel, duration, travel / duration, consistency, dx,
                     travel / max(dx, 1e-6), n - i)


def swipe_features(ts: np.ndarray, xs: np.ndarray, ys: np.ndarray, c: Candidate,
                   palm_len: float, spatial_scale: float = 1.0) -> np.ndarray:
    """12 direction-agnostic features (mirror symmetric: up and down share one model)."""
    sign = -1.0 if c.direction == SwipeDirection.UP else 1.0
    i = c.start
    st, sy, sx = ts[i:], ys[i:], xs[i:]
    steps = np.diff(sy) * sign
    dts = np.maximum(np.diff(st), 1e-3)
    if len(steps) >= 2:
        peak = float(np.max((steps[:-1] + steps[1:]) / (dts[:-1] + dts[1:])))
    else:
        peak = float(steps[0] / dts[0]) if len(steps) else 0.0
    j = int(np.searchsorted(st, st[-1] - 0.1))
    j = min(j, len(st) - 2)
    end_dt = float(st[-1] - st[j])
    end_speed = (float(sy[-1] - sy[j]) * sign / end_dt) if end_dt > 0.03 else c.speed
    end_ratio = float(np.clip(end_speed / max(c.speed, 1e-3), -1.0, 3.0))
    tort = float(min(4.0, np.abs(steps).sum() / max(c.travel, 1e-6)))
    if sign < 0:   # UP swipe: earlier motion that came *down* into the start point
        pre_opp = max(0.0, float(ys[i] - ys[: i + 1].min()))
    else:
        pre_opp = max(0.0, float(ys[: i + 1].max() - ys[i]))
    s = spatial_scale
    return np.array([
        c.travel * s, (c.travel / max(palm_len, 0.03)) * REF_PALM, c.duration, c.speed * s,
        c.consistency, float(np.log(np.clip(c.dom_ratio, 1.0, 150.0))), end_ratio, peak * s, tort,
        pre_opp * s, float(sx.max() - sx.min()) * s, float(ys.max() - ys.min()) * s,
    ], dtype=np.float64)
