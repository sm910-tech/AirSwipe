"""Synthetic hand landmarks and motion for camera-free tests."""
from __future__ import annotations

import math
from typing import Callable, Iterable, List, Optional

import numpy as np

from gesture_engine import GestureClassifier, GestureResult, HandFrame

FPS = 30.0
DT = 1.0 / FPS


def make_hand(cx: float = 0.5, cy: float = 0.5, pose: str = "point", L: float = 0.12,
              angle: float = 0.0) -> np.ndarray:
    """21x3 landmarks whose palm centre (mean of 0,5,9,13,17) sits at (cx, cy).

    pose: 'open' (4 fingers extended), 'fist' (4 curled), 'point' (index only).
    angle rotates the hand about the wrist (radians) to test rotation invariance.
    """
    pts = np.zeros((21, 3))
    mcp_x = [-0.3, -0.1, 0.1, 0.3]
    ext = {"open": [1, 1, 1, 1], "fist": [0, 0, 0, 0], "point": [1, 0, 0, 0]}[pose]
    for k in range(4):
        base = 5 + 4 * k
        x = mcp_x[k] * L
        pts[base] = (x, -L, 0)
        if ext[k]:
            pts[base + 1] = (x, -1.45 * L, 0)
            pts[base + 2] = (x, -1.70 * L, 0)
            pts[base + 3] = (x, -1.95 * L, 0)
        else:
            pts[base + 1] = (x, -1.35 * L, 0)
            pts[base + 2] = (x, -1.10 * L, 0)
            pts[base + 3] = (x, -0.85 * L, 0)
    pts[1] = (-0.2 * L, -0.2 * L, 0)
    pts[2] = (-0.5 * L, -0.45 * L, 0)
    pts[3] = (-0.7 * L, -0.65 * L, 0)
    pts[4] = (-0.85 * L, -0.80 * L, 0)
    if angle:
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s], [s, c]])
        pts[:, :2] = pts[:, :2] @ rot.T
    centre = pts[[0, 5, 9, 13, 17], :2].mean(axis=0)
    pts[:, 0] += cx - centre[0]
    pts[:, 1] += cy - centre[1]
    return pts


def minjerk(s: float) -> float:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Stream:
    """Builds a timestamped frame sequence piece by piece."""

    def __init__(self, t0: float = 1.0, x: float = 0.5, y: float = 0.5, pose: str = "point",
                 noise: float = 0.0, seed: int = 7):
        self.t, self.x, self.y, self.pose, self.noise = t0, x, y, pose, noise
        self.frames: List[HandFrame] = []
        self.rng = np.random.default_rng(seed)

    def _emit(self, x: float, y: float, pose: Optional[str] = None, hand: bool = True) -> None:
        if hand:
            jx, jy = self.rng.normal(0, self.noise, 2) if self.noise else (0.0, 0.0)
            lm = make_hand(x + jx, y + jy, pose or self.pose)
        else:
            lm = None
        self.frames.append(HandFrame(self.t, lm))
        self.t += DT

    def hold(self, seconds: float, pose: Optional[str] = None) -> "Stream":
        for _ in range(max(1, int(round(seconds * FPS)))):
            self._emit(self.x, self.y, pose)
        return self

    def move(self, dx: float, dy: float, seconds: float, pose: Optional[str] = None) -> "Stream":
        n = max(2, int(round(seconds * FPS)))
        x0, y0 = self.x, self.y
        for i in range(1, n + 1):
            s = minjerk(i / n)
            self._emit(x0 + dx * s, y0 + dy * s, pose)
        self.x, self.y = x0 + dx, y0 + dy
        return self

    def drift(self, dy: float, seconds: float) -> "Stream":
        """Perfectly linear slow movement."""
        n = int(round(seconds * FPS))
        y0 = self.y
        for i in range(1, n + 1):
            self._emit(self.x, y0 + dy * i / n)
        self.y = y0 + dy
        return self

    def gap(self, seconds: float) -> "Stream":
        for _ in range(int(round(seconds * FPS))):
            self._emit(self.x, self.y, hand=False)
        return self

    def jump_to(self, x: float, y: float) -> "Stream":
        self.x, self.y = x, y
        return self

    def raw(self, landmarks) -> "Stream":
        self.frames.append(HandFrame(self.t, landmarks))
        self.t += DT
        return self


def run(clf: GestureClassifier, frames: Iterable[HandFrame]) -> List[GestureResult]:
    return [clf.update(f) for f in frames]


def events(results: List[GestureResult]):
    return [r.event for r in results if r.event is not None]
