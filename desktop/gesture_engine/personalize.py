"""On-device personalisation: fine-tune the motion model on the user's own labelled gestures.

Guided phases (the user is told what to do, which gives the labels for free):
  * "up"    - swipe up repeatedly            -> windows that look like an upward swipe are positives
  * "down"  - swipe down repeatedly          -> same for downward
  * "other" - move the hand around WITHOUT swiping (drift, wave slowly, reposition) -> negatives
Training starts from the bundled model and replays synthetic data so it cannot forget the basics.
The result is only accepted if it does not do worse than the base model on a held-out part of the
user's own recording. Recorded landmarks are reduced to 12 numbers per window and never stored.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .features import find_candidate, swipe_features
from .learned import MotionModel
from .pose import palm_center, palm_length, validate_landmarks
from .types import HandFrame, SwipeDirection

PHASES = (
    ("up", "Swipe your hand UP, relax, repeat.", 12.0),
    ("down", "Swipe your hand DOWN, relax, repeat.", 12.0),
    ("other", "Move your hand around WITHOUT swiping: drift, wave slowly, reposition.", 10.0),
)
MIN_POS_PER_DIRECTION = 20
MIN_NEG = 40


@dataclass
class PersonalizationReport:
    ok: bool
    message: str
    n_pos: int = 0
    n_neg: int = 0
    base_loss: Optional[float] = None
    new_loss: Optional[float] = None


class PersonalRecorder:
    def __init__(self, alpha: float = 0.5, window_s: float = 0.5, loss_s: float = 0.3, gap_s: float = 0.2):
        self.alpha, self.window_s, self.loss_s, self.gap_s = alpha, window_s, loss_s, gap_s
        self._trail: Deque[Tuple[float, float, float]] = deque()
        self._xs = self._ys = None
        self._last_t: Optional[float] = None
        self._palm = 0.12
        self.rows: List[Tuple[np.ndarray, str, SwipeDirection, dict]] = []   # features, phase, direction, stats

    def add(self, phase: str, frame: HandFrame) -> None:
        lm = validate_landmarks(frame.landmarks)
        t = float(frame.t)
        if lm is None:
            if self._last_t is not None and t - self._last_t > self.loss_s:
                self._trail.clear(); self._xs = self._ys = None; self._last_t = None
            return
        if self._last_t is not None and t - self._last_t > self.gap_s:
            self._trail.clear(); self._xs = self._ys = None
        cx, cy = palm_center(lm)
        self._palm += 0.1 * (palm_length(lm) - self._palm)
        if self._xs is None:
            self._xs, self._ys = cx, cy
        else:
            self._xs += self.alpha * (cx - self._xs); self._ys += self.alpha * (cy - self._ys)
        self._last_t = t
        self._trail.append((t, self._xs, self._ys))
        while self._trail and t - self._trail[0][0] > self.window_s:
            self._trail.popleft()
        if len(self._trail) < 4:
            return
        ts = np.fromiter((p[0] for p in self._trail), float, len(self._trail))
        xs = np.fromiter((p[1] for p in self._trail), float, len(self._trail))
        ys = np.fromiter((p[2] for p in self._trail), float, len(self._trail))
        c = find_candidate(ts, xs, ys)
        if c is None or c.seg_n < 4 or c.duration < 0.08 or c.travel < 0.03:
            return
        self.rows.append((swipe_features(ts, xs, ys, c, self._palm), phase, c.direction,
                          {"travel": c.travel, "speed": c.speed, "cons": c.consistency, "dom": c.dom_ratio}))

    def dataset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
        """Features, labels, weights (0 = ignored) and counts of positives per direction."""
        X, y, w = [], [], []
        pos = {"up": 0, "down": 0}
        for f, phase, direction, st in self.rows:
            X.append(f)
            if phase == "other":
                y.append(0.0); w.append(1.0)
            else:
                want = SwipeDirection.UP if phase == "up" else SwipeDirection.DOWN
                if direction != want:
                    y.append(0.0); w.append(0.0)                 # the relaxing return stroke: unlabeled
                elif st["travel"] >= 0.07 and st["speed"] >= 0.2 and st["cons"] >= 0.7 and st["dom"] >= 1.5:
                    y.append(1.0); w.append(1.0); pos[phase] += 1
                elif st["travel"] < 0.045:
                    y.append(0.0); w.append(1.0)
                else:
                    y.append(0.0); w.append(0.0)                 # ambiguous
        return (np.array(X).reshape(-1, 12), np.array(y), np.array(w), pos)


def personalize(recorder: PersonalRecorder, base: MotionModel, replay_sequences: int = 1500,
                seed: int = 0) -> Tuple[Optional[MotionModel], PersonalizationReport]:
    from .simulate import build_dataset, sample_sequences    # imported lazily: only needed here
    from .training import train_mlp

    X, y, w, pos = recorder.dataset()
    keep = w > 0
    X, y = X[keep], y[keep]
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if pos["up"] < MIN_POS_PER_DIRECTION or pos["down"] < MIN_POS_PER_DIRECTION or n_neg < MIN_NEG:
        return None, PersonalizationReport(False, "Not enough clear swipes were recorded. Make deliberate swipes "
                                           "and keep your hand in view, then try again.", n_pos, n_neg)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    n_val = max(10, len(y) // 5)
    va, tr = idx[:n_val], idx[n_val:]

    def loss(model, Xe, ye):
        p = np.clip(model.predict_batch(Xe), 1e-6, 1 - 1e-6)
        wt = np.where(ye > .5, 0.5 / max(1.0, ye.mean()), 0.5 / max(1e-6, 1 - ye.mean()))
        return float(-(wt * (ye * np.log(p) + (1 - ye) * np.log(1 - p))).sum() / wt.sum())

    Xs, ys = build_dataset(sample_sequences(np.random.default_rng(seed + 1), replay_sequences, wide=True))
    sel = rng.choice(len(ys), size=min(len(ys), 12000), replace=False)
    Xs, ys = Xs[sel], ys[sel]
    # user rows are repeated so that they make up roughly a third of every epoch
    rep = max(1, int(round(0.5 * len(ys) / max(1, len(tr)))))
    Xt = np.vstack([Xs] + [X[tr]] * rep)
    yt = np.concatenate([ys] + [y[tr]] * rep)
    new = train_mlp(Xt, yt, sample_weight=np.ones(len(yt)), epochs=25, lr=1e-3, init=base, seed=seed,
                    meta={**base.meta, "personalised": True, "user_positives": n_pos, "user_negatives": n_neg})
    b, n = loss(base, X[va], y[va]), loss(new, X[va], y[va])
    if n > b:
        return None, PersonalizationReport(False, "Your recording did not improve on the built-in model, so it was "
                                           "kept as is.", n_pos, n_neg, b, n)
    return new, PersonalizationReport(True, f"Learned your style from {n_pos} swipe samples.", n_pos, n_neg, b, n)
