"""Temporal gesture classifier.

Pure Python + numpy: it consumes ``HandFrame`` objects and never touches a camera,
so it can be unit-tested with synthetic landmark streams.

Design in one paragraph: the palm centre (mean of wrist + 4 knuckles) is smoothed with
an EMA and kept in a short sliding window. A swipe is the largest monotonic excursion
inside that window; it only fires when travel, speed, direction consistency, vertical
dominance, sample count and a combined confidence score all pass. After firing, the
engine enforces a cooldown *and* waits for the hand to become calm again so the return
stroke / repositioning is never read as a second swipe. Short dropouts are bridged,
long ones reset everything. Holding a still open palm pauses, a still fist resumes.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

from .config import GestureConfig, ProximityMode
from .features import find_candidate, swipe_features
from .learned import MotionModel, default_model
from .pose import classify_pose, palm_center, palm_length, validate_landmarks
from .types import (GestureResult, GestureState, HandFrame, Pose, ScrollEvent,
                    SwipeDirection)


def _clip01(v: float) -> float:
    return 0.0 if v < 0 else 1.0 if v > 1 else v


_DEFAULT = object()


class GestureClassifier:
    """``model``: a MotionModel, ``None`` (rules only) or omitted (bundled default, if available)."""

    def __init__(self, config: Optional[GestureConfig] = None, model=_DEFAULT):
        self.config = (config or GestureConfig()).validated()
        self._model: Optional[MotionModel] = default_model() if model is _DEFAULT else model
        self._palm = 0.12
        self._hits = 0
        self._hit_dir: Optional[SwipeDirection] = None
        self._paused = False
        self._near: Optional[bool] = None
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self) -> None:
        """Forget all motion state (keeps config, pause flag and proximity)."""
        self._hits = 0
        self._hit_dir = None
        self._hit_t0 = 0.0
        self._dt = 1.0 / 30.0
        self._trail: Deque[Tuple[float, float, float]] = deque()
        self._xs: Optional[float] = None
        self._ys: Optional[float] = None
        self._last_valid_t: Optional[float] = None
        self._last_t: Optional[float] = None
        self._armed = True
        self._cooldown_until = -math.inf
        self._still_acc = 0.0
        self._conf = 0.0
        self._pose_seen = Pose.UNKNOWN
        self._hold_start: Optional[float] = None
        self._latched: Optional[Pose] = None
        self._last_result = GestureResult(GestureState.NO_HAND, active=self.active)

    def set_config(self, config: GestureConfig) -> None:
        self.config = config.validated()

    def set_model(self, model: Optional[MotionModel]) -> None:
        self._model = model

    @property
    def model(self) -> Optional[MotionModel]:
        return self._model

    @property
    def uses_learned_model(self) -> bool:
        return self._model is not None and self.config.use_learned

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False
        self._armed = False
        self._still_acc = 0.0

    @property
    def paused(self) -> bool:
        return self._paused

    def set_proximity(self, near: Optional[bool]) -> None:
        """``True`` = hand near sensor, ``False`` = far, ``None`` = no sensor / unknown."""
        self._near = near

    def _proximity_gate_open(self) -> bool:
        mode = self.config.proximity_mode
        if mode == ProximityMode.DISABLED or self._near is None:
            return True  # unavailable sensor never blocks the app
        if mode == ProximityMode.NEAR_PAUSES:
            return not self._near
        return bool(self._near)  # NEAR_ACTIVATES

    @property
    def active(self) -> bool:
        return (not self._paused) and self._proximity_gate_open()

    # ------------------------------------------------------------------- update
    def update(self, frame: HandFrame) -> GestureResult:
        t = float(frame.t)
        if not math.isfinite(t) or (self._last_t is not None and t <= self._last_t):
            r = self._last_result
            return GestureResult(r.state, r.pose, r.confidence, None, self.active,
                                 r.hand_present, False, r.palm, r.pose_hold,
                                 "ignored: non-monotonic timestamp")
        self._last_t = t
        landmarks = validate_landmarks(frame.landmarks)
        if landmarks is None:
            res = self._on_no_hand(t, invalid=frame.landmarks is not None)
        else:
            res = self._on_hand(t, landmarks)
        self._last_result = res
        return res

    def _max_gap(self) -> float:      # never treat a normal frame interval as a dropout (slow cameras)
        return max(self.config.max_gap_s, 2.5 * self._dt)

    def _loss_timeout(self) -> float:
        return max(self.config.loss_timeout_s, 4.0 * self._dt)

    # ---------------------------------------------------------------- no hand
    def _on_no_hand(self, t: float, invalid: bool) -> GestureResult:
        cfg = self.config
        if self._last_valid_t is None:
            self._conf = 0.0
            return GestureResult(GestureState.INVALID if invalid else GestureState.NO_HAND,
                                 active=self.active, reason="invalid landmarks" if invalid else "")
        if t - self._last_valid_t <= self._loss_timeout():
            self._conf *= 0.8
            return GestureResult(GestureState.SIGNAL_LOST, self._last_result.pose, self._conf,
                                 None, self.active, True, False, self._last_result.palm,
                                 reason="tracking dropout (holding)")
        # hand really left the frame: drop all motion + pose state
        self._clear_motion()
        self._hits = 0
        self._last_valid_t = None
        self._hold_start = None
        self._latched = None
        self._pose_seen = Pose.UNKNOWN
        self._armed = True
        self._still_acc = 0.0
        self._conf = 0.0
        return GestureResult(GestureState.INVALID if invalid else GestureState.NO_HAND,
                             active=self.active, hand_left_frame=True,
                             reason="hand left the frame")

    # ------------------------------------------------------------------- hand
    def _on_hand(self, t: float, lm: np.ndarray) -> GestureResult:
        cfg = self.config
        prev_t = self._last_valid_t
        if prev_t is not None and t - prev_t > self._max_gap():
            self._clear_motion()  # reacquired after a gap: never bridge motion across it
        elif prev_t is not None:
            self._dt += 0.1 * (min(t - prev_t, 0.5) - self._dt)   # running estimate of the frame interval
        cx, cy = palm_center(lm)
        self._palm += 0.1 * (palm_length(lm) - self._palm)
        if self._xs is None:
            self._xs, self._ys = cx, cy
        else:
            a = cfg.smoothing_alpha
            self._xs += a * (cx - self._xs)
            self._ys += a * (cy - self._ys)
        self._last_valid_t = t
        self._trail.append((t, self._xs, self._ys))
        while self._trail and t - self._trail[0][0] > cfg.window_s:
            self._trail.popleft()
        palm = (self._xs, self._ys)

        pose = classify_pose(lm)
        speed = self._recent_speed()
        hold = self._update_pose(t, pose, speed)

        if self._paused:
            return self._inactive(GestureState.PAUSED, pose, palm, hold)
        if not self._proximity_gate_open():
            return self._inactive(GestureState.PROXIMITY_PAUSED, pose, palm, hold)

        if t < self._cooldown_until:
            self._hits = 0
            self._conf = 0.0
            return GestureResult(GestureState.COOLDOWN, pose, 0.0, None, True, True, False,
                                 palm, hold, "cooldown")
        if not self._armed:
            dt = t - prev_t if prev_t is not None else 0.0
            if speed is not None and speed < cfg.still_speed:
                self._still_acc += dt
            else:
                self._still_acc = 0.0
            if self._still_acc >= cfg.rearm_still_s:
                self._armed = True
                self._trail.clear()
                self._trail.append((t, self._xs, self._ys))
            else:
                self._conf = 0.0
                return GestureResult(GestureState.COOLDOWN, pose, 0.0, None, True, True, False,
                                     palm, hold, "waiting for hand to settle")

        event, score = self._evaluate_swipe(t)
        self._conf = 0.6 * self._conf + 0.4 * score
        if event is not None:
            self._cooldown_until = t + cfg.cooldown_s
            self._armed = False
            self._still_acc = 0.0
            self._trail.clear()
            return GestureResult(GestureState.COOLDOWN, pose, event.confidence, event, True,
                                 True, False, palm, hold, "swipe " + event.direction.value)
        return GestureResult(GestureState.TRACKING, pose, self._conf, None, True, True, False,
                             palm, hold)

    def _inactive(self, state: GestureState, pose: Pose, palm, hold: float) -> GestureResult:
        self._hits = 0
        self._armed = False   # require calm hand before listening again
        self._still_acc = 0.0
        self._conf = 0.0
        return GestureResult(state, pose, 0.0, None, False, True, False, palm, hold)

    def _clear_motion(self) -> None:
        self._trail.clear()
        self._xs = self._ys = None
        self._hits = 0

    # --------------------------------------------------------------- helpers
    def _recent_speed(self, span: float = 0.12) -> Optional[float]:
        """2-D palm speed (frame units / s) over roughly the last ``span`` seconds."""
        if len(self._trail) < 2:
            return None
        t1, x1, y1 = self._trail[-1]
        old = None
        for sample in self._trail:
            if t1 - sample[0] <= span:
                old = sample
                break
        if old is None or old is self._trail[-1]:
            old = self._trail[-2]
        dt = t1 - old[0]
        if dt < 0.04:
            return None
        return math.hypot(x1 - old[1], y1 - old[2]) / dt

    def _update_pose(self, t: float, pose: Pose, speed: Optional[float]) -> float:
        cfg = self.config
        self._pose_seen = pose
        if self._latched is not None and pose != self._latched:
            self._latched = None
        target = Pose.FIST if self._paused else Pose.OPEN_PALM
        stationary = speed is not None and speed <= cfg.pose_max_speed
        if pose == target and stationary and self._latched is None:
            if self._hold_start is None:
                self._hold_start = t
            held = t - self._hold_start
            if held >= cfg.pose_hold_s:
                if self._paused:
                    self.resume()
                else:
                    self.pause()
                self._latched = pose
                self._hold_start = None
                return 1.0
            return _clip01(held / cfg.pose_hold_s)
        self._hold_start = None
        return 0.0

    def _evaluate_swipe(self, t: float) -> Tuple[Optional[ScrollEvent], float]:
        cfg = self.config
        n = len(self._trail)
        if n < cfg.min_samples:
            return None, 0.0
        ts = np.fromiter((p[0] for p in self._trail), float, n)
        xs = np.fromiter((p[1] for p in self._trail), float, n)
        ys = np.fromiter((p[2] for p in self._trail), float, n)
        if float(ys.max() - ys.min()) < 0.02:       # idle: nothing can qualify, skip the maths
            return None, 0.0
        cand = find_candidate(ts, xs, ys)
        if cand is None:
            return None, 0.0
        if self._model is not None and cfg.use_learned:
            return self._evaluate_learned(t, ts, xs, ys, cand)
        return self._evaluate_rules(t, cand)

    def _evaluate_learned(self, t, ts, xs, ys, cand) -> Tuple[Optional[ScrollEvent], float]:
        cfg = self.config
        scale = cfg.spatial_scale()
        # cheap hard floors first: they also keep the model away from windows it was never trained on
        if not (cand.seg_n >= max(cfg.min_samples, 4) and cand.duration >= max(cfg.min_duration_s, 0.08)
                and cand.travel * scale >= 0.04 and cand.speed * scale >= 0.12):
            self._hits = 0
            return None, 0.0
        feats = swipe_features(ts, xs, ys, cand, self._palm, scale)
        p = self._model.predict(feats)
        if p >= cfg.model_threshold():
            if self._hit_dir == cand.direction and self._hits > 0:
                self._hits += 1
            else:
                self._hits, self._hit_t0 = 1, t
            self._hit_dir = cand.direction
            if self._hits >= max(1, cfg.confirm_frames) and t - self._hit_t0 >= cfg.confirm_s - 1e-9:
                self._hits = 0
                return ScrollEvent(cand.direction, p, cand.travel, cand.speed, t), p
            return None, p
        self._hits = 0
        return None, p

    def _evaluate_rules(self, t, c) -> Tuple[Optional[ScrollEvent], float]:
        cfg = self.config
        min_travel, min_speed = cfg.min_travel(), cfg.min_speed()
        s_travel = _clip01(c.travel / (1.5 * min_travel))
        s_speed = _clip01(c.speed / (1.5 * min_speed))
        s_cons = _clip01((c.consistency - 0.5) / 0.5)
        s_dom = _clip01(c.dom_ratio / (2.0 * cfg.dominance))
        score = 0.40 * s_travel + 0.25 * s_speed + 0.25 * s_cons + 0.10 * s_dom
        passes = (c.seg_n >= cfg.min_samples and c.duration >= cfg.min_duration_s
                  and c.travel >= min_travel and c.speed >= min_speed
                  and c.consistency >= cfg.min_consistency and c.dom_ratio >= cfg.dominance
                  and score >= cfg.min_confidence)
        if not passes:
            return None, score
        return ScrollEvent(c.direction, score, c.travel, c.speed, t), score
