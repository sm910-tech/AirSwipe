"""Synthetic human-motion generator used to train and evaluate the learned motion model.

It produces timestamped palm trajectories with realistic nuisance factors (frame-rate jitter,
tremor, landmark outliers, dropouts, different hand sizes, speeds and amplitudes) for deliberate
swipes and for the movements that must NOT trigger (idle, drift, repositioning, horizontal and
diagonal motion, fidgeting, return strokes).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .features import find_candidate, swipe_features
from .types import HandFrame, SwipeDirection

KINDS = ("swipe", "swipe_return", "double", "idle", "drift", "slow_move", "horizontal",
         "diagonal", "fidget", "wave_small", "enter")
KIND_WEIGHTS = (0.30, 0.08, 0.06, 0.08, 0.10, 0.08, 0.08, 0.06, 0.08, 0.04, 0.04)
MIN_SWIPE_SPEED = 0.28          # amplitude/duration below this is not a "swipe" by definition


# ---------------------------------------------------------------- landmarks
def make_hand(cx: float, cy: float, pose: str = "point", L: float = 0.12) -> np.ndarray:
    pts = np.zeros((21, 3))
    mcp_x = [-0.3, -0.1, 0.1, 0.3]
    ext = {"open": [1, 1, 1, 1], "fist": [0, 0, 0, 0], "point": [1, 0, 0, 0]}[pose]
    for k in range(4):
        base, x = 5 + 4 * k, mcp_x[k] * L
        pts[base] = (x, -L, 0)
        ys = (-1.45, -1.70, -1.95) if ext[k] else (-1.35, -1.10, -0.85)
        for j in range(3):
            pts[base + 1 + j] = (x, ys[j] * L, 0)
    for j, (a, b) in enumerate(((-0.2, -0.2), (-0.5, -0.45), (-0.7, -0.65), (-0.85, -0.8))):
        pts[1 + j] = (a * L, b * L, 0)
    c = pts[[0, 5, 9, 13, 17], :2].mean(axis=0)
    pts[:, 0] += cx - c[0]
    pts[:, 1] += cy - c[1]
    return pts


# ---------------------------------------------------------------- profiles
@dataclass
class Profile:
    fps: float
    tremor: float
    outlier_p: float
    dropout_p: float
    palm: float
    amp_scale: float
    dur_scale: float


def sample_profile(rng: np.random.Generator, shift: bool = False, wide: bool = False) -> Profile:
    if wide and rng.random() < 0.5:   # intermediate conditions mixed into training (milder than `shift`)
        return Profile(float(rng.choice([10, 12, 15, 20, 24, 30, 30, 45, 60])), float(np.exp(rng.uniform(np.log(.0015), np.log(.013)))),
                       float(rng.choice([0.0, 0.003, 0.01])), float(rng.choice([0.0, 0.01, 0.04])),
                       float(rng.uniform(.06, .22)), float(np.exp(rng.normal(-.08, .28))),
                       float(np.exp(rng.normal(.1, .22))))
    if shift:   # deliberately different from training: noisier, slower, other frame rates, other hands
        return Profile(float(rng.choice([15, 24, 25, 48, 60])), float(np.exp(rng.uniform(np.log(.002), np.log(.016)))),
                       float(rng.choice([0.0, 0.005, 0.015])), float(rng.choice([0.0, 0.02, 0.06])),
                       float(rng.uniform(.05, .25)), float(np.exp(rng.normal(-.15, .3))),
                       float(np.exp(rng.normal(.2, .25))))
    return Profile(float(rng.choice([15, 20, 24, 30, 30, 30, 45, 60])), float(np.exp(rng.uniform(np.log(.0012), np.log(.010)))),
                   float(rng.choice([0.0, 0.0, 0.003, 0.01])), float(rng.choice([0.0, 0.0, 0.01, 0.04])),
                   float(rng.uniform(.07, .2)), float(np.exp(rng.normal(0, .25))), float(np.exp(rng.normal(0, .2))))


# ---------------------------------------------------------------- paths
def _minjerk(u): return 10 * u**3 - 15 * u**4 + 6 * u**5
def _cosine(u): return 0.5 - 0.5 * np.cos(np.pi * u)
def _linear(u): return u
def _overshoot(u): return _minjerk(u) + 0.10 * np.sin(np.pi * u) * (1 - u)
SHAPES = (_minjerk, _minjerk, _cosine, _linear, _overshoot)


@dataclass
class Path:
    x0: float
    y0: float
    segs: List[Tuple[float, float, float, float, Callable]] = field(default_factory=list)  # t0,t1,dx,dy,shape
    oscs: List[Tuple[float, float, float, float, float]] = field(default_factory=list)     # t0,t1,amp,freq,phase (y)

    def eval(self, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.full_like(t, self.x0, dtype=float)
        y = np.full_like(t, self.y0, dtype=float)
        for t0, t1, dx, dy, shape in self.segs:
            u = np.clip((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0)
            s = shape(u)
            x += dx * s
            y += dy * s
        for t0, t1, amp, freq, ph in self.oscs:
            m = (t >= t0) & (t <= t1)
            y = y + np.where(m, amp * np.sin(2 * np.pi * freq * (t - t0) + ph), 0.0)
        return x, y


@dataclass
class Sequence:
    kind: str
    t: np.ndarray
    x: np.ndarray            # noisy observations
    y: np.ndarray
    present: np.ndarray
    clean_y: np.ndarray
    events: List[Tuple[float, float, SwipeDirection, float]]   # t0, t1, direction, amplitude
    palm: float
    fps: float

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])


def _vertical_swipe(rng, prof, y_room: Tuple[float, float]):
    amp = float(np.clip(rng.uniform(.14, .45) * prof.amp_scale, .10, .55))
    dur = float(np.clip(rng.uniform(.15, .5) * prof.dur_scale, .12, .6))
    dur = min(dur, amp / MIN_SWIPE_SPEED)
    dur = max(dur, .12)
    up = bool(rng.random() < .5)
    return amp, dur, up


def gen_sequence(rng: np.random.Generator, kind: str, prof: Profile) -> Sequence:
    x0, y0 = rng.uniform(.25, .75), rng.uniform(.3, .7)
    path = Path(x0, y0)
    events: List[Tuple[float, float, SwipeDirection, float]] = []
    t_cur = float(rng.uniform(.3, 1.2))
    absent: List[Tuple[float, float]] = []

    def add_swipe(t_start: float, up: bool, amp: float, dur: float, wobble: float = None):
        dy = -amp if up else amp
        wob = rng.uniform(-.2, .2) * amp if wobble is None else wobble
        shape = SHAPES[rng.integers(len(SHAPES))]
        path.segs.append((t_start, t_start + dur, wob, dy, shape))
        events.append((t_start, t_start + dur, SwipeDirection.UP if up else SwipeDirection.DOWN, amp))

    if kind == "swipe":
        amp, dur, up = _vertical_swipe(rng, prof, (0, 1))
        add_swipe(t_cur, up, amp, dur); end = t_cur + dur + rng.uniform(.4, 1.0)
    elif kind == "swipe_return":
        amp, dur, up = _vertical_swipe(rng, prof, (0, 1))
        add_swipe(t_cur, up, amp, dur)
        rdur = float(np.clip(rng.uniform(.15, .6), .15, .6))
        r0 = t_cur + dur + rng.uniform(0, .15)
        path.segs.append((r0, r0 + rdur, -path.segs[-1][2], -path.segs[-1][3], SHAPES[rng.integers(len(SHAPES))]))
        end = r0 + rdur + rng.uniform(.4, .9)
    elif kind == "double":
        amp, dur, up = _vertical_swipe(rng, prof, (0, 1))
        add_swipe(t_cur, up, amp, dur)
        # reposition slowly back (not a swipe), then second swipe in a random direction
        back0 = t_cur + dur + rng.uniform(.2, .5)
        bdur = rng.uniform(.8, 1.4)
        path.segs.append((back0, back0 + bdur, 0.0, -path.segs[-1][3] * rng.uniform(.8, 1.0), _cosine))
        t2 = back0 + bdur + rng.uniform(.3, .8)
        amp2, dur2, up2 = _vertical_swipe(rng, prof, (0, 1))
        add_swipe(t2, up2, amp2, dur2); end = t2 + dur2 + rng.uniform(.4, .9)
    elif kind == "idle":
        end = t_cur + rng.uniform(3, 6)
    elif kind == "drift":
        d = rng.uniform(1.5, 4.0); amp = rng.uniform(.05, min(.4, .17 * d))
        path.segs.append((t_cur, t_cur + d, rng.uniform(-.05, .05), amp * rng.choice([-1, 1]), _linear))
        end = t_cur + d + .5
    elif kind == "slow_move":
        d = rng.uniform(.8, 2.2); amp = rng.uniform(.12, .5)
        if amp / d >= MIN_SWIPE_SPEED:
            d = amp / (MIN_SWIPE_SPEED * rng.uniform(.4, .9))
        path.segs.append((t_cur, t_cur + d, rng.uniform(-.1, .1), amp * rng.choice([-1, 1]), SHAPES[rng.integers(len(SHAPES))]))
        end = t_cur + d + .6
    elif kind == "horizontal":
        amp = float(np.clip(rng.uniform(.15, .5) * prof.amp_scale, .12, .6)); dur = float(np.clip(rng.uniform(.15, .6) * prof.dur_scale, .12, .8))
        path.segs.append((t_cur, t_cur + dur, amp * rng.choice([-1, 1]), rng.uniform(-.25, .25) * amp, SHAPES[rng.integers(len(SHAPES))]))
        end = t_cur + dur + rng.uniform(.4, 1)
    elif kind == "diagonal":
        amp = float(np.clip(rng.uniform(.15, .5) * prof.amp_scale, .12, .6)); dur = float(np.clip(rng.uniform(.15, .6) * prof.dur_scale, .12, .8))
        ang = np.deg2rad(rng.uniform(15, 45))             # at most 45 degrees from horizontal
        path.segs.append((t_cur, t_cur + dur, amp * np.cos(ang) * rng.choice([-1, 1]),
                          amp * np.sin(ang) * rng.choice([-1, 1]), SHAPES[rng.integers(len(SHAPES))]))
        end = t_cur + dur + rng.uniform(.4, 1)
    elif kind == "fidget":
        end = t_cur + rng.uniform(3, 6); tt = t_cur
        while tt < end - .5:
            d = rng.uniform(.15, .6)
            path.segs.append((tt, tt + d, rng.normal(0, .03), rng.normal(0, .035), SHAPES[rng.integers(len(SHAPES))]))
            tt += d + rng.uniform(0, .5)
    elif kind == "wave_small":
        d = rng.uniform(2, 4)
        path.oscs.append((t_cur, t_cur + d, rng.uniform(.015, .06), rng.uniform(2, 5), rng.uniform(0, 6.28)))
        end = t_cur + d + .4
    elif kind == "enter":      # hand appears from nowhere somewhere on screen, then rests / nudges
        end = t_cur + rng.uniform(2, 4)
        absent.append((0.0, t_cur + rng.uniform(.2, .8)))
        if rng.random() < .5:
            path.segs.append((t_cur + 1.0, t_cur + 1.0 + rng.uniform(.5, 1.2), rng.normal(0, .05), rng.normal(0, .05), _cosine))
    else:
        raise ValueError(kind)

    # --- sample on a jittered frame grid
    dt = 1.0 / prof.fps
    n = int(end / dt)
    t = np.arange(n) * dt + rng.uniform(-.08, .08, n) * dt + 1.0
    t = np.maximum.accumulate(t)
    t[1:] = np.maximum(t[1:], t[:-1] + 1e-4)
    cx, cy = path.eval(t - 1.0)
    # --- observation noise
    def wander(n_):
        w = np.zeros(n_); e = rng.normal(0, prof.tremor * 1.0, n_)
        for i in range(1, n_):
            w[i] = .9 * w[i - 1] + e[i]
        return w
    ox = cx + rng.normal(0, prof.tremor, n) + wander(n) * .8
    oy = cy + rng.normal(0, prof.tremor, n) + wander(n) * .8
    spikes = rng.random(n) < prof.outlier_p
    oy = oy + spikes * rng.uniform(.05, .2, n) * rng.choice([-1, 1], n)
    present = np.ones(n, bool)
    if prof.dropout_p > 0:
        present &= ~(rng.random(n) < prof.dropout_p)
        if rng.random() < .4:     # short burst
            b = int(rng.integers(0, max(1, n - 5))); present[b:b + int(rng.integers(2, 5))] = False
    for a, b in absent:
        present &= ~((t - 1.0 >= a) & (t - 1.0 < b))
    ev = [(a + 1.0, b + 1.0, d, amp) for a, b, d, amp in events]
    return Sequence(kind, t, ox, oy, present, cy, ev, prof.palm, prof.fps)


def sample_sequences(rng: np.random.Generator, n: int, shift: bool = False, kinds=None, weights=None,
                     wide: bool = False) -> List[Sequence]:
    kinds = kinds or KINDS
    w = weights if weights is not None else (KIND_WEIGHTS if kinds is KINDS else [1.0] * len(kinds))
    p = np.array(w, float)
    p = p / p.sum()
    out = []
    for _ in range(n):
        out.append(gen_sequence(rng, str(rng.choice(kinds, p=p)), sample_profile(rng, shift, wide)))
    return out


def frames_from_sequence(seq: Sequence) -> List[HandFrame]:
    return [HandFrame(float(seq.t[k]), make_hand(seq.x[k], seq.y[k], "point", seq.palm) if seq.present[k] else None)
            for k in range(len(seq.t))]


# ---------------------------------------------------------------- training data
def label_at(seq: Sequence, k: int) -> Optional[int]:
    """1 = deliberate swipe finished enough to fire, 0 = must not fire, None = ambiguous (ignored)."""
    t = seq.t[k]
    for (t0, t1, _d, amp) in seq.events:
        if t0 - 1e-9 <= t <= t1 + 0.4:
            y_start = seq.clean_y[max(0, int(np.searchsorted(seq.t, t0)) - 1)]
            p = abs(seq.clean_y[k] - y_start) / max(amp, 1e-6)
            if t <= t1 + 0.15:
                return 1 if p >= 0.6 else (0 if p < 0.35 else None)
            return None      # swipe still in the window but late: do not force either answer
    return 0


def trail_features(seq: Sequence, alpha: float = 0.5, window_s: float = 0.5, loss_s: float = 0.3,
                   gap_s: float = 0.2, spatial_scale: float = 1.0):
    """Replays the classifier's smoothing/windowing on a sequence; yields (frame index, features)."""
    trail: deque = deque()
    xs = ys = None
    last_t = None
    for k in range(len(seq.t)):
        if not seq.present[k]:
            if last_t is not None and seq.t[k] - last_t > loss_s:
                trail.clear(); xs = ys = None; last_t = None
            continue
        t = float(seq.t[k])
        if last_t is not None and t - last_t > gap_s:
            trail.clear(); xs = ys = None
        if xs is None:
            xs, ys = float(seq.x[k]), float(seq.y[k])
        else:
            xs += alpha * (seq.x[k] - xs); ys += alpha * (seq.y[k] - ys)
        last_t = t
        trail.append((t, xs, ys))
        while trail and t - trail[0][0] > window_s:
            trail.popleft()
        if len(trail) < 4:
            continue
        ts = np.fromiter((p[0] for p in trail), float, len(trail))
        xa = np.fromiter((p[1] for p in trail), float, len(trail))
        ya = np.fromiter((p[2] for p in trail), float, len(trail))
        cand = find_candidate(ts, xa, ya)
        if cand is None or cand.seg_n < 4 or cand.duration < 0.08 or cand.travel < 0.03:
            continue
        yield k, swipe_features(ts, xa, ya, cand, seq.palm, spatial_scale)


def trail_samples(seq: Sequence, **kw):
    """(features, label) pairs; frames whose label is ambiguous are dropped."""
    for k, f in trail_features(seq, **kw):
        lab = label_at(seq, k)
        if lab is not None:
            yield f, lab


def build_dataset(seqs: List[Sequence]):
    X, Y = [], []
    for s in seqs:
        for f, lab in trail_samples(s):
            X.append(f); Y.append(lab)
    return np.array(X), np.array(Y, dtype=float)


# ---------------------------------------------------------------- end-to-end event evaluation
def evaluate_events(factory: Callable[[], object], seqs: List[Sequence]) -> Dict:
    tp = fn = fp = wrong = 0
    lat: List[float] = []
    minutes = 0.0
    per_kind: Dict[str, Dict[str, int]] = {}
    for s in seqs:
        clf = factory()
        evs = []
        for f in frames_from_sequence(s):
            r = clf.update(f)
            if r.event is not None:
                evs.append((f.t, r.event.direction))
        minutes += s.duration / 60.0
        used = [False] * len(evs)
        k = per_kind.setdefault(s.kind, {"seqs": 0, "true": 0, "tp": 0, "fp": 0, "wrong": 0})
        k["seqs"] += 1
        for (t0, t1, d, _a) in s.events:
            k["true"] += 1
            hit = None
            for i, (te, de) in enumerate(evs):
                if not used[i] and t0 - 0.05 <= te <= t1 + 0.4:
                    hit = i; break
            if hit is None:
                fn += 1
            elif evs[hit][1] == d:
                tp += 1; k["tp"] += 1; used[hit] = True; lat.append(evs[hit][0] - t0)
            else:
                wrong += 1; k["wrong"] += 1; used[hit] = True; fn += 1
        extra = sum(1 for u in used if not u)
        fp += extra; k["fp"] += extra
    n_true = tp + fn
    return {"true_swipes": n_true, "recall": tp / max(1, n_true), "tp": tp, "missed": fn - wrong,
            "wrong_direction": wrong, "false_positives": fp, "fp_per_minute": fp / max(minutes, 1e-9),
            "minutes": minutes, "latency_median_s": float(np.median(lat)) if lat else None,
            "latency_p90_s": float(np.percentile(lat, 90)) if lat else None, "per_kind": per_kind}
