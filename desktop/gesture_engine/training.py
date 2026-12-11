"""Tiny numpy trainer for the motion MLP (used offline and for on-device personalisation)."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .learned import MotionModel


def _init(sizes: Sequence[int], rng) -> Tuple[list, list]:
    ws = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    bs = [np.zeros(b) for b in sizes[1:]]
    return ws, bs


def _forward(X, ws, bs):
    acts = [X]
    x = X
    for k, (w, b) in enumerate(zip(ws, bs)):
        x = x @ w + b
        if k < len(ws) - 1:
            x = np.maximum(x, 0.0)
        acts.append(x)
    return acts


def train_mlp(X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None,
              hidden: Sequence[int] = (16, 8), epochs: int = 60, lr: float = 3e-3, l2: float = 1e-4,
              batch: int = 256, seed: int = 0, val: Optional[Tuple[np.ndarray, np.ndarray]] = None,
              init: Optional[MotionModel] = None, patience: int = 10, meta: Optional[dict] = None) -> MotionModel:
    rng = np.random.default_rng(seed)
    if init is not None:
        mean, std = init.mean.copy(), init.std.copy()
        ws = [w.copy() for w in init.weights]; bs = [b.copy() for b in init.biases]
    else:
        mean = X.mean(axis=0); std = X.std(axis=0); std = np.where(std < 1e-6, 1.0, std)
        ws, bs = _init([X.shape[1], *hidden, 1], rng)
    Xn = (X - mean) / std
    sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    if sample_weight is None and init is None:   # balance the classes
        pos = max(1.0, float(y.sum())); neg = max(1.0, float(len(y) - y.sum()))
        sw = np.where(y > 0.5, 0.5 * len(y) / pos, 0.5 * len(y) / neg)
    m = [np.zeros_like(p) for p in ws + bs]; v = [np.zeros_like(p) for p in ws + bs]
    t = 0
    best = (np.inf, None)
    bad = 0
    for ep in range(epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            idx = order[s:s + batch]
            xb, yb, wb = Xn[idx], y[idx], sw[idx]
            acts = _forward(xb, ws, bs)
            z = np.clip(acts[-1][:, 0], -30, 30)
            p = 1 / (1 + np.exp(-z))
            dz = ((p - yb) * wb / wb.sum())[:, None]
            gws, gbs = [None] * len(ws), [None] * len(bs)
            for k in range(len(ws) - 1, -1, -1):
                gws[k] = acts[k].T @ dz + l2 * ws[k]
                gbs[k] = dz.sum(axis=0)
                if k > 0:
                    dz = (dz @ ws[k].T) * (acts[k] > 0)
            t += 1
            params, grads = ws + bs, gws + gbs
            for i, (pr, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                pr -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        if val is not None:
            Xv, yv = val
            zv = np.clip(_forward((Xv - mean) / std, ws, bs)[-1][:, 0], -30, 30)
            pv = 1 / (1 + np.exp(-zv))
            loss = float(-np.mean(yv * np.log(pv + 1e-9) + (1 - yv) * np.log(1 - pv + 1e-9)))
            if loss < best[0] - 1e-5:
                best = (loss, ([w.copy() for w in ws], [b.copy() for b in bs])); bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best[1] is not None:
        ws, bs = best[1]
    return MotionModel(mean, std, ws, bs, dict(meta or {}))
