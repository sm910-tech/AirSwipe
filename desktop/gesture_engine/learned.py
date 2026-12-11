"""Small MLP that decides "is this window a deliberate swipe?" (inference only, numpy)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from .features import FEATURE_NAMES

DEFAULT_MODEL_PATH = Path(__file__).with_name("motion_model_default.json")


@dataclass
class MotionModel:
    mean: np.ndarray
    std: np.ndarray
    weights: List[np.ndarray]     # W_k with shape (in, out)
    biases: List[np.ndarray]
    meta: dict

    def predict(self, features: np.ndarray) -> float:
        x = (np.asarray(features, dtype=np.float64) - self.mean) / self.std
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if k < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
        z = float(np.clip(x[0], -30.0, 30.0))
        return 1.0 / (1.0 + np.exp(-z))

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        x = (X - self.mean) / self.std
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if k < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
        return 1.0 / (1.0 + np.exp(-np.clip(x[:, 0], -30, 30)))

    def to_dict(self) -> dict:
        return {
            "format": "airswipe-motion-mlp-1",
            "features": list(FEATURE_NAMES),
            "mean": self.mean.tolist(), "std": self.std.tolist(),
            "layers": [{"W": w.tolist(), "b": b.tolist()} for w, b in zip(self.weights, self.biases)],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MotionModel":
        if d.get("format") != "airswipe-motion-mlp-1" or list(d.get("features", [])) != list(FEATURE_NAMES):
            raise ValueError("incompatible motion model")
        weights = [np.array(l["W"], dtype=np.float64) for l in d["layers"]]
        biases = [np.array(l["b"], dtype=np.float64) for l in d["layers"]]
        mean, std = np.array(d["mean"], float), np.array(d["std"], float)
        if weights[0].shape[0] != len(FEATURE_NAMES) or weights[-1].shape[1] != 1 or np.any(std <= 0):
            raise ValueError("malformed motion model")
        for w, b in zip(weights, biases):
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
                raise ValueError("non-finite weights")
        return cls(mean, std, weights, biases, d.get("meta", {}))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path) -> Optional["MotionModel"]:
        try:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None


_default_cache: Optional[MotionModel] = None
_default_loaded = False


def default_model() -> Optional[MotionModel]:
    global _default_cache, _default_loaded
    if not _default_loaded:
        _default_cache = MotionModel.load(DEFAULT_MODEL_PATH)
        _default_loaded = True
    return _default_cache
