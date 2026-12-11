"""Per-session statistics that can be shared to debug real-world behaviour. No images or landmarks."""
from __future__ import annotations

import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np

from .paths import settings_dir


class SessionStats:
    def __init__(self, engine: str):
        self.engine, self.t0 = engine, time.time()
        self.fps: List[float] = []
        self.infer: List[float] = []
        self.states: Counter = Counter()
        self.events: Counter = Counter()
        self.notices: Counter = Counter()
        self.frames = self.skipped = self.hand_frames = 0

    def frame(self, fps: float, infer_ms: float, state: str, hand: bool, skipped: bool) -> None:
        self.frames += 1
        self.states[state] += 1
        self.skipped += skipped
        self.hand_frames += hand
        if fps > 0:
            self.fps.append(fps)
        if infer_ms > 0:
            self.infer.append(infer_ms)

    def event(self, label: str) -> None:
        self.events[label] += 1

    def notice(self, text: str) -> None:
        self.notices[text] += 1

    def summary(self) -> Dict:
        pct = lambda a, q: float(np.percentile(a, q)) if a else None
        return {
            "app": "AirSwipe desktop", "python": platform.python_version(), "os": platform.platform(),
            "engine": self.engine, "duration_s": round(time.time() - self.t0, 1), "frames": self.frames,
            "frames_with_hand": self.hand_frames, "frames_detector_skipped": self.skipped,
            "fps": {"median": pct(self.fps, 50), "p5": pct(self.fps, 5)},
            "inference_ms": {"median": pct(self.infer, 50), "p95": pct(self.infer, 95)},
            "state_frames": dict(self.states), "scroll_events": dict(self.events),
            "scroll_not_delivered": dict(self.notices),
        }


def save_summary(summary: Dict, folder: Path = None) -> Path:
    folder = Path(folder or settings_dir() / "reports")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / time.strftime("session-%Y%m%d-%H%M%S.json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
