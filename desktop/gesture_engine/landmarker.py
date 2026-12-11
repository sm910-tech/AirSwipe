"""Thin wrapper around the MediaPipe Hand Landmarker (Tasks API, CPU by default)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol

import numpy as np


class HandTrackerProtocol(Protocol):
    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> Optional[np.ndarray]: ...
    def close(self) -> None: ...


class HandTracker:
    """Returns a (21, 3) float32 array of normalised landmarks, or ``None``."""

    def __init__(self, model_path, num_hands: int = 1, min_detection: float = 0.5,
                 min_presence: float = 0.5, min_tracking: float = 0.5):
        path = Path(model_path)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Hand Landmarker model not found or empty: {path}")
        import mediapipe as mp  # imported lazily so the engine tests need no mediapipe
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),  # CPU delegate (default)
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> Optional[np.ndarray]:
        ts = int(timestamp_ms)
        if ts <= self._last_ts:       # MediaPipe VIDEO mode needs strictly increasing stamps
            ts = self._last_ts + 1
        self._last_ts = ts
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, ts)
        if not result.hand_landmarks:
            return None
        hand = result.hand_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:  # pragma: no cover - best effort on shutdown
            pass
