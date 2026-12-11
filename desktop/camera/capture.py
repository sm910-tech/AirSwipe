"""Webcam access through OpenCV. Cameras are only opened on explicit user action."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .latest import LatestFrameReader


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or stops delivering frames."""


@dataclass(frozen=True)
class CameraInfo:
    index: int
    name: str


def _backends() -> List[int]:
    if sys.platform == "win32":
        return [getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY), getattr(cv2, "CAP_MSMF", cv2.CAP_ANY), cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def _open_capture(index: int) -> Optional["cv2.VideoCapture"]:
    for backend in _backends():
        cap = cv2.VideoCapture(index, backend)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()
    return None


def scan_cameras(max_index: int = 5) -> List[CameraInfo]:
    """Probe camera indices. This briefly opens each device (the camera LED will blink)."""
    found = []
    for i in range(max_index + 1):
        cap = _open_capture(i)
        if cap is None:
            continue
        ok, _ = cap.read()
        cap.release()
        if ok:
            found.append(CameraInfo(i, f"Camera {i}"))
    return found


class CameraSource:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self._cap: Optional["cv2.VideoCapture"] = None
        self._reader: Optional[LatestFrameReader] = None

    def open(self) -> None:
        cap = _open_capture(self.index)
        if cap is None:
            raise CameraError(f"Could not open camera {self.index}. Is it connected, "
                              "in use by another app, or blocked in Windows privacy settings?")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # pragma: no cover - not supported by every backend
            pass
        self._cap = cap
        self._reader = LatestFrameReader(lambda: self._read_raw(cap)).start()

    @staticmethod
    def _read_raw(cap):
        ok, frame = cap.read()
        return bool(ok), frame if ok else None

    def read_timed(self, timeout: float = 1.0):
        """(ok, newest frame, capture time on the time.monotonic clock). Never returns stale queued frames."""
        if self._reader is None:
            raise CameraError("Camera is not open")
        return self._reader.get(timeout)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame, _t = self.read_timed()
        return ok, frame

    def close(self) -> None:
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraSource":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
