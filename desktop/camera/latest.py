"""Always-fresh frame delivery with capture timestamps.

Webcam drivers queue frames. If inference is slower than the camera, reading from the queue returns
old frames (visible lag between hand and scroll) and processing-time timestamps distort swipe speed.
This reader grabs continuously on its own thread, keeps only the newest frame, and stamps it when it
arrives, so the consumer always works on the latest image with an accurate time.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np

ReadFn = Callable[[], Tuple[bool, Optional[np.ndarray]]]


class LatestFrameReader:
    def __init__(self, read_fn: ReadFn, clock: Callable[[], float] = time.monotonic):
        self._read, self._clock = read_fn, clock
        self._cv = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._t = 0.0
        self._seq = 0              # frames produced
        self._consumed = 0         # sequence number last handed to the consumer
        self._fails = 0
        self._stop = False
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, name="airswipe-camera", daemon=True)

    def start(self) -> "LatestFrameReader":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop:
            try:
                ok, frame = self._read()
            except Exception:  # noqa: BLE001 - a driver error must not kill the thread silently
                ok, frame = False, None
            t = self._clock()
            with self._cv:
                if ok and frame is not None:
                    if self._seq > self._consumed:
                        self.dropped += 1      # previous frame was never used: replaced by this newer one
                    self._frame, self._t = frame, t
                    self._seq += 1
                    self._fails = 0
                else:
                    self._fails += 1
                    if self._fails > 1:
                        time.sleep(0.005)
                self._cv.notify_all()

    def get(self, timeout: float = 1.0) -> Tuple[bool, Optional[np.ndarray], float]:
        """Newest frame not yet returned: (ok, frame, capture_time). ok=False on timeout/failure."""
        deadline = time.monotonic() + timeout        # real time: the injected clock only stamps frames
        with self._cv:
            while self._seq == self._consumed:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop:
                    return False, None, self._clock()
                self._cv.wait(min(remaining, 0.05))
            self._consumed = self._seq
            return True, self._frame, self._t

    @property
    def consecutive_failures(self) -> int:
        return self._fails

    def stop(self) -> None:
        self._stop = True
        with self._cv:
            self._cv.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
