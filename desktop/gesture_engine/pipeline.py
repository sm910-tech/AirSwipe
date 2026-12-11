"""camera frame -> preprocessing -> hand landmarks -> classifier -> scroll dispatch."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .actions import (NullDispatcher, OutputMode, ScrollCommand, ScrollDispatcher,
                      build_command)
from .classifier import GestureClassifier
from .preprocess import prepare_frame
from .types import GestureResult, HandFrame


@dataclass
class PipelineOutput:
    display_bgr: Optional[np.ndarray]
    landmarks: Optional[np.ndarray]
    result: GestureResult
    command: Optional[ScrollCommand]
    mean_luma: float
    enhanced: bool
    infer_ms: float
    skipped: bool = False   # detector deliberately not run on this frame (idle power saving)
    delivered: Optional[bool] = None   # did the OS accept the scroll command (None = no command)
    block_reason: Optional[str] = None


class Pipeline:
    def __init__(self, tracker, classifier: Optional[GestureClassifier] = None,
                 dispatcher: Optional[ScrollDispatcher] = None,
                 output_mode: OutputMode = OutputMode.WHEEL, target_width: int = 480,
                 idle_after_s: float = 1.5, idle_stride: int = 3):
        self.tracker = tracker
        self.classifier = classifier or GestureClassifier()
        self.dispatcher = dispatcher or NullDispatcher()
        self.output_mode = output_mode
        self.target_width = target_width
        self.dispatch_enabled = True   # False during calibration
        # Idle power saving: with no hand in view for a while, run the (expensive) detector on only
        # every `idle_stride`-th frame. A hand appearing is noticed within idle_stride frames.
        self.idle_after_s, self.idle_stride = idle_after_s, max(1, idle_stride)
        self._idle_since: Optional[float] = None
        self._idle_count = 0

    def process(self, frame_bgr, t: float) -> PipelineOutput:
        skip = (self._idle_since is not None and t - self._idle_since >= self.idle_after_s
                and self.idle_stride > 1)
        if skip:
            self._idle_count += 1
            skip = self._idle_count % self.idle_stride != 0
        try:
            prepared = prepare_frame(frame_bgr, self.target_width, model_input=not skip)
        except ValueError:
            res = self.classifier.update(HandFrame(t, None))
            return PipelineOutput(None, None, res, None, 0.0, False, 0.0)
        if skip:   # preview-only frame: no enhancement, no detector
            res = self.classifier.update(HandFrame(t, None))
            return PipelineOutput(prepared.bgr, None, res, None, prepared.mean_luma, False, 0.0, skipped=True)
        t0 = time.perf_counter()
        landmarks = self.tracker.detect(prepared.rgb, int(t * 1000))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        res = self.classifier.update(HandFrame(t, landmarks))
        if res.hand_present:
            self._idle_since = None
            self._idle_count = 0
        elif self._idle_since is None:
            self._idle_since = t
        command = None
        delivered = None
        if res.event is not None and self.dispatch_enabled:
            cfg = self.classifier.config
            command = build_command(res.event.direction, cfg.scroll_strength,
                                    cfg.invert_direction, self.output_mode)
            delivered = bool(self.dispatcher.dispatch(command))
        return PipelineOutput(prepared.bgr, landmarks, res, command, prepared.mean_luma,
                              prepared.enhanced, infer_ms, delivered=delivered,
                              block_reason=getattr(self.dispatcher, "last_block_reason", None))
