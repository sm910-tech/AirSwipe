"""Background capture + inference thread. All video stays in memory and is never written."""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from camera.capture import CameraError, CameraSource
from .diagnostics import SessionStats
from gesture_engine import (Calibrator, GestureClassifier, GestureConfig, HandFrame, MotionModel,
                            OutputMode, PHASES, PersonalRecorder, create_dispatcher, personalize)
from gesture_engine.landmarker import HandTracker
from gesture_engine.overlay import draw_hand
from gesture_engine.pipeline import Pipeline

log = logging.getLogger("airswipe.worker")

CAL_STILL_S, CAL_TOTAL_S = 2.0, 8.0


class VisionWorker(QThread):
    frame_ready = Signal(QImage)
    status = Signal(dict)
    error = Signal(str)
    started_ok = Signal()
    action = Signal(str)
    calibration = Signal(dict)
    personalization = Signal(dict)
    notice = Signal(str)
    summary = Signal(dict)

    def __init__(self, camera_index: int, config: GestureConfig, output_mode: OutputMode,
                 model_path, camera_factory: Optional[Callable] = None,
                 tracker_factory: Optional[Callable] = None, dispatcher=None, parent=None,
                 motion_model: Optional[MotionModel] = None):
        super().__init__(parent)
        self._camera_index = camera_index
        self._config = config
        self._output_mode = output_mode
        self._model_path = model_path
        self._camera_factory = camera_factory or (lambda i: CameraSource(i))
        self._tracker_factory = tracker_factory or (lambda: HandTracker(model_path))
        self._dispatcher = dispatcher
        self._motion_model = motion_model
        self._stop = False
        self._train_request = False
        self._pending_model: Optional[MotionModel] = None
        self._rec: Optional[PersonalRecorder] = None
        self._rec_t0 = 0.0
        self._calib_request = False
        self._pending_config: Optional[GestureConfig] = None
        self._pending_mode: Optional[OutputMode] = None
        self._cal: Optional[Calibrator] = None
        self._cal_t0 = 0.0
        self.pipeline: Optional[Pipeline] = None

    # ------------------------------------------------------------ GUI-thread API
    def request_stop(self) -> None:
        self._stop = True

    def update_config(self, config: GestureConfig) -> None:
        self._pending_config = config

    def set_output_mode(self, mode: OutputMode) -> None:
        self._pending_mode = mode

    def begin_calibration(self) -> None:
        self._calib_request = True

    def begin_personalization(self) -> None:
        self._train_request = True

    def set_model(self, model: Optional[MotionModel]) -> None:
        self._pending_model = model if model is not None else False   # False = back to bundled default

    # ------------------------------------------------------------------ thread
    def run(self) -> None:
        cam = tracker = None
        try:
            cam = self._camera_factory(self._camera_index)
            cam.open()
            tracker = self._tracker_factory()
        except CameraError as exc:
            self.error.emit(str(exc))
            self._cleanup(cam, tracker)
            return
        except FileNotFoundError as exc:
            self.error.emit(f"Hand tracking model is missing. {exc}")
            self._cleanup(cam, tracker)
            return
        except Exception as exc:  # noqa: BLE001 - surface anything to the user
            log.exception("start-up failed")
            self.error.emit(f"Could not start hand tracking: {exc}")
            self._cleanup(cam, tracker)
            return
        try:
            dispatcher = self._dispatcher or create_dispatcher()
            clf = (GestureClassifier(self._config, model=self._motion_model)
                   if self._motion_model is not None else GestureClassifier(self._config))
            self.pipeline = Pipeline(tracker, clf, dispatcher, self._output_mode)
            self.started_ok.emit()
            self.loop(cam, self.pipeline)
        except Exception as exc:  # noqa: BLE001
            log.exception("processing loop crashed")
            self.error.emit(f"Processing stopped unexpectedly: {exc}")
        finally:
            self._cleanup(cam, tracker)

    @staticmethod
    def _cleanup(cam, tracker) -> None:
        for res in (tracker, cam):
            try:
                if res is not None:
                    res.close()
            except Exception:  # noqa: BLE001
                pass

    def loop(self, cam, pipeline: Pipeline) -> None:
        fps = 0.0
        last = time.perf_counter()
        failures = 0
        stats = SessionStats("learned" if pipeline.classifier.uses_learned_model else "rules")
        try:
            self._loop_body(cam, pipeline, stats)
        finally:
            self.summary.emit(stats.summary())

    def _loop_body(self, cam, pipeline: Pipeline, stats: SessionStats) -> None:
        fps = 0.0
        last = time.perf_counter()
        failures = 0
        n = 0
        last_action = ""
        while not self._stop:
            cap_t = None
            if hasattr(cam, "read_timed"):
                ok, frame, cap_t = cam.read_timed()      # newest frame + its capture time (no queue lag)
            else:
                ok, frame = cam.read()
            if not ok or frame is None:
                failures += 1
                if failures > 60:
                    self.error.emit("The camera stopped delivering frames.")
                    return
                time.sleep(0.01)
                continue
            failures = 0
            if self._pending_config is not None:
                pipeline.classifier.set_config(self._pending_config)
                self._pending_config = None
            if self._pending_mode is not None:
                pipeline.output_mode = self._pending_mode
                self._pending_mode = None
            if self._pending_model is not None:
                from gesture_engine import default_model
                pipeline.classifier.set_model(default_model() if self._pending_model is False else self._pending_model)
                self._pending_model = None
            t = cap_t if cap_t is not None else time.monotonic()
            out = pipeline.process(frame, t)
            now = time.perf_counter()
            dt = now - last
            last = now
            if dt > 0:
                fps = (1.0 / dt) if fps == 0 else 0.9 * fps + 0.1 * (1.0 / dt)
            self._handle_calibration(t, out, pipeline)
            self._handle_personalization(t, out, pipeline)
            if out.command is not None:
                if out.delivered:
                    last_action = out.command.label
                    stats.event(last_action)
                    self.action.emit(last_action)
                else:
                    reason = out.block_reason or "The scroll command was not delivered."
                    stats.notice(reason)
                    self.notice.emit(reason)
            stats.frame(fps, out.infer_ms, out.result.state.value, out.result.hand_present, out.skipped)
            if out.display_bgr is not None:
                img = out.display_bgr
                draw_hand(img, out.landmarks)
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                self.frame_ready.emit(QImage(rgb.data, w, h, rgb.strides[0],
                                             QImage.Format.Format_RGB888).copy())
            n += 1
            if n % 2 == 0:
                r = out.result
                self.status.emit({
                    "fps": fps, "infer_ms": out.infer_ms, "state": r.state.value,
                    "pose": r.pose.value, "confidence": r.confidence, "paused": pipeline.classifier.paused,
                    "hand": r.hand_present, "hold": r.pose_hold, "luma": out.mean_luma,
                    "enhanced": out.enhanced, "left_frame": r.hand_left_frame,
                    "model": ("learned" if pipeline.classifier.uses_learned_model else "rules"),
                    "skipped": out.skipped,
                })

    # ------------------------------------------------------------- calibration
    def _handle_calibration(self, t: float, out, pipeline: Pipeline) -> None:
        if self._calib_request:
            self._calib_request = False
            self._cal, self._cal_t0 = Calibrator(), t
            pipeline.dispatch_enabled = False
        if self._cal is None:
            return
        elapsed = t - self._cal_t0
        if self._cal.phase == "still" and elapsed >= CAL_STILL_S:
            self._cal.begin_swipes()
        self._cal.add(HandFrame(t, out.landmarks))
        if elapsed < CAL_TOTAL_S:
            msg = ("Hold your hand still in view…" if self._cal.phase == "still"
                   else "Now swipe up and down a few times, naturally.")
            self.calibration.emit({"done": False, "message": msg, "progress": elapsed / CAL_TOTAL_S})
            return
        result = self._cal.result()
        pipeline.dispatch_enabled = True
        self._cal = None
        self.calibration.emit({"done": True, "ok": result.ok, "message": result.message,
                               "progress": 1.0, "calibrated_travel": result.calibrated_travel})

    # --------------------------------------------------------- personalisation
    READY_S = 2.5

    def _handle_personalization(self, t: float, out, pipeline: Pipeline) -> None:
        if self._train_request:
            self._train_request = False
            self._rec, self._rec_t0 = PersonalRecorder(), t
            pipeline.dispatch_enabled = False
        rec = self._rec
        if rec is None:
            return
        elapsed = t - self._rec_t0
        total = sum(self.READY_S + d for _n, _m, d in PHASES)
        start = 0.0
        for name, msg, dur in PHASES:
            if elapsed < start + self.READY_S:
                self.personalization.emit({"done": False, "progress": elapsed / total,
                                           "message": f"Get ready… next: {msg}"})
                return
            if elapsed < start + self.READY_S + dur:
                rec.add(name, HandFrame(t, out.landmarks))
                self.personalization.emit({"done": False, "progress": elapsed / total, "message": msg})
                return
            start += self.READY_S + dur
        self.personalization.emit({"done": False, "progress": 1.0, "message": "Training on your gestures…"})
        base = pipeline.classifier.model
        self._rec = None
        if base is None:
            new, rep = None, type("R", (), {"ok": False, "message": "No learned model is available."})()
        else:
            new, rep = personalize(rec, base)
        pipeline.dispatch_enabled = True
        if new is not None:
            pipeline.classifier.set_model(new)
        self.personalization.emit({"done": True, "ok": rep.ok, "message": rep.message,
                                   "progress": 1.0, "model": new})
