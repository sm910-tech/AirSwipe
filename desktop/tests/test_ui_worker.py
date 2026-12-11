"""UI + worker integration (offscreen Qt, fake camera and fake tracker; no webcam needed)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from app.settings import Settings
from app.worker import VisionWorker
from camera.capture import CameraError
from gesture_engine import GestureConfig, OutputMode, RecordingDispatcher, ScrollAction
from ui import theme
from ui.main_window import MainWindow

from synthetic import Stream


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.STYLESHEET)
    return app


class FakeCamera:
    """Delivers one frame per read and advances the (patched) clock by 1/30 s each time."""

    def __init__(self, frames, worker_ref, clock=None):
        self.frames, self.i, self.worker_ref, self.clock, self.closed = frames, 0, worker_ref, clock, False

    def open(self): pass

    def read(self):
        if self.i >= len(self.frames):
            self.worker_ref[0].request_stop()
            return False, None
        self.i += 1
        if self.clock is not None:
            self.clock["t"] += 1 / 30
        return True, np.full((480, 640, 3), 120, np.uint8)

    def close(self): self.closed = True


class ScriptedTracker:
    def __init__(self, frames): self._it = iter(frames)
    def detect(self, rgb, ts):
        return next(self._it).landmarks
    def close(self): pass


def test_main_window_builds_with_expected_controls(qapp):
    win = MainWindow(Settings(gesture=GestureConfig(sensitivity=0.7)))
    win.show(); qapp.processEvents()
    assert win.sens.value() == 70 and not win.calib_btn.isEnabled()
    assert win.start_btn.text() == "Start" and "not available" in win.prox_label.text()
    assert win.current_config().sensitivity == pytest.approx(0.7)
    win.close()


def test_sliders_update_config(qapp):
    win = MainWindow()
    win.sens.set_value(20); win.cool.set_value(150); win.strength.set_value(7)
    win.invert.setChecked(True)
    cfg = win.current_config()
    assert (cfg.sensitivity, cfg.cooldown_s, cfg.scroll_strength, cfg.invert_direction) == (0.2, 1.5, 7, True)
    win.close()


def test_worker_end_to_end_with_scripted_hand(qapp, monkeypatch):
    import app.worker as wk
    clock = {"t": 100.0}
    monkeypatch.setattr(wk.time, "monotonic", lambda: clock["t"])
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.4)
    ref, disp, got = [None], RecordingDispatcher(), {"actions": [], "frames": 0, "status": []}
    w = VisionWorker(0, GestureConfig(), OutputMode.WHEEL, "unused",
                     camera_factory=lambda i: FakeCamera(s.frames, ref, clock),
                     tracker_factory=lambda: ScriptedTracker(s.frames), dispatcher=disp)
    ref[0] = w
    w.action.connect(got["actions"].append)
    w.frame_ready.connect(lambda img: got.__setitem__("frames", got["frames"] + 1))
    w.status.connect(got["status"].append)
    w.run()      # run synchronously in this thread (the loop is identical in QThread)
    assert got["actions"] == ["Next item"]
    assert len(disp.commands) == 1 and disp.commands[0].action == ScrollAction.NEXT_ITEM
    assert got["frames"] == len(s.frames) and got["status"]


def test_worker_reports_camera_error(qapp):
    class Broken:
        def open(self): raise CameraError("no camera")
        def close(self): pass
    errors = []
    w = VisionWorker(0, GestureConfig(), OutputMode.WHEEL, "unused", camera_factory=lambda i: Broken())
    w.error.connect(errors.append)
    w.run()
    assert errors == ["no camera"]


def test_worker_reports_missing_model(qapp, tmp_path):
    class Cam:
        closed = False
        def open(self): pass
        def close(self): Cam.closed = True
    errors = []
    w = VisionWorker(0, GestureConfig(), OutputMode.WHEEL, tmp_path / "nope.task", camera_factory=lambda i: Cam())
    w.error.connect(errors.append)
    w.run()
    assert errors and "model is missing" in errors[0] and Cam.closed


def test_worker_gives_up_when_camera_stops_delivering(qapp):
    class Dead:
        def open(self): pass
        def read(self): return False, None
        def close(self): pass
    errors = []
    w = VisionWorker(0, GestureConfig(), OutputMode.WHEEL, "x", camera_factory=lambda i: Dead(),
                     tracker_factory=lambda: ScriptedTracker([]), dispatcher=RecordingDispatcher())
    w.error.connect(errors.append)
    w.run()
    assert errors and "stopped delivering" in errors[0]


def test_worker_calibration_flow(qapp, monkeypatch):
    import app.worker as wk
    monkeypatch.setattr(wk, "CAL_STILL_S", 1.0)
    monkeypatch.setattr(wk, "CAL_TOTAL_S", 3.2)
    clock = {"t": 100.0}
    monkeypatch.setattr(wk.time, "monotonic", lambda: clock["t"])
    s = Stream(y=0.65).hold(1.0)
    for _ in range(3):
        s.move(0, -0.25, 0.25).hold(0.1).move(0, 0.25, 0.25).hold(0.1)
    s.hold(1.0)                      # total ~4.3 s of frames, calibration ends at 3.2 s
    ref, results = [None], []
    w = VisionWorker(0, GestureConfig(), OutputMode.WHEEL, "x",
                     camera_factory=lambda i: FakeCamera(s.frames, ref, clock),
                     tracker_factory=lambda: ScriptedTracker(s.frames), dispatcher=RecordingDispatcher())
    ref[0] = w
    w.calibration.connect(results.append)
    w.begin_calibration()
    w.run()
    assert results and results[-1]["done"] and results[-1]["ok"], results[-1]
    assert 0.05 <= results[-1]["calibrated_travel"] <= 0.35
    assert w.pipeline.dispatch_enabled          # scrolling is re-enabled after calibration


def test_session_report_has_stats_and_no_images(qapp, monkeypatch, tmp_path):
    import json
    import app.worker as wk
    from app.diagnostics import save_summary
    clock = {"t": 100.0}
    monkeypatch.setattr(wk.time, "monotonic", lambda: clock["t"])
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.4)
    ref, got = [None], []
    w = VisionWorker(0, GestureConfig(), OutputMode.WHEEL, "x",
                     camera_factory=lambda i: FakeCamera(s.frames, ref, clock),
                     tracker_factory=lambda: ScriptedTracker(s.frames), dispatcher=RecordingDispatcher())
    ref[0] = w
    w.summary.connect(got.append)
    w.run()
    assert len(got) == 1
    r = got[0]
    assert r["frames"] == len(s.frames) and r["scroll_events"] == {"Next item": 1} and r["engine"] in ("learned", "rules")
    path = save_summary(r, tmp_path)
    text = path.read_text()
    assert json.loads(text)["frames"] == r["frames"] and "landmark" not in text.lower()
