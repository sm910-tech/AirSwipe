"""Integration: synthetic camera frames -> pipeline -> classifier -> dispatcher."""
import numpy as np
import pytest

from gesture_engine import GestureClassifier, GestureConfig, OutputMode, RecordingDispatcher, \
    ScrollAction
from gesture_engine.pipeline import Pipeline
from gesture_engine.preprocess import prepare_frame

from synthetic import Stream


class ScriptedTracker:
    """Stands in for MediaPipe: returns pre-scripted landmarks, one per frame."""

    def __init__(self, frames):
        self._it = iter(frames)
        self.calls = 0

    def detect(self, rgb, timestamp_ms):
        self.calls += 1
        assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3
        return next(self._it).landmarks

    def close(self):
        pass


def blank(w=640, h=480, value=120):
    return np.full((h, w, 3), value, np.uint8)


def test_pipeline_dispatches_next_item_for_upward_swipe():
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.4)
    disp = RecordingDispatcher()
    pipe = Pipeline(ScriptedTracker(s.frames), GestureClassifier(), disp)
    outs = [pipe.process(blank(), f.t) for f in s.frames]
    assert len(disp.commands) == 1
    assert disp.commands[0].action == ScrollAction.NEXT_ITEM and disp.commands[0].wheel_delta < 0
    assert sum(o.command is not None for o in outs) == 1
    assert outs[0].display_bgr.shape[1] == 480       # downscaled for low CPU


def test_pipeline_honours_config_and_mode():
    s = Stream(y=0.35).hold(0.4).move(0, 0.30, 0.3).hold(0.4)
    disp = RecordingDispatcher()
    clf = GestureClassifier(GestureConfig(scroll_strength=5, invert_direction=True))
    pipe = Pipeline(ScriptedTracker(s.frames), clf, disp, OutputMode.WHEEL)
    for f in s.frames:
        pipe.process(blank(), f.t)
    assert disp.commands[0].action == ScrollAction.NEXT_ITEM   # inverted
    assert disp.commands[0].wheel_delta == -600


def test_dispatch_can_be_disabled_for_calibration():
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.4)
    disp = RecordingDispatcher()
    pipe = Pipeline(ScriptedTracker(s.frames), GestureClassifier(), disp)
    pipe.dispatch_enabled = False
    outs = [pipe.process(blank(), f.t) for f in s.frames]
    assert disp.commands == [] and any(o.result.event for o in outs)


def test_bad_camera_frame_does_not_crash():
    pipe = Pipeline(ScriptedTracker([]), GestureClassifier(), RecordingDispatcher())
    out = pipe.process(None, 1.0)
    assert out.display_bgr is None and out.result.event is None
    out = pipe.process(np.zeros((0, 0, 3), np.uint8), 1.1)
    assert out.result.event is None


def test_low_light_frames_are_enhanced_and_bright_ones_are_not():
    rng = np.random.default_rng(0)
    dark = (rng.random((240, 320, 3)) * 40).astype(np.uint8)
    bright = np.full((240, 320, 3), 150, np.uint8)
    d, b = prepare_frame(dark), prepare_frame(bright)
    assert d.enhanced and not b.enhanced
    assert d.rgb.mean() > dark.mean()                 # CLAHE lifted the model input
    assert d.bgr.mean() < d.rgb.mean()                # preview stays untouched


def test_prepare_frame_mirrors_and_resizes():
    img = np.zeros((480, 960, 3), np.uint8)
    img[:, :100] = (0, 0, 255)                        # red band on the left
    p = prepare_frame(img, target_width=480)
    assert p.bgr.shape == (240, 480, 3)
    assert p.bgr[:, -1, 2].max() == 255 and p.bgr[:, 0, 2].max() == 0   # now on the right


def test_prepare_frame_rejects_garbage():
    for bad in (None, "x", np.zeros((10, 10)), np.zeros((10, 10, 4), np.uint8)):
        with pytest.raises(ValueError):
            prepare_frame(bad)
