"""Runs only where the real MediaPipe model file is present (CI downloads it; the sandbox cannot)."""
import numpy as np
import pytest

from app import paths

pytestmark = pytest.mark.skipif(not paths.model_path().exists(), reason="hand_landmarker.task not present")


def test_real_tracker_loads_and_sees_no_hand_in_empty_frames():
    from gesture_engine.landmarker import HandTracker
    tr = HandTracker(paths.model_path())
    try:
        rng = np.random.default_rng(0)
        for i, f in enumerate((np.zeros((240, 320, 3), np.uint8), np.full((240, 320, 3), 128, np.uint8),
                               rng.integers(0, 255, (240, 320, 3), dtype=np.uint8))):
            assert tr.detect(f, 10 * (i + 1)) is None
    finally:
        tr.close()


def test_real_pipeline_idle_skipping_and_timestamps_with_real_model():
    from gesture_engine import GestureClassifier
    from gesture_engine.landmarker import HandTracker
    from gesture_engine.pipeline import Pipeline
    tr = HandTracker(paths.model_path())
    try:
        pipe = Pipeline(tr, GestureClassifier(), idle_after_s=0.2)
        f = np.full((480, 640, 3), 120, np.uint8)
        outs = [pipe.process(f, i / 30.0) for i in range(60)]     # 2 s without a hand
        assert any(o.skipped for o in outs) and all(o.result.event is None for o in outs)
    finally:
        tr.close()
