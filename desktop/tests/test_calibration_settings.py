import json

import numpy as np

from app.settings import Settings, load_settings, save_settings
from gesture_engine import (Calibrator, GestureClassifier, GestureConfig, HandFrame,
                            OutputMode)

from synthetic import Stream, events, run


def _calibrate(still_noise, swipe_travel, swipes=4):
    cal = Calibrator()
    s = Stream(y=0.65, noise=still_noise).hold(2.0)
    for f in s.frames:
        cal.add(f)
    cal.begin_swipes()
    s2 = Stream(t0=s.t, y=0.65, noise=still_noise)
    for _ in range(swipes):
        s2.move(0, -swipe_travel, 0.3).hold(0.15).move(0, swipe_travel, 0.3).hold(0.15)
    for f in s2.frames:
        cal.add(f)
    return cal, cal.result()


def test_calibration_measures_swipe_size():
    cal, res = _calibrate(0.002, 0.30)
    assert res.ok and 0.25 <= res.typical_travel <= 0.31
    assert 0.12 <= res.calibrated_travel <= 0.16


def test_small_user_gets_lower_threshold_and_it_works(engine_mode):
    cal, res = _calibrate(0.002, 0.14)
    assert res.ok and res.calibrated_travel < 0.1
    cfg = cal.apply(GestureConfig(), res)
    clf = GestureClassifier(cfg)
    s = Stream(y=0.6).hold(0.3).move(0, -0.14, 0.3).hold(0.3)
    assert len(events(run(clf, s.frames))) == 1
    if engine_mode == "rules":   # default rules would have rejected that smaller swipe
        assert events(run(GestureClassifier(), Stream(y=0.6).hold(0.3).move(0, -0.14, 0.3).hold(0.3).frames)) == []


def test_calibration_rejects_tiny_movement():
    _, res = _calibrate(0.002, 0.02)
    assert not res.ok and "small" in res.message.lower()


def test_calibration_rejects_missing_data():
    assert not Calibrator().result().ok


def test_calibration_ignores_invalid_frames():
    cal = Calibrator()
    cal.add(HandFrame(0.0, None)); cal.add(HandFrame(0.1, "x")); cal.add(HandFrame(0.2, np.nan))
    assert not cal.result().ok


def test_calibrated_threshold_scales_with_sensitivity():
    base = GestureConfig(calibrated_travel=0.12, sensitivity=0.5)
    assert abs(base.min_travel() - 0.12) < 1e-9
    assert GestureConfig(calibrated_travel=0.12, sensitivity=1.0).min_travel() < 0.12 < \
        GestureConfig(calibrated_travel=0.12, sensitivity=0.0).min_travel()


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(camera_index=2, output_mode=OutputMode.ARROW_KEYS,
                 gesture=GestureConfig(sensitivity=0.8, cooldown_s=1.2))
    assert save_settings(s, p)
    loaded = load_settings(p)
    assert loaded.camera_index == 2 and loaded.output_mode == OutputMode.ARROW_KEYS
    assert loaded.gesture.sensitivity == 0.8 and loaded.gesture.cooldown_s == 1.2


def test_corrupt_or_missing_settings_fall_back(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json")
    assert load_settings(p).camera_index == 0
    assert load_settings(tmp_path / "missing.json").gesture.sensitivity == 0.5
    p.write_text(json.dumps({"camera_index": "x", "output_mode": "nope", "gesture": 5}))
    s = load_settings(p)
    assert s.camera_index == 0 and s.output_mode == OutputMode.WHEEL
