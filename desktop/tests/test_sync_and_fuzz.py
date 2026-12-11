"""Timing / sync behaviour, input guards and randomised robustness checks."""
import threading
import time

import numpy as np
import pytest

from camera.latest import LatestFrameReader
from gesture_engine import (GestureClassifier, GestureConfig, HandFrame, OutputMode, RecordingDispatcher,
                            SwipeDirection, build_command)
from gesture_engine.actions import GuardedDispatcher
from gesture_engine.pipeline import Pipeline
from gesture_engine.simulate import Profile, gen_sequence, make_hand

from synthetic import Stream, events, run


# ------------------------------------------------------------------ camera freshness / timestamps
def test_latest_frame_reader_never_serves_stale_frames_when_consumer_is_slow():
    counter = {"n": 0}

    def produce():                       # a 100 fps "camera"
        time.sleep(0.01)
        counter["n"] += 1
        return True, np.full((2, 2, 3), counter["n"] % 250, np.uint8)

    r = LatestFrameReader(produce).start()
    ages = []
    try:
        for _ in range(12):
            time.sleep(0.08)             # consumer needs 80 ms per frame (12 fps)
            ok, frame, t = r.get(timeout=1.0)
            assert ok
            ages.append(time.monotonic() - t)
    finally:
        r.stop()
    assert max(ages) < 0.05              # always the newest frame (~10 ms old), never a queue of old ones
    assert r.dropped > 20                # the frames in between were discarded, not queued


def test_latest_frame_reader_stamps_capture_time_and_handles_failure_and_stop():
    clock = {"t": 100.0}
    state = {"ok": True}

    def read():
        time.sleep(0.002)
        return (True, np.zeros((1, 1, 3), np.uint8)) if state["ok"] else (False, None)

    r = LatestFrameReader(read, clock=lambda: clock["t"]).start()
    ok, _f, t = r.get(1.0)
    assert ok and t == 100.0
    state["ok"] = False
    time.sleep(0.05)
    r.get(0.1)                           # drain whatever frame was already waiting
    ok, f, _t = r.get(timeout=0.15)
    assert not ok and f is None and r.consecutive_failures > 1
    r.stop()
    assert not r._thread.is_alive()


def test_reader_survives_driver_exceptions():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 5:
            raise RuntimeError("driver hiccup")
        time.sleep(0.002)
        return True, np.zeros((1, 1, 3), np.uint8)

    r = LatestFrameReader(flaky).start()
    try:
        ok, _f, _t = r.get(timeout=2.0)
        assert ok
    finally:
        r.stop()


# ------------------------------------------------------------------ own-window guard
def test_guard_blocks_arrow_keys_when_airswipe_has_focus_and_explains():
    rec = RecordingDispatcher()
    g = GuardedDispatcher(rec, focus_is_self=lambda: True, pointer_is_over_self=lambda: False)
    assert not g.dispatch(build_command(SwipeDirection.UP, mode=OutputMode.ARROW_KEYS))
    assert rec.commands == [] and "focus" in g.last_block_reason.lower()
    assert g.dispatch(build_command(SwipeDirection.UP, mode=OutputMode.WHEEL))   # wheel follows the pointer
    assert g.last_block_reason is None


def test_guard_blocks_wheel_when_pointer_over_airswipe():
    rec = RecordingDispatcher()
    g = GuardedDispatcher(rec, focus_is_self=lambda: False, pointer_is_over_self=lambda: True)
    assert not g.dispatch(build_command(SwipeDirection.DOWN, mode=OutputMode.WHEEL))
    assert "pointer" in g.last_block_reason.lower() and rec.commands == []
    assert g.dispatch(build_command(SwipeDirection.DOWN, mode=OutputMode.ARROW_KEYS))


def test_guard_reports_inner_failure():
    class Failing:
        def dispatch(self, c): return False
    g = GuardedDispatcher(Failing(), lambda: False, lambda: False)
    assert not g.dispatch(build_command(SwipeDirection.UP))
    assert g.last_block_reason


def test_pipeline_reports_delivery_and_reason():
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.4)
    g = GuardedDispatcher(RecordingDispatcher(), lambda: True, lambda: True)

    class T:
        def __init__(self): self.i = 0
        def detect(self, rgb, ts):
            lm = s.frames[min(self.i, len(s.frames) - 1)].landmarks; self.i += 1; return lm
        def close(self): pass
    pipe = Pipeline(T(), GestureClassifier(), g)
    frame = np.full((480, 640, 3), 100, np.uint8)
    outs = [pipe.process(frame, f.t) for f in s.frames]
    fired = [o for o in outs if o.command is not None]
    assert len(fired) == 1 and fired[0].delivered is False and fired[0].block_reason


# ------------------------------------------------------------------ frame-interval robustness
@pytest.mark.parametrize("fps", [15, 20, 30, 60])
def test_swipe_detected_across_frame_rates(fps, engine_mode):
    rng = np.random.default_rng(fps)
    prof = Profile(fps=fps, tremor=0.003, outlier_p=0, dropout_p=0, palm=0.12, amp_scale=1, dur_scale=1)
    hits = 0
    for _ in range(40):
        s = gen_sequence(rng, "swipe", prof)
        clf = GestureClassifier()
        n = sum(1 for k in range(len(s.t)) if clf.update(HandFrame(float(s.t[k]), make_hand(s.x[k], s.y[k]))).event)
        hits += n == 1
    need = 32 if engine_mode == "learned" else 22      # the rule fallback is weaker at low frame rates
    assert hits >= need, hits


def test_confirmation_is_time_based_not_frame_based():
    """At 120 fps two consecutive frames are 8 ms apart; one transient must not be enough."""
    clf = GestureClassifier()
    cfg = clf.config
    assert cfg.confirm_s >= 0.03 and cfg.confirm_frames >= 2


def test_stale_timestamps_and_clock_jumps_do_not_fire(engine_mode):
    clf = GestureClassifier()
    t = 1000.0
    for _ in range(20):
        clf.update(HandFrame(t, make_hand(0.5, 0.5))); t += 1 / 30
    # clock jumps forward an hour with the hand somewhere else: that is a new hand, not a swipe
    r = clf.update(HandFrame(t + 3600, make_hand(0.5, 0.2)))
    assert r.event is None
    r = clf.update(HandFrame(t + 3600 - 5, make_hand(0.5, 0.9)))         # and back in time: ignored
    assert r.event is None


# ------------------------------------------------------------------ randomised robustness
@pytest.mark.parametrize("seed", range(6))
def test_random_garbage_never_crashes_and_respects_invariants(seed, engine_mode):
    rng = np.random.default_rng(seed)
    clf = GestureClassifier(GestureConfig(sensitivity=float(rng.random())))
    t, last_event = 1.0, -9.0
    for _ in range(500):
        r = rng.random()
        if r < .55: lm = make_hand(rng.uniform(.1, .9), rng.uniform(.1, .9), str(rng.choice(["open", "fist", "point"])), rng.uniform(.05, .25))
        elif r < .65: lm = None
        elif r < .70: lm = np.full((21, 3), np.nan)
        elif r < .74: lm = rng.normal(0, 5, (21, 3))
        elif r < .77: lm = "junk"
        elif r < .80: lm = np.zeros((20, 2))
        elif r < .83: lm = make_hand(.5, .5) * 1e9
        else: lm = make_hand(rng.uniform(.1, .9), rng.uniform(.1, .9))
        t += float(rng.choice([1 / 30, 1 / 30, 1 / 30, 1 / 15, 0.5, 2.0, 1e-6, 0.0, -0.1]))
        if rng.random() < .02:
            clf.set_proximity(bool(rng.integers(0, 2)) if rng.random() < .7 else None)
        res = clf.update(HandFrame(t, lm))
        assert 0.0 <= res.confidence <= 1.0 + 1e-9
        if res.event is not None:
            assert res.active and not clf.paused
            assert t - last_event >= clf.config.cooldown_s - 1e-9
            last_event = t


def test_long_idle_session_produces_no_events(engine_mode):
    """30 simulated minutes of a person resting a hand in view with realistic jitter."""
    rng = np.random.default_rng(42)
    clf = GestureClassifier()
    t, fired = 0.0, 0
    for _ in range(30 * 60 * 30):
        t += 1 / 30
        lm = make_hand(0.5 + rng.normal(0, 0.004), 0.5 + rng.normal(0, 0.004), "point")
        fired += clf.update(HandFrame(t, lm)).event is not None
    assert fired == 0


def test_state_is_clean_after_pause_then_proximity_then_resume():
    """Stale confirmation counts must not survive a pause (regression: a hit before pausing fired on resume)."""
    clf = GestureClassifier()
    s = Stream(y=0.65).hold(0.4).move(0, -0.10, 0.1)       # partial swipe in progress
    run(clf, s.frames)
    clf.pause(); run(clf, Stream(t0=s.t, y=0.55).hold(0.5).frames)
    assert clf._hits == 0


def test_windows_probes_run_against_a_fake_win32(monkeypatch):
    """Exercises the real probe code (pid comparison, POINT by value) without Windows."""
    import ctypes
    import os
    import types
    from gesture_engine import actions

    own = os.getpid()
    state = {"fg_pid": own, "ptr_pid": 1}

    def fake_pid(hwnd, ptr):
        ptr._obj.value = state["fg_pid"] if getattr(hwnd, "value", hwnd) == 111 else state["ptr_pid"]
        return 1

    def get_cursor(ptr):
        ptr._obj.x, ptr._obj.y = 10, 20
        return 1

    user32 = types.SimpleNamespace(
        GetForegroundWindow=lambda: 111, WindowFromPoint=lambda pt: 222,
        GetWindowThreadProcessId=fake_pid, GetCursorPos=get_cursor)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(user32=user32), raising=False)
    focus, pointer = actions._own_window_probes()
    assert focus() is True and pointer() is False
    state.update(fg_pid=999, ptr_pid=own)
    assert focus() is False and pointer() is True
