import math

import numpy as np
import pytest

from gesture_engine import (GestureClassifier, GestureConfig, GestureState, HandFrame, Pose,
                            ProximityMode, SwipeDirection)
from gesture_engine.pose import classify_pose

from synthetic import DT, Stream, events, make_hand, run


@pytest.fixture
def clf():
    return GestureClassifier(GestureConfig())


# 1. upward gesture ------------------------------------------------------------------
def test_upward_swipe_is_recognised(clf):
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.30).hold(0.4)
    ev = events(run(clf, s.frames))
    assert len(ev) == 1
    assert ev[0].direction == SwipeDirection.UP
    assert 0.55 <= ev[0].confidence <= 1.0


# 2. downward gesture ----------------------------------------------------------------
def test_downward_swipe_is_recognised(clf):
    s = Stream(y=0.35).hold(0.4).move(0, 0.30, 0.30).hold(0.4)
    ev = events(run(clf, s.frames))
    assert len(ev) == 1 and ev[0].direction == SwipeDirection.DOWN


def test_swipe_works_with_open_palm_pose_while_moving(clf):
    s = Stream(y=0.65, pose="open").hold(0.4).move(0, -0.30, 0.30).hold(0.1)
    ev = events(run(clf, s.frames))
    assert [e.direction for e in ev] == [SwipeDirection.UP]
    assert not clf.paused  # a moving open hand is a swipe, not a pause request


def test_fast_swipe_detected(clf):
    s = Stream(y=0.7).hold(0.3).move(0, -0.35, 0.15).hold(0.3)
    assert len(events(run(clf, s.frames))) == 1


# 3. small movement rejection --------------------------------------------------------
def test_small_movement_rejected(clf):
    s = Stream().hold(0.3).move(0, -0.04, 0.25).hold(0.3).move(0, 0.04, 0.25).hold(0.3)
    assert events(run(clf, s.frames)) == []


def test_slow_drift_rejected(clf):
    s = Stream(y=0.7).hold(0.3).drift(-0.25, 3.0).hold(0.3)
    assert events(run(clf, s.frames)) == []


def test_horizontal_swipe_rejected(clf):
    s = Stream(x=0.3).hold(0.3).move(0.35, 0.0, 0.3).hold(0.3)
    assert events(run(clf, s.frames)) == []


def test_diagonal_motion_rejected(clf):
    s = Stream(x=0.3, y=0.6).hold(0.3).move(0.3, -0.25, 0.3).hold(0.3)
    assert events(run(clf, s.frames)) == []


# 4. noise rejection -----------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_jitter_never_triggers(seed):
    clf = GestureClassifier()
    s = Stream(noise=0.006, seed=seed).hold(8.0)
    assert events(run(clf, s.frames)) == []


@pytest.mark.parametrize("seed", range(5))
def test_heavy_jitter_never_triggers(seed):
    clf = GestureClassifier()
    s = Stream(noise=0.02, seed=seed).hold(8.0)
    assert events(run(clf, s.frames)) == []


def test_real_swipe_survives_moderate_noise():
    clf = GestureClassifier()
    s = Stream(y=0.65, noise=0.004).hold(0.4).move(0, -0.30, 0.30).hold(0.4)
    ev = events(run(clf, s.frames))
    assert len(ev) == 1 and ev[0].direction == SwipeDirection.UP


def test_single_noisy_frame_does_not_trigger(clf):
    s = Stream().hold(0.5)
    s.raw(make_hand(0.5, 0.15))      # one-frame spike
    s.raw(make_hand(0.5, 0.5))
    s.hold(0.5)
    assert events(run(clf, s.frames)) == []


# 5. tracking loss -------------------------------------------------------------------
def test_short_dropout_is_bridged_and_reported(clf):
    s = Stream(y=0.65).hold(0.4).move(0, -0.12, 0.12).gap(0.1).move(0, -0.18, 0.12).hold(0.2)
    res = run(clf, s.frames)
    assert any(r.state == GestureState.SIGNAL_LOST for r in res)
    assert not any(r.hand_left_frame for r in res)


def test_long_loss_resets_and_reappearance_is_not_a_swipe(clf):
    s = Stream(y=0.7).hold(0.4).gap(0.6).jump_to(0.5, 0.3).hold(0.5)
    res = run(clf, s.frames)
    assert events(res) == []
    assert any(r.hand_left_frame for r in res)
    assert res[-1].state == GestureState.TRACKING


def test_hand_gone_reports_no_hand(clf):
    s = Stream().hold(0.3).gap(1.0)
    res = run(clf, s.frames)
    assert res[-1].state == GestureState.NO_HAND and not res[-1].hand_present


def test_motion_is_not_bridged_across_long_gap(clf):
    # 0.25 s gap (> max_gap, < loss_timeout) then hand reappears much higher.
    s = Stream(y=0.75).hold(0.4).gap(0.25).jump_to(0.5, 0.35).hold(0.3)
    assert events(run(clf, s.frames)) == []


# 6. cooldown ------------------------------------------------------------------------
def test_cooldown_blocks_rapid_second_swipe(clf):
    s = (Stream(y=0.7).hold(0.3).move(0, -0.30, 0.25).hold(0.2)
         .jump_to(0.5, 0.7).hold(0.15).move(0, -0.30, 0.25).hold(0.1))
    res = run(clf, s.frames)
    assert len(events(res)) == 1


def test_second_swipe_after_cooldown_fires(clf):
    s = (Stream(y=0.7).hold(0.3).move(0, -0.30, 0.25).hold(0.3)
         .jump_to(0.5, 0.7).hold(0.9).move(0, -0.30, 0.25).hold(0.3))
    ev = events(run(clf, s.frames))
    assert len(ev) == 2


def test_return_stroke_is_not_a_second_swipe(clf):
    s = Stream(y=0.7).hold(0.3).move(0, -0.30, 0.25).move(0, 0.30, 0.3).hold(0.5)
    ev = events(run(clf, s.frames))
    assert [e.direction for e in ev] == [SwipeDirection.UP]


def test_return_stroke_slower_than_cooldown_still_ignored():
    clf = GestureClassifier(GestureConfig(cooldown_s=0.3))
    s = Stream(y=0.7).hold(0.3).move(0, -0.30, 0.25).move(0, 0.30, 0.45).hold(0.5)
    assert len(events(run(clf, s.frames))) == 1


def test_cooldown_is_configurable():
    fast = GestureClassifier(GestureConfig(cooldown_s=0.2))
    s = (Stream(y=0.7).hold(0.3).move(0, -0.30, 0.25).hold(0.3)
         .jump_to(0.5, 0.7).hold(0.3).move(0, -0.30, 0.25).hold(0.2))
    assert len(events(run(fast, s.frames))) == 2


# 7. invalid landmarks ---------------------------------------------------------------
@pytest.mark.parametrize("bad", [
    np.zeros((20, 3)), np.zeros((21, 4)), np.zeros(63), "garbage", [[1, 2]] * 21,
    np.full((21, 3), np.nan), np.full((21, 3), np.inf), np.full((21, 3), 5.0),
    np.full((21, 3), 0.5),            # collapsed hand
    [["a", "b", "c"]] * 21,
])
def test_invalid_landmarks_are_ignored(bad):
    clf = GestureClassifier()
    res = clf.update(HandFrame(1.0, bad))
    assert res.state == GestureState.INVALID and res.event is None


def test_recovers_after_invalid_data(clf):
    s = Stream(y=0.65).hold(0.2)
    s.raw(np.full((21, 3), np.nan)); s.raw("junk"); s.raw(None)
    s.hold(0.4).move(0, -0.30, 0.3).hold(0.2)
    res = run(clf, s.frames)
    assert len(events(res)) == 1


def test_non_monotonic_timestamps_ignored(clf):
    clf.update(HandFrame(5.0, make_hand()))
    r = clf.update(HandFrame(4.0, make_hand(0.5, 0.1)))
    assert r.event is None and "non-monotonic" in r.reason
    r = clf.update(HandFrame(float("nan"), make_hand()))
    assert r.event is None


# 8. sensor unavailable / proximity --------------------------------------------------
def test_proximity_unavailable_never_blocks():
    clf = GestureClassifier(GestureConfig(proximity_mode=ProximityMode.NEAR_PAUSES))
    clf.set_proximity(None)
    assert clf.active
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.2)
    assert len(events(run(clf, s.frames))) == 1


def test_proximity_unavailable_with_activate_mode_still_works():
    clf = GestureClassifier(GestureConfig(proximity_mode=ProximityMode.NEAR_ACTIVATES))
    clf.set_proximity(None)
    assert clf.active


def test_near_pauses_then_far_resumes():
    clf = GestureClassifier(GestureConfig(proximity_mode=ProximityMode.NEAR_PAUSES))
    clf.set_proximity(True)
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.3)
    res = run(clf, s.frames)
    assert events(res) == [] and res[-1].state == GestureState.PROXIMITY_PAUSED
    clf.set_proximity(False)
    s2 = Stream(t0=s.t, y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.2)
    assert len(events(run(clf, s2.frames))) == 1


def test_near_activates_requires_near():
    clf = GestureClassifier(GestureConfig(proximity_mode=ProximityMode.NEAR_ACTIVATES))
    clf.set_proximity(False)
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.3)
    assert events(run(clf, s.frames)) == []
    clf.set_proximity(True)
    s2 = Stream(t0=s.t, y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.2)
    assert len(events(run(clf, s2.frames))) == 1


def test_proximity_disabled_ignores_sensor():
    clf = GestureClassifier(GestureConfig(proximity_mode=ProximityMode.DISABLED))
    clf.set_proximity(True)
    assert clf.active


# pause / resume poses ---------------------------------------------------------------
def test_open_palm_held_pauses_and_fist_resumes(clf):
    s = Stream(y=0.65, pose="open").hold(1.0)
    res = run(clf, s.frames)
    assert clf.paused and res[-1].state == GestureState.PAUSED
    # swipes are ignored while paused
    s2 = Stream(t0=s.t, y=0.65, pose="point").hold(0.4).move(0, -0.30, 0.3).hold(0.3)
    assert events(run(clf, s2.frames)) == []
    s3 = Stream(t0=s2.t, y=0.65, pose="fist").hold(1.0)
    run(clf, s3.frames)
    assert not clf.paused
    s4 = Stream(t0=s3.t, y=0.65, pose="point").hold(0.4).move(0, -0.30, 0.3).hold(0.2)
    assert len(events(run(clf, s4.frames))) == 1


def test_brief_open_palm_does_not_pause(clf):
    s = Stream(pose="open").hold(0.3)
    s.pose = "point"
    s.hold(0.5)
    run(clf, s.frames)
    assert not clf.paused


def test_single_frame_palm_does_not_pause(clf):
    s = Stream().hold(0.5)
    s.raw(make_hand(pose="open"))
    s.hold(0.5)
    run(clf, s.frames)
    assert not clf.paused


def test_fist_does_nothing_when_running(clf):
    run(clf, Stream(pose="fist").hold(1.5).frames)
    assert not clf.paused


def test_pose_hold_progress_reported(clf):
    res = run(clf, Stream(pose="open").hold(0.45).frames)
    assert 0.0 < max(r.pose_hold for r in res) < 1.0


@pytest.mark.parametrize("angle", [0, 0.6, -0.9, 1.57, 3.0])
def test_pose_classification_is_rotation_invariant(angle):
    assert classify_pose(make_hand(pose="open", angle=angle)) == Pose.OPEN_PALM
    assert classify_pose(make_hand(pose="fist", angle=angle)) == Pose.FIST
    assert classify_pose(make_hand(pose="point", angle=angle)) == Pose.OTHER


# sensitivity & confidence -----------------------------------------------------------
def test_sensitivity_changes_threshold(engine_mode):
    moderate = lambda: Stream(y=0.6).hold(0.3).move(0, -0.14, 0.3).hold(0.3).frames
    strict = GestureClassifier(GestureConfig(sensitivity=0.1))
    eager = GestureClassifier(GestureConfig(sensitivity=0.95))
    n_strict, n_eager = len(events(run(strict, moderate()))), len(events(run(eager, moderate())))
    assert n_eager == 1
    if engine_mode == "rules":
        assert n_strict == 0
    else:        # the learned model also accepts this swipe; sensitivity may only ever make it stricter
        assert n_strict <= n_eager
    # a clearly too-small movement is rejected at every sensitivity
    tiny = lambda: Stream(y=0.6).hold(0.3).move(0, -0.05, 0.3).hold(0.3).frames
    assert events(run(GestureClassifier(GestureConfig(sensitivity=1.0)), tiny())) == []


def test_confidence_rises_during_swipe_and_is_bounded(clf):
    s = Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.2)
    res = run(clf, s.frames)
    confs = [r.confidence for r in res]
    assert all(0.0 <= c <= 1.0 for c in confs)
    assert confs[5] < 0.05 and max(confs) > 0.5


def test_config_is_clamped():
    c = GestureConfig(sensitivity=9, cooldown_s=-3, scroll_strength=99).validated()
    assert c.sensitivity == 1.0 and c.cooldown_s == 0.2 and c.scroll_strength == 10


def test_config_roundtrip_and_garbage():
    c = GestureConfig(sensitivity=0.3, proximity_mode=ProximityMode.NEAR_PAUSES)
    assert GestureConfig.from_dict(c.to_dict()).proximity_mode == ProximityMode.NEAR_PAUSES
    assert GestureConfig.from_dict({"sensitivity": "bad"}).sensitivity == 0.5
    assert GestureConfig.from_dict(None).sensitivity == 0.5
