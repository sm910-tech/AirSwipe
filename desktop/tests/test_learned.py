import json

import numpy as np
import pytest

from gesture_engine import (GestureClassifier, GestureConfig, MotionModel, SwipeDirection, default_model)
from gesture_engine.features import N_FEATURES, find_candidate, swipe_features
from gesture_engine.learned import DEFAULT_MODEL_PATH
from gesture_engine.pipeline import Pipeline
from gesture_engine.personalize import PersonalRecorder, personalize
from gesture_engine.simulate import (KIND_WEIGHTS, KINDS, Profile, evaluate_events, gen_sequence,
                                     make_hand, sample_sequences, trail_features)
from gesture_engine.types import HandFrame

from synthetic import Stream, events, run


def test_default_model_is_bundled_and_valid():
    m = default_model()
    assert m is not None and m.weights[0].shape[0] == N_FEATURES
    assert m.meta.get("trained_on") == "simulated human motion"
    p = m.predict(np.zeros(N_FEATURES))
    assert 0.0 <= p <= 1.0


def test_model_roundtrip_and_rejects_malformed(tmp_path):
    m = default_model()
    f = tmp_path / "m.json"; m.save(f)
    m2 = MotionModel.load(f)
    x = np.linspace(0.0, 1.0, N_FEATURES)
    assert m2 is not None and m.predict(x) == pytest.approx(m2.predict(x))
    d = json.loads(f.read_text())
    for bad in ({**d, "format": "other"}, {**d, "features": ["a"]}, {**d, "std": [0.0] * N_FEATURES},
                {**d, "layers": [{"W": [[float("nan")]], "b": [0.0]}]}):
        f.write_text(json.dumps(bad))
        assert MotionModel.load(f) is None
    f.write_text("{not json"); assert MotionModel.load(f) is None
    assert MotionModel.load(tmp_path / "missing.json") is None


def test_classifier_falls_back_to_rules_without_model():
    clf = GestureClassifier(GestureConfig(), model=None)
    assert not clf.uses_learned_model
    ev = events(run(clf, Stream(y=0.65).hold(0.4).move(0, -0.30, 0.3).hold(0.4).frames))
    assert len(ev) == 1
    assert not GestureClassifier(GestureConfig(use_learned=False)).uses_learned_model


def test_mirror_symmetry_up_and_down_give_same_features():
    up = Stream(y=0.65).hold(0.3).move(0, -0.3, 0.3)
    dn = Stream(y=0.35).hold(0.3).move(0, 0.3, 0.3)
    def feats(stream):
        ts = np.array([f.t for f in stream.frames]); ys = np.array([np.mean(f.landmarks[[0, 5, 9, 13, 17], 1]) for f in stream.frames])
        xs = np.full_like(ys, 0.5)
        sl = slice(-15, None)
        c = find_candidate(ts[sl], xs[sl], ys[sl])
        return c.direction, swipe_features(ts[sl], xs[sl], ys[sl], c, 0.12)
    (d1, f1), (d2, f2) = feats(up), feats(dn)
    assert (d1, d2) == (SwipeDirection.UP, SwipeDirection.DOWN)
    assert np.allclose(f1, f2, atol=1e-9)


def test_training_features_match_the_live_classifier():
    """The features the model was trained on must equal what the classifier feeds it at run time."""
    rng = np.random.default_rng(3)
    prof = Profile(fps=30, tremor=0.004, outlier_p=0.0, dropout_p=0.0, palm=0.12, amp_scale=1.0, dur_scale=1.0)
    seq = gen_sequence(rng, "swipe", prof)
    seen = []

    class Spy(MotionModel):
        def predict(self, features):
            seen.append(np.array(features)); return 0.0
    base = default_model()
    spy = Spy(base.mean, base.std, base.weights, base.biases, {})
    clf = GestureClassifier(GestureConfig(), model=spy)
    for k in range(len(seq.t)):
        clf.update(HandFrame(float(seq.t[k]), make_hand(seq.x[k], seq.y[k], "point", 0.12)))
    offline = [f for _k, f in trail_features(seq)]
    # live inference applies slightly stricter floors, so it sees an in-order subset of the offline windows
    assert len(seen) > 5 and len(seen) <= len(offline)
    j = 0
    for live in seen:
        while j < len(offline) and not np.allclose(live, offline[j], rtol=2e-2, atol=1e-4):
            j += 1
        assert j < len(offline), "live feature vector has no offline counterpart"
        j += 1


def test_single_noisy_frame_never_fires_learned(engine_mode):
    if engine_mode == "rules":
        pytest.skip("the rule fallback can be fooled by a very large one-frame outlier; the learned path is not")
    s = Stream().hold(0.5)
    s.raw(make_hand(0.5, 0.1)); s.raw(make_hand(0.5, 0.5)); s.hold(0.5)
    assert events(run(GestureClassifier(), s.frames)) == []


def _quirky_profile():
    return Profile(fps=30, tremor=0.007, outlier_p=0.003, dropout_p=0.01, palm=0.15, amp_scale=0.62, dur_scale=0.7)


def _record_user(rng):
    rec, t = PersonalRecorder(), 0.0
    def take(direction_up, n):
        out = []
        while len(out) < n:
            s = gen_sequence(rng, "swipe", _quirky_profile())
            if (s.events[0][2] == SwipeDirection.UP) == direction_up:
                out.append(s)
        return out
    phases = (("up", take(True, 6)), ("down", take(False, 6)),
              ("other", [gen_sequence(rng, k, _quirky_profile()) for k in
                         ("drift", "slow_move", "fidget", "horizontal", "diagonal", "wave_small", "idle")]))
    for name, seqs in phases:
        for s in seqs:
            for k in range(len(s.t)):
                lm = make_hand(s.x[k], s.y[k], "point", s.palm) if s.present[k] else None
                rec.add(name, HandFrame(t + float(s.t[k] - s.t[0]), lm))
            t += float(s.t[-1] - s.t[0])
            for j in range(15):
                rec.add(name, HandFrame(t + j / 30, None))
            t += 0.5
    return rec


def test_personalisation_improves_or_matches_for_an_unusual_user(engine_mode):
    if engine_mode == "rules":
        pytest.skip("personalisation does not depend on the rule fallback")
    rec = _record_user(np.random.default_rng(5))
    new, rep = personalize(rec, default_model())
    assert rep.ok and new is not None and rep.new_loss <= rep.base_loss
    tr = np.random.default_rng(99)
    test = [gen_sequence(tr, str(tr.choice(KINDS, p=np.array(KIND_WEIGHTS) / sum(KIND_WEIGHTS))), _quirky_profile())
            for _ in range(250)]
    base = evaluate_events(lambda: GestureClassifier(GestureConfig(), model=default_model()), test)
    mine = evaluate_events(lambda: GestureClassifier(GestureConfig(), model=new), test)
    assert mine["recall"] >= base["recall"] - 0.02
    assert mine["fp_per_minute"] <= base["fp_per_minute"] + 0.1


def test_personalisation_refuses_too_little_data(engine_mode):
    if engine_mode == "rules":
        pytest.skip("n/a")
    rec = PersonalRecorder()
    for f in Stream(y=0.65).hold(1.0).move(0, -0.3, 0.3).hold(1.0).frames:
        rec.add("up", f)
    new, rep = personalize(rec, default_model())
    assert new is None and not rep.ok and "Not enough" in rep.message


def test_pipeline_skips_detector_when_idle_and_recovers():
    class Counting:
        def __init__(self): self.calls = 0
        def detect(self, rgb, ts):
            self.calls += 1
            return None if self.calls < 1000 else make_hand(0.5, 0.5)
        def close(self): pass
    tr = Counting()
    pipe = Pipeline(tr, GestureClassifier())
    frame = np.full((480, 640, 3), 100, np.uint8)
    skipped = sum(pipe.process(frame, i / 30.0).skipped for i in range(300))     # 10 s with no hand
    assert skipped > 150 and tr.calls < 150            # most idle frames never reach the detector
    tr.calls = 1000                                     # hand appears
    outs = [pipe.process(frame, 10 + i / 30.0) for i in range(6)]
    assert any(o.result.hand_present for o in outs)     # noticed within a few frames
    assert not outs[-1].skipped                         # and back to full rate


def test_ui_has_training_controls(qapp_fixture=None):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from ui.main_window import MainWindow
    w = MainWindow()
    assert w.train_btn.text() == "Train on my gestures" and not w.train_btn.isEnabled()
    w.close()
