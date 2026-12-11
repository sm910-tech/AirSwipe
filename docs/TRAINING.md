# How the gesture recognition is trained

## What "trained" means here (please read)
The app now decides "was that a deliberate swipe?" with a small neural network (12 inputs, 16 + 8 hidden units)
instead of fixed thresholds only. **It was trained on simulated hand movement, not on recordings of real people**,
because no real hand recordings were available. The simulator produces timestamped palm trajectories with different
frame rates, speeds, amplitudes, hand sizes, tremor, landmark outliers and dropouts, for deliberate swipes and for
things that must NOT scroll (idle, slow drift, repositioning, horizontal/diagonal motion, fidgeting, waving a little,
the return stroke after a swipe). That is a stand-in for real data and carries its own blind spots.
The way to get real-data accuracy is **"Train on my gestures"** (below).

## Pipeline
`desktop/gesture_engine/simulate.py` → features (`features.py`, 12 numbers per 0.5 s motion window: travel, travel
relative to hand size, duration, speed, direction consistency, vertical dominance, end-speed ratio, peak speed,
tortuosity, preceding opposite motion, horizontal range, total range) → MLP (`training.py`, numpy, Adam, class balanced)
→ shipped as `gesture_engine/motion_model_default.json` (8 KB). Up and down share one model (the features are mirror
symmetric), so direction can never be biased. The model only ever sees windows that pass cheap sanity floors, and must
agree on 2 consecutive frames before an action fires. Cooldown, "wait for a calm hand", pause/resume poses and
proximity gating are unchanged. If the model file is missing or invalid the app falls back to the rule-based engine.

Reproduce: `cd desktop && python training/train_motion_model.py` (about 75 s on a CPU, deterministic seeds).
It writes the model and `docs/TRAINING_REPORT.json`. `python training/export_kotlin.py` regenerates the Android copy.

## Measured results (simulated, held-out data, whole-pipeline: landmarks → events)
800 unseen sequences (about 39 minutes of simulated motion) per set. "Shift" = noisier, slower, other frame rates and
hand sizes than anything seen in training.

| Set | Engine | Swipes caught | False triggers / min | Median delay |
|---|---|---|---|---|
| Held-out | old rules | 71.5 % | 0.10 | 0.23 s |
| Held-out | **learned, sensitivity 50 %** | **92.0 %** | **0.10** | 0.23 s |
| Held-out | learned, sensitivity 80 % | 94.3 % | 0.13 | 0.22 s |
| Shifted | old rules | 51.3 % | 0.26 | 0.26 s |
| Shifted | learned, sensitivity 50 % | 79.4 % | 0.21 | 0.27 s |
| Shifted | learned, sensitivity 20 % | 66.2 % | 0.23 | 0.26 s |

Wrong-direction triggers: 0 held-out, 3 of ~210 on the shifted set (old rules: 1 and 5). These are simulator numbers. Real-world accuracy
will differ and is unmeasured. The shifted result shows the model degrades (more false triggers) under conditions it
has not seen; lower the sensitivity slider if you see accidental scrolls.

## Train on my gestures (real data, on your device)
Button in the Windows app (needs a running session). Guided, about 50 s: swipe UP repeatedly, swipe DOWN repeatedly,
then move around WITHOUT swiping. Those instructions are the labels. The app fine-tunes the built-in model on those
windows plus replayed simulated data (so it cannot forget the basics), and keeps the result only if it does not do
worse than the built-in model on a held-out part of your recording. Only the tuned numbers are stored
(`%APPDATA%\AirSwipe\motion_model_user.json`); no video or landmarks are kept. **Reset training** deletes it.
Check with a simulated "unusual user" (small, fast, shaky swipes), 6 swipes per direction: swipes caught 85.5 % → 88.4 %,
false triggers 0.49 → 0.37 per minute. Not yet tried with real people. Not available on Android yet.

## Calibration vs training
Calibrate measures your typical swipe size and rescales the model's inputs. Train on my gestures changes the model.
They can be combined.

## Performance work
- Idle power saving: with no hand in view for 1.5 s the detector runs on 1 of 3 frames (a new hand is noticed within
  about 100 ms); both Windows and Android.
- Per-frame cost of everything except MediaPipe: classifier about 0.03 ms, preprocessing 1.5 ms (4 ms in low light with
  contrast enhancement) at 640×480 on the CPU used for development. MediaPipe inference time was NOT measured (model
  host unreachable here); the live panel shows it on your machine.
- Idle windows are rejected before any feature maths. Inference stays on the CPU; no GPU is required.
