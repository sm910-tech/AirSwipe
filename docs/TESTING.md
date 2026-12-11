# Testing: what was actually run

Status below is for the state of this repository when it was delivered. "Executed here" = run in the
development sandbox (Linux, no GPU, no webcam, no Android SDK). Nothing in this file was run on a physical
Windows PC or phone.

## Executed here
| Suite | Result |
|---|---|
| Desktop `pytest` (Python 3.12, pinned versions). Every test runs twice: with the learned model and with the rule fallback | 253 passed, 9 skipped (Windows-only `SendInput` test, learned-only tests skipped in rule mode, and real-model tests that need `hand_landmarker.task`, which CI downloads) |
| Kotlin gesture engine tests (`GestureClassifierTest`, 21 tests incl. feature/probability parity with the Python model to 1e-6 and identical events on 30 simulated sessions in both modes) compiled with kotlinc 2.0.21 and run on a JVM | 21 passed (using a minimal stand-in for JUnit's `@Test`/`Assert`, not Gradle) |
| Headless app smoke test from source (UI builds, OpenCV, MediaPipe import, dispatcher) | passed |
| PyInstaller build of the same spec on **Linux** + smoke test of the frozen app | passed (this found and fixed one bundling bug) |

Covered scenarios (desktop and Kotlin): upward / downward swipe, small-movement rejection, slow drift,
horizontal and diagonal motion, jitter/noise rejection, single noisy frame, tracking dropout (short and long),
reacquisition without a phantom swipe, cooldown, return-stroke rejection, invalid landmarks (shape, NaN, Inf,
out-of-range, collapsed), non-monotonic timestamps, proximity sensor unavailable / near / far in all modes,
open-palm pause and fist resume, rotation-invariant pose detection, sensitivity, calibration, scroll mapping,
`SendInput` structure layout (40 bytes on 64-bit), settings persistence/corruption, low-light preprocessing,
UI construction and the worker loop with a fake camera and scripted hand.

Also covered: learned-model file validation and fallback, training/inference feature parity, mirror symmetry,
personalisation (improves or matches for a simulated unusual user; refuses too little data), idle frame skipping.
Model accuracy numbers (simulated data): see `docs/TRAINING.md`. Sync/timing review: `docs/SYNC_AND_COMPATIBILITY.md`.
Also covered since the review: camera freshness under a slow consumer, capture timestamps, driver exceptions, own-window dispatch guard (including the real Win32 probe code against a fake Win32), frame-rate sweep 15-60 fps, clock jumps, 6 randomised garbage-input sessions per mode, a 30-minute idle session with zero events, stale-state regression.

## Real MediaPipe networks (executed here, with a stand-in model file)
The official `hand_landmarker.task` cannot be downloaded in the sandbox. I assembled a Tasks-API bundle from the two real
hand networks shipped inside the `mediapipe 0.10.21` wheel (palm detector + hand landmark model, the same architecture the
official file contains) and used it to run the real library. That exercised, for the first time, `HandTracker`, the pipeline
and the packaged app with genuine MediaPipe inference:
- `HandTracker` loads, runs on black/grey/noise frames and correctly finds no hand; the 4 real-model tests pass.
- The PyInstaller bundle (Linux) runs real inference inside the frozen app (smoke test incl. `hand_model` check passes).
- Measured on the 1-core sandbox CPU: no-hand frames cost 11-14 ms end to end; idle skipping cuts that by 54-58 %.
  A PC will differ; the app shows live FPS and inference time.
**Not possible here: any real hand image or video** (all dataset hosts are blocked), so detection accuracy on real hands,
landmark noise from a real webcam, and real swipe timing remain unmeasured. See `docs/REAL_WORLD_TEST_PLAN.md`.

## UI work in this round
Windows glass UI was rendered offscreen and inspected (frosted cards, aurora backdrop). Android glass drawables are
well-formed XML only: they have **not** been rendered, and the new bitmap reuse / signing / ABI settings are uncompiled.

## NOT executed (will first run in GitHub Actions)
- Windows `AirSwipe.exe` build and its launch smoke test, including loading the real MediaPipe model.
- Android Gradle build, Android unit tests via Gradle, and APK assembly. The Android UI, service,
  accessibility and sensor code has **never been compiled**, because the sandbox cannot reach Google's Maven or the
  Android SDK. Expect that the first CI run may need small fixes.
- The real MediaPipe model on real hands (model download host is unreachable from the sandbox).

## Needs a human with hardware (not automatable)
Webcam detection, real-hand recognition quality, scrolling in Instagram/YouTube/TikTok/browsers,
Android camera permission + preview, proximity/light sensor behaviour on a specific phone, accessibility swipes
in each app, battery and CPU use, FPS on your hardware. Compatibility with any particular app is unverified.

## Running the tests
`cd desktop && pip install -r requirements-dev.txt && python -m pytest`; Android: `cd android && gradle :app:testDebugUnitTest`.
