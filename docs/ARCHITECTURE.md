# Architecture

```
camera frame → preprocess → hand landmarks → palm tracking (EMA) → swipe/pose classifier
            → confidence validation → cooldown/re-arm → action dispatch
```

## Desktop (`desktop/`)
- `gesture_engine/learned.py`, `features.py`, `simulate.py`, `training.py`, `personalize.py` – learned swipe model, simulator, trainer, on-device personalisation (see `docs/TRAINING.md`).
- `gesture_engine/classifier.py` – pure Python/numpy state machine, no camera or ML imports; fully unit tested.
- `gesture_engine/pose.py` – landmark validation, open-palm/fist classification (rotation invariant).
- `gesture_engine/preprocess.py` – resize to 480 px wide, mirror, CLAHE when mean luma < 70 (model input only).
- `gesture_engine/landmarker.py` – MediaPipe `HandLandmarker`, VIDEO mode, CPU delegate. GPU is not used.
- `gesture_engine/pipeline.py` – glues tracker + classifier + dispatcher; used by the UI worker and by tests.
- `gesture_engine/actions.py` – swipe → `ScrollCommand` mapping; `SendInput` mouse wheel or Up/Down keys.
- `gesture_engine/calibration.py` – measures jitter and the user's natural swipe size.
- `camera/capture.py` – OpenCV capture (DirectShow first on Windows). Cameras are only opened when the user
  presses Start or Scan.
- `app/worker.py` – `QThread` running capture + inference; `ui/` – PySide6 dark UI.
- `build_windows.spec` – PyInstaller one-folder build.

## Android (`android/`)
- `gesture/GestureEngine.kt` – Kotlin port of the classifier (pure JVM, unit tested).
- `service/GestureService.kt` – foreground service (type `camera`): CameraX `ImageAnalysis` → `HandTracker`
  (MediaPipe) → classifier → accessibility swipe. The dashboard attaches a CameraX `Preview` to the same camera
  session while it is visible.
- `service/AirSwipeAccessibilityService.kt` – `dispatchGesture` vertical swipes; no window content access.
- `sensors/SensorMonitor.kt` – proximity + ambient light with availability detection.
- `ui/MainActivity.kt` – dashboard, permission flow, disclosure dialog.

## Design decisions
- Swipe start = latest sample near the extreme, so a pause before the swipe does not dilute its speed.
- After an action the engine waits for a calm hand, so the return stroke is never read as a swipe.
- Pause/resume poses only count when the hand is still, so a moving open hand is a normal swipe.
- Ambient light is displayed and used for a low-light hint on Android; the only automatic adaptation is the
  desktop CLAHE step (luma measured from the camera image, not a light sensor). No light-sensor adaptation
  has been validated, so none is applied.
- Windows has no proximity / light sensor integration (see Known limitations).
