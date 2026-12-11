# AirSwipe

Touchless vertical scrolling with hand gestures. Offline-first: all video is processed on your device.

| Platform | Stack | Build output |
|---|---|---|
| Windows 10/11 x64 | Python 3.11, PySide6, OpenCV, MediaPipe Hand Landmarker, PyInstaller | `AirSwipe-Windows-x64.zip` (portable folder with `AirSwipe.exe`) |
| Android 8.0+ | Kotlin, CameraX, MediaPipe Tasks Vision, SensorManager, AccessibilityService | `AirSwipe-Android-debug.apk` |

Both are built by GitHub Actions, so no compiler or toolchain is needed on your own computer.

## Gestures
| Gesture | Action |
|---|---|
| Hand moves up | Next item (next Short / Reel) |
| Hand moves down | Previous item |
| Open palm, held still 0.6 s | Pause detection |
| Fist, held still 0.6 s | Resume detection |
| Hand near / leaving proximity sensor (Android) | Configurable pause/resume or activate/stop |

## Recognition
A small learned model (trained on simulated motion; fine-tunable on your own gestures in the Windows app) decides
when a movement is a deliberate swipe. See `docs/TRAINING.md` for what that does and does not mean.

## Get the apps
1. Create an empty GitHub repository and push this folder to it (see `docs/INSTALLATION.md`).
2. Open the **Actions** tab. The *Windows build* and *Android build* workflows run on every push
   (or press **Run workflow**).
3. When a run is green, download `AirSwipe-Windows-x64` / `AirSwipe-Android-debug` from the run's **Artifacts**.

## Repository layout
`desktop/` Windows app, gesture engine, tests · `android/` Android app · `shared/gesture_spec/` the spec both
engines follow · `docs/` architecture, installation, testing, privacy · `.github/workflows/` CI.

Install problems / Play Protect: `docs/PLAY_PROTECT_AND_INSTALL.md`. Real-hardware checklist: `docs/REAL_WORLD_TEST_PLAN.md`.
Read `docs/TESTING.md` for exactly what has been verified and what has not.
