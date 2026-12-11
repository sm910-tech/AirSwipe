# AirSwipe gesture specification (shared by Windows and Android)

Both implementations follow this spec. Reference code: `desktop/gesture_engine/classifier.py`;
Kotlin port: `android/app/src/main/kotlin/app/airswipe/gesture/GestureEngine.kt`.
Both have equivalent test suites (scenarios mirror each other).

## Input
21 MediaPipe hand landmarks per frame (normalised x,y; y grows downward) plus a monotonic timestamp (s),
or "no hand". Landmarks are rejected as invalid when: wrong count/shape, NaN/Inf, a coordinate outside
[-0.25, 1.25], or a collapsed hand (wrist→middle-knuckle < 0.01).

## Motion
- Palm centre = mean of landmarks 0,5,9,13,17, smoothed with EMA (alpha 0.5).
- Sliding window 0.5 s. A swipe is the largest one-directional excursion in the window; its start is the
  latest sample within max(0.004, 3 % of travel) of the extreme.
- Fire only if ALL pass: samples ≥ 4, duration ≥ 0.08 s, travel ≥ minTravel, speed ≥ minSpeed,
  consistency (share of motion in swipe direction, magnitude weighted) ≥ 0.7, vertical/horizontal travel
  ≥ 1.5, confidence score ≥ 0.55.
- score = 0.40·travel + 0.25·speed + 0.25·consistency + 0.10·dominance (each normalised to 0..1).

| Sensitivity s (0..1) | minTravel (frame heights) | minSpeed (frame heights/s) |
|---|---|---|
| 0 | 0.30 | 0.80 |
| 0.5 (default) | 0.19 | 0.55 |
| 1 | 0.08 | 0.30 |

Calibration sets `calibratedTravel` (travel at s = 0.5); minTravel and minSpeed then scale with it.

## Protection
- Cooldown (default 0.8 s, 0.2–3 s) after every action, then the hand must be calm (< 0.15 frame-heights/s)
  for 0.12 s before listening again, so the return stroke is never a second swipe.
- Tracking dropout ≤ 0.30 s is bridged; longer = hand left frame (all state reset). Motion is never bridged
  across a gap > 0.20 s.
- Non-monotonic timestamps are ignored.

## Poses
Open palm (4 fingers extended) held still 0.6 s → pause. Fist (4 fingers curled) held still 0.6 s → resume.
A moving open hand is a swipe, not a pause. Each toggle needs the pose to be released before the next.
Extended = fingertip farther from wrist than the PIP joint by > 0.15 palm lengths; curled = nearer.

## Proximity policy
Modes: DISABLED, NEAR_PAUSES (near→pause, far→resume), NEAR_ACTIVATES (near→active, far→inactive).
Unknown/unavailable sensor never blocks the app.

## Action mapping
Hand up → NEXT item (content moves up: finger swipes up on Android, wheel down on Windows).
Hand down → PREVIOUS item. Invert flips both.
