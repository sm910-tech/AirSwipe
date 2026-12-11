# Timing, sync and app compatibility

## Problems found and fixed in this review
| Problem | Effect | Fix |
|---|---|---|
| Webcam frames queue up in the driver when inference is slower than the camera | Scroll fires noticeably after the hand moved; stale frames | Windows now grabs on its own thread and always processes the **newest** frame (`camera/latest.py`), dropping older ones |
| Frames were time-stamped when the processing thread got to them | A slow moment squashed a swipe's duration and made it look faster (or split it) | Windows stamps frames when captured; Android uses the camera sensor timestamp |
| Dropout/"hand left" timers were fixed (0.2 s / 0.3 s) | On slow cameras (8-12 fps) every frame looked like a dropout, so almost nothing was detected | Timers now scale with the measured frame interval |
| Confirmation needed "2 frames" | At 60 fps that is only 17 ms, so one-frame glitches got through (false triggers 0.17/min → 0.08/min at 60 fps) | Confirmation is now 2 frames **and** at least 30 ms |
| Stale "almost a swipe" counter survived pause / hand loss / cooldown | A leftover hit could fire a scroll immediately on resume | Cleared on every state change (Python + Kotlin) |
| Arrow-key mode sent keys while **AirSwipe itself** was focused (e.g. right after clicking Start) | The keys moved AirSwipe's own sliders instead of scrolling Instagram | A guard refuses to send when AirSwipe has focus (keys) or the pointer is over AirSwipe (wheel) and says why in the window |
| Android: a second swipe could start while the first was still running | The first gesture is cancelled, leaving the video half-scrolled | One swipe at a time; the next is refused until the first completes |
| Android: after repeated frame errors the app showed "error" while the camera kept running | Hidden camera session | Persistent failures now stop the session and notification |
| Android: "Last: Next item" was shown even if Android rejected the swipe | Misleading status | Only shown when the swipe was accepted |
| Windows worker reported a scroll as done even if Windows refused it | Silent failures | Refusals are shown ("not sent" + reason) |
| Test-only: a stalled test clock could hang the camera reader | n/a | Timeouts use real time |

Both engines (Python and Kotlin) now give **identical events** on 30 simulated sessions in both modes (see TESTING.md).

## Instagram, YouTube Shorts, TikTok and other apps: what is and is not known
**Nothing below has been tested against the real apps; I have no phone or Instagram access here.** Expect to tune.

Android (accessibility swipe):
- AirSwipe sends one finger swipe from 72 % to 28 % of the screen height in 220 ms, in the middle of the screen. That is
  the same kind of flick a thumb makes in Reels/Shorts/TikTok, so these apps should advance one video per gesture.
- Apps may ignore or block injected gestures on some screens (payment pages, some secure views, some OEM ROMs).
  Android then reports a rejected gesture and the app shows it.
- The dashboard must have been visible when you pressed Start (Android 14 rule for camera foreground services).
- Hold the phone upright.

Windows (browser Reels/Shorts/TikTok or any scrolling window):
- **Arrow keys** mode sends Down/Up to the focused window. Instagram/YouTube/TikTok in a browser are generally
  navigated with the arrow keys; click the video page first so it has focus. This is the recommended mode for
  short-video sites (unverified here).
- **Mouse wheel** mode scrolls whatever is under the pointer. One action is "scroll strength" wheel notches; a
  full-screen video feed usually needs a bigger value (try 5-8) because it snaps to the next item only after
  enough movement. Tune "Scroll strength".
- The desktop apps for these services may not accept injected input the same way as a browser.

## Behaviour limits to know
- Frame rate: best at 15 fps or more. Measured on simulated swipes: 10 fps catches about 70 %, 12 fps 81 %,
  15 fps 87 %, 30 fps 97 %. Below 12 fps the FPS figure turns amber. Low light makes webcams drop frame rate: add light.
- Holding an open hand still for 0.6 s pauses detection (that is the specified gesture). If you rest an open palm in
  view while waiting to swipe, it will pause: swipe with a relaxed/pointing hand or move continuously. The window shows
  "HOLD… PAUSING" while the timer runs.
- Delay from the swipe to the scroll is about 0.2 s on simulated data (the engine waits until the swipe is clearly
  deliberate); the camera, MediaPipe and the target app add their own latency, which is not measured here.
