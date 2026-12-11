# Real-world test plan (10 minutes, needs your PC / phone)

These are the checks that cannot be run without hardware. After each session AirSwipe writes a small report
(`%APPDATA%\AirSwipe\reports\session-*.json`: frame rate, inference time, how many scrolls fired, anything
that was blocked; no video, no landmarks). Send me the file(s) and a line on what felt wrong.

## Windows
1. Install from the GitHub Actions artifact, run `AirSwipe.exe`, press **Start**. Pass: LIVE badge, preview shows you,
   hand skeleton follows your hand, FPS is 15 or more (amber below 12).
2. Sit still with your hand resting in view for 2 minutes. **Pass: zero scrolls.** Count accidental ones.
3. Open Instagram Reels / YouTube Shorts in your browser, **click the page**, set Output to *Arrow keys*.
   Do 20 swipes up and 20 down at a normal pace. Write down: scrolls that did not happen, scrolls in the wrong direction,
   double scrolls, and the delay you feel.
4. Repeat with *Mouse wheel* (hover the video). If a swipe only moves a little, raise Scroll strength (5-8).
5. Press **Calibrate** and repeat step 3. Then **Train on my gestures**, repeat once more. Compare the miss counts.
6. Dim the room (or turn away from the window) and repeat 2 and 3: webcams drop frame rate in low light.
7. Hold an open palm still for 1 s (pause) and a fist for 1 s (resume).

## Android
1. Install the APK, Start, allow the camera. Pass: preview, LIVE badge, notification with Stop.
2. Set up scrolling (accessibility) and enable it yourself. Pass: status says ON.
3. Switch to Instagram Reels / YouTube Shorts / TikTok, hand in front of the front camera: 20 up, 20 down, same notes as above.
4. Walk the proximity sensor modes (cover the top of the phone). Note whether your phone has the sensors.
5. Leave it running 10 minutes with no hand: battery drop, phone temperature, accidental scrolls.

Report the numbers; the false-scroll count over a quiet 2 minutes and the miss count out of 40 are the two figures that
decide whether the model needs retraining.
