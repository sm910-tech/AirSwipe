# Privacy

- Camera frames are analysed in memory on your device and discarded. No frame is written to disk or sent anywhere.
  The apps contain no networking code and no analytics. (The model file is downloaded by the *build*, not by the app.)
- Only settings (sensitivity, cooldown, camera index, calibration value) are stored: `%APPDATA%\AirSwipe\settings.json`
  on Windows, app-private preferences on Android.
- The camera runs only after you press Start. A **LIVE** badge is shown in the window; on Android a persistent
  notification with a Stop button is shown and Android's own camera indicator applies.
- Android accessibility permission is requested only after an explanation dialog and must be switched on by you.
  The service declares no window-content access and no event types; it only dispatches swipes.
- Windows: scroll input is injected with the standard `SendInput` API.
