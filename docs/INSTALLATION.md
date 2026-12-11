# Installation

## 1. Put the code on GitHub (one time)
```bash
cd AirSwipe
git init -b main            # skip if the folder already is a repository
git add -A && git commit -m "AirSwipe"
git remote add origin https://github.com/<you>/AirSwipe.git
git push -u origin main
```
The workflows start automatically. Watch them in the **Actions** tab. If a run fails, open the failed step
and send me the log; do not edit code by hand.

## 2. Windows
1. Actions → *Windows build* → latest green run → download artifact **AirSwipe-Windows-x64** → unzip the download.
2. Unzip `AirSwipe-Windows-x64.zip` to e.g. `C:\AirSwipe`, run `AirSwipe\AirSwipe.exe`.
3. Windows SmartScreen may warn because the EXE is unsigned: **More info → Run anyway**.
4. Settings → Privacy → Camera must allow desktop apps. Press **Start**; pick the camera with **Scan** if needed.
5. Hover the mouse over the app you want to scroll (mouse-wheel mode), or choose *Arrow keys* to drive the focused
   window. Some apps only react to one of the two.

## 3. Android
1. Actions → *Android build* → latest green run → download **AirSwipe-Android-debug** → **unzip it** → `AirSwipe-Android-debug.apk`.
   (Installing the .zip itself, or an APK built with a different signing key, gives "App not installed": see `docs/PLAY_PROTECT_AND_INSTALL.md`.)
2. Copy to the phone, open it, allow "install unknown apps" for your file manager/browser when asked.
3. Open AirSwipe → **Start** → allow the camera.
4. Tap **Set up scrolling**, read the explanation, enable *AirSwipe scrolling* in Android's accessibility
   settings yourself (it is never enabled automatically). Turn it off any time from the app or Settings.
5. Start AirSwipe while the app is on screen, then switch to Instagram/YouTube. A notification with a **Stop**
   button stays visible and Android shows its camera indicator. Use the phone upright.

## Signing a release build
Debug APKs are signed with Android's debug key. For a release APK create a keystore (`keytool -genkeypair ...`),
then add four GitHub repository secrets: `ANDROID_KEYSTORE_BASE64` (`base64 -w0 your.jks`),
`ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`. Run *Android build* manually with
**release** ticked. The Gradle file reads these only from environment variables; nothing is stored in the repo.

## Developing on your own machine (optional)
Desktop: `cd desktop && python -m venv venv && venv\Scripts\activate && pip install -r requirements-dev.txt &&
python scripts/fetch_model.py && python -m pytest && python -m app.main`.
