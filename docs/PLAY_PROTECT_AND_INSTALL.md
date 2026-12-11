# Installing the APK, "App not installed", and Google Play Protect

**Straight answer first:** no APK built outside Google Play can be *guaranteed* to pass Play Protect, and I cannot test
installation on a phone from here. What I can do is remove every real cause of install failure that is under our control,
and be honest about the one that is not (Play Protect's own warning for apps that use the Accessibility API).

## Causes of "App not installed", and what was done
| Cause | Status |
|---|---|
| **Different signature than the copy already on the phone.** CI used to sign every build with a fresh random debug key, so build #2 could not install over build #1 | **Fixed.** Debug builds now use one fixed test key (`android/app/debug.keystore`). The CI log prints its SHA-256 on every build; it must stay `D8:22:21:1B:…:D0:81:63:CC`. **Uninstall any copy installed from an earlier build once**; after that updates install over each other |
| Version code not higher than the installed one | **Fixed.** `versionCode` = the GitHub run number |
| You tried to install the **.zip** GitHub gives you | Not a code problem: Actions artifacts are zip files. Extract first, then install the `.apk` inside |
| Phone CPU is not ARM (x86 emulator, some Chromebooks) | By design the APK contains arm64-v8a and armeabi-v7a only (smaller, faster to scan and install) |
| Android older than 8.0 (API 26) | Not supported |
| Truncated download / full storage | Re-download; free 200 MB |
| Work profile, parental controls, "install unknown apps" not allowed for the app you opened the APK from | Allow it in Settings → Apps → Special access → Install unknown apps |
| `targetSdk` too old (Android 14 refuses < 23) | Not applicable: targetSdk 35 |

## Play Protect
- Expect a prompt such as "Blocked by Play Protect" or "App scan recommended". Google flags apps from outside the Play Store
  that ask for the Accessibility API, because malware abuses it. That is a heuristic; AirSwipe uses it only to dispatch swipes.
  The manifest declares `canRetrieveWindowContent="false"` and no event types, so it cannot read the screen.
- Options on the phone: **More details → Install anyway**, or **Scan app** (sends it to Google for analysis).
- What reduces suspicion: a stable release signature over time, current `targetSdk`, no obfuscation, narrow permissions,
  no networking code, a clear in-app disclosure. All are in place. **Going through Google Play removes the warning:** upload to a
  Play Console internal-testing track ($25 one-time developer account); for the accessibility service Google asks you to
  complete a Permissions Declaration and provide a short demo video. I cannot do that for you.
- I will not add anything designed to evade scanning (packing, hiding the service, etc.): that would be dishonest and it is exactly
  what makes apps get blocked.

## Android 13+: the accessibility switch is greyed out
Sideloaded apps cannot use accessibility until you allow restricted settings: App info → ⋮ (top right) → **Allow restricted
settings**. AirSwipe shows a button that opens App info when this applies. (Apps installed from Google Play do not need this.)

## Your own release key (optional, recommended before sharing the app)
`bash android/make_release_keystore.sh`, add the four GitHub secrets it prints, then run *Android build* manually with
**release** ticked. Keep the `.jks` and password safe; a lost key means nobody can update in place.
