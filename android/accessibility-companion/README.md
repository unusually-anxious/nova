# NOVA Accessibility Companion

Android companion app for NOVA phone control. It implements the
bridge protocol in `../../docs/PHONE_CONTROL.md`: a localhost-only
HTTP server (`127.0.0.1:8718`, token required) in front of an
Accessibility service, gated by a master switch in this app.

**Status: source only, not compiled or device-verified by the
authors of this change** (no Android SDK in that environment).
Build it, install it, and verify on your phone before trusting it.

## Triple toggle (all three required, default OFF)

1. Android Accessibility enabled for this app.
2. Companion master switch ON (this app's main screen).
3. NOVA switch: Settings -> Phone control -> Allow phone control.

Any one off refuses every action. While the master switch is on, a
persistent notification shows a **Stop** button that turns it off.

## Build

Requirements: JDK 17, Android SDK platform 34 / build-tools 34.

The Gradle wrapper jar is a binary and is not committed. Generate
the wrapper once (needs a local Gradle 8.7+), or open the folder in
Android Studio and let it sync:

```bash
cd android/accessibility-companion
gradle wrapper --gradle-version 8.7   # once, creates gradlew + wrapper jar
./gradlew :app:assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
./gradlew :app:testDebugUnitTest      # GuardLogic JVM tests
```

No AndroidX/NanoHTTPD dependencies: framework widgets only,
hand-rolled `ServerSocket` bridge bound to `127.0.0.1`.

## Install + pair (Kai, on the WP60)

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
# or copy the APK to the phone and tap it (allow install from
# that source when Android asks)
```

1. Open **NOVA Companion**. Copy the pairing token.
2. Tap **Open Accessibility settings**, enable **NOVA phone
   control**, confirm the system warning.
3. Turn the **Companion master switch** ON. A persistent
   notification appears with Stop.
4. In NOVA (Termux): Settings -> Phone control -> paste token,
   bridge URL `http://127.0.0.1:8718`, turn the NOVA switch ON.
5. Approve a `phone_session` in chat (goal + app scope). Then
   `phone_screen` should return the current app's nodes.

To stop instantly: notification **Stop**, or master switch off, or
disable the Accessibility service, or NOVA's Stop button.

## Safety behavior (on-device, defense in depth)

- Bridge binds `127.0.0.1` only; token compared constant-time;
  bad token = 401, audited.
- Master switch off, expired/missing session, blocklisted or
  out-of-scope foreground app: refused before any action.
- Password nodes: text/hint never returned; typing into password
  fields or password-looking labels hard-refused.
- The companion's own UI (which shows the token) is never read or
  tapped. Back/Home/Recents always work so control can escape.
- Local audit log (app-private, capped): action + outcome, typed
  text as length only, token never.
- Blocklist editable in-app, seeded with banking/password-manager/
  authenticator/Settings defaults; unioned with the guard blocklist
  NOVA sends each request.

## Risks, plainly

Accessibility access is effectively full screen access. This app
can read what is on screen and tap/type in apps when all three
switches are on. Banking apps may detect/block it. Sideloaded debug
APKs are not Play-signed. Keep switches off when not in use, keep
the blocklist intact, treat the token like a password, and
regenerate it if the phone is ever shared or lost.
