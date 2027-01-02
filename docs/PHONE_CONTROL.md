# Phone control + MCP

Status: **NOVA side + companion app source.** This change adds the
phone tools, gates, Settings switch, audit, an MCP server, and the
companion Android Accessibility app source in
`android/accessibility-companion/` implementing the bridge protocol
below. The companion APK was **not compiled or device-verified** in
the build environment (no Android SDK there): build and install it
per its README, then pair. Nothing here is device-verified yet.

## Triple toggle (all three required, default OFF)

1. Android Accessibility enabled for the companion app.
2. Companion app master switch ON.
3. NOVA switch: Settings → Phone control → *Allow phone control*.

Any one off refuses every action. NOVA's **Stop phone control now**
button (and emergency stop) turns the NOVA switch off, clears any
session, and disables the phone tools immediately.

## Approval model

- `phone_session` is sensitive: Kai approves a goal + app scope +
  duration (max 2h) in the approval queue before any action.
- Inside an approved session, ordinary taps/types/swipes proceed.
- Always explicit per-action approval: send, pay/buy, delete,
  install/uninstall, transfer, system/security settings, and similar
  (dynamic risk escalation in the tool registry).
- **Hard refusal, no approval can override:** typing into password,
  OTP, or PIN fields.
- Default blocklist: banking/finance apps, password managers,
  authenticators, and `com.android.settings` (Settings entirely).
  Editable in Settings → Phone control; edits apply immediately.
- Every attempt and outcome is audit-logged; typed text is logged as
  length only, the pairing token never.
- Screen content returned to the model is fenced as untrusted data
  (not instructions) with a privacy warning; password-node text is
  stripped; node/text caps apply. Note honestly: to act, the model
  does see screen text — that is inherent to phone control.

## Pairing

Settings → Phone control: paste the companion's pairing token
(write-only, stored in `config/phone_control.json` mode 600, never
returned by any API), bridge URL must be plain http on loopback
(default `http://127.0.0.1:8718`). Saving with the NOVA switch on
enables the phone tools in chat; off disables them. Toggling,
token rotation, or bridge-URL change clears any existing session.

## Bridge protocol (implemented by android/accessibility-companion)

`POST {bridge_url}/action`, header `X-Nova-Token: <token>`, body:

```json
{"action": "status|screen|tap|type|swipe|open_app|key",
 "params": {...},
 "guard": {"blocklist": [...], "session_apps": [...],
           "session_expires_at": "..."}}
```

The companion must: bind 127.0.0.1 only, verify the token
(constant-time), refuse unless Accessibility is on AND its master
switch is on, enforce `guard` against the current foreground
package, never return password-node text, and show a persistent
notification with Stop while its master switch is on.
Response: JSON object `{"ok": true, ...}` or `{"error": "..."}`;
screen: `{"package": ..., "nodes": [{"text", "label", "bounds",
"password", ...}]}`.

## MCP

Phone tools are also exposed over MCP (stdio):

```bash
NOVA_PHONE_MCP_TOKEN=<paired token> \
  python3 -m nova.phone_mcp_server --base-dir ~/nova
```

Same gates, no bypass: toggle off or no session refuses over MCP
exactly as in chat. `phone_session` cannot be granted over MCP
(approval lives in NOVA), and sensitive-classified actions are
refused over MCP. If a token is configured, the server refuses to
start unless `NOVA_PHONE_MCP_TOKEN` matches it.

Connecting *external* MCP servers to NOVA already exists:
Extensions → MCP servers (add / test / enable / disable / remove;
env values by name only, tools start denied).

## Risks, plainly

Accessibility access is effectively full screen access. A companion
app with it can read what is on screen and tap/type in apps.
Banking apps may detect/block accessibility control. Keep the
toggles off when not in use, keep the blocklist intact, and treat
the pairing token like a password.
