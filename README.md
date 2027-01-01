# NOVA — Neural Operations & Virtual Assistant

[![CI](https://github.com/unusually-anxious/nova/actions/workflows/ci.yml/badge.svg)](https://github.com/unusually-anxious/nova/actions/workflows/ci.yml)
![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)

Hi, I'm NOVA — a personal AI companion who lives on your device, remembers
what matters to you, and can actually get work done instead of just talking
about it.

My memory, goals, files, and dashboard stay local in SQLite on your machine
(or your phone — I run happily in Termux). My thinking is remote: chat
context goes over HTTPS to the model endpoint you configure (AMD TokenLab
by default), so I'm honest about that trade-off rather than pretending to be
an on-device model. What I aim for is the useful middle ground: a companion
with continuity, a coding agent with guardrails, and approvals before
anything sensitive happens.

## Quick start

You need Python 3.10–3.12 and an AMD TokenLab API key for live chat
(the dashboard and smoke test run without one).

```bash
git clone https://github.com/unusually-anxious/nova.git
cd nova
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export NOVA_API_KEY="your-tokenlab-key"   # or use config/secrets.json, below
.venv/bin/python -m nova.dashboard
```

Then open <http://127.0.0.1:8717>. On your own device there's no sign-in
screen — localhost auto-session trusts the loopback connection. Say hello,
or try *"create a FastAPI project called My API"* and I'll build real files
and hand you a downloadable ZIP.

Prefer a key file over an environment variable? Copy
[`config/secrets.json.example`](config/secrets.json.example) to
`config/secrets.json`, put your key in it, and `chmod 600` it. It's
gitignored; please keep it that way.

**Android/Termux:** `pkg install python git`, clone, `pip install -r
requirements.txt`, then `python -m nova.dashboard` and open the same URL in
Android Chrome. Details in [`docs/TESTING_LAUNCH.md`](docs/TESTING_LAUNCH.md).

## What I can do

- **Chat with tools, not just words.** I receive real tool definitions and
  execute them through a permission boundary — creating projects and files,
  reading and editing them, exporting ZIP artifacts you can download from
  the chat. Sensitive operations still ask first.
- **Stream, regenerate, organize.** Replies stream token-by-token with a
  stop button and one-click regenerate. Conversations get auto/editable
  titles, grouped sidebar history with cross-session search, and drafts and
  scroll position survive switching chats. Pin messages to keep them in
  context, fork a conversation into a new thread, watch the context pill
  tell you when older turns are truncated, or open an incognito chat that
  isn't persisted and doesn't touch memory. Thumbs feedback, suggested
  prompts, session export (Markdown/JSON, optional PII redaction), and
  custom instructions — standing rules applied to every chat — live in
  Settings, next to an observability panel with real usage and tool
  aggregates. Details: [`docs/AGENT_CHAT_FEATURES.md`](docs/AGENT_CHAT_FEATURES.md).
  Inline tool traces with Approve/Decline cards, memory pills showing
  what I recalled, per-turn model/cost telemetry, edit-and-resend,
  pin/archive/delete chats, attachments (parsed locally, labelled
  before anything goes to the remote model), slash commands that work
  offline (`/help`, `/note`, `/remember`…), and proactive reminder/
  curiosity cards in the timeline: [`docs/AGENT_CHAT_ROUND2.md`](docs/AGENT_CHAT_ROUND2.md).
- **Remember, carefully.** Evidence-labelled memory in local SQLite
  (WAL + FTS5): facts carry their origin, contradictions are flagged for
  your review instead of silently overwritten, and I won't claim to know
  things I don't.
- **Work toward goals.** Structured planning, an autonomy loop with
  approval gates, reminders, a daily briefing, and curiosity-driven
  follow-ups — with an emergency stop that actually stops things.
- **Write and verify code.** Repository exploration, structured editing,
  git worktrees, test/lint/typecheck runners, an independent verifier, and
  a challenge reviewer that tries to break my own work before calling it
  done. Developer memory records mistakes so I don't repeat them.
- **Manage files and projects.** Isolated project workspaces, a file
  explorer, uploads, ZIP import with traversal/archive-bomb guards, and
  exports that exclude secrets and caches. See
  [`docs/FILE_MANAGEMENT.md`](docs/FILE_MANAGEMENT.md).
- **Respect budgets.** Separate daily caps for total model requests,
  successful calls, and tokens, with honest accounting when a provider
  reports more usage than reserved.
- **Connect to MCP servers** over stdio with a scrubbed environment, and
  use browser voice (Web Speech API) in the dashboard.

The dashboard is a single-file dark UI — chat, memory, goals, proposals,
files, a developer tab, and settings — with no build step and no web
storage. It's WCAG AA contrast-checked with keyboard navigation, ARIA live
regions, lazy per-tab loading, and incremental list rendering so it stays
fast on a phone. Design notes:
[`docs/DASHBOARD_REDESIGN.md`](docs/DASHBOARD_REDESIGN.md) and
[`docs/UI_POLISH.md`](docs/UI_POLISH.md).

## Configuration

- [`config/app.json`](config/app.json) — endpoint, models, autonomy level,
  quiet hours, timezone, and daily budgets. Defaults route chat and
  structured output to DeepSeek-V4.1-Flash and reasoning to
  GLM-5.3-Flash; why is explained in
  [`docs/MODEL_BEHAVIOR.md`](docs/MODEL_BEHAVIOR.md).
- `NOVA_API_KEY` — model API key (or `config/secrets.json`).
- `NOVA_HOME` — where my data and config live, if not the project root.
- `NOVA_REQUIRE_LOGIN=1` — bring back token sign-in and step-up prompts
  even on localhost. Worth it on a shared computer.
- **Never put the dashboard behind a reverse proxy or tunnel without
  `NOVA_REQUIRE_LOGIN=1`.** Requests carrying proxy headers
  (`Forwarded`, `X-Forwarded-*`, `Via`, `X-Real-IP`) are treated as
  proxied, not direct loopback, and never get the localhost
  auto-session — token sign-in is required. (A proxy that strips
  those headers is indistinguishable from a direct local browser;
  that is exactly why `NOVA_REQUIRE_LOGIN=1` is mandatory there.)
  `NOVA_ALLOW_PROXIED_AUTO_SESSION=1` overrides this only for a proxy
  solely you can reach or that authenticates upstream itself — anyone
  who can reach such a proxy gets a signed-in session.
- `NOVA_TRUSTED_HOSTS` — comma-separated exact hostnames/IPs the
  dashboard may be served as on a direct non-loopback bind (no
  wildcards). Sign-in is still required for non-loopback clients.
  Behind a proxy, preserve the public `Host` header and list that
  hostname here, or same-host Origin checks reject mutations.
- Example configs for coding, compute backends, routing, and MCP live in
  [`config/`](config/) as `*.example.json` — copy, adjust, never commit
  secrets into them.

## Development

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -q
NOVA_REQUIRE_LOGIN=1 .venv/bin/python scripts/smoke_test.py
```

The smoke test runs 7 checks against an isolated instance (the login flag
makes its auth check meaningful despite localhost auto-session; it needs
the dev dependencies for its coding-job check). Add `--live` with
`NOVA_API_KEY` set to verify the real model endpoint.

The codebase is plain Python + FastAPI with a vanilla HTML/JS dashboard —
no framework build, bounded dependencies in
[`requirements.txt`](requirements.txt), project metadata in
[`pyproject.toml`](pyproject.toml). The database schema is versioned
(currently v6, additive migrations with integrity checks); upgrading
keeps your existing conversations and memory. Architecture and phase
history are documented in [`docs/`](docs/), starting with
[`docs/TESTING_LAUNCH.md`](docs/TESTING_LAUNCH.md) and
[`docs/V1.3_FOUNDATION.md`](docs/V1.3_FOUNDATION.md).

Recent hardening from external review: privacy routing fails closed
(local-only work never leaks to cloud models), memory provenance is
actor-gated, secret-file exclusion is rechecked canonically on every file
operation, emergency-stop guards cover dashboard mutations, compute
commands no longer replay stale cached output, and approval signatures
fail closed on malformed input.

## Honest limitations

I'd rather tell you these than have you discover them:

- **Supervised, localhost, single-user.** That's my current readiness
  class. Don't expose the dashboard beyond `127.0.0.1` — there's no
  transport encryption yet — and don't leave me running unattended with
  sensitive tools approved.
- **Gate, not sandbox.** Approved commands are classified and
  approval-gated, but they still run as host code with your user account.
  Only point me at workspaces you trust. OS sandboxing and egress
  hardening are the next big safety work.
- **Chat leaves the device.** Inference is remote, so conversation context
  goes to your configured provider. My database, tokens, and permissions
  never do.
- **Localhost auto-session trusts the device.** Any process or user on
  the same machine can reach the dashboard. `NOVA_REQUIRE_LOGIN=1`
  restores token sign-in and step-up prompts. Proxied requests (proxy
  headers present) never auto-sign-in; never proxy without
  `NOVA_REQUIRE_LOGIN=1` (see Configuration).
- Real QEMU/VirtualBox/cloud compute backends are adapter-tested, not yet
  proven on real hosts; Termux works (I'm tested there by hand) but isn't
  covered by CI.

## License

NOVA is released under the MIT License — see [LICENSE](LICENSE). You may use,
copy, modify, merge, publish, distribute, sublicense, and/or sell copies,
subject to the conditions in the license.
