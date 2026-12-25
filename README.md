# NOVA — Neural Operations & Virtual Assistant

A personal AI companion whose **state stays local** — memory, personality,
goals, dashboard, and tool execution live on your device in SQLite — while
**model inference is remote**: conversation context is sent to the configured
model endpoint (AMD Token Lab by default) over HTTPS. NOVA is not an
on-device model, and anything you say in chat leaves the device for inference.
What never leaves: your database, dashboard token, and tool permissions.

Features: persistent personality, evidence-labelled memory, goal planning with
structured tool tasks executed behind a permission boundary, curiosity-driven
initiative, reminders, and a localhost web dashboard with chat and browser
voice (Web Speech API). A background lifecycle runs the scheduler, autonomy,
and maintenance loops while the dashboard process is up; stopping the process
stops all of it — there is no separate daemon.

## Architecture

```
nova/
  config.py            JSON config + strict validation (types, ranges, weights)
  db.py                SQLite WAL + FTS5, interruption-safe versioned migrations
  credentials.py       CSPRNG dashboard token (hash-only), API key from env/file
  scoring.py           Autonomy formula: (1-C)*(wp*P+wu*U+wv*V+ws*S)/(1-wc)
  dashboard.py         FastAPI: cookie sessions, step-up, SSE; launcher
                       hard-binds 127.0.0.1 (python -m nova.dashboard)
  static/index.html    Dashboard UI (chat, memory, goals, voice via Web Speech)
  core/
    agent_core.py      Lifecycle: startup recovery + background loops + shutdown
    event_bus.py       Async pub/sub with handler isolation
    model_manager.py   Remote model client (DeepSeek-V4.1-Flash primary/structured,
                       GLM-5.3-Flash reasoning/fallback), 429 handling, separate
                       daily budgets for total requests / successful calls /
                       tokens
    personality.py     3-layer personality, bounded evolution, deterministic
                       prompt synthesis
    memory.py          Origin classes + evidence guard + FTS; contradictions
                       are flagged for review, never auto-superseded
    retrieval.py       Hybrid FTS + local hashed-n-gram embeddings
    conversation.py    Context assembly, emotion cues, crisis guard
    consolidation.py   Idempotent batched extraction per conversation
    learning.py        Preference learning (0.6 gate), bounded trait proposals
    tools.py           THE execution boundary: permissions, autonomy gate,
                       schema-validated args, approval queue, idempotency,
                       cooperative cancellation, verify-first recovery, audit
    autonomy.py        Goal lifecycle, structured {tool, args} tasks, run cycles
    scheduler.py       Reminders (repeat-safe) + daily briefing
    curiosity.py       Interest model, dedupe, decline cooldown, daily budgets
    mcp_client.py      MCP stdio client + registry bridge (scrubbed env)
tools/probe_models.py  Minimal live capability probes (needs API key)
tests/                 Extensive test suite incl. hypothesis property tests
```

## Testing Launch (v1.3 Milestone A)

Supervised localhost hands-on testing: see
[`docs/TESTING_LAUNCH.md`](docs/TESTING_LAUNCH.md) for install/config/start
(Windows/Linux/Termux), safety box (**gate, not sandbox** — trusted test
workspaces only), and `scripts/smoke_test.py` verification.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        # runtime deps only
.venv/bin/python -m nova.dashboard               # hard-binds 127.0.0.1:8717
```

For development/tests: `.venv/bin/pip install -r requirements-dev.txt`, then
`.venv/bin/python -m pytest tests/ -q`.

**First boot prints the dashboard token exactly once. Only its hash is
stored, so it cannot be recovered later — not from the log, not from disk.
Save it in a password manager immediately; losing it means resetting the
credential store.** Sign in at http://127.0.0.1:8717. The session is an
HttpOnly, SameSite=strict cookie only — no token is kept in browser storage.

## Run on Android (Termux)

```bash
pkg update -y && pkg install -y python python-pip git
git clone <your-repo> ~/nova && cd ~/nova
pip install -r requirements.txt        # runtime only; no test deps on device
termux-wake-lock
python -m nova.dashboard
```

Open http://127.0.0.1:8717 in Android Chrome. Code targets Python 3.10+
(CI runs 3.10–3.12; developed on 3.12). Termux behaviour is not covered by CI.

## Configuration

- `config/app.json` — models, endpoint (HTTPS required except explicit
  localhost), autonomy level (0–4), quiet hours, timezone, scoring weights
  (validated at load: finite, non-negative, sum to 1, wc < 1), and the daily
  model budgets:
  - `daily_model_requests` — total HTTP requests to the provider, including
    retries and failures (bounds spend).
  - `daily_successful_model_calls` — successful calls (defaults to
    `daily_model_calls` when null).
  - `daily_token_budget` — total tokens across all attempts (provider-reported usage when available, otherwise a documented ~4-chars/token estimate). Honest bound: a provider can report more usage for a single call than was reserved, so settled usage can exceed the budget by that call's overage; the budget then blocks further calls, it cannot claw back spend already incurred.
  - `daily_autonomous_actions` — autonomous tool actions per day.
- `config/secrets.json` (gitignored, mode 0600, written atomically) —
  `api_key`, dashboard token hash. Never commit. Or set `NOVA_API_KEY` in the
  environment. See `config/secrets.json.example`.
- `config/mcp_servers.json` (optional) — MCP servers to connect at startup:
  a list of `{"name", "command", "args", "env"}`; see
  `config/mcp_servers.json.example`. Absent file = no MCP servers.
- `config/model_capabilities.json` — fill with `python3 tools/probe_models.py`
  once the key exists (a fixed, small number of time-bounded requests).
- `config/identity.json` — core identity, user-controlled; the agent has no
  API to edit it.

## Security model

- **One execution boundary.** Every tool call passes: emergency stop →
  registry/disabled check → argument validation against the tool's declared
  JSON schema (type/required/properties/additionalProperties/enum/bounds/
  pattern) → autonomy gate by risk class → approval queue (args pinned at
  queue time) → durable operations record with
  `hash(tool, canonical args, intent_id)` idempotency → verify. Approving a
  queued operation re-checks emergency stop and tool permission first.
- **Cooperative cancellation / emergency stop.** Emergency stop halts new
  tool execution, blocks chat/summarization/consolidation/goal-planning/
  curiosity generation and memory/preference writes (model spend and memory
  writes stop too; crisis replies, which never reach the model, remain),
  revokes all sessions, and signals in-flight handlers that
  declare a cancellation token to abort. A handler that ignores the token
  may still complete its external effect; such operations are recorded as
  interrupted with possible external effects and surfaced for review rather
  than silently retried. Recovery never blindly re-runs: verify decides
  done / safe re-run / escalate to `needs_review`.
- **Dashboard auth.** Server-side hashed sessions via HttpOnly cookie only.
  Sensitive changes (autonomy level, tool permissions, personality, memory
  purge/export, `user_fact`/`confirmed_fact` creation, explicit preference
  setting, goal approval/planning, curiosity generation, emergency stop,
  approvals) require a step-up nonce obtained
  by re-entering the dashboard token in a masked field; each nonce is
  single-use, short-lived, and bound to the session, action, and resource it
  was issued for. Tokens never travel in URLs. Host/Origin are validated and
  the launcher hard-binds 127.0.0.1 — do not expose the dashboard beyond
  localhost; it is a single-user local control plane, not a web service.
- **Memory evidence guard.** Memories carry an origin class. Model-extracted
  memories cannot mint `user_fact` on their own say-so: consolidation
  validates cited evidence against actual user messages and downgrades
  unverifiable claims; interpretations/assumptions require evidence and are
  excluded from retrieval by default. This reduces — it cannot eliminate —
  fabricated or poisoned memories; retrieved memories, preferences, and
  tool descriptions/schemas are escaped/delimited as data, not instructions
  (this is a structural mitigation, not a guarantee against prompt
  injection). When a new memory contradicts an existing one, it is flagged
  for your review; similarity alone never auto-supersedes (deletes) the old
  memory. Review is the gate only insofar as the candidate is quarantined
  until decided — check the contradiction queue rather than assuming an
  unreviewed candidate is inert in older databases.
- **Privacy operations.** Export contains active memories only by default (deleted/superseded content is excluded). Hard
  purge permanently deletes memory content (including superseded/deleted
  rows and their full-text index entries); soft delete alone does not.
  Decision/audit logs record tool execution and sensitive actions, not every
  read.
- **MCP servers are trusted local code.** A connected server runs as your OS
  user and can read anything you can read — only configure servers you would
  run yourself. NOVA's mitigations: the child environment is scrubbed to a
  small allowlist (`PATH`, `HOME`, locale, temp) plus variables you
  explicitly list per server, so `NOVA_API_KEY` and other secrets are not
  inherited; server/tool names are validated; remote tools register as
  sensitive, non-idempotent, permission-denied (reconnecting resets any
  prior grant), with their declared input schema enforced by the boundary
  (missing/oversized/invalid schemas fail closed to no-argument-only);
  requests are time-bounded and multiplexed, messages are capped at 8 MiB
  per line, and tool listing follows pagination up to 1,000 tools.
- **Secrets.** The API key comes from `NOVA_API_KEY` or the 0600
  `config/secrets.json`; it is never logged, never sent anywhere except the
  configured model endpoint, and proxy environment variables are not trusted
  for model traffic. `.gitignore` covers secrets, keys, databases, exports,
  and logs — still check `git status` before committing.
- **Migrations.** Schema migrations are versioned and interruption-safe:
  each runs transactionally with integrity checks before commit, a refreshed
  0600 pre-migration backup is kept (one file), and a failed/interrupted
  migration rolls back rather than leaving a half-migrated database. A
  database from a newer schema version is refused before any mutation.
- **Maintenance and retention are opt-in.** Hourly preference decay and
  memory pruning do NOT run by default; enable them explicitly via the
  `maintenance_decay_enabled` / `maintenance_prune_enabled` settings.
  Log/session/operation retention pruning is likewise opt-in
  (`retention_enabled`, `retention_days`, default 90) and never deletes
  memories. Without opting in, logs and history grow unboundedly.
- **Reminders** persist as pending notifications until acknowledged
  (`POST /api/notifications/{id}/ack`) and are replayed to the dashboard on
  reconnect, but nothing fires while the process is stopped.

## Honest limitations

- Inference quality, latency, and availability depend on the remote endpoint;
  without a key or network, chat/autonomy/curiosity cannot run (local state,
  dashboard, and tools still work).
- Autonomy is bounded by design: sensitive tools always need your approval,
  and the autonomy level caps what runs unattended. At level 1, approved-goal
  tasks queue for approval unattended but do not execute. Cancellation is
  cooperative: a handler that ignores its token may complete its effect.
- A stolen dashboard session can still chat (spending model budget within
  its caps), propose goals, and read local state; step-up protects the
  high-trust writes listed above, not reads or chat. Keep the dashboard on
  localhost.
- Voice is the browser's Web Speech API, whose recognition may itself use a
  cloud service depending on the browser.

## v1.2 coding system + v1.3 foundation (branches `upgrade/nova-v1.2` / `upgrade/nova-v1.3`, not yet merged)

Phases 1–8 add a governed autonomous coding system on top of the companion:
portable Linux compute backends (QEMU/KVM reference, VirtualBox
Windows-first-class, cloud adapter, Termux tiers — adapter/conformance
tested with fakes; no real hypervisor/cloud/device verified yet), repo
exploration + coding tools behind a path jail, a single-agent coding loop
(understand → plan → implement → test → debug → verify → report) with
durable checkpoints and approval policy (autonomy 2 default, trusted
project 3, sensitive always step-up, push/install off), independent
verification + challenge-based review (defects count only when reproduced),
project developer memory with mistake inspection and a quarantine gate,
adaptive model routing (shadow mode by default), and a Dev dashboard tab
(jobs, diffs, logs, approvals, curation, routing, costs). Phase 8
evaluation: 1,346 tests, 68 adversarial probes (65/68 post-fix), live
fixture tasks 4/4. Remediation of the remaining findings (local-tier
exec containment, preventive cost cap, billable-op gating, routing
wired into the loop, indexed developer-memory retrieval): 1,435 tests,
probes 68/68. Readiness: supervised single-user localhost with
conditions; not unattended/cloud/mobile production. See
`docs/V1.2_PHASE1.md` … `docs/V1.2_PHASE8.md` and
`docs/V1.2_REMEDIATION.md`.


v1.3 foundation + first two workstreams (atomic job claiming/leases,
production worker wiring, fail-closed emergency stop, shared command
classifier, git neutralisation, env allowlist, exact-parameter signed
approvals): see `docs/V1.3_FOUNDATION.md`. Command classification is a
gate, not a sandbox; OS isolation is the next security phase.
