# NOVA — Neural Operations & Virtual Assistant

An autonomous personal AI companion running entirely on-device: persistent
personality, evidence-guarded memory, autonomous goal planning and execution
behind a permission boundary, curiosity-driven initiative, and a localhost web
dashboard with chat and voice.

Built to the approved NOVA Technical Development Plan v1.4.

## Architecture

```
nova/
  config.py            JSON config + validation (weights sum, autonomy 0-4)
  db.py                SQLite WAL, schema v1, FTS5 search, durable transactions
  credentials.py       CSPRNG dashboard token (hash-only), API key from env/file
  scoring.py           Autonomy formula: (1-C)*(wp*P+wu*U+wv*V+ws*S)/(1-wc)
  dashboard.py         FastAPI: sessions, AuthorizationService, step-up, SSE
  static/index.html    Dashboard UI (chat, memory, goals, voice via Web Speech)
  core/
    agent_core.py      Lifecycle + startup recovery
    event_bus.py       Async pub/sub with handler isolation
    model_manager.py   AMD Token Lab client: GLM-5.3-Flash primary,
                       DeepSeek-V4.1-Flash fallback, 429 handling, daily budget
    personality.py     3-layer personality, bounded evolution, deterministic
                       prompt synthesis
    memory.py          Origin classes + evidence guard (never fabricate) + FTS
    retrieval.py       Hybrid FTS + local hashed-n-gram embeddings
    conversation.py    Context assembly, emotion cues, crisis guard
    consolidation.py   One batched model call per conversation for extraction
    learning.py        Preference learning (0.6 gate), bounded trait proposals
    tools.py           THE execution boundary: permissions, autonomy gate,
                       approval queue, idempotency, verify-first recovery, audit
    autonomy.py        Goal lifecycle, 3-stage prioritization, run cycles
    scheduler.py       Reminders (repeat-safe) + daily briefing
    curiosity.py       Interest model, dedupe, decline cooldown, daily budgets
    mcp_client.py      Minimal MCP stdio client + registry bridge
tools/probe_models.py  Minimal live capability probes (needs API key)
tests/                 220+ tests incl. hypothesis property tests
```

## Run (this container)

```bash
.venv/bin/python -m pytest tests/ -q        # test suite
.venv/bin/uvicorn nova.dashboard:create_app \
  --factory --host 127.0.0.1 --port 8717    # dashboard on localhost only
```

First boot generates a dashboard token (printed once, or read it later from the
log). Sign in at http://127.0.0.1:8717.

## Run on Android (Termux)

```bash
pkg update -y && pkg install -y python python-pip git
git clone <your-repo> ~/nova && cd ~/nova
pip install -r requirements.txt
termux-wake-lock
uvicorn nova.dashboard:create_app --factory --host 127.0.0.1 --port 8717
```

Open http://127.0.0.1:8717 in Android Chrome. Code targets Python 3.10+
(tested on 3.12).

## Configuration

- `config/app.json` — models, autonomy level, budgets, quiet hours, scoring
  weights (validated at load: non-negative, sum to 1, wc < 1).
- `config/secrets.json` (gitignored, mode 0600) — `api_key`, dashboard token
  hash. Never commit. Or set `NOVA_API_KEY`.
- `config/model_capabilities.json` — fill with `python3 tools/probe_models.py`
  once the key exists (minimal requests only).
- `config/identity.json` — core identity, user-controlled; the agent never
  edits it itself.

## Security model

- Every tool call passes one boundary: emergency stop → registry/disabled →
  autonomy gate by risk class → approval queue (args pinned) → durable
  operations record with `hash(tool, args, intent_id)` idempotency → verify.
- Recovery never blindly re-runs: verify decides done / safe re-run / escalate
  to `needs_review` for the user.
- Sensitive dashboard changes (autonomy level, tool permissions, personality,
  bulk memory delete/export, emergency stop, approvals) require a step-up
  nonce from re-entering the dashboard token. Tokens never travel in URLs.
- Memory writes with origin `agent_interpretation` / `assumption` are rejected
  without an evidence reference.
- All activity lands in `decision_log`; sessions live server-side and die on
  emergency stop.
