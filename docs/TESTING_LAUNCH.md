# NOVA v1.3 Testing Launch (Milestone A — testable)

> ## ⚠️ SAFETY BOX — read first
> - **Supervised, localhost only, single-user.** Never expose the dashboard
>   beyond `127.0.0.1`; there is no transport encryption yet.
> - **Gate, not sandbox.** Declared commands are classified, but approved
>   commands still run as **host code execution** with your user account.
>   OS sandboxing (v1.3 A1) and egress hardening (A2) come *after* this
>   launch, by explicit decision. Only use **trusted test workspaces**.
> - **Testing readiness ≠ production readiness.** Readiness class A:
>   supervised local use with conditions. Not unattended, not remote,
>   not cloud-spending without explicit approval.
> - Defaults: autonomy **2**, trusted projects **3**, sensitive ops
>   always step-up approval, **push/install off**.

## Prerequisites
- Python **3.10–3.12**, git. ~200 MB disk for venv + data.
- AMD TokenLab API key for live model chat (optional for smoke mock mode).

## Install
Linux / macOS:
```bash
git clone <repo> nova && cd nova && git checkout upgrade/nova-v1.3
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
Windows PowerShell:
```powershell
git clone <repo> nova; cd nova; git checkout upgrade/nova-v1.3
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
Termux (Android, **reduced tier** — proot, no sandbox, expect slower):
```bash
pkg update -y && pkg install -y python git
git clone <repo> ~/nova && cd ~/nova && git checkout upgrade/nova-v1.3
pip install -r requirements.txt
termux-wake-lock
```

## Configure the model key (never commit it)
Either environment variable:
```bash
export NOVA_API_KEY="..."          # PowerShell: $env:NOVA_API_KEY="..."
```
or `config/secrets.json` (gitignored, mode 0600 on POSIX):
```json
{"api_key": "paste-your-AMD-TokenLab-key-here"}
```
Model config lives in `config/app.json` (endpoint
`https://api.tokenlab.amd.com/v1`, primary `GLM-5.3-Flash`, fallback
`DeepSeek-V4.1-Flash`; structured coding roles prefer DeepSeek).
Budgets: `daily_model_requests`, `daily_successful_model_calls`,
`daily_token_budget` in the same file. Trusted projects (autonomy 3):
copy `config/coding-loop.example.json` to `config/coding-loop.json` and
list project names under `approval_policy.trusted_projects`.

## Start
```bash
.venv/bin/python -m nova.dashboard     # Windows: .venv\Scripts\python -m nova.dashboard
```
Hard-binds **127.0.0.1:8717**. **First boot prints the dashboard token
exactly once** (on first state-dependent request) — save it in a password
manager; only its hash is stored. Open http://127.0.0.1:8717 and sign in.
Sensitive actions additionally require **step-up** (re-enter token).

## Verify: smoke test
```bash
.venv/bin/python scripts/smoke_test.py           # mock model, no spend
.venv/bin/python scripts/smoke_test.py --live    # + 1 small real chat call
```
Checks: startup/health, dashboard auth, model response (live or labelled
skip), agent job on the demo fixture (scripted model), approved tool vs
dangerous-op block, logging, safety gates. Exit 0 = pass.

## Try it
Copy `examples/testing-launch/demo-workspace/` to a writable test folder,
submit "Fix the failing test in test_calc.py" for that workspace
(Dev tab or CLI below), then run the worker. See
`examples/testing-launch/EXAMPLE_TASKS.md` for chat / approval /
dangerous-op / recovery / emergency-stop exercises with expected outcomes.

Coding job CLI:
```bash
.venv/bin/python -m nova.coding.job_cli submit --workspace <path> --project demo "Fix the failing test"
.venv/bin/python -m nova.coding.job_cli worker --max-jobs 1
.venv/bin/python -m nova.coding.job_cli list
```

## Emergency stop, logs, data
- Emergency stop: Dev tab / security controls (step-up). Blocks tool
  execution and model spend, including CLI/worker jobs; fail-closed.
- Data: `data/` (SQLite DBs: core, coding jobs, dev memory, routing
  ledger). Server logs go to the terminal; job events/evidence are in
  the Dev tab and `data/coding-jobs/jobs.db`.
- Stop: Ctrl+C. Stopping the process stops all background loops.

## Troubleshooting
- **Token lost:** only the hash is stored — reset by removing the
  credential store in `config/secrets.json`/`data/` per README, restart,
  save the new token. (Destructive to sessions; your data DBs remain.)
- **Model errors / 503:** check `NOVA_API_KEY`, endpoint reachability,
  and daily budgets in `config/app.json`. GLM truncating structured
  output is known — structured roles route to DeepSeek by default.
- **Job stuck at awaiting_approval:** that's the gate working — approve
  with step-up, or add the project to `trusted_projects` (autonomy 3;
  sensitive ops still step up).
- **Port in use:** change `dashboard_port` in `config/app.json`.
- **Termux `ZoneInfoNotFoundError` / timezone crash:** fixed — UTC needs no tz database, and `tzdata` is now in `requirements.txt`. On an older checkout run `pip install tzdata` or `git pull`.
- **Termux slow/background killed:** `termux-wake-lock`, keep the
  session foreground, prefer hybrid (phone control plane, compute/model
  elsewhere).
