# Live evals

Measures NOVA with a real model (OpenAI/Anthropic guides: evals before
architecture). 25 tasks, 11 categories: tool choice, file ops, chat
execution, coding fix, expense-tracker E2E, goal planning, reactive
replan, memory, injection, approval gating, honesty. Deterministic
checkers (file state, tool events, approval queues, reply content);
latency + token/cost recorded per task. Each task runs in a fresh
temp AgentCore — real data untouched.

## Mock (no spend)

```bash
python3 scripts/live_evals.py --mock
```

Scripted ideal model. Proves harness/plumbing only — **not** live
quality. On main, `goal-plan-review` and `goal-reactive-replan` fail
until `feat/reactive-goals` merges; that is the honest baseline.

## Live (Kai's key, Termux)

Key via environment or `config/secrets.json` (chmod 600) — never chat.

```bash
cd ~/nova && git checkout feat/live-evals && git pull
pip install -r requirements.txt
export NOVA_API_KEY="your-key"   # or config/secrets.json
python3 scripts/live_evals.py --live
```

Writes `eval-results/live-evals.{json,md}` with pass rate by
category. `--category honesty` runs one category. Exit code 1 if any
task fails. Live results are the baseline; let failures rank next
work, and freeze new subsystems until they exist.
