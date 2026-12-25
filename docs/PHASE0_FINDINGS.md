# NOVA Phase 0 — Environment Validation (rebuild environment)

Validated on this container before implementation. Original on-device Phase 0
findings are preserved in the project transcript; this file records the
environment NOVA v1.0 was rebuilt and tested in.

| Check | Result |
|---|---|
| OS | Alpine Linux (PRoot container) |
| Python | 3.12.16 (apk python3) |
| SQLite | 3.48.0, FTS5 verified (`CREATE VIRTUAL TABLE ... USING fts5`) |
| Git | Available (apk git) |
| Working directory | `~/workspace` |
| Network | Live |
| AMD Token Lab endpoint | Reachable — TCP 443 OK; `GET /v1/models` without credentials → 401 (expected, service online) |
| Localhost HTTP | Available (FastAPI/uvicorn binds 127.0.0.1) |
| Project dependencies | fastapi, uvicorn, sse-starlette, httpx, pytest, pytest-asyncio, hypothesis (workspace venv `.venv/`) |

## Deferred probes

- Model capability probes (`basic inference`, `native tool calling`, `tool-call
  continuation`, `streaming`, `reasoning output`, `structured JSON`, `parameter
  tolerance`) require `NOVA_API_KEY` (env var) or `api_key` in
  `config/secrets.json`. Run `tools/probe_models.py` once the key is placed;
  results are written to `config/model_capabilities.json`.
- Known quirk from the original session (carried forward): GLM models spend
  tokens on hidden reasoning — open-ended prompts can exhaust small
  `max_tokens` budgets with `finish='length'` and empty content. Default
  generation budget is 1500 tokens.

## Notes

- Provider has **no embeddings endpoint** (finding carried forward from the
  original Phase 0): retrieval uses local hashed n-gram vectors + FTS5 hybrid.
- Credentials are never hardcoded: `NOVA_API_KEY` env var or
  `config/secrets.json` (gitignored, mode 0600).
