# Model behavior tuning

## Routing defaults

Live verification (2026-12-25) showed GLM-5.3-Flash spends 49–472
reasoning tokens per call and truncates/empties small completions,
while DeepSeek-V4.1-Flash answered cleanly with 0 reasoning tokens
and faster. Defaults are therefore:

| Role | Default model | Notes |
|---|---|---|
| `primary_model` (chat) | DeepSeek-V4.1-Flash | concise, fast |
| `structured_model` (planner, consolidation, curiosity, summarize, challenge JSON) | DeepSeek-V4.1-Flash | clean JSON |
| `reasoning_model` (planning prose / hard reasoning) | GLM-5.3-Flash | `max_tokens` floored at 2000 in ModelManager |
| `fallback_model` | GLM-5.3-Flash | tried on empty completion / provider failure |

An explicit model choice no longer disables fallback: the chain is
explicit → primary → fallback (deduplicated), so an empty structured
completion falls back instead of dead-ending. Budget accounting
reserves the floored reasoning budget, so caps stay honest.

### Migration note

Only defaults changed. An existing `config/app.json` with explicit
`primary_model`/`fallback_model` values keeps them; new
`structured_model`/`reasoning_model` keys default as above when
absent. To adopt the new routing on an existing install, set
`primary_model` and `structured_model` to `DeepSeek-V4.1-Flash` and
`fallback_model`/`reasoning_model` to `GLM-5.3-Flash`.

## Photo vision (`vision_models`)

Uploaded images are sent to the provider as OpenAI-compatible
`image_url` data-URI content parts **only** for models named in the
config `vision_models` allowlist, e.g. `"vision_models": ["<model>"]`
in `config/app.json`. The default is empty: neither DeepSeek-V4.1-Flash
nor GLM-5.3-Flash is assumed vision-capable on TokenLab until verified
live and allowlisted by the operator. With no allowlisted model, image
attachments are metadata-only and the reply metadata says so honestly.
Fallback candidates that are not allowlisted never receive image bytes
(the parts are replaced with a text note). Only inline
png/jpeg/gif/webp data URIs (magic-byte validated, ≤2 MiB) are sent;
remote image URLs are refused. Image bytes are not persisted or logged.

## Behavior prompt

The system prompt now carries explicit behavior rules: concise by
default, no apology loops/sycophancy, honest capability/state
statements (never claim execution that did not happen), no ending
with a question when execution was instructed and specifics are
sufficient, ask once for exactly what's missing otherwise, accurate
memory/context references with admitted unknowns, and approval
honesty for sensitive actions.

## Chat → goal proposals

Explicit execution intent in chat ("complete all five challenges
now", "please fix the login bug") creates a **goal proposal** when
chat did not already run tools for that turn. If chat already
executed the work, no duplicate goal is filed. The reply states the
proposal exists and that it will not run until approved in Goals
(step-up); after approval the goal is planned and enters the
autonomy loop, and sensitive steps still require their own
approval. Questions/discussion create nothing. Repeat requests
deduplicate against the pending proposal.

## Localhost sign-in

On loopback (server bound to loopback **and** client connecting
from loopback) the dashboard auto-creates a local session: no
sign-in on your own device. `NOVA_REQUIRE_LOGIN=1` re-enables token
login; a non-loopback bind always requires it. Host/Origin/CSRF
checks are retained, and sensitive actions still require
token-verified step-up confirmation.

Threat model, honestly: auto-session trusts the device. Any other
process or user account on the same device can reach a loopback
dashboard. On a shared device, set `NOVA_REQUIRE_LOGIN=1`.
