# Agent chat round 2

Stacked on `fix/mobile-ui-extensions`. Desktop layout preserved; mobile
adaptive under the existing 860px breakpoint.

## Already present before this round
Streaming + stop, regenerate, fork/branch, feedback storage, grouped
searchable sessions with titles/drafts/scroll, context pill, pinned
messages, incognito, custom instructions, export with PII redaction,
observability, WCAG polish, and the P0 external-review fixes (including
the clock-boundary CI failure). The pasted analysis predated those merges.

## Implemented in this round
- Inline tool step traces (name, redacted args, latency, truncated
  output, expandable) persisted in message `meta` (schema v4), plus
  inline Approve/Decline cards on `ApprovalRequired`.
- Edit & resend user messages (truncates later turns); thumbs feedback
  also records implicit learning via `LearningEngine.record_feedback`.
- Grounded memory pills per reply with inspect / correct / forget
  (existing sensitive memory endpoints, step-up policy unchanged).
- Conversation pin / archive / delete in the sidebar (delete is
  force-sensitive); archived view toggle.
- Context inspection (pinned list + summary), clear pinned, compact
  into summary; bounded auto-consolidation on thread switch
  (≥4 messages, 10-minute throttle, emergency-stop/budget guarded).
- Turn guardrails: max tool rounds (existing), per-turn token/cost
  budget, repeated-identical-call cycle detection → partial summary.
- Proactive cards persisted (`proactive_cards`): fired reminders,
  curiosity questions, completed goals, daily briefing; ack/dismiss.
- Attachments: drag/drop/paste/picker, ≤5 files, ≤2 MiB each, parsed
  locally (text/code/log, best-effort PDF text extraction), marked
  "text sent to remote model" vs metadata-only. Images (png/jpeg/
  gif/webp, magic-byte validated, ≤2 MiB) are sent as OpenAI-compatible
  `image_url` data URIs only when the chosen model is allowlisted in
  config `vision_models` (empty by default — no model is assumed
  vision-capable); otherwise metadata-only with an honest note, and
  image bytes are withheld from non-vision fallbacks. Image bytes are
  never persisted (metadata only in message meta); no OCR is performed.
  Attachment/mention/tool/MCP/file content is framed as untrusted data.
- Slash commands (deterministic, local, offline-safe): `/help /status
  /stop /remember /note /goal /memories /reminders`; `@note: @tool:
  @repo:` mentions with autocomplete (`/api/chat/mentions`).
- Voice: recognition populates the composer (optional auto-send
  toggle), push-to-talk hold, barge-in cancels TTS, off-device speech
  privacy indicator while listening.
- Per-turn telemetry footer: model, primary/fallback role,
  local/remote, latency, tokens, cost, daily budget usage.
- Degraded mode: banner when no API key / emergency stop, drafts
  preserved on error, local commands/notes/memories/reminders usable.
- Scripted multi-turn evals (`nova/core/chat_evals.py`): tool
  selection, injection framing, schema-invalid recovery, cycle guard,
  mid-loop emergency stop. Scripted model — wiring evidence, not
  live-model quality.

## Honest gaps
- Image understanding/OCR (provider path is text-only here).
- PDF extraction is best-effort local text; scanned PDFs yield none.
- Streaming tool traces appear with the final reply (tools cannot run
  mid-token-stream); ordinary chat streams token-by-token.
- A1 OS sandbox / A2 egress remain open; readiness stays supervised
  localhost. Branch CI and Python 3.10/3.11 runtime unverified locally.

Integrated with the dashboard redesign (docs/DASHBOARD_REDESIGN.md):
the attachment button sits in the composer controls row, Compact
context / Clear pinned / Archived chats are in the conversation
overflow menu, and pin/archive/delete are text controls in the Chats
panel. No emoji icons.
