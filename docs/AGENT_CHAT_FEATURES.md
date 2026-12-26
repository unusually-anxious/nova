# Modern agent chat features

Implemented on `feat/agent-chat-features` (base main `38407f5`).

## Chat
- **Streaming**: `POST /api/chat/stream` (SSE `status`/`delta`/`done`/`error`)
  uses real model token streaming (`ModelManager.stream_chat`) for ordinary
  chat, with stop button (AbortController). Explicit file/tool intent uses
  the bounded tool loop instead (tools cannot run mid-token-stream) and
  emits a status event + final reply. Stream failure before any chunk falls
  back to the non-streaming path; partial replies are saved and labelled.
- **Regenerate**: `POST /api/conversations/{id}/regenerate` replaces the
  last assistant reply.
- **Incognito**: toggle in composer; turns are not persisted, memory is not
  retrieved, no goal proposals; ephemeral history is sent by the client.
- **Suggested prompts** on the empty state; **AI-generated** label on
  assistant messages; collapsible tall code blocks (>18 lines).

## Sessions
- Auto-titles from the first message, rename (type title in composer →
  Rename), grouped sidebar (Today/Yesterday/Previous 7 days/Older),
  cross-session search (`GET /api/conversations?q=`), draft + scroll
  preservation across switching (in-memory only, no web storage),
  fork (`POST .../fork`, optional `upto_message_id`).

## Context controls
- Context pill shows in-window/total, truncation, pinned count
  (`GET .../context`). Pin/unpin any message (`POST /api/messages/{id}/pin`);
  pinned messages are injected into context regardless of window.
- Message feedback thumbs (+ optional note via API) stored in
  `message_feedback`.
- Custom instructions (Settings) applied to every chat.
- Session export Markdown/JSON with optional PII redaction
  (`GET .../export?format=md|json&redact_pii=true`).

## Observability
- Settings → Observability: model calls/tokens, operations by state, top
  tools from real logs (`GET /api/observability`). Scheduled automations
  use the existing Reminders scheduler UI.

## Honest gaps (not faked)
SSO/RBAC/multi-tenant, A2A, computer-use/browser control, video
generation, team collaboration/sharing, permissions-aware enterprise RAG,
and confidence scores (no real signal — not displayed) remain out of
scope for the single-user local app. Citations are shown only where real
sources exist (memory/tool artifacts), never fabricated.

Schema v3 (additive): `conversations.title/updated_at`,
`messages.pinned`, `message_feedback`.
