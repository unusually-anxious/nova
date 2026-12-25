# NOVA dashboard redesign

UI/UX overhaul of the single-file frontend (`nova/static/index.html`).
No backend, API, auth, memory, tool, or data changes; no new
dependencies. Every pre-redesign element id and security property is
preserved (CSP hash-pinned inline script, no `unsafe-inline` scripts,
DOM + `textContent` rendering only, no web storage, cookie-only auth,
step-up dialog unchanged).

## Design system
Premium dark palette: bg `#090D16`, sidebar `#111827`, surface
`#151C2C`, elevated `#1C2638`, accent `#6EA8FE`, text `#F1F5F9`,
secondary `#94A3B8`, border `#263247`, success `#34D399`. Minimal
borders, no gradients/glow, rounded components, system typography,
`prefers-reduced-motion` respected, safe-area insets, 16px mobile
inputs (no iOS zoom), touch targets ≥42px on mobile.

## What changed
- **Navigation:** collapsible left sidebar (brand, New chat, real
  conversation history from `GET /api/conversations`, all 11 sections,
  status pills, sign out); mobile drawer + hamburger + scrim. The
  horizontally overflowing tab bar is gone.
- **Chat:** clean conversational layout — subtle right-aligned user
  containers, full-width assistant responses with avatar/name/timestamp,
  safe DOM-built Markdown (headings, lists, quotes, bold/italic, inline
  code, fenced code blocks with copy, http(s) links only), copy-message
  action, typing indicator tied to the real request, sensible
  auto-scroll with a "↓ Latest" button, empty state, collapsed agent
  activity panel (real operations/jobs).
- **Composer:** floating rounded multiline auto-expanding textarea,
  Enter send / Shift+Enter newline, mic (existing Web Speech), stop
  button (aborts waiting client-side; server may still save the reply),
  speak-replies toggle, visible focus, mobile keyboard safe.
- **Identity/status:** NOVA mark/avatar, header name, real connection
  status (Ready / Thinking… / Error / Emergency stop / No API key),
  active model from `/api/settings` and chat responses.
- **Dashboard:** overview cards (agent status, current tasks, recent
  conversations, active goals, pending proposals, memory overview,
  recent activity) fed by existing endpoints with honest empty states
  and loading skeletons; briefing/cycle/curiosity preserved below.
- **Memory/Goals/etc.:** same controls and behaviour, restyled cards,
  page headings, status badges; searchable memory and contradiction
  review unchanged.
- **Microinteractions/a11y:** subtle transitions, message entrance,
  toasts with ARIA roles, semantic landmarks, labels, focus rings,
  keyboard navigation, Escape closes the drawer.

## Honest limitations
- No regenerate button: the backend has no regenerate endpoint, and
  resending would duplicate the user turn in history.
- No attachment button: no upload endpoint exists.
- No streaming token display: `/api/chat` is request/response; the
  typing indicator reflects the real in-flight request instead.
- Syntax highlighting is structural (code blocks + language label +
  copy), not token-coloured — no dependency added for a highlighter.
- Stop aborts the client wait only; the server may complete and save.
