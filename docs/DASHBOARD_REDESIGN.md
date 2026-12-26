# NOVA dashboard redesign

Frontend-only redesign of the single-file dashboard
(`nova/static/index.html`), done in two passes: desktop agent console,
then a mobile pass targeting Android Chrome (NOVA in Termux). No
backend, API, auth, memory, tool, or data changes; no new
dependencies. Every pre-existing element id, `data-tab`, ARIA hook,
shortcut, and the login/step-up flows are preserved. Security
properties are unchanged: CSP hash-pinned inline script (exactly one
`<script>` tag, no attributes), DOM + `textContent` rendering only
(no `innerHTML`/`document.write`/`prompt(`), no web storage,
cookie-only auth. Dynamic SVG icons are built with
`createElementNS`; static icons are inline SVG. There are no
external fonts, images, CDNs, or build steps.

## Design system

Premium dark palette (pinned by tests): bg `#090D16`, sidebar
`#111827`, surface `#151C2C`, elevated `#1C2638`, accent `#6EA8FE`,
text `#F1F5F9`, secondary `#94A3B8`, border `#263247`, success
`#34D399`. 16px rounded panels, thin borders, airy spacing, system
fonts, one consistent inline SVG line-icon set (no emoji/Unicode
icons). Exactly one gradient is allowed: a soft blue radial glow
behind the chat panel (plus the matching halo behind the empty-state
star); text over it keeps WCAG AA contrast. `prefers-reduced-motion`
and forced-colors are respected.

## Desktop (1200px+)

- **Left sidebar:** brand, grouped labeled navigation — Talk (Chat,
  Dashboard), Mind (Memory, Goals, Proposals, Reminders), Work
  (Files, Dev, Extensions, Reviews), System (Activity, Settings) —
  with status pills and Sign out pinned at the bottom. Collapsible.
- **Center:** chat in one rounded panel. Header carries the NOVA
  four-point star mark, live status, active model, and an overflow
  menu (Regenerate, Fork chat, Rename, Export .md/.json, Redact PII
  on export). The menu only shows on the Chat tab.
- **Right (300px, Chat tab only):** "Chats" panel with New chat,
  conversation search, and grouped history. These are the same
  elements that used to live in the sidebar, moved — not duplicated.
- **Empty state:** large star with blue halo, time-of-day greeting,
  "How can I help?", centered composer, suggested-prompt chips.
- **Conversation:** user bubbles right; NOVA replies left in surface
  cards with a star avatar; icon actions under messages (copy, pin,
  good, bad) with aria-labels. Composer docked at the bottom:
  multiline input on top, then Incognito / Speak replies / Voice
  auto-send chips, context pill, attachment button (paperclip SVG,
  drag/drop/paste/picker from agent-chat round 2), mic, stop, and a
  round send button. Attachment chips and slash/@ suggestions render
  under the composer; Compact context / Clear pinned / Archived chats
  live in the overflow menu alongside Regenerate/Fork/Rename/Export.

## Mobile (Android Chrome priority)

- **Under 1200px:** the Chats panel becomes a right drawer with its
  own header button. **860px and under:** the sidebar is also a left
  drawer. The 1200px+ layout is unchanged by the mobile pass.
- Slim top bar: menu, NOVA name + status, Chats button, overflow
  menu. Drawers are 85% wide (max 320px), one open at a time, and
  close on scrim tap, Escape, item selection, and Android Back
  (`history.pushState`/`popstate`). Focus is trapped in the open
  drawer and returned to its button on close.
- The overflow menu opens as a bottom sheet on phones.
- Empty state: star, greeting, and four prompt chips in a 2×2 grid.
- Messages: no avatars, user bubbles max 88% width, actions always
  visible; code blocks and tables scroll inside their own box.
- Composer stays above the keyboard: `100dvh` shell plus
  `interactive-widget=resizes-content` in the viewport meta
  (`viewport-fit=cover` kept). Text box grows to about five lines;
  controls row below it; keyboard-shortcut hints hidden.
- Other tabs: single column, stacked forms, full-width primary
  buttons. 16px inputs (no focus zoom), 42px+ touch targets,
  safe-area insets, no `backdrop-filter`, no horizontal scroll at
  360px/412px/landscape by construction (fluid widths, `min-width: 0`,
  internal scroll boxes).

## Honest limitations

- Verified with the test suite, a restarted local server (CSP hash
  recomputed at startup), and labelled layout renders — there is no
  headless browser in the build VM, so real Android Chrome behaviour
  (keyboard resize, Back-button drawer close, drawer focus) still
  needs a hands-on check on Kai's phone.
- Attachments, tool traces, approvals, memory pills, proactive cards,
  telemetry, slash/@ commands, and conversation pin/archive/delete
  arrived with the agent-chat round-2 integration
  (docs/AGENT_CHAT_ROUND2.md), restyled to this design (SVG/text
  controls, no emoji icons).
- Syntax highlighting remains structural (code blocks + language
  label + copy), not token-coloured — no dependency added.
- Stop aborts the client wait only; the server may complete and save
  the reply.
