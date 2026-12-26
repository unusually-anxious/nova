# NOVA UI polish round 2

Accessibility, performance, and feedback polish inside the existing
single-file frontend (`nova/static/index.html`). No React/Tailwind
rewrite, no new dependencies, no backend/API changes, 100% feature
parity. Security properties preserved: CSP hash-pinned inline script
(no `unsafe-inline` scripts), DOM + `textContent` rendering only, no
web storage, cookie-only auth, loopback auto-session unchanged.

## WCAG 2.1 AA

Measured contrast (relative-luminance ratios, shipped palette):

| Foreground | Background | Ratio | AA normal text (4.5:1) |
|---|---|---|---|
| text `#F1F5F9` | bg `#090D16` | 17.74 | pass |
| text | surface `#151C2C` | 15.53 | pass |
| text | elevated `#1C2638` | 13.85 | pass |
| dim `#94A3B8` | bg | 7.58 | pass |
| dim | surface | 6.64 | pass |
| dim | elevated | 5.92 | pass |
| dim | hover `#22304A` | 5.15 | pass |
| accent `#6EA8FE` | bg | 8.05 | pass |
| accent | elevated | 6.28 | pass |
| accent-ink `#0A1428` | accent | 7.60 | pass |
| ok `#34D399` | surface | 8.85 | pass |
| warn `#FBBF24` | surface | 10.19 | pass |
| bad `#F87171` | elevated | 5.49 | pass |
| line-strong `#526C96` | bg | 3.65 | pass (non-text 3:1) |
| line-strong | surface | 3.20 | pass (non-text 3:1) |

The decorative `--line #263247` border (1.3–1.5:1) is retained for
cards/dividers; interactive control boundaries (inputs, composer)
now use `--line-strong` to meet WCAG 1.4.11 non-text contrast.
Placeholders use `--dim` at full opacity. Disabled controls use
reduced opacity (WCAG-exempt).

Also: skip link, landmarks, `aria-current` on nav/conversations,
live regions (chat log additions, agent status, toast region with
`role=alert` errors), focus trap + focus return for the step-up
dialog and mobile drawer, `aria-expanded` on menu/collapse, labels
on previously placeholder-only controls, keyboard-reachable file
inputs, ≥42px touch targets (44px composer icons), message actions
visible on touch (`hover: none`), forced-colors support, reduced
motion respected.

Keyboard: Enter send, Shift+Enter newline, `/` focus composer,
Ctrl/⌘+K new chat, Esc closes drawer/dialog.

## Performance

- Lazy per-tab data loading: sign-in loads health + conversation
  history only; each section fetches on first visit (was ~15
  endpoints up front).
- Incremental list rendering (`renderIncremental`, idle slices) for
  conversation history and file tree; chat restore/open batch via
  `DocumentFragment`.
- Debounced search inputs (memory, dev lessons, files) with a
  stale-response race guard on memory search.
- rAF-throttled scroll/composer handlers, passive scroll listener.
- Dev-job polling skips hidden tab/document and overlapping polls;
  dashboard overview re-render cached for 10s on tab hops.
- `content-visibility: auto` on messages/list items.
- Agent-status live region only updates on actual change.

## Feedback / micro-interactions

- Skeletons with `aria-busy` on section loads (briefing, memory,
  goals, activity, approvals, tools).
- Toast region: stacked (max 3), deduped, success/error styling,
  longer duration for errors.
- Button loading state (`withLoading`, spinner + `aria-busy`) on
  sign-in; consistent empty states; message appearance animation
  retained, reduced-motion safe.

## Limitations

No headless browser in the build VM: visual QA is static-contract
tests + localhost API harness + labelled renders. Real Android
Chrome check recommended. Token streaming, regenerate, and
attachments remain absent (no backend endpoints) — unchanged.
