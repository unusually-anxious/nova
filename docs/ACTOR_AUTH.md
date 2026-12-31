# Actor authentication (F-B7)

Trust boundaries no longer accept a bare `actor="user"` string when an
actor authority is configured (AgentCore always configures one).

- `nova/core/actor_auth.py` — `ActorAuthority` mints/verifies
  short-lived HMAC-signed actor tokens (kind + origin + optional
  session). The secret lives in `<data_dir>/actor_secret` (0600) and
  is never exposed to the model, tool arguments, or external content.
- Kinds: `user`, `user_delegated`, `agent`, `system`. Privileged kinds
  (`user`, `user_delegated`) always require a valid token; forged,
  expired, or wrong-kind tokens are refused and audited.
- Tool registry: `execute(..., actor_token=...)` verified when an
  authority is set. The chat tool loop now runs as `user_delegated`
  (model chose the tool; server minted the token inside the
  authenticated conversation) instead of claiming `actor="user"`.
  Low/medium tools still run; sensitive tools still need approval.
- Memory boundaries (`approve_pending`, `reject_pending`, `correct`,
  `resolve_contradiction`, `delete`, `purge`, inactive export) and
  dev-memory curation (`approve`/`reject`/`delete`) require a minted
  user token when their store has an authority. Dashboard routes mint
  server-side after existing session/step-up checks — localhost
  auto-session UX is unchanged (no sign-in, no popups on loopback).

Limits (honest): this stops model/external-content forgery and actor
laundering between subsystems. It does not stop another process as
the same OS user reading the secret file — that is A1 sandbox
territory. Stores/registries constructed without an authority (unit
tests, legacy wiring) keep the pre-F-B7 string contract, except
`user_delegated`, which only exists as a minted token.
