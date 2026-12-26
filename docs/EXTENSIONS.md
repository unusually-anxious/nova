# Extensions: tools, skills, and MCP servers

The **Extensions** section in the dashboard manages three things. All of
them start disabled; enabling is always an explicit action, mutations
are sensitive (step-up; on loopback auto-session they are audited
instead of prompting, per the localhost policy), and every change is
written to the decision log.

## Tools

Every registered tool — built-in, file, custom, MCP — is listed with
its risk class (`low` / `medium` / `sensitive`) and source. The
*allowed* toggle persists in the tool-permissions table and survives
restarts. Sensitive tools still need per-execution approval even when
allowed.

## Custom tools (declarative, no arbitrary code by default)

| Type | What it does | Risk |
|---|---|---|
| `template` | Renders text with `{arg}` substitution. No I/O. | low |
| `webhook` | POSTs JSON arguments to a fixed https URL chosen at creation; the model cannot change it. SSRF-guarded (https only, private/loopback hosts and redirects refused, timeout + size caps). | sensitive |
| `command` | Runs a fixed argv declared at creation; `{arg}` placeholders substitute as single argv elements, never a shell. Environment scrubbed, time-bounded. This is local code execution — treat it that way. | sensitive |

Names are prefixed `custom_` so they cannot shadow built-ins. An
optional JSON input schema validates arguments before execution.
Definitions persist in `config/custom_tools.json` and re-register on
boot (permission state is preserved separately). Enabled custom tools
are offered to the chat model like built-in chat tools.

## Skills

A skill is a named instruction pack. While enabled, its instructions
are added to the chat system prompt (delimited, total length capped)
as standing user instructions. Skills shape behaviour only — they
cannot grant permissions, change policy, or approve actions.
Definitions persist in `config/skills.json`.

## MCP servers

Adding a server only writes `config/mcp_servers.json` — **nothing is
executed**. Pressing **Test connection** or **Enable** is the explicit
action that spawns the server (sensitive/step-up). Its tools register
as `mcp_<server>_<tool>`, sensitive and denied by default; enable the
ones you want in the Tools list. **Disable** disconnects and stops
auto-connect at boot; **Remove** disconnects and deletes the config.

Environment variables are referenced by **name only**
(`env_names`): values are resolved from NOVA's own process
environment at connect time and are never shown in the UI or API.
Legacy entries with an inline `env` object still work; the API only
ever returns the names. The child process environment is scrubbed to
an allowlist plus the variables you named — `NOVA_API_KEY` is not
inherited. An MCP server is still trusted local code running as your
OS user: only connect servers you would run yourself.
