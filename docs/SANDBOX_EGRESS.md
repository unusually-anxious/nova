# A1 OS Sandbox + A2 Egress Control

## Tiers (strongest first, no silent downgrade)

| Tier | Where | Boundary |
|---|---|---|
| `vm` / `cloud-vm` | QEMU/KVM reference, VirtualBox (Windows first-class), cloud | Hypervisor |
| `sandbox` | Linux with bubblewrap | User+mount+pid+ipc+uts namespaces; workspace writable at `/workspace`, system dirs read-only, `$HOME` absent, network namespace isolated by default |
| `container` | inside-VM test envs | Not an outer boundary |
| `proot` | Termux/Android | **Not a security boundary** — declared-command gate, sensitive ops denied |
| `gate-only` | anywhere without bubblewrap/VM | Classification gate only; runs as host user with host network, labelled as such in every result |

## Policy

`NOVA_SANDBOX=on|auto|off` (default `auto`), or `Agent(sandbox_policy=...)`:

- `on` — fail closed: refuse to run if bubblewrap namespaces are unavailable.
- `auto` — sandbox when available; otherwise gate-only, disclosed in capabilities and every exec result (`sandbox.tier`, `sandbox.egress_mode`, `sandbox.disclosure`).
- `off` — gate-only, disclosed.

Applies to compute-agent `proc.exec`/`shell.exec` (non-VM tiers) and coding runners (`nova/coding/runners.py`), i.e. the declared-command path where allowed tests/scripts previously ran as the host user with network.

## Egress (A2)

- Default: **netns-blocked** — sandboxed commands have no network namespace access at all. This is the hard guarantee.
- Allowlisted network operations (existing default-deny allowlist, exact or `*.suffix`): sandbox shares the host netns and tools are pointed at a loopback allowlist proxy (`nova/compute/egress_proxy.py`, HTTP CONNECT + HTTP forwarding). The proxy re-checks the allowlist and refuses names resolving only to private/loopback/link-local addresses (DNS-rebinding guard).
- Honest limit: that mode is **proxy-cooperative** — proxy-aware tools (curl/pip/git-over-https) are enforced; raw sockets can bypass it. Results label it `egress_mode=proxy-cooperative`. A TOCTOU window between DNS check and connect also remains.
- Without a sandbox (Termux/Windows gate-only), egress remains classification-level: network programs need an allowlisted host in argv, but executed code can open its own sockets. Labelled `unrestricted-gate`.

## Termux / WP60

No bubblewrap on Android: NOVA stays proot/gate tier there, disclosed, sensitive ops denied on proot. Nothing changes in how Kai runs NOVA; `NOVA_SANDBOX=on` on Termux will refuse exec rather than pretend. For a strong boundary from the phone, drive a VM/cloud backend (M1/M3 tiers).

## Remaining gaps

- Landlock/seccomp syscall filtering inside the sandbox (defense in depth).
- Hard egress enforcement in allowlisted mode (netns + veth/nftables or pasta/slirp user networking) to close the raw-socket bypass.
- Sandbox for MCP servers and custom-tool command execution.
- Real QEMU/VirtualBox/Windows/Termux verification of tier labels end-to-end.

## Chat execution tools (run_command / run_tests)

Chat previously had file/project/note tools only, so NOVA could write
code but not run it or show real test output. `nova/exec_tools.py`
registers `run_command` (argv list, no shell) and `run_tests`
(pytest) as medium-risk chat tools bound to a FileManager project
workspace: shared declared-command classifier (shells, `python -c`,
installers, network and sensitive commands refused — their existing
approval/egress paths are not loosened), jailed cwd, secret-scrubbed
env, timeout with process-group kill, capped stdout/stderr with
truncation disclosed, A1 sandbox + netns-blocked egress when
bubblewrap is available, honest gate-only labelling otherwise
(Termux). Results return the real exit code and output to the model.

## Loosened guardrails (Kai, 2026-12-31) — hard limits kept

- **Autonomy 3 (trusted) by default** in `AgentConfig`, `config/app.json`
  and the coding approval policy. A persisted dashboard setting still
  wins over the default; the dashboard status pill shows the current
  level and isolation tier, and Kai can lower it in Settings.
  Sensitive operations still require step-up/per-action approval at
  every level.
- **Chat network/install with approval:** `run_command` with a declared
  network read (`curl`/`wget` single http(s) URL) or a strict
  `pip install <PyPI specs>` queues as sensitive with exact argv,
  category and egress implications shown in Approvals. No approval =
  no run; approval is bound to the exact queued argv/project.
  Pip installs land in project-local `.nova_packages`, never
  system-wide. If `egress_allowlist` is configured in
  `config/app.json`, hosts must match it even when approved (and the
  allowlist proxy enforces proxy-aware tools in the sandbox);
  unconfigured, the exact-argv approval authorises that host and the
  result labels egress `approved-egress`.
- **Fewer prompts:** non-sensitive queued operations can be
  batch-approved (bound to a plan hash of the exact op set + args;
  sensitive/network/install refuse the whole batch), and Kai can
  grant session-scoped approval for `low`/`medium`/`read`/`build`/
  `test` categories (in-memory, expiring, revocable, audited).
  Sensitive, network, install, destructive, push and system-install
  categories can never be session- or batch-approved.
- **Unchanged hard limits:** sandbox/egress defaults and honest tier
  labels (Termux dashboard shows "Gate only — NOT a sandbox"; autonomy
  is not forced down there), F-B7 actor tokens, audit log,
  delete/purge/push/system-install per-action approval, no fabricated
  evidence, emergency stop / `/stop`, localhost no sign-in/popups,
  non-loopback login/step-up.
