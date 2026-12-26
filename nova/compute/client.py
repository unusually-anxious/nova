"""Core-side clients for the nova-vm-agent (blueprint App. C).

``AgentClient`` dispatches in-process (fake/local backend, tests).
``SubprocessAgentClient`` spawns ``python -m nova.compute.agent`` and speaks
JSON-lines over its stdio.  Secrets (session token, approval secret)
are passed ONLY in a bootstrap line on the stdin pipe -- never via
environment (visible in /proc/<pid>/environ) and never argv.  The
agent subprocess environment is an allowlist (F-C3): sentinel model
keys in Core's environment do not reach the agent.  Both run the hello handshake (version negotiation, nonce
echo, capabilities) and manage session-monotonic seq numbers.  Agent output
is untrusted data: responses are envelope-validated before use (C.13.6).

``call`` returns the result dict and raises ComputeError on an error
response.  Mutating methods get an auto-generated idempotency key when the
caller does not supply one (supply one explicitly to make retries safe).
For cancellable long ops use ``params={"async": True, ...}`` on proc.exec,
then ``cancel(op_id)`` / ``status(op_id)``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
from collections import OrderedDict
from typing import Optional

from nova.coding.workspace import allowlisted_env, is_secret_env

from .agent import Agent
from .protocol import (METHOD_CATALOG, SessionGrant, build_hello,
                       build_request, mint_approval_token, validate_envelope)
from .types import PROTOCOL_VERSION, ComputeError, IsolationTier


class _BaseClient:
    def __init__(self, token: str, grant: Optional[SessionGrant] = None,
                 protocol_versions=(PROTOCOL_VERSION,),
                 job_id: Optional[str] = None,
                 workspace_id: str = "default",
                 approval_secret: Optional[str] = None) -> None:
        self._token = token
        self._approval_secret = approval_secret
        self._grant = grant
        self._protocol_versions = tuple(protocol_versions)
        self.job_id = job_id
        self.workspace_id = workspace_id
        self._seq = 0
        self._seq_lock = threading.Lock()
        self.capabilities: dict = {}
        self.protocol_version: Optional[str] = None
        self.session_epoch: Optional[str] = None
        self.last_op_id: Optional[str] = None
        self._known_op_ids: OrderedDict = OrderedDict()  # bounded FIFO
        self._closed = False

    # -- handshake ---------------------------------------------------------
    def _finish_hello(self, ack: dict, nonce: str) -> dict:
        if not isinstance(ack, dict):
            raise ComputeError("BACKEND_UNAVAILABLE", "no hello_ack")
        if ack.get("kind") == "error":
            err = ack.get("error") or {}
            raise ComputeError(err.get("code", "AUTH_FAILED"),
                               err.get("detail", ""), err.get("retryable", False))
        if ack.get("kind") != "hello_ack":
            raise ComputeError("BACKEND_UNAVAILABLE",
                               f"unexpected handshake reply {ack.get('kind')!r}")
        if ack.get("nonce_echo") != nonce:
            raise ComputeError("AUTH_FAILED", "hello nonce echo mismatch")
        self.protocol_version = ack.get("protocol_version")
        self.session_epoch = ack.get("session_epoch")
        self.capabilities = ack.get("capabilities") or {}
        return ack

    def _hello_message(self) -> tuple:
        msg = build_hello(self._token, self._protocol_versions,
                          grant=self._grant)
        return msg, msg["nonce"]

    # -- calls -------------------------------------------------------------
    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def build_call_envelope(self, method: str, params: Optional[dict] = None,
                            idempotency_key: Optional[str] = None,
                            approval_token: Optional[str] = None,
                            deadline_ms: Optional[int] = None,
                            job_id: Optional[str] = None,
                            quota_class: Optional[str] = None,
                            op_id: Optional[str] = None) -> dict:
        info = METHOD_CATALOG.get(method)
        if info is not None and info.mutating and not idempotency_key:
            idempotency_key = uuid.uuid4().hex
        if quota_class is None:
            quota_class = ("sensitive" if info and info.sensitive else
                           "build" if info and info.mutating else "read")
        return build_request(
            method, params or {}, seq=self._next_seq(),
            job_id=job_id if job_id is not None else self.job_id,
            op_id=op_id or uuid.uuid4().hex,
            idempotency_key=idempotency_key, deadline_ms=deadline_ms,
            quota_class=quota_class, approval_token=approval_token)

    def _unwrap(self, envelope: dict, response: dict) -> dict:
        validate_envelope(response, expect_kind="response")
        if response.get("request_id") != envelope["request_id"]:
            raise ComputeError("BACKEND_UNAVAILABLE",
                               "response request_id mismatch")
        error = response.get("error")
        if error:
            raise ComputeError(error.get("code", "INTERNAL"),
                               error.get("detail", ""),
                               bool(error.get("retryable")),
                               op_state=error.get("op_state"))
        result = response.get("result") or {}
        if isinstance(result, dict) and result.get("op_id"):
            self.last_op_id = result["op_id"]
            self._known_op_ids[result["op_id"]] = None
            while len(self._known_op_ids) > 1000:
                self._known_op_ids.popitem(last=False)
        return result

    def call(self, method: str, params: Optional[dict] = None, **kw) -> dict:
        raise NotImplementedError

    # -- convenience -------------------------------------------------------
    def mint_approval(self, method: str, params: dict,
                      ttl_seconds: float = 300,
                      job_id: Optional[str] = None,
                      workspace_id: Optional[str] = None,
                      ceiling: Optional[float] = None,
                      approver: str = "kai") -> str:
        """Mint a single-use exact-bound approval token (A7).

        ``params`` must be exactly the params dict of the call the
        token will authorise; cross-parameter use is rejected by the
        agent.  Requires a configured approval secret distinct from
        the session token; without one this refuses (fail closed)
        rather than self-minting with the session token.
        """
        if not self._approval_secret:
            raise ComputeError(
                "APPROVAL_REQUIRED",
                "no approval secret configured on the client; refusing "
                "to mint an approval with the session token")
        if self._approval_secret == self._token:
            raise ComputeError(
                "APPROVAL_REQUIRED",
                "approval secret must be distinct from the session token")
        return mint_approval_token(
            self._approval_secret, method, params,
            workspace_id=workspace_id or self.workspace_id,
            ceiling=ceiling, approver=approver,
            ttl_seconds=ttl_seconds,
            job_id=job_id if job_id is not None else self.job_id)

    def cancel(self, op_id: str) -> dict:
        return self.call("op.cancel", {"op_id": op_id})

    def status(self, op_id: str) -> dict:
        return self.call("op.status", {"op_id": op_id})

    def reconcile(self, op_id: Optional[str] = None,
                  idempotency_key: Optional[str] = None) -> dict:
        return self.call("op.reconcile",
                         {"op_id": op_id, "idempotency_key": idempotency_key})

    def emergency_stop(self) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class AgentClient(_BaseClient):
    """In-process client bound directly to an Agent instance."""

    def __init__(self, agent: Agent, token: str, **kw) -> None:
        super().__init__(token, **kw)
        self.agent = agent
        msg, nonce = self._hello_message()
        try:
            ack = agent.handle_hello(msg)
        except ComputeError:
            raise
        self._finish_hello(ack, nonce)

    def call(self, method: str, params: Optional[dict] = None, **kw) -> dict:
        if self._closed:
            raise ComputeError("BACKEND_UNAVAILABLE", "client closed")
        envelope = self.build_call_envelope(method, params, **kw)
        response = self.agent.handle(envelope, auth_token=self._token)
        return self._unwrap(envelope, response)

    def emergency_stop(self) -> dict:
        return self.agent.emergency_stop()


class SubprocessAgentClient(_BaseClient):
    """Spawns the agent as a subprocess; JSON-lines over stdio.

    ``token`` is what the client presents; the agent process receives
    ``agent_token`` (default: same) via the stdin bootstrap line.
    One request is in flight at a time (lock); use async proc.exec for ops
    you may need to cancel.  ``emergency_stop`` cancels known ops, falling
    back to terminating the agent process if a call is wedged.
    """

    def __init__(self, workspace, token: str,
                 agent_token: Optional[str] = None,
                 shell_enabled: bool = False,
                 tier: IsolationTier = IsolationTier.NONE,
                 egress_allowlist=(), audit_path=None,
                 python_executable: Optional[str] = None,
                 env_extra: Optional[dict] = None, **kw) -> None:
        super().__init__(token, **kw)
        self._io_lock = threading.Lock()
        # Allowlisted env only (F-C3).  PYTHONPATH is Core-controlled
        # (needed when nova is not installed) and is the one explicit
        # exception; env_extra is validated fail-closed.
        env = allowlisted_env()
        if os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if env_extra:
            for key, value in env_extra.items():
                if is_secret_env(key, str(value)) or key in (
                        "LD_PRELOAD", "PYTHONSTARTUP", "NODE_OPTIONS") \
                        or key.startswith(("GIT_CONFIG", "DYLD_")):
                    raise ComputeError(
                        "POLICY_DENIED",
                        f"env_extra {key!r} is secret/injection-shaped; "
                        "secrets are not passed via environment")
            env.update({str(k): str(v) for k, v in env_extra.items()})
        argv = [python_executable or sys.executable, "-m",
                "nova.compute.agent", "--workspace", str(workspace),
                "--bootstrap-stdin",
                "--tier", IsolationTier(tier).value,
                "--workspace-id", self.workspace_id]
        if shell_enabled:
            argv.append("--shell-enabled")
        for host in egress_allowlist:
            argv += ["--egress", host]
        if audit_path:
            argv += ["--audit-path", str(audit_path)]
        self._proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
        self._stderr_tail: list = []
        threading.Thread(target=self._drain_stderr, daemon=True).start()
        try:
            # Bootstrap secrets over the stdin pipe only.
            bootstrap = {"kind": "bootstrap",
                         "token": agent_token if agent_token is not None
                         else token,
                         "approval_secret": self._approval_secret}
            self._proc.stdin.write(json.dumps(bootstrap) + "\n")
            self._proc.stdin.flush()
            msg, nonce = self._hello_message()
            ack = self._roundtrip(msg)
            self._finish_hello(ack, nonce)
        except Exception:
            self.close()
            raise

    def _drain_stderr(self) -> None:
        try:
            for line in self._proc.stderr:
                self._stderr_tail.append(line.rstrip())
                del self._stderr_tail[:-50]
        except (OSError, ValueError):
            pass

    def _roundtrip(self, msg: dict) -> dict:
        if self._proc.poll() is not None:
            raise ComputeError(
                "BACKEND_UNAVAILABLE",
                f"agent process exited {self._proc.returncode}: "
                + " | ".join(self._stderr_tail[-3:]))
        try:
            self._proc.stdin.write(json.dumps(msg) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        except (OSError, ValueError) as exc:
            raise ComputeError("BACKEND_UNAVAILABLE", f"agent io: {exc}")
        if not line:
            raise ComputeError(
                "BACKEND_UNAVAILABLE",
                "agent closed stdout: " + " | ".join(self._stderr_tail[-3:]))
        try:
            return json.loads(line)
        except ValueError:
            raise ComputeError("BACKEND_UNAVAILABLE",
                               "agent sent non-JSON reply")

    def call(self, method: str, params: Optional[dict] = None, **kw) -> dict:
        if self._closed:
            raise ComputeError("BACKEND_UNAVAILABLE", "client closed")
        envelope = self.build_call_envelope(method, params, **kw)
        with self._io_lock:
            response = self._roundtrip(envelope)
        return self._unwrap(envelope, response)

    def emergency_stop(self) -> dict:
        if self._io_lock.acquire(timeout=0.2):
            try:
                reply = self._roundtrip({"kind": "emergency_stop"})
                return reply
            except ComputeError:
                pass
            finally:
                self._io_lock.release()
        # Wedged call in flight: terminate the agent (kills its op groups
        # only via process death; last-resort fallback, audited Core-side).
        self._terminate()
        return {"cancelled": [], "agent_terminated": True}

    def _terminate(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None:
                try:
                    self._proc.stdin.close()
                except (OSError, ValueError):
                    pass
                try:
                    self._proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._terminate()
        except Exception:
            pass
