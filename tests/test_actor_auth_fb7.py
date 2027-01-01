"""F-B7 actor authentication: forged/bare actor claims are refused."""
import asyncio
import time

import pytest

from nova.config import AgentConfig
from nova.core.actor_auth import ActorAuthority, ActorAuthError
from nova.core.memory import MemoryError, MemoryStore
from nova.core.tools import PermissionDenied, ToolRegistry, ToolSpec
from nova.db import Database


@pytest.fixture()
def authority():
    return ActorAuthority(b"x" * 48)


def test_mint_verify_roundtrip(authority):
    tok = authority.mint("user", "dashboard", session_id="s1")
    ident = authority.verify(tok, required_kind="user")
    assert ident.authenticated and ident.is_user
    assert ident.origin == "dashboard" and ident.session_id == "s1"


def test_forged_and_tampered_tokens_rejected(authority):
    tok = authority.mint("agent", "loop")
    body = tok.split(".")[1]
    forged = f"nova-actor-v1.{body}.{'0' * 64}"
    with pytest.raises(ActorAuthError):
        authority.verify(forged)
    other = ActorAuthority(b"y" * 48)
    with pytest.raises(ActorAuthError):
        other.verify(tok)
    with pytest.raises(ActorAuthError):
        authority.verify("user")
    with pytest.raises(ActorAuthError):
        authority.verify(None)


def test_wrong_kind_and_expired_rejected(authority):
    agent_tok = authority.mint("agent", "loop")
    with pytest.raises(ActorAuthError):
        authority.require("user", agent_tok)
    expired = authority.mint("user", "dashboard", ttl_seconds=-1)
    with pytest.raises(ActorAuthError):
        authority.require("user", expired)


def test_secret_file_created_0600(tmp_path):
    path = tmp_path / "actor_secret"
    a1 = ActorAuthority.from_secret_file(path)
    a2 = ActorAuthority.from_secret_file(path)
    tok = a1.mint("user", "dashboard")
    assert a2.verify(tok).is_user  # stable across restarts
    assert (path.stat().st_mode & 0o777) == 0o600


def test_secret_file_whitespace_bytes_survive_reload(tmp_path, monkeypatch):
    path = tmp_path / "actor_secret"
    raw = b"\n" + b"k" * 46 + b" "
    monkeypatch.setattr(
        "nova.core.actor_auth.secrets.token_bytes", lambda n: raw)
    a1 = ActorAuthority.from_secret_file(path)
    tok = a1.mint("user", "dashboard")
    stored = path.read_bytes()
    assert stored.endswith(b"\n")
    assert stored.strip() == raw.hex().encode("ascii")
    a2 = ActorAuthority.from_secret_file(path)
    assert a2.verify(tok).is_user


def test_existing_raw_secret_file_still_verifies(tmp_path):
    path = tmp_path / "actor_secret"
    raw = b"\t" + b"r" * 46 + b"\n"
    path.write_bytes(raw)
    a1 = ActorAuthority.from_secret_file(path)
    tok = a1.mint("user", "dashboard")
    a2 = ActorAuthority.from_secret_file(path)
    assert a2.verify(tok).is_user
    assert path.read_bytes() == raw


def _registry(tmp_path, authority):
    db = Database(str(tmp_path / "t.db"))
    reg = ToolRegistry(AgentConfig(), db)
    reg.actor_authority = authority
    reg.register(ToolSpec(
        name="echo_tool", description="echo", risk_class="medium",
        handler=lambda x=None: {"echo": x},
        input_schema={"type": "object", "properties": {"x": {}}}))
    reg.register(ToolSpec(
        name="danger_tool", description="danger", risk_class="sensitive",
        handler=lambda: {"ok": True},
        input_schema={"type": "object", "properties": {}}))
    reg.set_permission("echo_tool", True)
    reg.set_permission("danger_tool", True)
    return reg


def test_registry_refuses_bare_user_string(tmp_path, authority):
    reg = _registry(tmp_path, authority)
    with pytest.raises(PermissionDenied):
        asyncio.run(reg.execute("user", "echo_tool", {"x": 1}))
    with pytest.raises(PermissionDenied):
        asyncio.run(reg.execute("user_delegated", "echo_tool", {"x": 1},
                                actor_token="forged"))


def test_registry_accepts_minted_user_and_delegated(tmp_path, authority):
    reg = _registry(tmp_path, authority)
    out = asyncio.run(reg.execute(
        "user", "echo_tool", {"x": 2},
        actor_token=authority.mint("user", "dashboard")))
    assert out["result"] == {"echo": 2}
    out = asyncio.run(reg.execute(
        "user_delegated", "echo_tool", {"x": 3},
        actor_token=authority.mint("user_delegated", "chat")))
    assert out["result"] == {"echo": 3}


def test_delegated_sensitive_still_approval_gated(tmp_path, authority):
    from nova.core.tools import ApprovalRequired
    reg = _registry(tmp_path, authority)
    with pytest.raises(ApprovalRequired):
        asyncio.run(reg.execute(
            "user_delegated", "danger_tool", {},
            actor_token=authority.mint("user_delegated", "chat")))


def test_agent_tokenless_still_works_but_cannot_claim_user(
        tmp_path, authority):
    reg = _registry(tmp_path, authority)
    # agent medium at default autonomy 3 (Kai loosening) runs; the
    # point is no actor-auth refusal for the agent kind itself, while
    # claiming "user" without a token is still refused.
    out = asyncio.run(reg.execute("agent", "echo_tool", {"x": 1}))
    assert out["state"] == "done"
    with pytest.raises(PermissionDenied):
        asyncio.run(reg.execute(
            "user", "echo_tool", {"x": 1},
            actor_token=authority.mint("agent", "loop")))


def test_memory_boundary_requires_token_when_authority_set(
        tmp_path, authority):
    db = Database(str(tmp_path / "m.db"))
    store = MemoryStore(db)
    store.actor_authority = authority
    mid = store.add("fact", "user_fact", "candidate", 0.5,
                    evidence="dashboard:user", actor="user")
    # quarantine it via contradiction-free path: use correct() boundary
    with pytest.raises(MemoryError):
        store.correct(mid, "laundered", actor="user")
    store.correct(mid, "fixed", actor="user",
                  actor_token=authority.mint("user", "dashboard"))
    with pytest.raises(MemoryError):
        store.delete(mid, actor="user")
    store.delete(mid, actor="user",
                 actor_token=authority.mint("user", "dashboard"))


def test_dev_memory_curation_requires_token(tmp_path, authority):
    from nova.coding.dev_memory import (
        DeveloperMemoryStore, DevMemoryEntry, DevMemoryError)
    store = DeveloperMemoryStore(tmp_path / "dev.db")
    store.actor_authority = authority
    entry = DevMemoryEntry(
        project_id="p", category="convention", title="t", body="b",
        evidence_refs=["job:1"])
    saved = store.add(entry, actor="agent")
    with pytest.raises(DevMemoryError):
        store.approve(saved.id, actor="user")
    approved = store.approve(
        saved.id, actor="user",
        actor_token=authority.mint("user", "dev-dashboard"))
    assert approved.state == "active"
