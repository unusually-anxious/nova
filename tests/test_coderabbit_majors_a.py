"""CodeRabbit-style review Majors, cluster A: M1, M4, M5.

M1 reverse proxy must not defeat login; M4 pip install is wheels-only
and disclosed as such; M5 approver sees exact (redacted) parameters,
with cwd in the network/install summary.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import nova.dashboard as dashboard_module
import nova.exec_tools as exec_module
from nova.credentials import SecretStore
from nova.dashboard import AgentState, _allowed_hosts, _redact_op, create_app
from nova.exec_tools import ExecutionTools, classify_chat_command, _dynamic_risk
from nova.files import FileManager

DASHBOARD_TOKEN = "test-dashboard-token-123"


@pytest.fixture()
def seeded(tmp_ws, monkeypatch):
    path = tmp_ws / "config" / "secrets.json"
    store = SecretStore(path)
    data = store._read()
    data["dashboard_token_salt"] = "ab" * 16
    data["dashboard_token_hash"] = store._hash_token(
        DASHBOARD_TOKEN, data["dashboard_token_salt"])
    store._write(data)
    monkeypatch.setattr(dashboard_module, "_STATE", AgentState())
    for var in ("NOVA_REQUIRE_LOGIN", "NOVA_BIND_HOST",
                "NOVA_ALLOW_PROXIED_AUTO_SESSION", "NOVA_TRUSTED_HOSTS"):
        monkeypatch.delenv(var, raising=False)
    return tmp_ws


def _client(host="127.0.0.1"):
    return TestClient(create_app(), client=(host, 54321),
                      raise_server_exceptions=False)


# -- M1: reverse proxy defeats login -----------------------------------------

def test_m1_direct_loopback_still_no_signin(seeded):
    # Kai rule preserved: direct loopback, no proxy headers.
    with _client() as c:
        resp = c.get("/api/settings")
        assert resp.status_code == 200
        assert resp.json()["auto_session"] is True


@pytest.mark.parametrize("headers", [
    {"X-Forwarded-For": "203.0.113.9"},
    {"X-Forwarded-Host": "nova.example.com"},
    {"X-Forwarded-Proto": "https"},
    {"Forwarded": "for=203.0.113.9;proto=https"},
    {"Via": "1.1 proxy.example.com"},
    {"X-Real-IP": "203.0.113.9"},
])
def test_m1_proxy_headers_refuse_auto_session(seeded, headers):
    # Loopback client (the proxy) + proxy headers: no auto-session.
    with _client() as c:
        assert c.get("/api/settings", headers=headers).status_code == 401


def test_m1_proxied_login_works_without_stepup_bypass(seeded):
    headers = {"X-Forwarded-For": "203.0.113.9"}
    with _client() as c:
        resp = c.post("/api/login", json={"token": DASHBOARD_TOKEN},
                      headers=headers)
        assert resp.status_code == 200
        settings = c.get("/api/settings", headers=headers)
        assert settings.status_code == 200
        # Real login session, not auto-session: step-up still applies.
        assert settings.json()["auto_session"] is False


def test_m1_stale_cookie_proxied_still_401(seeded):
    with _client() as c:
        c.cookies.set("nova_session", "stale-revoked-token")
        assert c.get("/api/settings", headers={
            "X-Forwarded-For": "203.0.113.9"}).status_code == 401


def test_m1_explicit_opt_in_restores_proxied_auto_session(seeded,
                                                          monkeypatch):
    monkeypatch.setenv("NOVA_ALLOW_PROXIED_AUTO_SESSION", "1")
    with _client() as c:
        resp = c.get("/api/settings",
                     headers={"X-Forwarded-For": "203.0.113.9"})
        assert resp.status_code == 200
        assert resp.json()["auto_session"] is True


def test_m1_opt_in_never_overrides_require_login(seeded, monkeypatch):
    monkeypatch.setenv("NOVA_ALLOW_PROXIED_AUTO_SESSION", "1")
    monkeypatch.setenv("NOVA_REQUIRE_LOGIN", "1")
    with _client() as c:
        assert c.get("/api/settings", headers={
            "X-Forwarded-For": "203.0.113.9"}).status_code == 401
        assert c.get("/api/settings").status_code == 401


def test_m1_opt_in_never_overrides_non_loopback_client(seeded,
                                                       monkeypatch):
    monkeypatch.setenv("NOVA_ALLOW_PROXIED_AUTO_SESSION", "1")
    with _client("203.0.113.9") as c:
        assert c.get("/api/settings", headers={
            "X-Forwarded-For": "203.0.113.9"}).status_code == 401


def test_m1_trusted_hosts_config_exact_only(monkeypatch):
    monkeypatch.delenv("NOVA_TRUSTED_HOSTS", raising=False)
    assert "nova.lan" not in _allowed_hosts()
    monkeypatch.setenv(
        "NOVA_TRUSTED_HOSTS", "nova.lan, 192.168.1.50, *, *.evil.example,"
                              " http://bad.example, nova.lan")
    hosts = _allowed_hosts()
    assert "nova.lan" in hosts
    assert "192.168.1.50" in hosts
    assert "*" not in hosts
    assert "*.evil.example" not in hosts
    assert "http://bad.example" not in hosts
    assert hosts.count("nova.lan") == 1


def test_m1_trusted_host_direct_bind_still_requires_login(seeded,
                                                          monkeypatch):
    monkeypatch.setenv("NOVA_TRUSTED_HOSTS", "nova.lan")
    monkeypatch.setenv("NOVA_BIND_HOST", "0.0.0.0")
    with _client("192.168.1.9") as c:
        # Served (not TrustedHost 400) but login required.
        assert c.get("/api/settings",
                     headers={"Host": "nova.lan"}).status_code == 401
        resp = c.post("/api/login", json={"token": DASHBOARD_TOKEN},
                      headers={"Host": "nova.lan"})
        assert resp.status_code == 200
        settings = c.get("/api/settings", headers={"Host": "nova.lan"})
        assert settings.status_code == 200
        assert settings.json()["auto_session"] is False
        # Unconfigured host still rejected.
        assert c.get("/api/settings",
                     headers={"Host": "evil.example"}).status_code == 400


# -- M4: pip-install approval understates ------------------------------------

def test_m4_install_summary_discloses_wheels_and_transitive():
    category, summary, hosts = classify_chat_command(
        ["pip", "install", "requests"], cwd="subdir")
    assert category == "install"
    assert "--only-binary=:all:" in summary
    assert "wheels only" in summary
    assert "no sdist build code" in summary
    assert "transitive" in summary
    assert "cwd subdir" in summary
    assert hosts == ("pypi.org", "files.pythonhosted.org")


def test_m4_network_summary_includes_cwd():
    category, summary, _ = classify_chat_command(
        ["curl", "-s", "https://example.com/"], cwd="work/dir")
    assert category == "network"
    assert "cwd work/dir" in summary
    # Omitted cwd is named too, not silently absent.
    _, summary, _ = classify_chat_command(
        ["curl", "-s", "https://example.com/"])
    assert "cwd . (project workspace root)" in summary


def test_m4_dynamic_risk_summary_carries_cwd_from_args():
    risk, category, summary = _dynamic_risk(
        {"argv": ["pip", "install", "requests"], "cwd": "pkg"})
    assert (risk, category) == ("sensitive", "install")
    assert "cwd pkg" in summary


def test_m4_pip_argv_is_wheels_only(tmp_path, monkeypatch):
    files = FileManager(tmp_path / "files")
    pid = files.create_project("m4")["id"]
    tools = ExecutionTools(files)
    import nova.approval_binding as binding
    monkeypatch.setattr(
        binding, "approved_operation_args",
        lambda name: {"project_id": pid,
                      "argv": ["pip", "install", "requests"],
                      "cwd": None})
    captured = {}

    def fake_apply_policy(policy, argv, root, cwd, env, network=False,
                          proxy_url=None):
        captured["argv"] = list(argv)
        return SimpleNamespace(argv=argv, cwd=cwd, env=env, tier="gate",
                               egress_mode="approved", disclosure="gate")

    def fake_run_capped(argv, cwd, env, timeout):
        sink = {"data": b"", "total": 0}
        return SimpleNamespace(returncode=0), sink, dict(sink), False

    monkeypatch.setattr(exec_module, "apply_policy", fake_apply_policy)
    monkeypatch.setattr(exec_module, "_run_capped", fake_run_capped)
    out = tools.run_command(pid, ["pip", "install", "requests"])
    assert out["exit_code"] == 0
    assert "--only-binary=:all:" in captured["argv"]
    # The flag precedes the specs; specs are unchanged.
    assert captured["argv"][-1] == "requests"
    assert captured["argv"].index("--only-binary=:all:") < \
        captured["argv"].index("requests")


def test_m4_approval_bound_to_cwd_too(tmp_path, monkeypatch):
    files = FileManager(tmp_path / "files")
    pid = files.create_project("m4cwd")["id"]
    tools = ExecutionTools(files)
    import nova.approval_binding as binding
    monkeypatch.setattr(
        binding, "approved_operation_args",
        lambda name: {"project_id": pid,
                      "argv": ["curl", "-s", "https://example.com/"],
                      "cwd": "approved-dir"})
    with pytest.raises(Exception, match="per-action approval"):
        tools.run_command(pid, ["curl", "-s", "https://example.com/"],
                          cwd="other-dir")


# -- M5: approver sees exact parameters ---------------------------------------

def test_m5_long_args_shown_in_full_redacted():
    long_value = "x" * 5000
    op = {"args_json": json.dumps(
        {"path": "a.py", "content": long_value,
         "nested": {"api_key": "sekrit"}})}
    redacted = _redact_op(op)
    assert long_value in redacted["args_json"]
    assert "sekrit" not in redacted["args_json"]
    assert redacted["args_json_truncated"] is False
    assert redacted["args_json_length"] == len(redacted["args_json"])


def test_m5_long_outcome_shown_in_full():
    op = {"outcome": json.dumps({"result": "y" * 3000,
                                  "token": "sekrit"})}
    redacted = _redact_op(op)
    assert "y" * 3000 in redacted["outcome"]
    assert "sekrit" not in redacted["outcome"]
    assert redacted["outcome_truncated"] is False
    assert redacted["outcome_length"] == len(redacted["outcome"])


def test_m5_unparseable_secret_text_flagged_not_shown():
    op = {"args_json": "not json, password=hunter2 " + "z" * 2000}
    redacted = _redact_op(op)
    assert "hunter2" not in redacted["args_json"]
    assert redacted["args_json_truncated"] is True


def test_m5_unparseable_plain_text_shown_in_full():
    raw = "plain text " + "z" * 2000
    redacted = _redact_op({"args_json": raw})
    assert redacted["args_json"] == raw
    assert redacted["args_json_truncated"] is False
    assert redacted["args_json_length"] == len(raw)


def test_m5_dict_args_redacted_with_metadata():
    redacted = _redact_op({"args_json": {"content": "x" * 2000,
                                         "secret": "sekrit"}})
    assert redacted["args_json"]["content"] == "x" * 2000
    assert redacted["args_json"]["secret"] == "[redacted]"
    assert redacted["args_json_truncated"] is False
    assert redacted["args_json_length"] > 2000


def test_m5_frontend_expands_full_args():
    html = (dashboard_module.Path(dashboard_module.__file__).parent
            / "static" / "index.html").read_text(encoding="utf-8")
    assert "function approvalTextBlock(op, field, label)" in html
    assert "expand to review exact" in html
    assert 'approvalTextBlock(op, "args_json", "Arguments")' in html
    assert "innerHTML" not in html


def test_m5_dev_approvals_show_full_redacted_args(seeded):
    import datetime as dt
    with _client() as c:
        assert c.get("/api/settings").status_code == 200  # auto-session
        core = dashboard_module._STATE.core
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        core.db.execute(
            "INSERT INTO operations(id, intent_id, tool_name, args_json, "
            "idempotency_key, state, risk_class, created_at, updated_at) "
            "VALUES('op-dev','i-dev','note_write',?,'k-dev',"
            "'awaiting_approval','sensitive',?,?)",
            (json.dumps({"api_key": "sekrit", "title": "t" * 25000}),
             now, now))
        ops = c.get("/api/dev/approvals").json()["operations"]
        assert "sekrit" not in ops[0]["args_json"]
        assert "t" * 25000 in ops[0]["args_json"]
        assert ops[0]["args_json_truncated"] is False
        assert ops[0]["args_json_length"] == len(ops[0]["args_json"])
