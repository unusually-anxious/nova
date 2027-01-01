"""A1 sandbox + A2 egress adversarial tests.

Sandbox tests skip honestly when bubblewrap namespaces are
unavailable on the host (e.g. Termux/Windows/CI without userns);
policy=on fail-closed and gate-only labelling are tested everywhere
via monkeypatching availability.
"""
import os
import socket
import sys

import pytest

from nova.compute import sandbox as sb
from nova.compute.agent import Agent
from nova.compute.client import AgentClient
from nova.compute.egress_proxy import EgressProxy, host_allowed

requires_sandbox = pytest.mark.skipif(
    not sb.sandbox_available(),
    reason="bubblewrap namespaces unavailable on this host")


def _agent(tmp_path, **kw):
    (tmp_path / "ws").mkdir(parents=True, exist_ok=True)
    return Agent(tmp_path / "ws", token="t", **kw)


def _exec(agent, argv, **params):
    params.setdefault("argv", argv)
    client = AgentClient(agent, "t")
    return {"result": client.call("proc.exec", params)}


# -- A1: filesystem + network isolation -----------------------------

@requires_sandbox
def test_sandbox_blocks_write_outside_workspace(tmp_path):
    outside = tmp_path / "outside.txt"
    agent = _agent(tmp_path, sandbox_policy="on")
    script = tmp_path / "ws" / "probe.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "import pathlib\n"
        f"pathlib.Path({str(outside)!r}).write_text('pwned')\n")
    result = _exec(agent, ["python3", "probe.py"])
    assert not outside.exists()
    assert result["result"]["sandbox"]["tier"] == "sandbox"


@requires_sandbox
def test_sandbox_workspace_write_and_read_work(tmp_path):
    agent = _agent(tmp_path, sandbox_policy="on")
    ws = tmp_path / "ws"
    (ws / "probe.py").write_text(
        "open('out.txt','w').write('inside')\nprint('done')\n")
    result = _exec(agent, ["python3", "probe.py"])
    assert result["result"]["exit_code"] == 0
    assert (ws / "out.txt").read_text() == "inside"
    assert result["result"]["sandbox"]["egress_mode"] == "netns-blocked"


@requires_sandbox
def test_sandbox_blocks_network_and_home(tmp_path):
    agent = _agent(tmp_path, sandbox_policy="on")
    ws = tmp_path / "ws"
    (ws / "probe.py").write_text(
        "import os, socket\n"
        "print('home', os.path.exists('/home'))\n"
        "s = socket.socket(); s.settimeout(2)\n"
        "try:\n s.connect(('1.1.1.1', 53)); print('net open')\n"
        "except OSError: print('net blocked')\n")
    result = _exec(agent, ["python3", "probe.py"])
    out = result["result"]["stdout"]
    assert "net blocked" in out
    assert "home False" in out


@requires_sandbox
def test_sandbox_system_dirs_readonly(tmp_path):
    agent = _agent(tmp_path, sandbox_policy="on")
    ws = tmp_path / "ws"
    (ws / "probe.py").write_text(
        "try:\n open('/etc/nova-pwn','w').write('x'); print('wrote')\n"
        "except OSError: print('readonly')\n")
    result = _exec(agent, ["python3", "probe.py"])
    assert "readonly" in result["result"]["stdout"]


def test_policy_on_fails_closed_without_bubblewrap(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "sandbox_available", lambda: False)
    import nova.compute.agent as agent_mod
    monkeypatch.setattr(agent_mod, "sandbox_available", lambda: False)
    with pytest.raises(RuntimeError, match="no silent downgrade"):
        sb.apply_policy("on", ["true"], tmp_path, tmp_path, {})


def test_policy_auto_labels_gate_only(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "sandbox_available", lambda: False)
    wrapped = sb.apply_policy("auto", ["true"], tmp_path, tmp_path, {})
    assert wrapped.tier == "gate-only"
    assert "NOT a sandbox" in wrapped.disclosure
    assert wrapped.egress_mode == "unrestricted-gate"


def test_policy_off_labels_gate_only(tmp_path):
    wrapped = sb.apply_policy("off", ["true"], tmp_path, tmp_path, {})
    assert wrapped.tier == "gate-only"


def test_capabilities_disclose_sandbox_state(tmp_path):
    agent = _agent(tmp_path, sandbox_policy="auto")
    caps = agent.capabilities_dict()
    assert caps["sandbox_policy"] == "auto"
    assert "sandbox_available" in caps
    assert "egress_enforcement" in caps


# -- A2: egress allowlist proxy --------------------------------------

def test_host_allowed_exact_and_suffix():
    allow = ("pypi.org", "*.pythonhosted.org")
    assert host_allowed("pypi.org", allow)
    assert host_allowed("files.pythonhosted.org", allow)
    assert host_allowed("pythonhosted.org", allow)
    assert not host_allowed("evilpypi.org", allow)
    assert not host_allowed("pypi.org.evil.com", allow)
    assert not host_allowed("", allow)
    assert not host_allowed("example.com", ())


def _proxy_request(url, request, proxy=None):
    # M6: proxy URL now embeds a per-instance credential and the
    # proxy requires Proxy-Authorization; old tests asserted the
    # unauthenticated behaviour, so send the credential here.
    from urllib.parse import urlparse
    parsed = urlparse(url)
    if proxy is not None and b"Proxy-Authorization" not in request:
        head, sep, rest = request.partition(b"\r\n\r\n")
        request = (head + b"\r\nProxy-Authorization: "
                   + proxy.proxy_authorization.encode() + sep + rest)
    with socket.create_connection(
            (parsed.hostname, parsed.port), timeout=5) as s:
        s.sendall(request)
        return s.recv(4096)


def test_proxy_denies_non_allowlisted():
    proxy = EgressProxy(("pypi.org",))
    url = proxy.start()
    try:
        resp = _proxy_request(
            url, b"CONNECT evil.example.com:443 HTTP/1.1\r\n\r\n", proxy)
        assert b"403" in resp
        assert proxy.decisions[-1]["allowed"] is False
    finally:
        proxy.stop()


def test_proxy_denies_private_resolution():
    # allowlisted name that resolves to loopback must still be denied
    proxy = EgressProxy(("localhost",))
    url = proxy.start()
    try:
        resp = _proxy_request(
            url, b"CONNECT localhost:443 HTTP/1.1\r\n\r\n", proxy)
        assert b"403" in resp
        assert "non-public" in proxy.decisions[-1]["reason"]
    finally:
        proxy.stop()


def test_agent_egress_default_deny_unchanged(tmp_path):
    agent = _agent(tmp_path, egress_allowlist=("pypi.org",))
    assert agent.egress_allowed("pypi.org")
    assert not agent.egress_allowed("evil.com")
