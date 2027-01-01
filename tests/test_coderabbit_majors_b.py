"""Regression tests for CodeRabbit-style Majors M2, M3, M6.

M2 sandbox parent-dir bind, M3 webhook SSRF rebinding/proxy-env/
unbounded buffering, M6 egress proxy auth/port/method/lifecycle.
No test needs external network: webhook transport/resolver are
mocked; proxy upstream is a loopback capture server via a patched
address lookup.
"""
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from nova import extensions as ext
from nova.compute import sandbox as sb
from nova.compute.egress_proxy import EgressProxy
from nova.core.tools import ToolError

requires_sandbox = pytest.mark.skipif(
    not sb.sandbox_available(),
    reason="bubblewrap namespaces unavailable on this host")


# -- M2: sandbox binds ------------------------------------------------

def _tool(tmp_path, rel="bin/tool"):
    tool = tmp_path / rel
    tool.parent.mkdir(parents=True, exist_ok=True)
    tool.write_text("#!/bin/sh\necho ran\n")
    tool.chmod(0o755)
    (tool.parent / "secret.txt").write_text("sibling-secret")
    return tool


def test_m2_program_outside_workspace_binds_single_file_only(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = _tool(tmp_path / "home")
    program, binds, _ = sb._map_program(str(tool), ws)
    assert program == str(tool)
    assert binds == [(str(tool.resolve()), str(tool))]
    assert str(tool.parent) not in [src for src, _ in binds]


def test_m2_home_program_does_not_bind_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    tool = _tool(home, rel="tool")  # ~/tool: parent IS $HOME
    monkeypatch.setattr(Path, "home",
                        classmethod(lambda cls: home))
    ws = tmp_path / "ws"
    ws.mkdir()
    _, binds, _ = sb._map_program(str(tool), ws)
    assert binds == [(str(tool.resolve()), str(tool))]
    assert str(home) not in [src for src, _ in binds]


def test_m2_venv_prefix_bind_refused_when_prefix_is_home(
        tmp_path, monkeypatch):
    home = tmp_path / "home"
    tool = _tool(home, rel="bin/python")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(sys, "prefix", str(home))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    ws = tmp_path / "ws"
    ws.mkdir()
    _, binds, notes = sb._map_program(str(tool), ws)
    assert binds == [(str(tool.resolve()), str(tool))]
    assert any("refused" in n for n in notes)


def test_m2_venv_prefix_bind_refused_for_data_dir_ancestor(
        tmp_path, monkeypatch):
    prefix = tmp_path / "prefix"
    tool = _tool(prefix, rel="bin/python")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    ws = tmp_path / "ws"
    ws.mkdir()
    _, binds, notes = sb._map_program(
        str(tool), ws, protected_paths=[prefix / "data"])
    assert binds == [(str(tool.resolve()), str(tool))]
    assert any("refused" in n for n in notes)


def test_m2_venv_prefix_still_bound_when_safe(tmp_path, monkeypatch):
    prefix = tmp_path / "venv"
    tool = _tool(prefix, rel="bin/python")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    ws = tmp_path / "ws"
    ws.mkdir()
    _, binds, _ = sb._map_program(str(tool), ws)
    assert binds == [(str(prefix), str(prefix))]


def test_m2_wrap_argv_discloses_extra_binds(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "bubblewrap_path", lambda: "/usr/bin/bwrap")
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = _tool(tmp_path / "home")
    wrapped = sb.wrap_argv([str(tool)], ws, ws, {})
    assert "extra read-only binds:" in wrapped.disclosure
    assert str(tool) in wrapped.disclosure
    argv = wrapped.argv
    bind_srcs = [argv[i + 1] for i, a in enumerate(argv)
                 if a == "--ro-bind"]
    assert str(tool.resolve()) in bind_srcs
    assert str(tool.parent) not in bind_srcs


@requires_sandbox
def test_m2_sandboxed_tool_cannot_read_sibling(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = _tool(tmp_path / "home")
    secret = tool.parent / "secret.txt"
    tool.write_text(
        "#!/bin/sh\necho ran\n"
        f"cat {secret} 2>/dev/null || echo secret-blocked\n")
    tool.chmod(0o755)
    wrapped = sb.wrap_argv([str(tool)], ws, ws, {})
    proc = subprocess.run(wrapped.argv, capture_output=True,
                          text=True, timeout=30)
    assert "ran" in proc.stdout
    assert "secret-blocked" in proc.stdout
    assert "sibling-secret" not in proc.stdout


def _fake_python_prefix(root: Path, version="3.12"):
    """Minimal non-system CPython layout for bind tests."""
    bindir = root / "bin"
    libdir = root / "lib"
    stdlib = libdir / f"python{version}"
    bindir.mkdir(parents=True)
    stdlib.mkdir(parents=True)
    interpreter = bindir / "python3"
    shutil.copy2(sys.executable, interpreter)
    interpreter.chmod(0o755)
    (libdir / f"libpython{version}.so.1.0").write_bytes(b"fake-libpython")
    (stdlib / "os.py").write_text("# simulated stdlib\n")
    (root / "sibling-secret.txt").write_text("should-not-bind-parent")
    return interpreter


def test_non_system_python_binds_runtime_prefix(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    prefix = tmp_path / "standalone-python"
    interpreter = _fake_python_prefix(prefix)
    program, binds, _ = sb._map_program(str(interpreter), ws)
    assert program == str(interpreter)
    bind_srcs = [src for src, _ in binds]
    bind_dsts = [dst for _, dst in binds]
    assert str(prefix) in bind_srcs or str(prefix.resolve()) in bind_srcs
    assert str(prefix) in bind_dsts or str(prefix.resolve()) in bind_dsts
    assert str(prefix.parent) not in bind_srcs
    assert str(tmp_path) not in bind_srcs


def test_non_system_python_runtime_refused_when_prefix_is_home(
        tmp_path, monkeypatch):
    home = tmp_path / "home"
    interpreter = _fake_python_prefix(home)
    (home / "lib").mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    ws = tmp_path / "ws"
    ws.mkdir()
    _, binds, notes = sb._map_program(str(interpreter), ws)
    bind_srcs = [src for src, _ in binds]
    assert str(home) not in bind_srcs
    assert str(home.resolve()) not in bind_srcs
    assert any("refused" in n or "fell back" in n for n in notes)
    # Fallback may bind lib/stdlib under home, never home itself.
    assert str(home / "lib") in bind_srcs or any(
        src.startswith(str(home / "lib")) for src in bind_srcs)


def test_non_system_python_runtime_refused_for_workspace_ancestor(
        tmp_path):
    prefix = tmp_path / "pyroot"
    interpreter = _fake_python_prefix(prefix)
    ws = prefix / "ws"
    ws.mkdir()
    _, binds, notes = sb._map_program(str(interpreter), ws)
    bind_srcs = [src for src, _ in binds]
    assert str(prefix) not in bind_srcs
    assert str(prefix.resolve()) not in bind_srcs
    assert any("refused" in n for n in notes)
    assert str(prefix / "lib") in bind_srcs or str(
        (prefix / "lib").resolve()) in bind_srcs


def test_venv_binds_non_system_base_runtime(tmp_path, monkeypatch):
    base = tmp_path / "base-python"
    _fake_python_prefix(base)
    venv = tmp_path / "venv"
    venv_bin = venv / "bin"
    venv_bin.mkdir(parents=True)
    venv_python = venv_bin / "python"
    venv_python.write_text("#!/bin/sh\necho venv-python\n")
    venv_python.chmod(0o755)
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", str(base))
    ws = tmp_path / "ws"
    ws.mkdir()
    _, binds, _ = sb._map_program(str(venv_python), ws)
    bind_srcs = [src for src, _ in binds]
    assert str(venv) in bind_srcs
    assert str(base) in bind_srcs or str(base.resolve()) in bind_srcs
    assert str(tmp_path) not in bind_srcs


@requires_sandbox
def test_running_python_starts_inside_sandbox(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hi.py").write_text("print('sandbox-python-ok')\n")
    wrapped = sb.wrap_argv([sys.executable, "hi.py"], ws, ws, {})
    proc = subprocess.run(wrapped.argv, capture_output=True,
                          text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "sandbox-python-ok" in proc.stdout
    home = str(Path.home().resolve())
    bind_srcs = [wrapped.argv[i + 1] for i, a in enumerate(wrapped.argv)
                 if a == "--ro-bind"]
    assert home not in bind_srcs


# -- M3: webhook pinning / trust_env / streaming cap ------------------

def _mock_transport(handler):
    return httpx.MockTransport(handler)


def test_m3_pinned_ip_host_and_sni():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["host"] = request.headers.get("host")
        seen["sni"] = request.extensions.get("sni_hostname")
        return httpx.Response(200, json={"ok": True})

    out = ext._post_webhook(
        "https://hooks.example.com:8443/path?q=1", {"a": 1},
        transport=_mock_transport(handler),
        resolver=lambda host, port: ["93.184.216.34"])
    assert out["status"] == 200
    assert seen["url"] == "https://93.184.216.34:8443/path?q=1"
    assert seen["host"] == "hooks.example.com:8443"
    assert seen["sni"] == "hooks.example.com"


def test_m3_resolver_called_once_with_real_host_and_port():
    calls = []

    def resolver(host, port):
        calls.append((host, port))
        return ["93.184.216.34"]

    ext._post_webhook(
        "https://hooks.example.com/hook", {},
        transport=_mock_transport(lambda r: httpx.Response(204)),
        resolver=resolver)
    assert calls == [("hooks.example.com", 443)]


def test_m3_private_resolution_refused_before_connect(monkeypatch):
    def fake_getaddrinfo(host, port, proto=0):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 ("93.184.216.34", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 ("127.0.0.1", port))]
    monkeypatch.setattr(ext.socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(ToolError, match="private/local"):
        ext._resolve_public("hooks.example.com", 443)


def test_m3_resolve_public_dedupes_and_validates():
    infos = [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
              ("93.184.216.34", 443))] * 2
    orig = ext.socket.getaddrinfo
    ext.socket.getaddrinfo = lambda h, p, proto=0: infos
    try:
        assert ext._resolve_public("h.example", 443) == ["93.184.216.34"]
    finally:
        ext.socket.getaddrinfo = orig
    with pytest.raises(ToolError):
        ext._resolve_public("127.0.0.1", 443)
    assert ext._resolve_public("93.184.216.34", 443) == ["93.184.216.34"]


def test_m3_trust_env_disabled(monkeypatch):
    captured = {}
    real_client = httpx.Client

    def recording_client(*args, **kwargs):
        captured.update(kwargs)
        return real_client(*args, **kwargs)
    monkeypatch.setattr(httpx, "Client", recording_client)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    ext._post_webhook(
        "https://hooks.example.com/hook", {},
        transport=_mock_transport(lambda r: httpx.Response(200)),
        resolver=lambda h, p: ["93.184.216.34"])
    assert captured["trust_env"] is False
    assert captured["follow_redirects"] is False


class _CountingStream(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.yielded = 0

    def __iter__(self):
        for chunk in self.chunks:
            self.yielded += 1
            yield chunk


def test_m3_response_streamed_under_hard_cap():
    stream = _CountingStream([b"x" * 8192] * 100)  # 800 KiB total
    out = ext._post_webhook(
        "https://hooks.example.com/hook", {},
        transport=_mock_transport(
            lambda r: httpx.Response(200, stream=stream)),
        resolver=lambda h, p: ["93.184.216.34"])
    assert len(out["body"].encode()) == ext.WEBHOOK_MAX_RESPONSE
    assert out["truncated"] is True
    assert stream.yielded < 100  # stopped early, not fully buffered


def test_m3_connect_fallback_to_next_validated_ip():
    attempts = []

    def handler(request):
        attempts.append(request.url.host)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, text="ok")

    out = ext._post_webhook(
        "https://hooks.example.com/hook", {},
        transport=_mock_transport(handler),
        resolver=lambda h, p: ["93.184.216.34", "93.184.216.35"])
    assert out["body"] == "ok"
    assert attempts == ["93.184.216.34", "93.184.216.35"]


def test_m3_redirect_not_followed_and_bad_urls_refused():
    out = ext._post_webhook(
        "https://hooks.example.com/hook", {},
        transport=_mock_transport(lambda r: httpx.Response(
            302, headers={"Location": "https://127.0.0.1/admin"})),
        resolver=lambda h, p: ["93.184.216.34"])
    assert out["status"] == 302
    for bad in ("http://hooks.example.com/hook",
                "https://user:pass@hooks.example.com/hook",
                "https://127.0.0.1/hook",
                "https://localhost/hook"):
        with pytest.raises(ToolError):
            ext._post_webhook(
                bad, {},
                transport=_mock_transport(
                    lambda r: httpx.Response(200)),
                resolver=lambda h, p: ["93.184.216.34"])


# -- M6: egress proxy auth / port / method / lifecycle ----------------

def _request(proxy, raw, auth=True):
    if auth and b"Proxy-Authorization" not in raw:
        head, sep, rest = raw.partition(b"\r\n\r\n")
        raw = (head + b"\r\nProxy-Authorization: "
               + proxy.proxy_authorization.encode() + sep + rest)
    parsed = urlparse(proxy.url)
    with socket.create_connection(
            (parsed.hostname, parsed.port), timeout=5) as s:
        s.sendall(raw)
        chunks = []
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\r\n\r\n" in b"".join(chunks):
                break
        return b"".join(chunks)


def test_m6_unauthenticated_and_wrong_auth_refused():
    with EgressProxy(("pypi.org",)) as proxy:
        resp = _request(proxy, b"CONNECT pypi.org:443 HTTP/1.1\r\n\r\n",
                        auth=False)
        assert b"407" in resp
        assert b"Proxy-Authenticate" in resp
        resp = _request(
            proxy,
            b"CONNECT pypi.org:443 HTTP/1.1\r\n"
            b"Proxy-Authorization: Basic d3Jvbmc=\r\n\r\n", auth=False)
        assert b"407" in resp
        assert all(not d["allowed"] for d in proxy.decisions)


def test_m6_connect_only_443_and_plain_only_80_get_head():
    with EgressProxy(("pypi.org",)) as proxy:
        resp = _request(proxy, b"CONNECT pypi.org:22 HTTP/1.1\r\n\r\n")
        assert b"403" in resp
        assert "CONNECT only" in proxy.decisions[-1]["reason"]
        resp = _request(
            proxy, b"POST http://pypi.org/upload HTTP/1.1\r\n"
                   b"Host: pypi.org\r\nContent-Length: 0\r\n\r\n")
        assert b"403" in resp
        assert "not forwarded" in proxy.decisions[-1]["reason"]
        resp = _request(
            proxy, b"GET http://pypi.org:8080/ HTTP/1.1\r\n"
                   b"Host: pypi.org\r\n\r\n")
        assert b"403" in resp
        assert "plain HTTP only" in proxy.decisions[-1]["reason"]
        resp = _request(
            proxy, b"DELETE http://pypi.org/x HTTP/1.1\r\n"
                   b"Host: pypi.org\r\n\r\n")
        assert b"403" in resp


def test_m6_url_embeds_unique_random_credential():
    a, b = EgressProxy(("pypi.org",)), EgressProxy(("pypi.org",))
    assert a.auth_token != b.auth_token
    with a:
        assert a.auth_token in a.url
        assert urlparse(a.url).username == "nova"


def _capture_upstream(monkeypatch, response=b"HTTP/1.1 200 OK\r\n"
                                             b"Content-Length: 2\r\n\r\nok"):
    """Loopback upstream; patched lookup keeps tests network-free."""
    import nova.compute.egress_proxy as ep
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    captured = {}

    def serve():
        conn, _ = server.accept()
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
            captured["request"] = data
            conn.sendall(response)
        server.close()

    threading.Thread(target=serve, daemon=True).start()
    monkeypatch.setattr(
        ep, "_public_address",
        lambda host, p: (socket.AF_INET, socket.SOCK_STREAM, 6, "",
                         ("127.0.0.1", port)))
    return captured


def test_m6_plain_get_forwarded_without_proxy_credential(monkeypatch):
    captured = _capture_upstream(monkeypatch)
    with EgressProxy(("pypi.org",)) as proxy:
        resp = _request(
            proxy, b"GET http://pypi.org/simple/?x=1 HTTP/1.1\r\n"
                   b"Host: pypi.org\r\n\r\n")
        assert b"200" in resp
    request = captured["request"]
    assert request.startswith(b"GET /simple/?x=1 HTTP/1.1")
    assert b"Proxy-Authorization" not in request
    assert proxy.auth_token.encode() not in request


def test_m6_connect_443_tunnelled_when_authed_and_allowlisted(
        monkeypatch):
    captured = _capture_upstream(monkeypatch, response=b"hello")
    with EgressProxy(("pypi.org",)) as proxy:
        parsed = urlparse(proxy.url)
        with socket.create_connection(
                (parsed.hostname, parsed.port), timeout=5) as s:
            s.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\n"
                      b"Proxy-Authorization: "
                      + proxy.proxy_authorization.encode() + b"\r\n\r\n")
            assert b"200" in s.recv(4096)
            s.sendall(b"ping\r\n\r\n")
            assert s.recv(4096) == b"hello"
    assert proxy.decisions[-1]["allowed"] is True


def test_m6_context_manager_stops_proxy():
    proxy = EgressProxy(("pypi.org",))
    with proxy:
        parsed = urlparse(proxy.url)
    with pytest.raises(OSError):
        socket.create_connection((parsed.hostname, parsed.port),
                                 timeout=2)


def test_m6_agent_proxy_is_per_command(tmp_path, monkeypatch):
    import nova.compute.agent as agent_mod
    from nova.compute.agent import Agent
    from nova.compute.client import AgentClient
    from nova.compute.sandbox import gate_only_result

    instances = []

    class FakeProxy:
        def __init__(self, allowlist):
            self.allowlist = allowlist
            self.started = self.stopped = False
            instances.append(self)

        def start(self):
            self.started = True
            return "http://nova:secret@127.0.0.1:9"

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(agent_mod, "EgressProxy", FakeProxy)
    seen_proxy_urls = []

    def fake_apply_policy(policy, argv, workspace, cwd, env,
                          network=False, proxy_url=None):
        seen_proxy_urls.append(proxy_url)
        return gate_only_result(["true"], cwd, env)
    monkeypatch.setattr(agent_mod, "apply_policy", fake_apply_policy)

    ws = tmp_path / "ws"
    ws.mkdir()
    agent = Agent(ws, token="t", egress_allowlist=("pypi.org",),
                  sandbox_policy="off")
    assert not hasattr(agent, "_egress_proxy")  # no persistent proxy
    client = AgentClient(agent, "t")
    for _ in range(2):
        result = client.call(
            "proc.exec", {"argv": ["curl", "https://pypi.org/"]})
        assert result["exit_code"] == 0
    assert len(instances) == 2  # fresh proxy per command
    assert all(p.started and p.stopped for p in instances)
    assert seen_proxy_urls == ["http://nova:secret@127.0.0.1:9"] * 2
