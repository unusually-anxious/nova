"""A2 egress allowlist proxy (HTTP CONNECT + plain HTTP forwarding).

Default-deny: only exact or *.suffix allowlisted hosts are tunnelled.
Resolved private/loopback/link-local addresses are refused even for
allowlisted names (DNS-rebinding guard; the validated address is the
one connected to).

M6 hardening: every proxy instance carries a random per-instance
credential; clients must present it as Proxy-Authorization (the
credential travels only in the proxy URL handed to the approved
child). CONNECT is tunnelled only to port 443, plain HTTP is
forwarded only to port 80 and only for GET/HEAD. Callers run one
proxy per command and stop it when the command ends, so no
unauthenticated, persistent loopback proxy is left for other local
processes to use.

Honest scope: this enforces egress for proxy-aware tools when the
sandbox shares the host network namespace ("proxy-cooperative").
Raw sockets in that mode bypass it. The hard guarantee is the
sandbox default: no network namespace access at all
("netns-blocked") for every non-network operation.
"""
from __future__ import annotations

import base64
import hmac
import ipaddress
import secrets
import select
import socket
import socketserver
import threading
from urllib.parse import quote, urlparse

_PROXY_USER = "nova"
_CONNECT_PORT = 443
_PLAIN_PORT = 80
_PLAIN_METHODS = ("GET", "HEAD")


def host_allowed(host: str, allowlist) -> bool:
    host = (host or "").strip().lower().split(":")[0].rstrip(".")
    if not host:
        return False
    for entry in allowlist:
        entry = entry.lower()
        if entry.startswith("*."):
            if host == entry[2:] or host.endswith(entry[1:]):
                return True
        elif host == entry:
            return True
    return False


def _public_address(host: str, port: int):
    infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local \
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            continue
        return info
    return None


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        proxy = self.server.proxy  # type: ignore[attr-defined]
        try:
            self.request.settimeout(10)
            data = b""
            while b"\r\n\r\n" not in data and len(data) < 65536:
                chunk = self.request.recv(4096)
                if not chunk:
                    return
                data += chunk
            head, _, rest = data.partition(b"\r\n\r\n")
            lines = head.decode("iso-8859-1", "replace").split("\r\n")
            parts = lines[0].split()
            if len(parts) < 2:
                return self._deny(proxy, "", "malformed request")
            method, target = parts[0].upper(), parts[1]
            headers = {}
            for line in lines[1:]:
                name, sep, value = line.partition(":")
                if sep:
                    headers[name.strip().lower()] = value.strip()
            # Auth first: no allowlist/DNS oracle for unauthenticated
            # local processes (M6).
            if not proxy._authorized(headers.get("proxy-authorization")):
                return self._deny(proxy, "", "proxy authentication "
                                  "required or failed", status=407)
            if method == "CONNECT":
                host, _, port_s = target.rpartition(":")
                host = host.strip("[]")
                port = int(port_s) if port_s.isdigit() else 443
                if port != _CONNECT_PORT:
                    return self._deny(
                        proxy, host,
                        f"CONNECT only allowed to port {_CONNECT_PORT}")
            elif method in _PLAIN_METHODS:
                parsed = urlparse(target)
                if parsed.scheme != "http" or not parsed.hostname:
                    return self._deny(proxy, parsed.hostname or "",
                                      "plain forwarding needs an "
                                      "absolute http URL")
                host = parsed.hostname
                port = parsed.port or _PLAIN_PORT
                if port != _PLAIN_PORT:
                    return self._deny(
                        proxy, host,
                        f"plain HTTP only allowed to port {_PLAIN_PORT}")
            else:
                return self._deny(
                    proxy, "",
                    f"method {method} not forwarded "
                    "(CONNECT/GET/HEAD only)")
            if not host_allowed(host, proxy.allowlist):
                return self._deny(proxy, host, "not in egress allowlist")
            info = _public_address(host, port)
            if info is None:
                return self._deny(proxy, host,
                                  "resolves only to non-public addresses")
            upstream = socket.socket(info[0], info[1], info[2])
            upstream.settimeout(10)
            upstream.connect(info[4])
            proxy._log(host, port, True, "allowed")
            if method == "CONNECT":
                self.request.sendall(
                    b"HTTP/1.1 200 Connection Established\r\n\r\n")
                if rest:
                    upstream.sendall(rest)
            else:
                upstream.sendall(self._forward_head(
                    method, parsed, lines[1:]) + b"\r\n\r\n" + rest)
            self._tunnel(upstream)
        except (OSError, ValueError):
            return

    @staticmethod
    def _forward_head(method, parsed, header_lines) -> bytes:
        """Origin-form request head with proxy headers stripped, so
        the proxy credential never leaks to the origin (M6)."""
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        kept = [line for line in header_lines
                if line.split(":", 1)[0].strip().lower()
                not in ("proxy-authorization", "proxy-connection")]
        return "\r\n".join(
            [f"{method} {path} HTTP/1.1"] + kept).encode("iso-8859-1")

    def _deny(self, proxy, host, reason, status=403):
        proxy._log(host, 0, False, reason)
        label = {403: "Forbidden",
                 407: "Proxy Authentication Required"}[status]
        extra = (b"Proxy-Authenticate: Basic realm=\"nova-egress\"\r\n"
                 if status == 407 else b"")
        try:
            self.request.sendall(
                f"HTTP/1.1 {status} {label}\r\n".encode()
                + extra + b"Content-Length: 0\r\n\r\n")
        except OSError:
            pass

    def _tunnel(self, upstream):
        sockets = [self.request, upstream]
        try:
            while True:
                readable, _, _ = select.select(sockets, [], [], 30)
                if not readable:
                    return
                for sock in readable:
                    chunk = sock.recv(65536)
                    if not chunk:
                        return
                    other = upstream if sock is self.request \
                        else self.request
                    other.sendall(chunk)
        except OSError:
            return
        finally:
            try:
                upstream.close()
            except OSError:
                pass


class EgressProxy:
    """Loopback allowlist proxy; start()/stop(), decision log kept.

    One instance per approved command (context manager supported);
    ``url`` embeds the per-instance random credential and is the
    only place it should be handed out (approved child env only).
    """

    def __init__(self, allowlist, auth_token=None):
        self.allowlist = tuple(h.lower() for h in allowlist)
        self.decisions: list = []
        self._lock = threading.Lock()
        self._server = None
        self._thread = None
        self.auth_token = auth_token or secrets.token_urlsafe(24)

    def _log(self, host, port, allowed, reason):
        with self._lock:
            self.decisions.append({"host": host, "port": port,
                                   "allowed": allowed,
                                   "reason": reason})
            del self.decisions[:-1000]

    @property
    def proxy_authorization(self) -> str:
        raw = f"{_PROXY_USER}:{self.auth_token}".encode()
        return "Basic " + base64.b64encode(raw).decode()

    def _authorized(self, header) -> bool:
        return bool(header) and hmac.compare_digest(
            header.strip(), self.proxy_authorization)

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("egress proxy not started")
        port = self._server.server_address[1]
        return (f"http://{_PROXY_USER}:{quote(self.auth_token, safe='')}"
                f"@127.0.0.1:{port}")

    def start(self) -> str:
        if self._server is not None:
            return self.url
        server = socketserver.ThreadingTCPServer(
            ("127.0.0.1", 0), _Handler)
        server.daemon_threads = True
        server.proxy = self  # type: ignore[attr-defined]
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever,
                                        daemon=True,
                                        name="nova-egress-proxy")
        self._thread.start()
        return self.url

    def stop(self):
        if self._server is not None:
            if self._thread is not None and self._thread.is_alive():
                self._server.shutdown()
            self._server.server_close()
            self._server = None
            self._thread = None

    def __enter__(self) -> "EgressProxy":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
