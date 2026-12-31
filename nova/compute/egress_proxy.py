"""A2 egress allowlist proxy (HTTP CONNECT + plain HTTP forwarding).

Default-deny: only exact or *.suffix allowlisted hosts are tunnelled.
Resolved private/loopback/link-local addresses are refused even for
allowlisted names (DNS-rebinding guard; resolution is re-checked at
connect time, though a TOCTOU window remains and is documented).

Honest scope: this enforces egress for proxy-aware tools when the
sandbox shares the host network namespace ("proxy-cooperative").
Raw sockets in that mode bypass it. The hard guarantee is the
sandbox default: no network namespace access at all
("netns-blocked") for every non-network operation.
"""
from __future__ import annotations

import ipaddress
import select
import socket
import socketserver
import threading
from urllib.parse import urlparse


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
            if method == "CONNECT":
                host, _, port_s = target.rpartition(":")
                port = int(port_s) if port_s.isdigit() else 443
            else:
                parsed = urlparse(target)
                host = parsed.hostname or ""
                port = parsed.port or 80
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
                upstream.sendall(data)
            self._tunnel(upstream)
        except (OSError, ValueError):
            return

    def _deny(self, proxy, host, reason):
        proxy._log(host, 0, False, reason)
        try:
            self.request.sendall(
                b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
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
    """Loopback allowlist proxy; start()/stop(), decision log kept."""

    def __init__(self, allowlist):
        self.allowlist = tuple(h.lower() for h in allowlist)
        self.decisions: list = []
        self._lock = threading.Lock()
        self._server = None
        self._thread = None

    def _log(self, host, port, allowed, reason):
        with self._lock:
            self.decisions.append({"host": host, "port": port,
                                   "allowed": allowed,
                                   "reason": reason})
            del self.decisions[:-1000]

    @property
    def url(self) -> str:
        port = self._server.server_address[1]
        return f"http://127.0.0.1:{port}"

    def start(self) -> str:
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
            self._server.shutdown()
            self._server.server_close()
            self._server = None
