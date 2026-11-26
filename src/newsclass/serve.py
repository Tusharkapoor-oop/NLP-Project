"""Dual-stack local HTTP server launcher for the News Topic Classification API.

Binds both IPv4 (``127.0.0.1``) and IPv6 (``::1``) when started with
``--host localhost`` so Windows callers (where ``localhost`` resolves to
``::1`` first) and explicit IPv4/IPv6 probes both connect without timing out.
"""

from __future__ import annotations

import argparse
import errno
import os
import socket
import sys

import uvicorn


def _target_endpoints(host: str, port: int) -> list[tuple[socket.AddressFamily, str, bool]]:
    """Expand logical host aliases into explicit socket families and addresses."""
    lowered = host.strip().lower()
    if lowered in {"localhost", "loopback"}:
        return [
            (socket.AF_INET, "127.0.0.1", False),
            (socket.AF_INET6, "::1", True),
        ]
    if lowered == "0.0.0.0":
        return [
            (socket.AF_INET, "0.0.0.0", False),
            (socket.AF_INET6, "::", True),
        ]
    if ":" in host:
        return [(socket.AF_INET6, host, False)]
    try:
        socket.inet_aton(host)
    except OSError:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        seen: set[tuple[socket.AddressFamily, str]] = set()
        targets: list[tuple[socket.AddressFamily, str, bool]] = []
        for family, _kind, _proto, _canon, sockaddr in infos:
            addr = sockaddr[0]
            key = (family, addr)
            if key not in seen and family in (socket.AF_INET, socket.AF_INET6):
                seen.add(key)
                targets.append((family, addr, len(targets) > 0))
        return targets or [(socket.AF_INET, host, False)]
    return [(socket.AF_INET, host, False)]


def bind_sockets(host: str, port: int, *, backlog: int = 2048) -> list[socket.socket]:
    """Bind listening TCP sockets for all resolved target addresses."""
    sockets: list[socket.socket] = []
    try:
        for family, addr, optional_v6 in _target_endpoints(host, port):
            try:
                sock = socket.socket(family, socket.SOCK_STREAM)
            except OSError:
                if optional_v6:
                    continue
                raise

            try:
                # On Windows, SO_REUSEADDR permits two servers to bind the same port;
                # SO_EXCLUSIVEADDRUSE catches port conflicts loudly at launch.
                if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                elif os.name != "nt":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

                if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
                    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)

                sock.bind((addr, port))
                sock.listen(backlog)
                sock.setblocking(False)
                sockets.append(sock)
            except OSError as exc:
                sock.close()
                af_unsupported = {errno.EAFNOSUPPORT, getattr(errno, "WSAEAFNOSUPPORT", 10047)}
                if optional_v6 and exc.errno in af_unsupported:
                    continue
                raise
    except Exception:
        for sock in sockets:
            sock.close()
        raise
    return sockets


def serve(host: str = "localhost", port: int = 8000, *, log_level: str = "info") -> int:
    """Bind sockets with clear port-conflict reporting and run Uvicorn."""
    try:
        sockets = bind_sockets(host, port)
    except OSError as exc:
        print(
            f"Error: cannot bind http://{host}:{port} ({exc}). "
            "Stop the process already using this port or pass --port.",
            file=sys.stderr,
        )
        return 1

    try:
        config = uvicorn.Config(
            "newsclass.app:app",
            host=host,
            port=port,
            log_level=log_level,
        )
        server = uvicorn.Server(config)
        server.run(sockets=sockets)
    finally:
        for sock in sockets:
            sock.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the News Topic Classification API.")
    parser.add_argument("--host", default="localhost", help="Bind host (default: localhost)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level")
    args = parser.parse_args(argv)
    return serve(host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    raise SystemExit(main())
