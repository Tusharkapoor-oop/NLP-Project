"""Tests for dual-stack local serving and CLI launcher defaults."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

from newsclass.serve import _target_endpoints, bind_sockets, serve


def _free_dual_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_localhost_expands_to_ipv4_and_ipv6():
    targets = _target_endpoints("localhost", 8000)
    assert (socket.AF_INET, "127.0.0.1") in [(fam, addr) for fam, addr, _ in targets]
    assert (socket.AF_INET6, "::1") in [(fam, addr) for fam, addr, _ in targets]


def test_bind_sockets_handles_dual_stack_and_reports_port_conflict(capsys):
    port = _free_dual_port()
    sockets = bind_sockets("localhost", port)
    try:
        assert sockets
        assert serve(host="127.0.0.1", port=port) == 1
        err = capsys.readouterr().err
        assert "cannot bind" in err
    finally:
        for sock in sockets:
            sock.close()


def test_run_tests_preserves_flag_values(monkeypatch):
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import run_tests

    captured: list[list[str]] = []

    class FakeResult:
        returncode = 0

    def fake_run(cmd, cwd, env):
        captured.append(cmd)
        return FakeResult()

    monkeypatch.setattr(run_tests.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_tests.py", "-k", "api"])

    assert run_tests.main() == 0
    assert captured and captured[0][-2:] == ["-k", "api"]
