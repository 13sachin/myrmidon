"""The session's server runs outside the client, on a Unix socket in a private runtime
directory, and serves there what it serves on stdio."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from mcp_types import LATEST_PROTOCOL_VERSION

from myrmidon.server.launch import LaunchError, session_socket

CALL = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize",
     "params": {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
     "params": {"name": "skill_lookup", "arguments": {}}},
]
SERVE = [sys.executable, "-m", "myrmidon.cli", "serve"]


def _answer(send, lines) -> dict:
    """The call's response, read before the session's input is closed."""
    send("".join(json.dumps(m) + "\n" for m in CALL).encode())
    for line in lines:
        message = json.loads(line)
        if message.get("id") == 2:
            return message
    raise AssertionError("the session ended before the call was answered")


@pytest.fixture
def runtime(monkeypatch):
    """A short private runtime directory: a socket address holds 107 bytes."""
    with tempfile.TemporaryDirectory(prefix="rt", dir="/tmp") as path:
        monkeypatch.setenv("XDG_RUNTIME_DIR", path)
        yield Path(path)


def test_a_tool_call_over_the_socket_returns_what_stdio_returns(cli_env, tmp_path, runtime):
    stdio = subprocess.Popen(SERVE, cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def send(data: bytes) -> None:
        stdio.stdin.write(data)
        stdio.stdin.flush()

    by_stdio = _answer(send, stdio.stdout)
    stdio.stdin.close()
    stdio.wait(30)
    path = session_socket("call")
    server = subprocess.Popen([*SERVE, "--socket", str(path)], cwd=tmp_path)
    deadline = time.monotonic() + 60
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(path))
        by_socket = _answer(conn.sendall, conn.makefile("rb"))
    server.wait(30)
    assert by_socket == by_stdio and by_socket["result"]["content"]


def test_the_server_stops_when_the_client_exits(cli_env, tmp_path, runtime):
    client = ("import sys; from pathlib import Path; from myrmidon.client_registry import get; "
              "from myrmidon.server.launch import start_server; "
              "print(start_server(Path(sys.argv[1]), get('pi'), 'exits'), flush=True)")
    out = subprocess.run([sys.executable, "-c", client, str(tmp_path)], capture_output=True,
                         text=True, timeout=120, check=True)
    path = Path(out.stdout.strip())
    deadline = time.monotonic() + 30
    while path.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not path.exists()


def test_a_socket_path_over_the_address_limit_is_refused_by_name(tmp_path, monkeypatch):
    long = tmp_path / ("d" * 110)
    long.mkdir()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(long))
    with pytest.raises(LaunchError) as refused:
        session_socket("s")
    assert str(long / "myrmidon" / "s" / "server.sock") in str(refused.value)


def test_the_runtime_directory_is_private(runtime):
    path = session_socket("private")
    assert path.parent.stat().st_mode & 0o777 == 0o700


def test_the_launchers_server_takes_the_options_the_projects_entry_names(tmp_path):
    from myrmidon.client_registry import get
    from myrmidon.server.install import init_project
    from myrmidon.server.launch import entry_server_args

    init_project(tmp_path, ("pi",), studies_root=str(tmp_path / "studies"))
    entry = tmp_path / ".pi" / "mcp.json"
    entry.write_text(entry.read_text().replace('"--delivery-unit"', '"--mock", "--delivery-unit"'))
    assert "--mock" in entry_server_args(tmp_path, get("pi"))


def test_a_loopback_session_is_served_to_the_connection_that_says_its_token(cli_env, tmp_path,
                                                                            runtime):
    port_file = runtime / "server.port"
    server = subprocess.Popen([*SERVE, "--port-file", str(port_file)], cwd=tmp_path,
                              stdin=subprocess.PIPE)
    server.stdin.write(b"the-token\n")
    server.stdin.close()
    deadline = time.monotonic() + 60
    while not port_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    port = int(port_file.read_text())
    with socket.create_connection(("127.0.0.1", port)) as stranger:
        stranger.sendall(b"a-guess\n")
        refused = stranger.recv(10)
    with socket.create_connection(("127.0.0.1", port)) as conn:
        conn.sendall(b"the-token\n")
        answer = _answer(conn.sendall, conn.makefile("rb"))
    server.wait(30)
    assert (refused, bool(answer["result"]["content"])) == (b"", True)
