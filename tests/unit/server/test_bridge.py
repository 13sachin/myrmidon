"""The bridge joins a client's stdio to the session's server socket, and is otherwise the
command it names."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading

from myrmidon.server.install import bridge_path


def _bridge(argv: list[str], env: dict[str, str]) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-I", str(bridge_path()), *argv],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)


def test_the_bridge_copies_bytes_both_ways_and_ends_with_the_socket(tmp_path):
    path = tmp_path / "s.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(1)
    heard = []

    def server():
        conn, _ = listener.accept()
        with conn:
            heard.append(conn.recv(100))
            conn.sendall(b"from the server\n")

    thread = threading.Thread(target=server)
    thread.start()
    bridge = _bridge(["/bin/false", "serve"], {"MYRMIDON_SOCKET": str(path)})
    out, _ = bridge.communicate(b"from the client\n", timeout=20)
    thread.join(5)
    assert (heard, out, bridge.returncode) == ([b"from the client\n"], b"from the server\n", 0)


def test_a_command_other_than_the_server_runs_as_named(tmp_path):
    bridge = _bridge(["/bin/echo", "status"], {"MYRMIDON_SOCKET": str(tmp_path / "s.sock")})
    out, _ = bridge.communicate(timeout=20)
    assert out == b"status\n"


def test_the_server_command_without_a_socket_runs_as_named():
    bridge = _bridge(["/bin/echo", "serve"], {})
    out, _ = bridge.communicate(timeout=20)
    assert out == b"serve\n"


def test_the_bridge_closes_the_descriptor_that_carries_the_persons_secret():
    read, write = os.pipe()
    os.close(write)
    bridge = subprocess.run([sys.executable, "-I", str(bridge_path()), "/bin/ls", "/proc/self/fd"],
                            env={"MYRMIDON_PERSON_FD": str(read)}, pass_fds=(read,),
                            capture_output=True, text=True, timeout=20)
    os.close(read)
    assert str(read) not in bridge.stdout.split()


def test_the_bridge_says_the_sessions_token_before_the_clients_bytes():
    listener = socket.create_server(("127.0.0.1", 0))
    heard = []

    def server():
        conn, _ = listener.accept()
        with conn, conn.makefile("rb") as stream:
            heard.extend([stream.readline(), stream.readline()])
            conn.sendall(b"ok\n")

    thread = threading.Thread(target=server)
    thread.start()
    bridge = _bridge(["/bin/false", "serve"], {
        "MYRMIDON_SERVER_PORT": str(listener.getsockname()[1]),
        "MYRMIDON_SERVER_TOKEN": "the-token"})
    out, _ = bridge.communicate(b"from the client\n", timeout=20)
    thread.join(5)
    listener.close()
    assert (heard, out) == ([b"the-token\n", b"from the client\n"], b"ok\n")
