"""The client's side of the tool server: a client's server entry runs this file in front of
the server command, ``python -I bridge.py <myrmidon> serve …``.

When the launcher has started the session's server outside the client, it hands the client
a connection to that server's socket (``MYRMIDON_SERVER_FD``, made before the client was
confined) and names the socket in ``MYRMIDON_SOCKET``, and the bridge joins this process's
stdin and stdout to it byte for byte, ending when the connection ends. The client then
holds no harness code: this file imports only the standard library, so a confined client
reads nothing of the harness but it. With no socket named (a client started without the
launcher), or for a command that is not the server (a view the client's plugin runs,
``<myrmidon> status``), the bridge becomes the command it names, as the entry would.
"""

from __future__ import annotations

import contextlib
import os
import socket
import sys
import threading

ENV = "MYRMIDON_SOCKET"
#: the descriptor of the connection to that socket the launcher made before confinement
HELD_ENV = "MYRMIDON_SERVER_FD"
CHUNK = 65536


def _forward(read_fd: int, conn: socket.socket) -> None:
    """Copy stdin into the socket; at its end, close the socket's sending half, so the
    server reads the end of the session."""
    with contextlib.suppress(OSError):
        while data := os.read(read_fd, CHUNK):
            conn.sendall(data)
    with contextlib.suppress(OSError):
        conn.shutdown(socket.SHUT_WR)


def join(path: str = "", read_fd: int = 0, write_fd: int = 1, held: int = -1) -> int:
    """Join the two descriptors to the server until the server closes it: by the connection
    ``held`` the launcher made before the client was confined (a confined process makes no
    Unix-domain socket), else by connecting to ``path``."""
    try:
        if held >= 0:
            conn = socket.socket(fileno=held)
        else:
            conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.connect(path)
    except OSError as exc:
        sys.stderr.write(f"myrmidon bridge: the session's tool server ({path or held}) does "
                         f"not answer ({exc.strerror}); restart the session with `myrmidon`\n")
        return 1
    threading.Thread(target=_forward, args=(read_fd, conn), daemon=True).start()
    while data := conn.recv(CHUNK):
        view = memoryview(data)
        while view:
            view = view[os.write(write_fd, view):]
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        sys.stderr.write("usage: bridge.py <server command …>\n")
        return 2
    held = os.environ.get("MYRMIDON_PERSON_FD", "")
    if held.isdigit() and int(held) > 2:  # the person's secret is the extension's alone
        with contextlib.suppress(OSError):
            os.close(int(held))
    path, connected = os.environ.get(ENV, ""), os.environ.get(HELD_ENV, "")
    if connected.isdigit() and "serve" in argv:
        return join(path, held=int(connected))
    if path and "serve" in argv:
        return join(path)
    if "serve" in argv:
        sys.stderr.write("myrmidon bridge: no session socket; the server runs as this "
                         "client's child, unconfined\n")
    os.execv(argv[0], argv)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
