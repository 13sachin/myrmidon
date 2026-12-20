"""Own one confined process tree, including descendants which detach from its session."""

import ctypes
import os
import select
import signal
import sys
from pathlib import Path


def main(control: int, argv: list[str]) -> int:
    # A dedicated Linux subreaper adopts only this assignment's orphans. EOF on
    # the control pipe also covers sudden death of the supervising process.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):  # PR_SET_CHILD_SUBREAPER
        return 1
    child = os.fork()
    if not child:
        os.close(control)
        os.execv(argv[0], argv)
    status = 1
    while not select.select([control], [], [], 0.02)[0]:
        pid, code = os.waitpid(child, os.WNOHANG)
        if pid:
            status = os.waitstatus_to_exitcode(code)
            break
    # Reparenting after each kill exposes the next generation, even after setsid().
    children = Path("/proc/thread-self/children")
    while pids := children.read_text().split():
        for pid in map(int, pids):
            os.kill(pid, signal.SIGKILL)
        for pid in map(int, pids):
            os.waitpid(pid, 0)
    return status


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2:]))
