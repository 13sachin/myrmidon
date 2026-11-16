"""Confinement: a process, and every child it starts, held by the kernel to an allowlist.

    Allowlist(read, write, tcp, udp)
      ──► confine(allowlist)            between fork and exec, in the process to confine
            ├─ Landlock: every filesystem right handled; `read` roots read and execute,
            │    `write` roots read, write, create and remove; TCP connect only to the
            │    `tcp` ports and no TCP bind; no signal to, and no abstract socket of, a
            │    process outside the domain
            ├─ no new privileges
            └─ seccomp: no datagram socket of the internet families (unless `udp`), no
                 ptrace, no reading or writing another process's memory, no io_uring
      ──► exec the command: the policy is inherited by every child and never dropped

A kernel without what the policy needs is a refusal, ``SandboxUnavailable``
(``SANDBOX_UNAVAILABLE``), naming the missing feature: never a weaker sandbox.

    python -m myrmidon.execution.sandbox --policy <file.json> -- <command …>

confines itself to the allowlist the file holds and becomes the command. The file is
``Allowlist.to_json()``.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import json
import os
import platform
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

CODE = "SANDBOX_UNAVAILABLE"

#: the Landlock ABI the policy needs: TCP rules (4), device ioctls (5), the scoping of
#: signals and abstract sockets to the domain (6)
NEEDED_ABI = 6
#: what each ABI added, for a refusal that names the missing feature
FEATURES = {1: "Landlock filesystem rules", 2: "Landlock file reparenting",
            3: "Landlock truncation", 4: "Landlock TCP rules", 5: "Landlock device ioctls",
            6: "Landlock signal and abstract-socket scoping"}

# landlock(7)
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_VERSION = 1
_RULE_PATH_BENEATH, _RULE_NET_PORT = 1, 2
_EXECUTE, _WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _MAKE_DIR = 1 << 4, 1 << 7
_TRUNCATE, _IOCTL_DEV = 1 << 14, 1 << 15
_ALL_FS = (1 << 16) - 1
_READ = _EXECUTE | _READ_FILE | _READ_DIR
_FILE_RIGHTS = _EXECUTE | _WRITE_FILE | _READ_FILE | _TRUNCATE | _IOCTL_DEV
_BIND_TCP, _CONNECT_TCP = 1 << 0, 1 << 1
_SCOPE_ABSTRACT_UNIX, _SCOPE_SIGNAL = 1 << 0, 1 << 1

# seccomp(2)
_PR_SET_NO_NEW_PRIVS, _PR_SET_SECCOMP, _SECCOMP_MODE_FILTER = 38, 22, 2
_RET_ALLOW, _RET_EPERM = 0x7FFF0000, 0x00050000 | errno.EPERM
_LD_W_ABS, _JEQ_K, _JSET_K, _AND_K, _RET_K = 0x20, 0x15, 0x45, 0x54, 0x06
_AF_INET, _AF_INET6, _SOCK_DGRAM = 2, 10, 2
#: per machine: the audit architecture and the numbers of socket, ptrace,
#: process_vm_readv, process_vm_writev and io_uring_setup
_ARCH = {"x86_64": (0xC000003E, 41, 101, 310, 311, 425),
         "aarch64": (0xC00000B7, 198, 117, 270, 271, 425)}
_X32_BIT = 0x40000000


class SandboxUnavailable(RuntimeError):
    """The kernel cannot hold the policy: ``feature`` is what it lacks."""

    code = CODE

    def __init__(self, feature: str):
        self.feature = feature
        super().__init__(f"{CODE}: this kernel cannot confine a session: it lacks {feature}. "
                         "Set [sandbox] mode = \"off\" in the machine config to run unconfined, "
                         "as a choice that is recorded")


@dataclass(frozen=True)
class Allowlist:
    """What a confined process may reach: ``read`` roots (read and execute), ``write`` roots
    (read, write, create, remove), ``lock`` directories (read, and a directory made and
    removed in them: a client's lock beside a settings file it may not write), the TCP
    ``tcp`` ports it may connect to, and whether it may open a datagram socket of the
    internet families (``udp``, a name resolver's)."""

    read: tuple[Path, ...] = ()
    write: tuple[Path, ...] = ()
    lock: tuple[Path, ...] = ()
    tcp: tuple[int, ...] = ()
    udp: bool = False

    def __or__(self, other: Allowlist) -> Allowlist:
        def both(a, b):
            return tuple(dict.fromkeys((*a, *b)))
        return Allowlist(read=both(self.read, other.read), write=both(self.write, other.write),
                         lock=both(self.lock, other.lock), tcp=both(self.tcp, other.tcp),
                         udp=self.udp or other.udp)

    def to_json(self) -> str:
        return json.dumps({"read": [str(p) for p in self.read],
                           "write": [str(p) for p in self.write],
                           "lock": [str(p) for p in self.lock],
                           "tcp": list(self.tcp), "udp": self.udp}, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Allowlist:
        data = json.loads(text)
        return cls(read=tuple(Path(p) for p in data.get("read", [])),
                   write=tuple(Path(p) for p in data.get("write", [])),
                   lock=tuple(Path(p) for p in data.get("lock", [])),
                   tcp=tuple(int(p) for p in data.get("tcp", [])),
                   udp=bool(data.get("udp", False)))


#: what any confined program needs of the system: its libraries and configuration read, the
#: process and device views read, and the null device and its terminal writable
SYSTEM = Allowlist(
    read=tuple(Path(p) for p in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/proc",
                                 "/sys", "/dev/urandom", "/dev/random")),
    write=tuple(Path(p) for p in ("/dev/null", "/dev/zero", "/dev/tty", "/dev/pts")))

_libc = ctypes.CDLL(None, use_errno=True)


def abi() -> int:
    """The Landlock ABI this kernel offers; 0 when it offers none."""
    found = _libc.syscall(_CREATE_RULESET, None, 0, _VERSION)
    return max(int(found), 0)


def _checked(found: int) -> int:
    if found < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return found


def _syscall(*args) -> int:
    return _checked(_libc.syscall(*args))


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _NetPort(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def _path_rule(ruleset: int, path: Path, rights: int) -> None:
    try:
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
    except FileNotFoundError:
        return  # a root this machine does not have grants nothing
    try:
        allowed = rights if os.path.isdir(path) else rights & _FILE_RIGHTS
        rule = _PathBeneath(allowed, fd)
        _syscall(_ADD_RULE, ruleset, _RULE_PATH_BENEATH, ctypes.byref(rule), 0)
    finally:
        os.close(fd)


def _filter(udp: bool) -> bytes:
    """The seccomp program of the module docstring, for this machine."""
    machine = platform.machine()
    if machine not in _ARCH:
        raise SandboxUnavailable(f"a seccomp filter for {machine}")
    arch, nr_socket, *denied = _ARCH[machine]

    def stmt(code: int, k: int) -> bytes:
        return struct.pack("HBBI", code, 0, 0, k)

    def jump(code: int, k: int, true: int, false: int) -> bytes:
        return struct.pack("HBBI", code, true, false, k)

    prog = [stmt(_LD_W_ABS, 4), jump(_JEQ_K, arch, 1, 0), stmt(_RET_K, _RET_EPERM),
            stmt(_LD_W_ABS, 0)]
    if machine == "x86_64":  # the x32 numbers would pass every check below
        prog += [jump(_JSET_K, _X32_BIT, 0, 1), stmt(_RET_K, _RET_EPERM)]
    for nr in denied:
        prog += [jump(_JEQ_K, nr, 0, 1), stmt(_RET_K, _RET_EPERM)]
    if not udp:
        prog += [jump(_JEQ_K, nr_socket, 0, 7),
                 stmt(_LD_W_ABS, 16),                       # the family
                 jump(_JEQ_K, _AF_INET, 1, 0), jump(_JEQ_K, _AF_INET6, 0, 4),
                 stmt(_LD_W_ABS, 24), stmt(_AND_K, 0xF),     # the type, its flags off
                 jump(_JEQ_K, _SOCK_DGRAM, 0, 1), stmt(_RET_K, _RET_EPERM)]
    prog.append(stmt(_RET_K, _RET_ALLOW))
    return b"".join(prog)


def confine(allow: Allowlist) -> None:
    """Hold the calling thread, and everything it execs and starts, to ``allow``. Called
    between fork and exec (or just before exec): the exec makes that thread the process."""
    found = abi()
    if found < NEEDED_ABI:
        raise SandboxUnavailable(FEATURES[found + 1] if found else "Landlock")
    attr = _RulesetAttr(_ALL_FS, _BIND_TCP | _CONNECT_TCP, _SCOPE_ABSTRACT_UNIX | _SCOPE_SIGNAL)
    ruleset = _syscall(_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    try:
        for path in allow.read:
            _path_rule(ruleset, path, _READ)
        for path in allow.write:
            _path_rule(ruleset, path, _ALL_FS)
        for path in allow.lock:
            _path_rule(ruleset, path, _READ | _MAKE_DIR | _REMOVE_DIR)
        for port in allow.tcp:
            rule = _NetPort(_CONNECT_TCP, port)
            _syscall(_ADD_RULE, ruleset, _RULE_NET_PORT, ctypes.byref(rule), 0)
        program = _filter(allow.udp)
        buffer = ctypes.create_string_buffer(program, len(program))
        fprog = _SockFprog(len(program) // 8, ctypes.cast(buffer, ctypes.c_void_p))
        _checked(_libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        _checked(_libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0))
        _syscall(_RESTRICT_SELF, ruleset, 0)
    finally:
        os.close(ruleset)


def wrapped(argv: list[str], policy: str) -> list[str]:
    """``argv`` run confined to the allowlist in the file ``policy``: this module first, which
    confines itself and becomes the command (on a node whose kernel cannot, it ends with
    ``SANDBOX_UNAVAILABLE`` before the command starts)."""
    return [sys.executable, "-m", "myrmidon.execution.sandbox", "--policy", policy, "--", *argv]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m myrmidon.execution.sandbox",
        description="Confine this process to the allowlist in a policy file, then become the "
        "command: every child it starts is held to the same policy.")
    parser.add_argument("--policy", required=True, type=Path,
                        help="a JSON allowlist: read and write roots, TCP ports, udp")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="-- then the command to run confined")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command after --")
    try:
        confine(Allowlist.from_json(args.policy.read_text()))
    except SandboxUnavailable as exc:
        sys.stderr.write(f"{exc}\n")
        return 3
    os.execvp(command[0], command)
    return 1


if __name__ == "__main__":
    sys.exit(main())
