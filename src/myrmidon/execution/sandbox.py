"""Confinement: a process, and every child it starts, held by the kernel to an allowlist.

    Allowlist(read, write, tcp, udp)
      ──► confine(allowlist)            between fork and exec, in the process to confine
            ├─ Landlock: every filesystem right handled; `read` roots read and execute,
            │    `write` roots read, write, create and remove; TCP connect only to the
            │    `tcp` ports and no TCP bind; no signal to, and no abstract socket of, a
            │    process outside the domain
            ├─ no new privileges
            └─ seccomp: no Unix-domain socket made (a connected one is handed over before),
                 an internet socket only as TCP (or UDP with `udp`), no ptrace, no reading or
                 writing another process's memory, no taking its descriptors, no io_uring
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
_AF_UNIX, _AF_INET, _AF_INET6 = 1, 2, 10
_SOCK_STREAM, _SOCK_DGRAM = 1, 2
_IPPROTO_TCP, _IPPROTO_UDP = 6, 17
#: per machine: the audit architecture and the numbers of socket, then of the calls refused
#: outright: ptrace, process_vm_readv, process_vm_writev, io_uring_setup, pidfd_getfd
_ARCH = {"x86_64": (0xC000003E, 41, 101, 310, 311, 425, 438),
         "aarch64": (0xC00000B7, 198, 117, 270, 271, 425, 438)}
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
    internet families (``udp``, a name resolver's). No grant opens a ``sealed`` file."""

    read: tuple[Path, ...] = ()
    write: tuple[Path, ...] = ()
    lock: tuple[Path, ...] = ()
    tcp: tuple[int, ...] = ()
    udp: bool = False
    sealed: tuple[Path, ...] = ()

    def __or__(self, other: Allowlist) -> Allowlist:
        def both(a, b):
            return tuple(dict.fromkeys((*a, *b)))
        return Allowlist(read=both(self.read, other.read), write=both(self.write, other.write),
                         lock=both(self.lock, other.lock), tcp=both(self.tcp, other.tcp),
                         udp=self.udp or other.udp, sealed=both(self.sealed, other.sealed))

    def to_json(self) -> str:
        return json.dumps({"read": [str(p) for p in self.read],
                           "write": [str(p) for p in self.write],
                           "lock": [str(p) for p in self.lock],
                           "sealed": [str(p) for p in self.sealed],
                           "tcp": list(self.tcp), "udp": self.udp}, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Allowlist:
        data = json.loads(text)
        return cls(read=tuple(Path(p) for p in data.get("read", [])),
                   write=tuple(Path(p) for p in data.get("write", [])),
                   lock=tuple(Path(p) for p in data.get("lock", [])),
                   sealed=tuple(Path(p) for p in data.get("sealed", [])),
                   tcp=tuple(int(p) for p in data.get("tcp", [])),
                   udp=bool(data.get("udp", False)))


#: what any confined program needs of the system: its libraries and configuration read, the
#: kernel's system-wide views read (no process's directory under /proc: a process's memory
#: and descriptors stay its own), and the null devices writable
SYSTEM = Allowlist(
    read=tuple(Path(p) for p in ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/sys",
                                 "/proc/cpuinfo", "/proc/meminfo", "/proc/stat",
                                 "/proc/loadavg", "/proc/uptime", "/proc/version",
                                 "/proc/filesystems", "/proc/sys", "/dev/urandom",
                                 "/dev/random")),
    write=tuple(Path(p) for p in ("/dev/null", "/dev/zero")))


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


def _sealed_paths(allow: Allowlist) -> set[Path]:
    """Find hard links under grants before splitting directory rules. Only a file
    with more than one name needs a search, which ends at its last link."""
    sealed = {p.resolve() for p in allow.sealed}
    remaining = {}
    for path in sealed:
        if path.is_file() and (st := path.stat()).st_nlink > 1:
            key = st.st_dev, st.st_ino
            remaining[key] = remaining.get(key, st.st_nlink) - 1
    if not any(remaining.values()):
        return sealed
    # Check individual file grants and the study trees before wider grants.
    roots = dict.fromkeys(p.resolve() for p in (*allow.read, *allow.write, *allow.lock))
    devices = {dev for dev, _ in remaining}
    same_device = [r for r in roots if r.exists() and r.stat().st_dev in devices]
    for root in sorted(same_device, key=lambda r: (r.is_dir(), not any(
            r in p.parents for p in sealed))):
        candidates = ((Path(d) / name for d, _, files in os.walk(root) for name in files)
                      if root.is_dir() else (root,))
        for path in candidates:
            if path in sealed:
                continue
            st = path.lstat()
            key = st.st_dev, st.st_ino
            if remaining.get(key):
                sealed.add(path)
                remaining[key] -= 1
                if not any(remaining.values()):
                    return sealed
    return sealed


def _path_rule(ruleset: int, path: Path, rights: int, sealed: set[Path]) -> None:
    # Landlock grants are additive. Split every grant above a sealed file, keeping
    # directory listings and granting the unaffected subtrees whole. A symlink's
    # target must have its own grant, just as under an unsplit directory.
    if sealed:
        path = path.resolve()
        if path in sealed:
            return
        if any(path in p.parents for p in sealed):
            for child in path.iterdir():
                if not child.is_symlink():
                    _path_rule(ruleset, child, rights, sealed)
            rights = _READ_DIR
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


def _assemble(program: list[tuple]) -> bytes:
    """A classic BPF program from ``("label", name)``, ``("stmt", code, k)`` and
    ``("jump", code, k, if_true, if_false)`` items, the jumps naming labels (None: the next
    instruction): the offsets are counted here, never by hand."""
    at: dict[str, int] = {}
    count = 0
    for item in program:
        if item[0] == "label":
            at[item[1]] = count
        else:
            count += 1
    out, index = [], 0
    for item in program:
        if item[0] == "label":
            continue
        if item[0] == "stmt":
            out.append(struct.pack("HBBI", item[1], 0, 0, item[2]))
        else:
            _, code, k, yes, no = item
            hop = [0 if t is None else at[t] - index - 1 for t in (yes, no)]
            out.append(struct.pack("HBBI", code, hop[0], hop[1], k))
        index += 1
    return b"".join(out)


def _filter(udp: bool) -> bytes:
    """The seccomp program of the module docstring, for this machine: no Unix-domain socket
    is created (a named one, the user's service manager or a terminal multiplexer, is reached
    by path, which Landlock does not hold; ``socketpair`` stays), an internet socket only as
    TCP (or UDP with ``udp``), and the cross-process calls refused."""
    machine = platform.machine()
    if machine not in _ARCH:
        raise SandboxUnavailable(f"a seccomp filter for {machine}")
    arch, nr_socket, *denied = _ARCH[machine]
    deny, allow = ("stmt", _RET_K, _RET_EPERM), ("stmt", _RET_K, _RET_ALLOW)
    prog: list[tuple] = [("stmt", _LD_W_ABS, 4), ("jump", _JEQ_K, arch, "known", None), deny,
                         ("label", "known"), ("stmt", _LD_W_ABS, 0)]
    if machine == "x86_64":  # the x32 numbers would pass every check below
        prog += [("jump", _JSET_K, _X32_BIT, "deny", None)]
    for nr in denied:
        prog += [("jump", _JEQ_K, nr, "deny", None)]
    prog += [("jump", _JEQ_K, nr_socket, None, "allow"),
             ("stmt", _LD_W_ABS, 16),                                   # the family
             ("jump", _JEQ_K, _AF_UNIX, "deny", None),
             ("jump", _JEQ_K, _AF_INET, "inet", None),
             ("jump", _JEQ_K, _AF_INET6, "inet", "allow"),
             ("label", "inet"), ("stmt", _LD_W_ABS, 24), ("stmt", _AND_K, 0xF),  # the type
             ("jump", _JEQ_K, _SOCK_STREAM, "stream", None),
             ("jump", _JEQ_K, _SOCK_DGRAM, "dgram" if udp else "deny", "deny"),
             ("label", "stream"), ("stmt", _LD_W_ABS, 32),             # the protocol
             ("jump", _JEQ_K, 0, "allow", None), ("jump", _JEQ_K, _IPPROTO_TCP, "allow", "deny"),
             ("label", "dgram"), ("stmt", _LD_W_ABS, 32),
             ("jump", _JEQ_K, 0, "allow", None), ("jump", _JEQ_K, _IPPROTO_UDP, "allow", "deny"),
             ("label", "deny"), deny, ("label", "allow"), allow]
    return _assemble(prog)


def confine(allow: Allowlist) -> None:
    """Hold the calling thread, and everything it execs and starts, to ``allow``. Called
    between fork and exec (or just before exec): the exec makes that thread the process."""
    found = abi()
    if found < NEEDED_ABI:
        raise SandboxUnavailable(FEATURES[found + 1] if found else "Landlock")
    attr = _RulesetAttr(_ALL_FS, _BIND_TCP | _CONNECT_TCP, _SCOPE_ABSTRACT_UNIX | _SCOPE_SIGNAL)
    ruleset = _syscall(_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    try:
        sealed = _sealed_paths(allow)
        for path in allow.read:
            _path_rule(ruleset, path, _READ, sealed)
        for path in allow.write:
            _path_rule(ruleset, path, _ALL_FS, sealed)
        for path in allow.lock:
            _path_rule(ruleset, path, _READ | _MAKE_DIR | _REMOVE_DIR, sealed)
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


#: what a job step's launcher tells the one process it started of its place in the step: the
#: process manager's variables and Slurm's of the step. The allocation's (its id, its nodes,
#: its cores per task) say what the job holds, and stay.
_STEP_VARIABLES = ("PMI_", "PMI2_", "PMIX_", "SLURM_STEP", "SLURM_PMI", "SLURM_MPI_TYPE",
                   "SLURM_SRUN_COMM_", "SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID",
                   "SLURM_GTIDS", "SLURM_TASK_PID", "SLURM_LAUNCH_NODE_IPADDR")


def wrapped(argv: list[str], policy: str, env: dict[str, str], *,
            alone: bool = False) -> list[str]:
    """``argv`` run confined to the allowlist in the file ``policy``: this module first, which
    confines itself and becomes the command (on a node whose kernel cannot, it ends with
    ``SANDBOX_UNAVAILABLE`` before the command starts). ``alone``: the command is the only
    task of its job step, so it is not told of the step (``_STEP_VARIABLES``): an MPI program
    it starts would take itself for the step's own task and look for a process manager the
    sandbox closes to it."""
    # No startup hooks or imports from cwd. Apply the guest environment inside the
    # sandbox, including settings the dynamic loader consumes before Python starts.
    # env treats a leading argument containing '=' as an assignment, even after --.
    if "=" in argv[0]:
        argv = ["/bin/bash", "-c", 'exec -- "$@"', "job-payload", *argv]
    return [sys.executable, "-I", "-S", str(Path(__file__).resolve()), "--policy", policy,
            *(["--alone"] if alone else []), "--", "/usr/bin/env", "--",
            *(f"{k}={v}" for k, v in env.items()), *argv]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m myrmidon.execution.sandbox",
        description="Confine this process to the allowlist in a policy file, then become the "
        "command: every child it starts is held to the same policy.")
    parser.add_argument("--policy", required=True, type=Path,
                        help="a JSON allowlist: read and write roots, TCP ports, udp")
    parser.add_argument("--alone", action="store_true",
                        help="keep the job step's launcher variables from the command")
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
    if args.alone:
        for name in [name for name in os.environ if name.startswith(_STEP_VARIABLES)]:
            del os.environ[name]
    os.execvp(command[0], command)
    return 1


if __name__ == "__main__":
    sys.exit(main())
