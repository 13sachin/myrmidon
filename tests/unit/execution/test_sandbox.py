"""A confined process, and every child it starts, reaches only what its allowlist names.
Each test runs a real child under ``python -m myrmidon.execution.sandbox``: these are the
sandbox's boundary tests, and they skip only where the kernel has no Landlock to test."""

from __future__ import annotations

import errno
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from myrmidon.core.access import SessionPolicy
from myrmidon.core.workspace import Workspace
from myrmidon.execution import sandbox
from myrmidon.execution.access import allowlist
from myrmidon.execution.sandbox import SYSTEM, Allowlist, SandboxUnavailable

kernel = pytest.mark.skipif(
    sandbox.abi() < sandbox.NEEDED_ABI,
    reason=f"LANDLOCK ABI {sandbox.NEEDED_ABI} IS ABSENT ON THIS KERNEL: the sandbox's "
    "boundary tests did not run")

#: what the child interpreter itself needs: the system and its own install
INTERPRETER = SYSTEM | Allowlist(read=(Path(sys.base_prefix), Path(sys.prefix),
                                       Path(sys.executable).resolve().parent.parent))

#: the child's helper: try an act, print what came of it as an errno (0: it was done)
TRY = """
import json, os, socket, subprocess, sys
def attempt(act):
    try:
        act()
        return 0
    except OSError as exc:
        return exc.errno
"""


def confined(tmp_path: Path, allow: Allowlist, code: str) -> dict:
    policy = tmp_path / "policy.json"
    policy.write_text((INTERPRETER | allow).to_json())
    out = subprocess.run([sys.executable, "-m", "myrmidon.execution.sandbox", "--policy",
                          str(policy), "--", sys.executable, "-I", "-c", TRY + code],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _files(tmp_path: Path, *names: str) -> list[Path]:
    paths = [tmp_path / n for n in names]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n")
    return paths


@kernel
def test_a_confined_child_reads_only_the_allowed_roots(tmp_path):
    allowed, denied = _files(tmp_path, "allowed/data.csv", "elsewhere/secrets.env")
    found = confined(tmp_path, Allowlist(read=(allowed.parent,)),
                     f"print(json.dumps([attempt(lambda: open(p).read()) "
                     f"for p in ({str(allowed)!r}, {str(denied)!r})]))")
    assert found == [0, errno.EACCES]


@kernel
def test_a_confined_child_writes_only_the_workspace(tmp_path):
    ws = Workspace.create(tmp_path / "studies" / "s1", "s1", origin=tmp_path)
    policy = SessionPolicy(study=ws.root, project=tmp_path.resolve(), studies=ws.root.parent)
    targets = [ws.workspace_dir / "script.py", ws.root / "notes.txt"]
    found = confined(tmp_path, allowlist(policy),
                     f"print(json.dumps([attempt(lambda: open(p, 'w').write('x')) "
                     f"for p in {[str(t) for t in targets]!r}]))")
    assert found == [0, errno.EACCES]


@kernel
def test_a_confined_child_opens_no_outside_tcp_connection(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        port = listener.getsockname()[1]
        found = confined(tmp_path, Allowlist(),
                         f"print(attempt(lambda: socket.create_connection(('127.0.0.1', {port}),"
                         " timeout=5)))")
    assert found == errno.EACCES


@kernel
def test_a_confined_child_sends_no_udp_datagram(tmp_path):
    found = confined(tmp_path, Allowlist(),
                     "print(attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)"
                     ".sendto(b'x', ('127.0.0.1', 9))))")
    assert found == errno.EPERM


@kernel
@pytest.mark.skipif(shutil.which("squeue") is None, reason="no scheduler client on this machine")
def test_a_confined_child_reaches_no_scheduler(tmp_path):
    # a client outside the system directories is refused at its start, one inside them runs
    # and fails to reach the scheduler
    started, code = confined(tmp_path, Allowlist(), f"""
codes = []
started = attempt(lambda: codes.append(subprocess.run(
    [{shutil.which('squeue')!r}, '-h'], capture_output=True, timeout=30).returncode))
print(json.dumps([started, codes[0] if codes else None]))""")
    assert started == errno.EACCES or (started == 0 and code != 0)


@kernel
def test_a_confined_child_cannot_write_protected_records(tmp_path):
    ws = Workspace.create(tmp_path / "studies" / "s1", "s1", origin=tmp_path)
    protected = [ws.root / "myrmidon.ledger.jsonl", ws.root / "myrmidon.workspace.json",
                 *_files(ws.root, "mandate.yaml", ".myrmidon/jobs/job-1.json"),
                 *_files(tmp_path, "config/myrmidon/config.toml",
                         "client/extensions/myrmidon.ts")]
    policy = SessionPolicy(study=ws.root, project=tmp_path.resolve(), studies=ws.root.parent)
    allow = allowlist(policy) | Allowlist(read=(tmp_path / "config", tmp_path / "client"))
    found = confined(tmp_path, allow,
                     f"print(json.dumps([attempt(lambda: open(p, 'a').write('x')) "
                     f"for p in {[str(p) for p in protected]!r}]))")
    assert found == [errno.EACCES] * len(protected)


@kernel
@pytest.mark.parametrize("alone", [True, False])
def test_a_command_alone_in_its_job_step_sees_the_allocation_and_not_the_step(
        tmp_path, monkeypatch, alone):
    """An MPI program that reads its step's process-manager variables expects to have been
    started by it; the allocation's variables size what a script runs."""
    step = {"PMI_RANK": "0", "PMIX_NAMESPACE": "slurm.1.0", "SLURM_STEP_ID": "0",
            "SLURM_STEPID": "0", "SLURM_PROCID": "0", "SLURM_PMIXP_ABORT_AGENT_PORT": "1"}
    job = {"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "4", "OMP_NUM_THREADS": "4"}
    for name, value in {**step, **job}.items():
        monkeypatch.setenv(name, value)
    policy = tmp_path / "policy.json"
    policy.write_text(INTERPRETER.to_json())
    out = subprocess.run(
        sandbox.wrapped([sys.executable, "-I", "-c",
                         "import json, os; print(json.dumps(dict(os.environ)))"],
                        str(policy), {"LABEL": "data"}, alone=alone),
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    seen = json.loads(out.stdout)
    assert {**job, "LABEL": "data"}.items() <= seen.items()
    assert set(step) & set(seen) == (set() if alone else set(step))


def test_a_kernel_without_the_feature_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(sandbox, "abi", lambda: 3)
    with pytest.raises(SandboxUnavailable) as refused:
        sandbox.confine(Allowlist())
    assert (refused.value.code, refused.value.feature) == ("SANDBOX_UNAVAILABLE",
                                                           "Landlock TCP rules")


#: the child's helper for a process: the libc calls by number, a failed one an errno
PROCESS = """
import ctypes, errno
libc = ctypes.CDLL(None, use_errno=True)
def call(*args):
    if libc.syscall(*args) < 0:
        raise OSError(ctypes.get_errno(), 'refused')
"""

# (what a confined child tries on a process, the errno it meets): its own confined parent's
# memory, read by a grandchild (the client's secret, read by its shell); a trace of a process
# outside (ptrace); a signal to one; another process's descriptor taken (pidfd_getfd)
PROCESSES = [
    ("print(subprocess.run([sys.executable, '-I', '-c', 'import os\\ntry:\\n    open(f\"/proc/"
     "{os.getppid()}/mem\", \"rb\")\\n    print(0)\\nexcept OSError as e:\\n    print(e.errno)'],"
     " capture_output=True, text=True).stdout.strip())", errno.EACCES),
    ("print(attempt(lambda: call(PTRACE, 16, OUTSIDE, 0, 0)))", errno.EPERM),
    ("print(attempt(lambda: os.kill(OUTSIDE, 0)))", errno.EPERM),
    ("print(attempt(lambda: call(438, libc.syscall(434, OUTSIDE, 0), 0, 0)))", errno.EPERM),
]


@kernel
@pytest.mark.parametrize("act,refused", PROCESSES)
def test_a_confined_child_reaches_no_other_process(tmp_path, act, refused):
    ptrace = {"x86_64": 101, "aarch64": 117}[os.uname().machine]
    found = confined(tmp_path, Allowlist(),
                     f"import sys\n{PROCESS}\nOUTSIDE, PTRACE = {os.getpid()}, {ptrace}\n{act}\n")
    assert int(found) == refused


@kernel
def test_a_confined_child_makes_no_unix_domain_socket(tmp_path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(tmp_path / "service.sock"))
        listener.listen(1)
        found = confined(tmp_path, Allowlist(read=(tmp_path,)),
                         f"print(attempt(lambda: socket.socket(socket.AF_UNIX).connect("
                         f"{str(tmp_path / 'service.sock')!r})))")
    assert found == errno.EPERM


@kernel
def test_confined_script_imports_myrmidon_study_while_harness_stays_blocked(tmp_path):
    """The installed SDK is all of the harness a confined script reaches: its interpreter's
    packages and the SDK's directory are granted, the harness's own package is not."""
    import myrmidon
    from myrmidon.execution.access import python_reads, sdk_root

    cwd = tmp_path / "call"
    cwd.mkdir()
    allow = Allowlist(read=(*python_reads(Path(sys.executable), site=True), sdk_root()),
                      write=(cwd,))
    found = confined(tmp_path, allow, f"""
sys.path[:0] = [{str(sdk_root())!r}, {str(Path(myrmidon.__file__).parent.parent)!r}]
def imports(name):
    try:
        __import__(name)
        return 0
    except ImportError:
        return 1
print(json.dumps([imports("myrmidon_study"), imports("myrmidon")]))
""")
    assert found == [0, 1]


@kernel
def test_a_confined_script_runs_an_mdanalysis_transformation_through_the_sdk(tmp_path):
    """A confined process may not read its memory map, which MDAnalysis's thread-pool limit
    reads even when it limits nothing: through the SDK, such a limit does nothing there."""
    from myrmidon.execution.access import python_reads, sdk_root

    cwd = tmp_path / "call"
    cwd.mkdir()
    allow = Allowlist(read=(*python_reads(Path(sys.executable), site=True), sdk_root()),
                      write=(cwd,))
    found = confined(tmp_path, allow, f"""
sys.path.insert(0, {str(sdk_root())!r})
import myrmidon_study
from MDAnalysis.transformations import base
myrmidon_study._confined_transformations()
def limited():
    with base.threadpool_limits(None):
        pass
print(json.dumps([attempt(limited), attempt(lambda: open("/proc/self/maps").read())]))
""")
    assert found == [0, errno.EACCES]
