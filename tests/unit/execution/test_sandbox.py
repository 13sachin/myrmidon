"""A confined process, and every child it starts, reaches only what its allowlist names.
Each test runs a real child under ``python -m myrmidon.execution.sandbox``: these are the
sandbox's boundary tests, and they skip only where the kernel has no Landlock to test."""

from __future__ import annotations

import errno
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from myrmidon.core.workspace import Workspace
from myrmidon.execution import sandbox
from myrmidon.execution.access import SessionPolicy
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
    found = confined(tmp_path, policy.allowlist(),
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
    found = confined(tmp_path, Allowlist(),
                     f"print(subprocess.run([{shutil.which('squeue')!r}, '-h'], "
                     "capture_output=True, timeout=30).returncode)")
    assert found != 0


@kernel
def test_a_confined_child_cannot_write_protected_records(tmp_path):
    ws = Workspace.create(tmp_path / "studies" / "s1", "s1", origin=tmp_path)
    protected = [ws.root / "myrmidon.ledger.jsonl", ws.root / "myrmidon.workspace.json",
                 *_files(ws.root, "mandate.yaml", ".myrmidon/jobs/job-1.json"),
                 *_files(tmp_path, "config/myrmidon/config.toml",
                         "client/extensions/myrmidon.ts")]
    policy = SessionPolicy(study=ws.root, project=tmp_path.resolve(), studies=ws.root.parent)
    allow = policy.allowlist() | Allowlist(read=(tmp_path / "config", tmp_path / "client"))
    found = confined(tmp_path, allow,
                     f"print(json.dumps([attempt(lambda: open(p, 'a').write('x')) "
                     f"for p in {[str(p) for p in protected]!r}]))")
    assert found == [errno.EACCES] * len(protected)


def test_a_kernel_without_the_feature_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(sandbox, "abi", lambda: 3)
    with pytest.raises(SandboxUnavailable) as refused:
        sandbox.confine(Allowlist())
    assert (refused.value.code, refused.value.feature) == ("SANDBOX_UNAVAILABLE",
                                                           "Landlock TCP rules")
