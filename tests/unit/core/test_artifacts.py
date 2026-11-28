"""A supplied file's identity: the approved bytes, or a replay of the splices beside it."""

import hashlib
import json
import os

import pytest

from myrmidon.core.artifacts import Splice, derived_from

APPROVED = b"&SYSTEM\r\n CUTOFF\r\n  70\r\n&END\r\n"
CUTOFF = Splice(offset=18, old=b"  70\r\n", new=b"  90.\r\n", keys=("&SYSTEM/CUTOFF",))


# (what is at the approved path now, the copy, the splices recorded beside it; whether the
# copy is the approved inventory). Nothing but the approved bytes, at their approved hash,
# with exactly the recorded splices made, is.
@pytest.mark.parametrize("source, copy, splices, held", [
    (APPROVED, APPROVED, None, True),
    (APPROVED, APPROVED.replace(b"  70", b"  90."), [CUTOFF], True),
    (APPROVED, APPROVED.replace(b"  70", b"  95."), [CUTOFF], False),
    (APPROVED, APPROVED.replace(b"  70", b"  90."), None, False),
    (APPROVED.replace(b"70", b"80"), APPROVED.replace(b"80", b"90."), [CUTOFF], False),
], ids=["as_approved", "recorded_splice", "changed_after_splice", "unrecorded_edit",
        "source_changed_after_approval"])
def test_a_copy_is_the_approved_bytes_or_their_recorded_splices(tmp_path, source, copy,
                                                                splices, held):
    approved, prepared = tmp_path / "approved.inp", tmp_path / "prepared.inp"
    approved.write_bytes(source)
    prepared.write_bytes(copy)
    if splices is not None:  # the record copy_supplied writes beside its copy
        (tmp_path / "prepared.inp.myrmidon.json").write_text(json.dumps({
            "source_sha256": hashlib.sha256(APPROVED).hexdigest(),
            "sha256": hashlib.sha256(APPROVED.replace(b"  70", b"  90.")).hexdigest(),
            "splices": [s.record() for s in splices]}))
    assert derived_from(prepared, approved, hashlib.sha256(APPROVED).hexdigest()) is held


# (whether the study has hashed the file before, whether the ledger recorded it as it is,
# whether its bytes are read again in a new process)
@pytest.mark.parametrize("hashed,recorded,read", [
    (True, False, False), (False, True, False), (False, False, True)])
def test_an_unchanged_large_file_is_hashed_once_across_processes(tmp_path, monkeypatch,
                                                                 hashed, recorded, read):
    from datetime import UTC, datetime, timedelta

    from myrmidon.core import artifacts

    study = tmp_path / "study"
    (study / ".myrmidon").mkdir(parents=True)
    trajectory = study / "md" / "md.xtc"
    trajectory.parent.mkdir()
    trajectory.write_bytes(b"x" * artifacts.PERSISTED_BYTES)
    settled = trajectory.stat().st_mtime - 10  # written before this call, not within its tick
    os.utime(trajectory, (settled, settled))
    digest = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    if hashed:
        artifacts.sha256_cached(trajectory)
    if recorded:
        at = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
        ref = {"path": "md/md.xtc", "role": "trajectory", "sha256": digest,
               "size_bytes": artifacts.PERSISTED_BYTES}
        (study / "myrmidon.ledger.jsonl").write_text(json.dumps(
            {"timestamp": at, "tool": "job_status", "outputs": [ref]}) + "\n")
    monkeypatch.setattr(artifacts, "_HASH_CACHE", {})  # a new process
    monkeypatch.setattr(artifacts, "_PERSISTED", {})
    opened = []
    real = artifacts.sha256_file
    monkeypatch.setattr(artifacts, "sha256_file", lambda p, *a: opened.append(p) or real(p))
    assert (artifacts.sha256_cached(trajectory), bool(opened)) == (digest, read)
