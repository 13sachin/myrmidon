"""A supplied file's identity: the approved bytes, or a replay of the splices beside it."""

import errno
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


# (whether the cache, ledger or unversioned cache has an entry, and whether a new
# process reads the file's bytes)
@pytest.mark.parametrize("cached,recorded,legacy,read", [
    (True, False, False, False), (False, True, False, True),
    (False, False, True, True), (False, False, False, True),
], ids=["cache", "ledger", "unversioned_cache", "none"])
def test_an_unchanged_large_file_is_hashed_once_across_processes(tmp_path, monkeypatch,
                                                                 cached, recorded, legacy, read):
    from datetime import UTC, datetime, timedelta

    from myrmidon.core import artifacts

    study = tmp_path / "study"
    state = study / ".myrmidon"
    state.mkdir(parents=True)
    trajectory = study / "md" / "md.xtc"
    trajectory.parent.mkdir()
    trajectory.write_bytes(b"x" * artifacts.PERSISTED_BYTES)
    st = trajectory.stat()
    after_settling = max(st.st_mtime_ns, st.st_ctime_ns) + artifacts.SETTLED_NS
    monkeypatch.setattr(artifacts.time, "time_ns", lambda: after_settling)
    digest = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    if cached:
        artifacts.sha256_cached(trajectory)
    if recorded:
        at = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
        ref = {"path": "md/md.xtc", "role": "trajectory", "sha256": digest,
               "size_bytes": artifacts.PERSISTED_BYTES}
        log = {"path": "md/md.log", "role": "log", "sha256": "0" * 64, "size_bytes": 1}
        (study / "myrmidon.ledger.jsonl").write_text(json.dumps(
            {"timestamp": at, "tool": "job_status", "outputs": [log, ref]}) + "\n")
    if legacy:
        (state / artifacts.HASHES_FILE).write_text(json.dumps({
            "md/md.xtc": [*artifacts.file_stamp(st), "0" * 64]}))
    monkeypatch.setattr(artifacts, "_HASH_CACHE", {})  # a new process
    opened = []
    real = artifacts._sha256_stream
    monkeypatch.setattr(artifacts, "_sha256_stream", lambda fh: opened.append(fh) or real(fh))
    assert (artifacts.sha256_cached(trajectory), bool(opened)) == (digest, read)


# (a string in a call, the input it is recorded as): a file of the project the study was
# made from is one, by its absolute path; a file outside the project and every study,
# named relative to the project or absolute, is none; nor is a name no file system holds
# (a component past 255 characters), which is not a path at all
NAMED = [("data.csv", "project/data.csv"), ("{tmp}/project/data.csv", "project/data.csv"),
         ("../elsewhere/x.dat", None), ("{tmp}/elsewhere/x.dat", None),
         ("a" * 300 + ".py", None)]


@pytest.mark.parametrize("value,recorded", NAMED)
def test_a_call_names_an_input_of_its_project_alone(tmp_path, value, recorded):
    from myrmidon.core.artifacts import consumed_inputs

    for rel in ("project/data.csv", "elsewhere/x.dat"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x\n")
    root = tmp_path / "studies" / "s"
    root.mkdir(parents=True)
    refs = consumed_inputs({"script": value.format(tmp=tmp_path)}, root,
                           origin=tmp_path / "project")
    assert [r.path for r in refs] == (
        [str((tmp_path / recorded).resolve())] if recorded else [])


# a view of the study the harness derives: the status page, a result's detail file
@pytest.mark.parametrize("view", ["STATUS.md", "observations/observation-1.json"])
def test_a_view_of_the_study_is_never_a_consumed_input(tmp_path, view):
    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.core.workspace import Workspace

    root = Workspace.create(tmp_path / "s", "s").root
    (root / view).parent.mkdir(exist_ok=True)
    (root / view).write_text("derived\n")
    assert consumed_inputs({"path": view}, root) == []


@pytest.mark.parametrize("size,ledger", [(8, False), (1 << 20, False), (1 << 20, True)])
def test_replacing_a_file_with_the_same_size_and_mtime_invalidates_its_digest(
        ws_ctx, size, ledger):
    import shutil

    from myrmidon.core import artifacts
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    original = ws.root / "input"
    original.write_bytes(b"a" * size)
    settled = original.stat().st_mtime - 10
    os.utime(original, (settled, settled))
    if ledger:
        ref = artifacts.ArtifactRef(path=original.name, role="input", size_bytes=size,
                                    sha256=artifacts.sha256_file(original))
        ws.ledger.append(ProvenanceEvent(tool="file_write", outputs=[ref]))
    else:
        assert artifacts.sha256_cached(original) == artifacts.sha256_file(original)
    replacement = original.with_suffix(".new")
    replacement.write_bytes(b"b" * size)
    shutil.copystat(original, replacement)
    replacement.replace(original)
    assert artifacts.sha256_cached(original) == artifacts.sha256_file(original)


def test_replacing_a_file_during_hashing_rejects_the_digest(tmp_path, monkeypatch):
    from myrmidon.core import artifacts

    original = tmp_path / "input"
    original.write_bytes(b"a")
    replacement = original.with_suffix(".new")
    replacement.write_bytes(b"b")
    real = artifacts._sha256_stream

    def replace_during_hash(fh):
        digest = real(fh)
        replacement.replace(original)
        return digest

    monkeypatch.setattr(artifacts, "_sha256_stream", replace_during_hash)
    with pytest.raises(OSError) as exc:
        artifacts.sha256_cached(original)
    assert exc.value.errno == errno.ESTALE
