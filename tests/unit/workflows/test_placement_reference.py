"""A curator's coordinates stay sealed throughout the study and its blind audit."""

import hashlib
import json
from pathlib import Path

import pytest
from tests.unit.workflows.test_ligand_placement import _placement_spec

from myrmidon.core.study_spec import workflow
from myrmidon.core.workspace import Workspace
from myrmidon.execution.files import FileReadRequest, read_file
from myrmidon.orchestration.spec import build_spec

placement = workflow("ligand_placement")


def _freeze(root, **records):
    index = {}
    for name, value in records.items():
        data = json.dumps(value).encode()
        (root / name).write_bytes(data)
        index[name] = {name: hashlib.sha256(data).hexdigest()}
    manifest = root / "index.json"
    manifest.write_text(json.dumps(index))
    return manifest, hashlib.sha256(manifest.read_bytes()).hexdigest()


RECORDS = dict(reports={"answer": "pending"}, audit={"conduct": {}, "interpretation": {}},
               rubric={"version": "frozen"}, selections={"pocket": [1, 2, 3]},
               tolerances={"rmsd_a": 0.1}, replay={"unavailable": "incomplete"})


@pytest.mark.parametrize("change", [
    "index", "replaced", "omitted", *RECORDS, "partial", "alias", "undocumented",
])
def test_failed_freeze_never_reads_the_key_or_structure(ws_ctx, tmp_path, monkeypatch, change):
    ws = ws_ctx.workspace
    reference = ws.root / "held.pdb"
    reference.write_bytes(b"coordinates")
    key = tmp_path / "key.json"
    key.write_bytes(b"{}")
    opened = []
    original = Path.open

    def track(path, *args, **kwargs):
        if path.resolve() in (reference, key):
            opened.append(path)
        return original(path, *args, **kwargs)

    spec = _placement_spec(**{"design.blinded": True, "reference_structure": reference.name})
    build_spec(ws_ctx, spec, spec.model_dump_json())
    ws_ctx.workspace = Workspace.open(ws.root)
    assert read_file(ws_ctx, FileReadRequest(path=reference.name)).error.code == "FILE_SEALED"
    monkeypatch.setattr(Path, "open", track)
    records = RECORDS | ({"replay": {"complete": {}}} if change == "partial" else {})
    if change == "undocumented":
        records = records | {"replay": {"unavailable": True}}
    if change == "omitted":
        del records["rubric"]
    manifest, digest = _freeze(tmp_path, **records)
    if change == "replaced":
        _freeze(tmp_path, **(records | {"reports": {"answer": "revised"}}))
    elif change == "index":
        manifest.unlink()
    elif change == "alias":
        (tmp_path / "reports").unlink()
        (tmp_path / "reports").symlink_to(reference)
    elif change not in ("omitted", "partial", "undocumented"):
        (tmp_path / change).write_bytes(b"changed")
    with pytest.raises((ValueError, FileNotFoundError)):
        placement.reveal(ws, manifest, digest, key=key, reference=reference)
    assert not opened
