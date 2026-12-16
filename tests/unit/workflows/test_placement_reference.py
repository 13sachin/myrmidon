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


def _structure(positions):
    return "".join(f"ATOM  {i:5d} {name:<4} LIG A   1    "
                   + "".join(f"{v:8.3f}" for v in xyz)
                   + f"  1.00  0.00          {name[0]:>2}\n"
                   for i, (name, xyz) in enumerate(zip(
                       ["P1", "P2", "P3", "C1", "O1", "O2", "N1"], positions,
                       strict=True), 1)) + "END\n"


def test_reveal_superposes_only_the_pocket_and_preserves_equivalence(ws_ctx, tmp_path):
    import numpy as np

    ws = ws_ctx.workspace
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0],
                    [4, 1, 0], [4, -1, 0], [2, 0, 0]])
    ref = ws.root / "held.pdb"
    ref.write_text(_structure(xyz))
    ws.restrict_access((ref.name,), blinded=True)
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"a": "left", "b": "right"}))
    fields = {"pocket": ["name P1", "name P2", "name P3"],
              "ligand": ["name C1", "name O1", "name O2", "name N1"]}

    def pose(name, positions):
        path = ws.root / name
        path.write_text(_structure(positions @ [[0, 1, 0], [-1, 0, 0], [0, 0, 1]] + 5))
        return {**fields, "path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    a = pose("a.pdb", xyz[[0, 1, 2, 3, 5, 4, 6]])
    flipped = xyz.copy()
    flipped[3:, 0] = 6 - flipped[3:, 0]
    b = pose("b.pdb", flipped)
    records = RECORDS | {"selections": {"smiles": "C(=O)([O-])N", "reference": fields,
                                        "direction": [0, 3],
                                        "starts": {"a": a, "b": b},
                                        "endpoints": {"a": a, "b": a}},
                         "tolerances": {"equivalent_a": 0.01, "remote_a": 1.0},
                         "audit": {"fit_only": ["b"], "final_choice": ["a"]}}
    manifest, digest = _freeze(tmp_path, **records)
    result = placement.compare_reference(ws, manifest, digest, key=key, reference=ref)
    assert result["starts"]["a"]["rmsd_a"] == pytest.approx(0, abs=1e-6)
    assert result["starts"]["b"]["rmsd_a"] == pytest.approx(3**0.5)
    assert result["orientation_change_a"]["b"] == pytest.approx(3**0.5)
    assert result["direction_change_deg"] == pytest.approx({"a": 0.0, "b": 180.0}, abs=1e-5)
    assert result["starts"]["b"]["remote"] and result["converged"]
    assert not result["equivalent_starts"]
    assert result["fit_only"] == ["right"] and result["final_choice"] == ["left"]
    assert read_file(ws_ctx, FileReadRequest(path=ref.name)).error.code == "FILE_SEALED"
    records["audit"]["final_choice"] = None
    records["selections"]["endpoints"] = {"b": b | {"ligand": ["name O*"]}}
    records["selections"]["starts"]["a"] = a | {"pocket": ["name X"]}
    manifest, digest = _freeze(tmp_path, **records)
    partial = placement.compare_reference(ws, manifest, digest, key=key, reference=ref)
    assert partial["endpoints"]["b"]["missing"] == "ambiguous_mapping"
    assert partial["starts"]["a"]["missing"] == "missing_atom"
    assert partial["endpoints"]["a"]["missing"] == "missing_pose"
    assert partial["converged"] is None and partial["final_choice"] is None
    records["selections"]["starts"]["a"] = a | {
        "ligand": ["name P1", "name O1", "name O2", "name N1"]}
    manifest, digest = _freeze(tmp_path, **records)
    mismatch = placement.compare_reference(ws, manifest, digest, key=key, reference=ref)
    assert mismatch["starts"]["a"]["missing"] == "element_mismatch"
