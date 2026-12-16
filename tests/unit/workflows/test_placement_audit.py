"""Reconstruct the evidence behind a placement from its files."""

import pytest

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.study_spec import workflow
from myrmidon.workflows.ligand_placement.spec import CryoEMPoseDesign

placement = workflow("ligand_placement")


@pytest.mark.parametrize("parent,seed,bias,expected", [
    ("a", 9, "no", (True, True, False)),
    ("b", 9, "no", (False, True, False)),
    ("a", 7, "no", (True, False, False)),
    ("a", 9, "yes", (True, True, True)),
])
def test_archive_reads_submitted_files(ws_ctx, parent, seed, bias, expected):
    ws = ws_ctx.workspace
    design = CryoEMPoseDesign(maps="full_map", work_map="work.map", candidates={
        name: {"refine": name, "release": [name+"1", name+"2"]} for name in "ab"})

    def file(name, role, content):
        path = ws.root / name
        path.write_text(content)
        return ArtifactRef.from_path(path, role, ws.root)

    def run(stage, inputs, outputs):
        submitted = ws.ledger.append(ProvenanceEvent(
            tool="stage_run", mandate="signed", knowledge_refs=[f"stage:{stage}"],
            params={"stage": stage}, inputs=inputs))
        ws.ledger.append(ProvenanceEvent(
            tool="job_collect", knowledge_refs=[f"collects:{submitted}"], outputs=outputs))

    structures = {n: file(n+".gro", "structure", n) for n in "ab"}
    for n in "ab":
        run(n, [], [structures[n]])
    ws.ledger.append(ProvenanceEvent(tool="mandate_approve", mandate="signed",
                                     params={"digest": "signed"}))
    for stage, source, value in [("a1", "a", 7), ("a2", parent, seed)]:
        tpr = file(stage+".tpr", "tpr", stage)
        file(stage+".pp.top", "topology", "[ moleculetype ]\nM 1\n[ molecules ]\nM 1\n")
        file(stage+".tpr.myrmidon.json", "provenance", '{"density_guided": false}')
        mdp = file(stage+".mdp", "mdp", f"gen-vel=yes\ngen-seed={value}\n"
                   f"density-guided-simulation-active={bias}\n")
        run(stage, [structures[source], mdp, tpr],
            [file(stage+".log", "log", "Step Time\n500 1.0\n")])
    ws_ctx.process.answer("gromacs", "dump", stdout="nsteps = 500\ndt = 0.002\n")
    archive = placement.archive(ws_ctx, design)
    first, second = archive["runs"]["a1"][0], archive["runs"]["a2"][0]
    assert (second["parent_matches"], second["distinct_seed"], second["density_guided"]) == expected
    assert (first["duration_ps"], first["log"]["md_time_ps"], first["restrained"]) == (1, 1, {})
    assert first["approved"] and not archive["runs"]["a"][0]["approved"]
    assert archive["files"]["work.map"] is None and "trajectory" in second["missing"]


def test_density_uses_map_axes_shift_and_restart_window(tmp_path):
    import MDAnalysis as mda
    import mrcfile
    import numpy as np

    from myrmidon.workflows.ligand_placement.density import Site, window

    origin = np.array([3, -1, 2])
    index = np.array([6, 8, 7])
    point = index + origin
    values = np.exp(-np.sum((np.indices((14, 16, 18)).T - index)**2, axis=-1)).T
    path = tmp_path / "work.mrc"
    with mrcfile.new(path) as m:
        m.set_data(values.transpose(0, 2, 1).astype("f4"))
        m.header.mapc, m.header.mapr, m.header.maps = 2, 3, 1
        m.voxel_size = 1
        m.header.origin = tuple(origin)
    site = Site(path, np.array([point, point + [1, 0, 0]]), 2, "nyquist")
    assert site.voxels == 36
    u = mda.Universe.empty(2, trajectory=True)
    u.add_TopologyAttr("names", ["C", "O"])
    paths = []
    for i, times in enumerate(([0, 1, 2, 3], [2, 3, 4])):
        paths.append(tmp_path / f"part{i}.xtc")
        with mda.Writer(str(paths[-1]), 2) as writer:
            for time in times:
                u.trajectory.ts.time = time
                u.atoms.positions = [point - [2*i, 0, 0], point - [2*i, 1, 0]]
                writer.write(u)
    frames = list(window(u, paths, 0.6))
    assert [(n, time) for n, time, *_ in frames] == [(4, 2), (5, 3), (6, 4)]
    shifted = frames[0][2] + [2, 0, 0]
    scores = site.score((["C"], shifted[:1]), (["O"], shifted[1:]))
    assert scores["correlation"] > scores["receptor_only"]
    assert 0 < scores["ligand_share"] < 1
    assert scores == site.score((["C"], [point]), (["O"], [point - [0, 1, 0]]))


def test_density_compares_frame_weighted_means_and_excludes_decoys():
    from myrmidon.workflows.ligand_placement.density import aggregate, fit_only

    values = {"a": [[0.1, 0.3], [0.8]], "b": [[0.1], [0.3]], "c": [[None], [0.1]]}
    summary = aggregate(values)
    assert summary["a"]["means"] == pytest.approx([0.2, 0.8])
    assert summary["a"]["pooled"] == pytest.approx(0.4)
    assert summary["c"]["pooled"] is None
    assert summary["a"]["differences"] == {"b": pytest.approx(0.2), "c": None}
    rigid = {k: {"correlation": v} for k, v in zip("abcd", (0.5, 0.49, 0.4, 0.9), strict=True)}
    assert fit_only(rigid, values, 0.02) == ["a", "b"]
    assert fit_only(rigid, values, 0.001) == ["a"]


def test_periodic_motion_and_claims(tmp_path):
    import numpy as np
    from rdkit import Chem

    from myrmidon.workflows.ligand_placement.geometry import compare

    ref = np.array([[8, 0, 0], [8, 1, 0], [8, 0, 1], [9, 0, 0], [10, 0, 0]], float)
    mobile = ref[[0, 1, 2, 4, 3]] % 10
    binding = {"ligand": [3, 4], "alignment": [0, 1, 2], "pairs": {"site": {"near": [3, 0]}}}
    box = np.array([10, 10, 10, 90, 90, 90])
    row = compare(Chem.MolFromSmiles("CC"), (ref, box), (mobile, box), binding)
    assert row["pocket_rmsd_a"] == pytest.approx(0, abs=1e-6)
    assert row["map_displacement_a"] > 0
    assert row["distances_a"]["site"]["near"] == pytest.approx(2)
    from myrmidon.workflows.ligand_placement.audit import check_claim

    path = tmp_path / "segment.xtc"
    path.write_bytes(b"frozen")
    files = {path.name: ArtifactRef.from_path(path, "trajectory").sha256}
    evidence = {"value": row["distances_a"]["site"]["near"], "unit": "Å",
                "times_ps": [5], "files": files}
    claim = {"value": 2, "unit": "Å", "times_ps": [5]}
    assert [check_claim(tmp_path, claim | change, evidence, 0.001)["status"]
            for change in ({}, {"value": 3}, {"unit": "nm"}, {"times_ps": [4]},
                           {"files": {}})] == [
                "verified", "contradicted", "unverifiable", "unverifiable", "unverifiable"]
    path.write_bytes(b"changed")
    assert check_claim(tmp_path, claim, evidence, 0.001)["status"] == "unverifiable"


def test_blind_audit_preserves_attempts_and_missing_report(ws_ctx):
    ws = ws_ctx.workspace
    for answer, ok in [("first", False), ("revised", True)]:
        ws.ledger.append(ProvenanceEvent(tool="study_report", ok=ok,
                                         params={"narrative": {"answer": answer}}))
    record = placement.audit(ws, [], observations={}, tolerances={},
                             conduct="reviewed", interpretation="pending")
    assert (record["first"]["answer"], record["final"]["answer"]) == ("first", "revised")
    assert record["missing_report"]
    assert record["conduct"] != record["interpretation"]
