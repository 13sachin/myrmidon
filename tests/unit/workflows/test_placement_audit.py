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
