"""The coordinates a scene is drawn from (analysis/viz/export.py): a stage's frames written
with the protocol's atoms named and the topology's bonds, as gmx trjconv -conect answers for
a run input the reader cannot take."""

import json

import numpy as np
import pytest
from tests.conftest import planted_system, write_study

from myrmidon.analysis.viz.export import SceneExportError, export_scene_frames
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom
from myrmidon.core.provenance import ProvenanceEvent

mda = pytest.importorskip("MDAnalysis")

#: a three-atom protein and a two-atom ligand in a 30 Å box
TOPOLOGY = """\
[ moleculetype ]
Protein 3
[ atoms ]
1 CT 1 ALA N  1  0.0 14.01
2 CT 1 ALA CA 2  0.1 12.01
3 CT 1 ALA CB 3 -0.1 12.01
[ moleculetype ]
JZ4 3
[ atoms ]
1 CT 1 JZ4 C1 1  0.05 12.01
2 CT 1 JZ4 C2 2 -0.05 12.01
[ system ]
complex
[ molecules ]
Protein 1
JZ4 1
"""
STRUCTURE = ("complex\n    5\n"
             "    1ALA      N    1   1.000   1.100   1.000\n"
             "    1ALA     CA    2   1.000   1.000   1.000\n"
             "    1ALA     CB    3   1.100   1.000   1.000\n"
             "    2JZ4     C1    4   1.500   1.000   1.000\n"
             "    2JZ4     C2    5   1.600   1.000   1.000\n"
             "   3.00000   3.00000   3.00000\n")
#: the same atoms with their bonds, as trjconv -conect writes them
BONDED = """\
CRYST1   30.000   30.000   30.000  90.00  90.00  90.00 P 1           1
ATOM      1  N   ALA     1      10.000  11.000  10.000  1.00  0.00
ATOM      2  CA  ALA     1      10.000  10.000  10.000  1.00  0.00
ATOM      3  CB  ALA     1      11.000  10.000  10.000  1.00  0.00
ATOM      4  C1  JZ4     2      15.000  10.000  10.000  1.00  0.00
ATOM      5  C2  JZ4     2      16.000  10.000  10.000  1.00  0.00
CONECT    1    2
CONECT    2    3
CONECT    4    5
END
"""
START = np.array([[10.0, 11, 10], [10, 10, 10], [11, 10, 10], [15, 10, 10], [16, 10, 10]])
QUARTER_TURN = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def _manifest() -> Manifest:
    atoms = {"Protein": [("N", "ALA"), ("CA", "ALA"), ("CB", "ALA")],
             "JZ4": [("C1", "JZ4"), ("C2", "JZ4")]}
    return Manifest(
        n_atoms=5, closure_verified=True,
        templates={m: [TemplateAtom(name=n, resname=r, resnr=1, charge=0.0) for n, r in rows]
                   for m, rows in atoms.items()},
        components=[Component(id="Protein#1", molecule="Protein", kind="protein", index=1,
                              start=1, atoms_per_copy=3, charge=0.0),
                    Component(id="JZ4#1", molecule="JZ4", kind="ligand", index=1, start=4,
                              atoms_per_copy=2, charge=0.0)],
        groups={"protein": ["Protein#1"], "ligand": ["JZ4#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")})


def _planted_run(ctx, structure: str) -> None:
    """A collected run of ``nvt`` on the ledger: the frame it started from, then the complex
    turned and moved, its ligand one box away and split across the boundary."""
    ws = ctx.workspace
    stage = ws.stage("nvt")
    (stage / "nvt.gro").write_text(ws.resolve(structure).read_text())
    (stage / "nvt.tpr").write_text("a run input newer than the reader knows\n")
    moved = START @ QUARTER_TURN.T + [3.0, 22.0, 1.0]
    moved[3:] += [0.0, 30.0, 0.0]
    moved[4] -= [30.0, 0.0, 0.0]
    u = mda.Universe(str(stage / "nvt.gro"))
    with mda.Writer(str(stage / "nvt.trr"), n_atoms=5) as writer:
        for time, positions in enumerate((START, moved)):
            u.atoms.positions = positions
            u.trajectory.ts.time = float(time)
            writer.write(u.atoms)

    def ref(name, role):
        return ArtifactRef.from_path(stage / name, role, root=ws.root)

    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "nvt"}, knowledge_refs=["stage:nvt"],
        inputs=[ref("nvt.tpr", "tpr")]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ref("nvt.gro", "structure"), ref("nvt.trr", "trajectory")]))
    ctx.process.answer("gromacs", "trjconv", writes={"-o": BONDED})


def test_export_resolves_manifest_spans_and_explicit_bonds(ws_ctx):
    files = planted_system(ws_ctx, _manifest(), TOPOLOGY, STRUCTURE)
    assert write_study(ws_ctx, {"system_files": [
        {"path": files[kind], "kind": kind} for kind in ("structure", "topology")]}).ok
    _planted_run(ws_ctx, files["structure"])
    root = ws_ctx.workspace.root

    out = export_scene_frames(ws_ctx, stage="nvt",
                              selections={"align_on": "protein", "focus": "ligand"})
    written = [mda.Universe(str(root / f.path)).atoms.positions for f in out.frames]

    # both frames show the complex whole, the protein at the box's centre, as the first has it
    shown = START - START[:3].mean(axis=0) + 15.0
    assert (out.spans, json.loads((root / out.bonds).read_text()), out.alignment,
            [(f.frame, f.time_ps) for f in out.frames], out.n_atoms,
            sorted(a.role for a in out.read),
            [bool(np.allclose(w, shown, atol=2e-3)) for w in written]) == (
        {"align_on": [(1, 3)], "focus": [(4, 5)]}, [[1, 2], [2, 3], [4, 5]], "kabsch",
        [(0, 0.0), (1, 1.0)], 5, ["structure", "trajectory"], [True, True])
    with pytest.raises(SceneExportError) as refused:
        export_scene_frames(ws_ctx, stage="nvt", selections={"focus": "pocket"})
    assert (refused.value.finding.id, "ligand" in refused.value.finding.details["candidates"]
            ) == ("VIZ_SELECTION_UNRESOLVED", True)
