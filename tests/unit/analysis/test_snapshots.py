from types import SimpleNamespace

import pytest

from myrmidon.analysis.snapshots import closest_to_target, displaced_structures, evenly_spaced
from myrmidon.engines.structure import gro


def test_repeated_snapshot_outputs_preserve_the_first_selection(ws_ctx):
    import numpy as np
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile

    from myrmidon.analysis.snapshots import picked_frames

    ws = ws_ctx.workspace
    (ws.root / "atoms.gro").write_text("\n".join(_gro((0., 0., 0.))) + "\n")
    with TRRFile(str(ws.root / "frames.trr"), "w") as out:
        out.write(np.zeros((1, 3)), None, None, np.eye(3), 0, 0., 0., 1)
    request = SimpleNamespace(structure="atoms.gro", trajectory="frames.trr", frames=[0],
        n_frames=3, output="structures", output_stage="frames", prefix="frame",
        target_temperature_k=None)
    first = picked_frames(ws_ctx, request)
    second = picked_frames(ws_ctx, request)
    assert first.artifacts[0].path != second.artifacts[0].path
    assert first.artifacts[0].sha256 == second.artifacts[0].sha256
    assert ws.resolve(first.artifacts[0].path).is_file()


@pytest.mark.parametrize("times,target,expected", [
    ([0., 2., 4.], 2., 1), ([0., 2., 4.], 3.5, 2),
    ([0., 2., 4.], 1., 0), ([0., 2.], 3., None),
    ([], 0., None), ([0., float("nan")], 0., None),
    ([0., 1.], float("inf"), None),
])
def test_a_time_selects_an_actually_stored_frame(times, target, expected):
    from contextlib import nullcontext

    from myrmidon.analysis.snapshots import nearest_time

    with pytest.raises(ValueError) if expected is None else nullcontext():
        assert nearest_time(times, target) == expected


@pytest.mark.parametrize("change,structure,valid", [
    (None, None, True), ("md/old.trr", None, False),
    ("md/old.gro", None, False), (None, "other.gro", False),
    ("md/ENERGIES", None, True),
])
def test_a_recorded_snapshot_source_verifies_its_files(ws_ctx, change, structure, valid):
    from contextlib import nullcontext

    from tests.conftest import planted_segments

    from myrmidon.analysis.snapshots import recorded_source
    from myrmidon.core.stage_run import StageRunError

    ids = planted_segments(ws_ctx, "md", [{"trajectory": ("md/old.trr", "old frames"),
                                          "structure": ("md/old.gro", "old atoms"),
                                          "log": ("md/md.log", "GROMACS - gmx mdrun\n"),
                                          "energies": ("md/ENERGIES", "old energies")}])
    source = recorded_source(ws_ctx.workspace, run=f"md@{ids[0]}")
    from myrmidon.core.provenance import ProvenanceEvent

    continued = ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "md", "continue_run": True},
        knowledge_refs=["stage:md"]))
    ws_ctx.workspace.ledger.append(ProvenanceEvent(
        tool="job_status", ok=False, knowledge_refs=[f"collects:{continued}"],
        outputs=[source.files["trajectory"]]))
    planted_segments(ws_ctx, "md", [{"trajectory": ("md/new.trr", "new frames"),
                                     "structure": ("md/new.gro", "new atoms")}])
    if change:
        ws_ctx.workspace.resolve(change).write_text("changed bytes")
    with nullcontext() if valid else pytest.raises(StageRunError):
        source.verify(ws_ctx.workspace)
        chosen = recorded_source(ws_ctx.workspace, run=source.run_id, segment=source.segment,
                                 structure=structure)
        assert chosen.files["structure"].path == "md/old.gro"
        assert chosen.collection == source.collection

# (frames in the trajectory, frames asked, the indices picked)
SPACED = [(10, 3, [0, 4, 9]), (5, 1, [0]), (2, 5, [0, 1]), (0, 3, [])]


@pytest.mark.parametrize("n_total,k,expected", SPACED)
def test_evenly_spaced_frames_span_the_trajectory(n_total, k, expected):
    assert evenly_spaced(n_total, k) == expected


# (the series, the target, the index picked): in the closing half of four values or more,
# in the whole of a shorter one
CLOSEST = [([300.0, 310.0, 330.0, 320.0], 300.0, 3), ([300.0, 340.0, 320.0], 300.0, 0),
           ([290.0, 300.0, 305.0, 300.0, 302.0, 299.0], 300.0, 3)]


@pytest.mark.parametrize("values,target,expected", CLOSEST)
def test_the_frame_nearest_a_target_is_read_from_the_closing_half(values, target, expected):
    assert closest_to_target(values, target) == expected


def _gro(*xyz):
    atoms = [f"    1MOL     C{i}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}"
             for i, (x, y, z) in enumerate(xyz, 1)]
    return ["two atoms", f"{len(xyz):5d}", *atoms, "   3.00000   3.00000   3.00000"]


def test_a_displaced_atom_stands_at_the_target_distance_on_its_axis(ws_ctx):
    coords = ws_ctx.workspace.root / "pair.gro"
    coords.write_text("\n".join(_gro((0.0, 0.0, 0.0), (0.1, 0.0, 0.0))) + "\n")
    made = displaced_structures(ws_ctx, SimpleNamespace(
        coords="pair.gro", pair=[1, 2], rigid_group=[], targets_a=[2.5], pair_label="C1-C2",
        output_stage="disp"))
    moved = gro.read(ws_ctx.workspace.root / made.windows[0]["coords"])
    assert moved.positions_nm[1][0] == pytest.approx(0.25)



@pytest.mark.parametrize("missing,change,valid", [
    (None, None, True), ("tpr", None, False), ("cpmd_input", None, False),
    ("qm_trajectory", None, False), (None, "aligned.inp", False),
    (None, "tpr", False), (None, "prepared.inp", True),
])
def test_native_snapshot_source_pins_its_mapping_inputs(ws_ctx, missing, change, valid):
    from contextlib import nullcontext

    from myrmidon.analysis.snapshots import recorded_source
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.stage_run import StageRunError

    ws = ws_ctx.workspace
    refs = {}
    for name, role in (("prepared.inp", "inputs.cpmd_input"),
                       ("aligned.inp", "cpmd_input"), ("tpr", "inputs.tpr"),
                       ("qm_trajectory", "qm_trajectory")):
        path = ws.root / name
        path.write_text(name)
        refs[name] = ArtifactRef.from_path(path, role, root=ws.root)
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run",
        inputs=[a for name, a in refs.items() if name in ("prepared.inp", "tpr")
                and a.role.split(".")[-1] != missing],
        outputs=[refs["aligned.inp"]] if missing != "cpmd_input" else [],
        params={"stage": "coupled"}, knowledge_refs=["stage:coupled"]))
    ws.ledger.append(ProvenanceEvent(tool="job_status",
        outputs=[refs["qm_trajectory"]] if missing != "qm_trajectory" else [],
        knowledge_refs=[f"collects:{submission}"]))
    with nullcontext() if valid else pytest.raises(StageRunError):
        source = recorded_source(ws, run=f"coupled@{submission}")
        if change:
            ws.resolve(change).write_text("changed bytes")
        ws.ledger.append(ProvenanceEvent(tool="stage_run", ok=False,
            params={"stage": "coupled", "continue_run": True}, knowledge_refs=["stage:coupled"]))
        source.verify(ws)
        assert source.files["cpmd_input"] == refs["aligned.inp"]
        assert set(source.files) == {"cpmd_input", "tpr", "qm_trajectory"}


def test_historical_snapshot_with_tampered_artifact_refuses_cleanly(ws_ctx):
    """A run's files are verified when the call is sized and again when the step selects from
    them: bytes changed at either point are not the run the call names."""
    from tests.conftest import planted_segments

    from myrmidon.analysis.snapshots import (
        SnapshotSelectRequest,
        recorded_source,
        select_snapshots,
    )
    from myrmidon.core.stage_run import StageRunError

    ids = planted_segments(ws_ctx, "md", [{"trajectory": ("md/old.trr", "old frames"),
                                          "structure": ("md/old.gro", "old atoms"),
                                          "log": ("md/md.log", "GROMACS - gmx mdrun\n")}])
    request = SnapshotSelectRequest(run=f"md@{ids[0]}", n_frames=1)
    sized_before = request.sized(ws_ctx)
    ws_ctx.workspace.resolve("md/old.trr").write_text("changed bytes")
    sized_after = request.sized(ws_ctx)
    with pytest.raises(StageRunError) as verifier:
        recorded_source(ws_ctx.workspace, run=f"md@{ids[0]}")
    refused = [select_snapshots.step.fn(ws_ctx, r) for r in (sized_before, sized_after)]
    assert [(r.ok, r.error.code, r.error.message) for r in refused] == [
        (False, "SNAPSHOT_SOURCE_UNRESOLVED", str(verifier.value))] * 2


def test_a_displacement_moves_its_rigid_group_with_the_mobile_atom(ws_ctx):
    """The mobile atom stands at the target along the pair's axis; its group partner moves by
    the same vector, keeping their internal geometry; an atom outside the group stays put."""
    from myrmidon.analysis.snapshots import SnapshotSelectRequest, select_snapshots

    coords = ws_ctx.workspace.root / "rigid.gro"
    coords.write_text("\n".join(_gro((1.0, 1.0, 1.0), (1.2, 1.0, 1.0), (1.3, 1.1, 1.0),
                                     (2.0, 2.0, 2.0))) + "\n")
    made = select_snapshots(ws_ctx, SnapshotSelectRequest(
        coords="rigid.gro", pair=[1, 2], rigid_group=[2, 3], targets_a=[4.0],
        pair_label="C1-C2", output_stage="rg"))
    moved = gro.read(ws_ctx.workspace.root / made.windows[0]["coords"]).positions_nm
    assert [list(p) for p in moved[1:]] == [pytest.approx([1.4, 1.0, 1.0]),
                                            pytest.approx([1.5, 1.1, 1.0]), [2.0, 2.0, 2.0]]


MINI_GRO = (
    "mini\n    3\n"
    "    1ACT     C1    1   1.000   1.000   1.000\n"
    "    1ACT     O1    2   1.122   1.000   1.000\n"
    "    1SOL     OW    3   2.000   2.000   2.000\n"
    "   3.00000   3.00000   3.00000\n"
)


def _write_trr(path, structure, n_frames=5):
    """``n_frames`` frames of ``structure``, 10 ps apart, each moved 0.1 nm along x."""
    import numpy as np

    mda = pytest.importorskip("MDAnalysis")

    u = mda.Universe(str(structure))
    with mda.Writer(str(path), n_atoms=len(u.atoms)) as w:
        for i in range(n_frames):
            u.atoms.positions = u.atoms.positions + np.array([0.1, 0.0, 0.0])
            u.trajectory.ts.time = 10.0 * i
            w.write(u.atoms)


def test_a_frame_picked_from_an_earlier_run_records_its_pinned_source(ws_ctx):
    """A frame by time from a run before the stage's latest: the frame stored nearest, the
    collection it came from, and that run's own structure and trajectory as the inputs."""
    from tests.conftest import planted_segments

    from myrmidon.analysis.snapshots import SnapshotSelectRequest, select_snapshots
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    gro, trr, mdp = ws.root / "old.gro", ws.root / "old.trr", ws.root / "old.mdp"
    gro.write_text(MINI_GRO)
    mdp.write_text("integrator = md\n")
    _write_trr(trr, gro)
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run",
        params={"stage": "md"}, knowledge_refs=["stage:md"],
        inputs=[ArtifactRef.from_path(gro, "inputs.structure", root=ws.root),
                ArtifactRef.from_path(mdp, "inputs.mdp", root=ws.root)]))
    collection = ws.ledger.append(ProvenanceEvent(tool="job_status",
        knowledge_refs=[f"collects:{submission}"],
        outputs=[ArtifactRef.from_path(trr, "trajectory", root=ws.root)]))
    planted_segments(ws_ctx, "md", [{"trajectory": ("new.trr", "new frames")}])
    obs = select_snapshots(ws_ctx, SnapshotSelectRequest(
        run=f"md@{submission}", segment=submission, time_ps=19.))
    frame, = obs.frames
    assert (obs.ok, frame["index"], frame["time_ps"], frame["source"]["collection"]) == (
        True, 2, 20., collection)
    assert {i.sha256 for i in list(ws.ledger.events())[-1].inputs} >= {
        ArtifactRef.from_path(gro, "structure").sha256,
        ArtifactRef.from_path(trr, "trajectory").sha256}


def test_a_coupled_runs_frame_is_taken_by_its_engine_from_the_files_it_ran_on(
        ws_ctx, engine, monkeypatch):
    """A frame of a coupled run's own trajectory, with another engine also offering native
    frames: the run's engine maps it, and the call's inputs are the run's input files and
    its trajectory, byte for byte."""
    import shutil
    from dataclasses import replace
    from pathlib import Path

    from myrmidon.analysis import snapshots
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.registry import adapter, adapters

    fixtures = Path(__file__).parents[2] / "fixtures"
    ws = ws_ctx.workspace
    inputs = []
    for role, filename in (("cpmd_input", "native_state.inp"), ("tpr", "native_state.tpr")):
        path = ws.root / filename
        shutil.copyfile(fixtures / "cpmd" / filename, path)
        inputs.append(ArtifactRef.from_path(path, f"inputs.{role}", root=ws.root))
    native = ws.root / "TRAJECTORY"
    shutil.copyfile(fixtures / "cpmd/native_state.TRAJECTORY", native)
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=inputs,
        params={"stage": "stored"}, knowledge_refs=["stage:stored"]))
    native_ref = ArtifactRef.from_path(native, "qm_trajectory", root=ws.root)
    ws.ledger.append(ProvenanceEvent(tool="job_status", outputs=[native_ref],
        knowledge_refs=[f"collects:{submission}"]))
    engine.answer("gromacs", "dump", stdout=(fixtures / "gromacs/dump_s_solvated.out").read_text())
    extra = replace(adapter("cpmd"), name="another_engine")
    monkeypatch.setattr(snapshots, "adapters", lambda: (*adapters(), extra))
    obs = snapshots.select_snapshots(ws_ctx, snapshots.SnapshotSelectRequest(
        run=f"stored@{submission}", frames=[1]))
    assert (obs.ok, obs.frames[0]["source"]["engine"],
            {"geometry", "structure", "snapshot"} <= {a.role for a in obs.artifacts}) == (
        True, "cpmd", True)
    assert {a.sha256 for a in list(ws.ledger.events())[-1].inputs} == {
        a.sha256 for a in [*inputs, native_ref]}
