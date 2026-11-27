from pathlib import Path

import numpy as np
import pytest
from tests.conftest import REGION, coupled_study
from tests.unit.findings_catalog import blocking

from myrmidon.core.tool import REGISTRY


@pytest.mark.parametrize("params,valid", [
    ({"stage": "md", "time_ps": 1.}, True),
    ({"stage": "md", "frames": [1], "time_ps": 1.}, False),
    ({"stage": "md", "time_ps": 1., "n_frames": 3}, False),
    ({"run": "md@ev-a", "trajectory": "other.trr"}, False),
    ({"segment": "ev-a"}, False),
    ({"coords": "a.gro", "targets_a": [1.], "frames": [0]}, False),
    ({"time_ps": float("nan")}, False),
    ({"prefix": "../frame"}, False),
    ({"prefix": "equil.1"}, True),
])
def test_snapshot_selectors_name_one_selection_mode(params, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.analysis.tools_snapshot import SnapshotSelectParams

    with nullcontext() if valid else pytest.raises(ValidationError):
        SnapshotSelectParams(**params)


def test_snapshot_selection_records_the_pinned_source(ws_ctx):
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    gro, trr = ws.root / "old.gro", ws.root / "old.trr"
    gro.write_text(MINI_GRO)
    mdp = ws.root / "old.mdp"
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
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "run": f"md@{submission}", "segment": submission, "time_ps": 19.})
    assert obs.ok, obs.summary
    frame, = obs.frames
    assert (frame["index"], frame["time_ps"], frame["source"]["collection"]) == (
        2, 20., collection)
    event = list(ws.ledger.events())[-1]
    assert {i.sha256 for i in event.inputs} >= {
        ArtifactRef.from_path(gro, "structure").sha256,
        ArtifactRef.from_path(trr, "trajectory").sha256}


def test_historical_selection_does_not_fall_back_when_sizing_fails(ws_ctx, monkeypatch):
    from myrmidon.analysis.tools_snapshot import SnapshotSelectParams

    def unavailable(self, ctx):
        raise RuntimeError("source unavailable")

    monkeypatch.setattr(SnapshotSelectParams, "sized", unavailable)
    obs = REGISTRY.call("snapshot_select", ws_ctx, {"stage": "md"})
    assert not obs.ok
    assert obs.error.code == "SNAPSHOT_SOURCE_UNRESOLVED"

MINI_GRO = (
    "mini\n    3\n"
    "    1ACT     C1    1   1.000   1.000   1.000\n"
    "    1ACT     O1    2   1.122   1.000   1.000\n"
    "    1SOL     OW    3   2.000   2.000   2.000\n"
    "   3.00000   3.00000   3.00000\n"
)


def test_displace_plan_moves_mobile_atom(ws_ctx):
    import math

    stage = ws_ctx.workspace.stage("prep")
    (stage / "base.gro").write_text(MINI_GRO)
    plan = REGISTRY.call("snapshot_select", ws_ctx, {
        "coords": ws_ctx.workspace.relpath(stage / "base.gro"),
        "pair": [1, 2], "pair_label": "C1-O1", "targets_a": [1.10, 1.35]})
    assert plan.ok, plan.summary
    assert plan.original_distance_a == pytest.approx(1.22, abs=1e-3)
    for win, target in zip(plan.windows, (1.10, 1.35), strict=True):
        text = (ws_ctx.workspace.root / win["coords"]).read_text().splitlines()
        def xyz(line):
            return [float(line[20:28]), float(line[28:36]), float(line[36:44])]
        a, b = xyz(text[2]), xyz(text[3])
        d = math.dist(a, b) * 10
        assert d == pytest.approx(target, abs=2e-2)  # %8.3f gro precision
        assert xyz(text[4]) == xyz(MINI_GRO.splitlines()[4])  # others untouched


def test_a_displacement_moves_its_rigid_group(ws_ctx):
    ws = ws_ctx.workspace
    gro = ws.root / "rigid.gro"
    gro.write_text(
        "t\n"
        "4\n"
        "    1MG      MG    1   1.000   1.000   1.000\n"
        "    1AKG     O3    2   1.200   1.000   1.000\n"
        "    1AKG     C2    3   1.300   1.100   1.000\n"
        "    1SOL     OW    4   2.000   2.000   2.000\n"
        "   5.00000   5.00000   5.00000\n")
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "coords": "rigid.gro", "pair": [1, 2], "pair_label": "Mg-O3",
        "targets_a": [4.0], "rigid_group": [2, 3], "output_stage": "rg"})
    assert obs.ok, obs.summary
    out = (ws.root / obs.windows[0]["coords"]).read_text().splitlines()
    def xyz(i):
        ln = out[1 + i]
        return [float(ln[20:28]), float(ln[28:36]), float(ln[36:44])]
    o3, c2, ow = xyz(2), xyz(3), xyz(4)
    # mobile at target 4 A = 0.4 nm along +x from anchor
    assert abs(o3[0] - 1.4) < 1e-6 and abs(o3[1] - 1.0) < 1e-6
    # group partner translated by the SAME vector (internal geometry preserved)
    assert abs(c2[0] - 1.5) < 1e-6 and abs(c2[1] - 1.1) < 1e-6
    d_int = sum((a - b) ** 2 for a, b in zip(o3, c2, strict=True)) ** 0.5
    assert abs(d_int - (0.02 ** 0.5)) < 1e-6      # unchanged internal distance
    # non-group atom untouched
    assert ow == [2.0, 2.0, 2.0]


RIGID_GRO = ("t\n4\n"
             "    1MG      MG    1   1.000   1.000   1.000\n"
             "    1AKG     O3    2   1.200   1.000   1.000\n"
             "    1AKG     C2    3   1.300   1.100   1.000\n"
             "    1SOL     OW    4   2.000   2.000   2.000\n"
             "   5.00000   5.00000   5.00000\n")


# a rigid group must move with the atom displaced, and never hold the anchor
@pytest.mark.parametrize("group", [[3], [1, 2]])
def test_a_rigid_group_without_the_mobile_atom_or_with_the_anchor_is_refused(ws_ctx, group):
    (ws_ctx.workspace.root / "rigid.gro").write_text(RIGID_GRO)
    bad = REGISTRY.call("snapshot_select", ws_ctx, {
        "coords": "rigid.gro", "pair": [1, 2], "pair_label": "x",
        "targets_a": [4.0], "rigid_group": group, "output_stage": "rg"})
    assert bad.ok is False


def _write_trr(path, structure, n_frames=5):
    mda = pytest.importorskip("MDAnalysis")
    import numpy as np

    u = mda.Universe(str(structure))
    with mda.Writer(str(path), n_atoms=len(u.atoms)) as w:
        for i in range(n_frames):
            u.atoms.positions = u.atoms.positions + np.array([0.1, 0.0, 0.0])
            u.trajectory.ts.time = 10.0 * i
            w.write(u.atoms)


def test_snapshots_are_picked_evenly_spaced_or_by_index(ws_ctx):
    ws = ws_ctx.workspace
    inputs = ws.stage("inputs")
    (inputs / "ref.gro").write_text(MINI_GRO)
    _write_trr(inputs / "ref.trr", inputs / "ref.gro", n_frames=5)
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "structure": "01_inputs/ref.gro", "trajectory": "01_inputs/ref.trr", "n_frames": 3,
    })
    assert obs.ok, obs.summary
    assert obs.n_total == 5 and [f["index"] for f in obs.frames] == [0, 2, 4]
    assert [f["time_ps"] for f in obs.frames] == [0.0, 20.0, 40.0]
    for f in obs.frames:
        assert (ws.root / f["path"]).exists() and f["path"].startswith("02_frames/")
    assert {a.role for a in obs.artifacts} == {"structure", "snapshot"}


def test_a_frame_the_trajectory_does_not_have_is_refused(ws_ctx):
    inputs = ws_ctx.workspace.stage("inputs")
    (inputs / "ref.gro").write_text(MINI_GRO)
    _write_trr(inputs / "ref.trr", inputs / "ref.gro", n_frames=5)
    explicit = REGISTRY.call("snapshot_select", ws_ctx, {
        "structure": "01_inputs/ref.gro", "trajectory": "01_inputs/ref.trr", "frames": [1, 9]})
    assert explicit.ok is False


def _run_stage(ws_ctx, name, **call):
    """A stage's run through the one run tool, waited for and collected."""
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": name, **call})
    assert obs.ok, obs.summary
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 20})
    return obs, collected


@pytest.mark.parametrize("unread_energy", [False, True])
def test_a_snapshot_of_a_coupled_run_is_one_step_cut_from_both_engines(
        ws_ctx, unread_energy, monkeypatch):
    """The frame nearest a target in the settled part, written as GEOMETRY for CPMD and .gro for
    GROMACS from a step both stored, and the run's own numbering of it respected."""
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile

    from myrmidon.core.lineage import stage_run as collected_run
    from myrmidon.engines.mimic.trajectory import frame_rows, trajectory_steps

    cpmd = Path(__file__).parents[2] / "fixtures" / "cpmd"
    coupled_study(ws_ctx, [{"name": "hot", "kind": "dynamics", "regime": "qmmm",
                             "ensemble": "NVE", "steps": 20, "qm_region": REGION}])
    ws = ws_ctx.workspace
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "hot"}).ok
    assert _run_stage(ws_ctx, "hot")[1].ok
    wrote = collected_run(ws, "hot")[0]
    roles = {a.role: ws.resolve(a.path) for a in wrote}
    roles["trajectory"] = next(ws.resolve(a.path) for a in wrote if a.path.endswith(".trr"))
    roles["qm_trajectory"].write_text((cpmd / "acetone_coupled.TRAJECTORY_4atoms").read_text())
    roles["energies"].write_text((cpmd / "acetone_coupled.ENERGIES").read_text())
    if unread_energy:
        with roles["energies"].open("a") as fh:
            fh.write("\n21 0 unread\n")
    positions = np.arange(12.0).reshape(4, 3)
    with TRRFile(str(roles["trajectory"]), "w") as fh:
        for step in (0, 10):
            fh.write(positions + step, positions, positions, np.eye(3) * 3.0, step, 0.01 * step,
                     0.0, 4)
    atoms = "".join(f"    1ACT     C{i}{i:5d}   0.100   0.100   0.100\n" for i in range(1, 5))
    gro = ws.stage("input") / "four.gro"
    gro.write_text(f"four atoms\n    4\n{atoms}   3.00000   3.00000   3.00000\n")
    assert trajectory_steps(roles["qm_trajectory"]) == [1, 11]
    # steps 1 and 11 are at 0.111 and a higher temperature in the fixture: nearest 0 is step 1
    raw = {"structure": ws.relpath(gro), "trajectory": ws.relpath(roles["trajectory"]),
           "qm_trajectory": ws.relpath(roles["qm_trajectory"]),
           "energies": ws.relpath(roles["energies"]), "target_temperature_k": 0.0}
    from dataclasses import replace

    from myrmidon.analysis import tools_snapshot
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.engines.registry import adapter, adapters

    extra = replace(adapter("cpmd"), name="another_engine")
    monkeypatch.setattr(tools_snapshot, "adapters", lambda: (*adapters(), extra))
    previous = next(e for e in ws.ledger.events() if e.tool == "stage_run" and e.inputs)
    inputs = [a for a in previous.inputs if a.role.split(".")[-1] != "structure"]
    inputs.append(ArtifactRef.from_path(gro, "inputs.structure", root=ws.root))
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=inputs,
        params={"stage": "stored"}, knowledge_refs=["stage:stored"]))
    ws.ledger.append(ProvenanceEvent(tool="job_status",
        knowledge_refs=[f"collects:{submission}"],
        outputs=[ArtifactRef.from_path(roles[name], name, root=ws.root)
                 for name in ("trajectory", "qm_trajectory", "energies")]))
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "run": f"stored@{submission}", "target_temperature_k": 0.0})
    raw["engine"] = "cpmd"
    assert obs.ok, obs.summary
    assert ("READER_DATA_UNREAD" in {f.id for f in obs.findings}) == unread_energy
    (frame,) = obs.frames
    assert frame["step"] == 1
    written = [[float(v) for v in line.split()]
               for line in ws.resolve(frame["geometry"]).read_text().splitlines()]
    rows = frame_rows(roles["qm_trajectory"], 1)
    assert np.allclose(written, rows, atol=1e-11) and len(written) == 4
    # the .gro is the GROMACS half's frame of that step: its coordinates, in Å from nm
    lines = ws.resolve(frame["structure"]).read_text().splitlines()
    assert float(lines[2][20:28]) == pytest.approx(positions[0, 0], abs=1e-3)
    assert {"geometry", "structure", "snapshot"} <= {a.role for a in obs.artifacts}
    # a stride the two do not share leaves nothing to cut
    with TRRFile(str(roles["trajectory"]), "w") as fh:
        fh.write(positions, positions, positions, np.eye(3) * 3.0, 7, 0.07, 0.0, 4)
    apart = REGISTRY.call("snapshot_select", ws_ctx, raw)
    assert not apart.ok
    assert ("READER_DATA_UNREAD" in {f.id for f in apart.findings}) == unread_energy
    # a stage with no RESTART line would never read it; and what is cut from a structure outside
    # the system descends from nothing the mandate approved
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "hot", "snapshot": frame["geometry"],
                                              "preview": True})
    assert {f.id for f in blocking(run)} >= {"STAGE_SNAPSHOT_UNREAD", "MANDATE_SYSTEM"}, run.summary

