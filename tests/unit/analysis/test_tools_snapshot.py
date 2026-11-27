from pathlib import Path

import pytest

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
    ({"run": "a@event", "inputs": {"tpr": "a.tpr"}}, False),
    ({"qm_trajectory": "TRAJECTORY", "engine": "cpmd",
      "inputs": {"cpmd_input": "a.inp", "tpr": "a.tpr"}}, True),
    ({"qm_trajectory": "TRAJECTORY", "inputs": {"topology": "a.top"}}, False),
    ({"qm_trajectory": "TRAJECTORY", "inputs": {"tpr": "a.tpr"}}, False),
    ({"qm_trajectory": "TRAJECTORY", "inputs": {"cpmd_input": "a.inp"}}, False),
    ({"qm_trajectory": "TRAJECTORY"}, False),
    ({"qm_trajectory": "TRAJECTORY", "structure": "a.gro"}, False),
    ({"qm_trajectory": "TRAJECTORY", "trajectory": "a.trr"}, False),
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



def test_native_snapshot_dispatch_records_exact_source_inputs(ws_ctx, engine, monkeypatch):
    import shutil
    from dataclasses import replace

    from myrmidon.analysis import tools_snapshot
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
    monkeypatch.setattr(tools_snapshot, "adapters", lambda: (*adapters(), extra))
    obs = REGISTRY.call("snapshot_select", ws_ctx, {"run": f"stored@{submission}", "frames": [1]})
    assert obs.ok, obs.summary
    assert obs.frames[0]["source"]["engine"] == "cpmd"
    assert {"geometry", "structure", "snapshot"} <= {a.role for a in obs.artifacts}
    event = list(ws.ledger.events())[-1]
    assert {a.sha256 for a in event.inputs} == {a.sha256 for a in [*inputs, native_ref]}
