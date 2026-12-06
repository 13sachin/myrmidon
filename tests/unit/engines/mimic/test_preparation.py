import pytest
from tests.conftest import _spin_open, _unreadable


def test_unread_partition_charge_keeps_its_source(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.engines.mimic.preparation import _sidecar_charge

    path = ws_ctx.workspace.root / "region.json"
    path.write_text("{")
    partition = SimpleNamespace(outputs=[SimpleNamespace(role="provenance", path="region.json")])
    charge, findings = _sidecar_charge(ws_ctx.workspace, partition)
    assert charge is None
    assert findings[0].details["file"] == "region.json"
    assert findings[0].details["first_row"] == "{"
    path.write_text('{"charge": 0}')
    assert _sidecar_charge(ws_ctx.workspace, partition) == (0, [])
    path.write_text('{"charge": null}')
    assert _sidecar_charge(ws_ctx.workspace, partition) == (None, [])


def test_scan_input_selection_retains_failed_trajectory_reads(ws_ctx, monkeypatch):
    from types import SimpleNamespace

    from tests.unit.analysis.test_snapshots import MINI_GRO, _write_trr

    from myrmidon.core import lineage
    from myrmidon.engines.mimic.preparation import stage_inputs

    root = ws_ctx.workspace.root
    (root / "system.gro").write_text(MINI_GRO)
    _write_trr(root / "valid.trr", root / "system.gro", n_frames=2)
    # An absent preferred trajectory must not hide why the next one was chosen.
    outputs = [SimpleNamespace(path=p, role="trajectory") for p in ("missing.xtc", "valid.trr")]
    monkeypatch.setattr(lineage, "stage_run", lambda *args: (outputs, None))
    monkeypatch.setattr(lineage, "stage_parameters", lambda *args: (None, None))
    monkeypatch.setattr(lineage, "system_file", lambda *args: None)
    spec = SimpleNamespace(
        system=SimpleNamespace(files=[SimpleNamespace(path="system.gro", kind="structure")]),
        starts_from=lambda stage: SimpleNamespace(name="prior"))
    stage = SimpleNamespace(name="scan", kind="single_point_calculation",
                            scan=SimpleNamespace(parameter="frames"))
    chosen, findings = stage_inputs(ws_ctx, spec, stage, {}, False)
    assert chosen["trajectory"] == "valid.trr"
    assert findings[0].details["file"] == "missing.xtc"
    assert findings[0].details["section"] == "trajectory frames"


GRO = "01_input/acetone_equilibrated.gro"


def _selected_on(ws_ctx) -> str:
    """The coordinates the selection read."""
    return GRO


def _moved(ws_ctx) -> str:
    """The selection's coordinates as another frame of them: other bytes, the same atoms."""
    other = ws_ctx.workspace.stage("elsewhere") / "other.gro"
    text = ws_ctx.workspace.resolve(GRO).read_text()
    other.write_text("another frame\n" + text.split("\n", 1)[1])
    return ws_ctx.workspace.relpath(other)


def _as_recorded(text: str) -> str:
    """The region's chemistry as the partition recorded it: acetone, neutral, a singlet."""
    return text


ACT = ["add resname is ACT"]

# (what the stage's region states over the conftest's, the chemistry record the selection
# left, the researcher's locks, the selection made last, the structure the stage starts from,
# what stops it): which atoms are quantum is the approved mandate's selection, and CPMD takes
# them from the coordinates that selection read while GROMACS takes the rest from the
# structure; a charge the atoms do not carry runs only on a lock that states it; a charge or
# spin no stage or lock settles is the researcher's to answer; a record that cannot be read is
# said, never read as clean
REGIONS = [
    ({}, _as_recorded, {}, ACT, _selected_on, []),
    ({}, _as_recorded, {}, ACT, _moved, ["QM_REGION_ON_OTHER_COORDINATES"]),
    ({}, _as_recorded, {}, [*ACT, "add resid is 2"], _selected_on,
     ["QM_SELECTION_NOT_APPROVED"]),
    ({"charge": -1}, _as_recorded, {}, ACT, _selected_on, ["QM_CHARGE_DISAGREES"]),
    ({"charge": -1}, _as_recorded, {"first.qm_region": {"multiplicity": 1}}, ACT, _selected_on,
     ["QM_CHARGE_DISAGREES"]),
    ({"charge": -1}, _as_recorded, {"first.qm_region.charge": -1}, ACT, _selected_on, []),
    ({"charge": -1}, _as_recorded, {"*.qm_region.charge": -1}, ACT, _selected_on, []),
    ({"charge": None}, _as_recorded, {}, ACT, _selected_on, ["QM_REGION_OPEN"]),
    ({}, _spin_open, {}, ACT, _selected_on, ["QM_REGION_OPEN"]),
    ({"multiplicity": 1}, _spin_open, {}, ACT, _selected_on, []),
    ({"multiplicity": 1}, _unreadable, {}, ACT, _selected_on, ["READER_DATA_UNREAD"]),
]


@pytest.mark.parametrize("region,record,locks,selections,structure,said", REGIONS)
def test_a_coupled_stage_starts_on_the_approved_region_and_its_coordinates(
        ws_ctx, region, record, locks, selections, structure, said):
    from tests.conftest import _qmmm, _select_on, coupled_study

    from myrmidon.core.mandate import LockRule
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.mimic.preparation import prepare_findings

    coupled_study(ws_ctx, [_qmmm("first")])
    selected = _select_on(ws_ctx, GRO, selections=selections)
    side = ws_ctx.workspace.resolve(next(a.path for a in selected.artifacts
                                         if a.role == "provenance"))
    side.write_text(record(side.read_text()))
    spec = read_protocol(ws_ctx.workspace)
    stage = spec.stages[0]
    stage.qm_region = stage.qm_region.model_copy(update=region)
    found = prepare_findings(ws_ctx, spec, stage, structure(ws_ctx),
                             [LockRule(said="the researcher's", locks=locks)])
    assert [f.id for f in found] == said


# (bytes added to the prepared run input, what stops the run): a compiled seed runs on the
# copies its preparation made, each standing for its pin, or it is prepared again
SEED_COPIES = [(b"", []), (b"edited", ["SEED_PREPARATION_CHANGED"])]


@pytest.mark.parametrize("added,said", SEED_COPIES)
def test_a_compiled_seed_runs_only_on_its_unchanged_prepared_copies(ws_ctx, added, said):
    from tests.unit.engines.mimic.test_supplied import supplied_stage

    from myrmidon.engines.mimic.preparation import stage_inputs
    from myrmidon.execution.seed import prepare_compiled

    stage = supplied_stage(ws_ctx)
    prepared = prepare_compiled(ws_ctx, stage, {}, []).files
    with ws_ctx.workspace.resolve(prepared["tpr"]).open("ab") as copy:
        copy.write(added)
    _, findings = stage_inputs(ws_ctx, None, stage, prepared, False)
    assert [f.id for f in findings] == said


def _its_selection(ws, index: str) -> None:
    """The approved selection as the conftest's study pins it: the partition's sele.dat."""


def _its_index(ws, index: str) -> str:
    """The approved selection's partition pinned by the index it wrote."""
    return index


def _a_copy_of_its_index(ws, index: str) -> str:
    """The approved atoms in an index file no call of the study wrote."""
    copy = ws.root / "01_input" / "qm_atoms.ndx"
    copy.write_text(ws.resolve(index).read_text())
    return ws.relpath(copy)


def _a_topology(ws, index: str) -> str:
    """A file no call wrote that is no index: its groups hold no atom numbers."""
    itp = ws.root / "01_input" / "qm.itp"
    itp.write_text("[ moleculetype ]\n; name nrexcl\nACT 3\n")
    return ws.relpath(itp)


# (what the mandate pins as the QM selection, whether the stage's partition resolved other
# QMatoms than the approved one, what stops it): a file a partition wrote stands for all that
# partition selected, so its index and its sele.dat approve the same commands resolving to the
# same atoms; the same commands resolving to other atoms are another region; a file no call
# wrote is its QMatoms group, or else its commands, which a topology's lines are not
APPROVED_SELECTIONS = [
    (_a_topology, False, ["QM_SELECTION_NOT_APPROVED"]),
    (_its_selection, False, []),
    (_its_index, False, []),
    (_a_copy_of_its_index, False, []),
    (_its_selection, True, ["QM_SELECTION_NOT_APPROVED"]),
    (_its_index, True, ["QM_SELECTION_NOT_APPROVED"]),
    (_a_copy_of_its_index, True, ["QM_SELECTION_NOT_APPROVED"]),
]


@pytest.mark.parametrize("pinned,other_atoms,said", APPROVED_SELECTIONS)
def test_qm_selection_checks_both_commands_and_resolved_qmatoms(
        ws_ctx, pinned, other_atoms, said):
    from tests.conftest import _qmmm, _select_on, coupled_study

    from myrmidon.core.simulation import SystemFile, read_protocol
    from myrmidon.engines.mimic.preparation import prepare_findings

    coupled_study(ws_ctx, [_qmmm("first")])
    ws = ws_ctx.workspace
    first = next(ev for ev in ws.ledger.events() if ev.tool == "qm_region" and ev.ok)
    path = pinned(ws, next(a.path for a in first.outputs if a.role == "index"))
    selected = _select_on(ws_ctx, GRO, selections=ACT)
    if other_atoms:
        ndx = ws.resolve(next(a.path for a in selected.artifacts if a.role == "index"))
        ndx.write_text("[ System ]\n1 2 3\n[ QMatoms ]\n999\n")
    spec = read_protocol(ws)
    if path is not None:
        spec.system.files = [SystemFile(path=path, kind="qm_selection")
                             if f.kind == "qm_selection" else f for f in spec.system.files]
    found = prepare_findings(ws_ctx, spec, spec.stages[0], _selected_on(ws_ctx))
    assert [f.id for f in found] == said

