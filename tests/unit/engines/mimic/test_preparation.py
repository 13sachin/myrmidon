import pytest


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

    from tests.unit.tools.test_analysis import MINI_GRO, _write_trr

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


# (the selection made last, the structure the stage starts from, what stops it): which atoms
# are quantum is the approved mandate's selection, and CPMD takes them from the coordinates
# that selection read while GROMACS takes the rest from the structure
REGIONS = [
    (["add resname is ACT"], _selected_on, []),
    (["add resname is ACT"], _moved, ["QM_REGION_ON_OTHER_COORDINATES"]),
    (["add resname is ACT", "add resid is 2"], _selected_on, ["QM_SELECTION_NOT_APPROVED"]),
]


@pytest.mark.parametrize("selections,structure,said", REGIONS)
def test_a_coupled_stage_starts_on_the_approved_region_and_its_coordinates(
        ws_ctx, selections, structure, said):
    from tests.conftest import _qmmm, _select_on, coupled_study

    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.mimic.preparation import prepare_findings

    coupled_study(ws_ctx, [_qmmm("first")])
    _select_on(ws_ctx, GRO, selections=selections)
    spec = read_protocol(ws_ctx.workspace)
    found = prepare_findings(ws_ctx, spec, spec.stages[0], structure(ws_ctx))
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
