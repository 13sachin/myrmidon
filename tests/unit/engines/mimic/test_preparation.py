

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

    from tests.unit.analysis.test_tools_snapshot import MINI_GRO, _write_trr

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
    mandate = SimpleNamespace(
        system=SimpleNamespace(files=[SimpleNamespace(path="system.gro", kind="structure")]),
        method=SimpleNamespace(starts_from=lambda stage: SimpleNamespace(name="prior")))
    stage = SimpleNamespace(name="scan", kind="single_point_calculation",
                            scan=SimpleNamespace(parameter="frames"))
    chosen, findings = stage_inputs(ws_ctx, mandate, stage, {}, False)
    assert chosen["trajectory"] == "valid.trr"
    assert findings[0].details["file"] == "missing.xtc"
    assert findings[0].details["section"] == "trajectory frames"
