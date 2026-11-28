"""A fit's tables: parsers on real-format .itp text, and the charge and bonded diffs."""


import pytest

from myrmidon.engines.gromacs.itp import parse_itp_atoms, parse_itp_bonded
from myrmidon.orchestration.fit_report import bonded_diff, charge_diff


@pytest.mark.parametrize("selector,value", [("time_ps", 0.), ("target_temperature_k", 300.)])
def test_snapshot_selection_mode_survives_in_the_fit_report(ws_ctx, selector, value):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.fit_report import build_fit_report

    path = ws_ctx.workspace.root / "snapshots.json"
    path.write_text("[]")
    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="snapshot_select", params={
        "trajectory": "frames.trr", selector: value, "run": "md@ev-source",
        "segment": "ev-segment"},
        outputs=[ArtifactRef.from_path(path, "snapshot", root=ws_ctx.workspace.root)]))
    record, = build_fit_report(ws_ctx.workspace)["reference"]["snapshot_selections"]
    assert (record[selector], record["run"], record["segment"]) == (
        value, "md@ev-source", "ev-segment")

# real mimicpy output layout (a ligand itp from a metalloenzyme fit): mixed row formats,
# comments after ';', funct-9 dihedrals with one row per multiplicity
ORIG = """; original
[ moleculetype ]
;name nrexcl
 NDP 3

[ atoms ]
;   nr  type  resi  res  atom  cgnr  charge  mass
     1 NDP_CA   1 NDP  C6N   1  -0.2000  12.010 ; qtot -0.2
     2 NDP_H4   1 NDP  H26   2   0.1733   1.008
     3 NDP_CA   1 NDP  C5N   3  -0.2000  12.010

[ bonds ]
;   ai  aj funct  r  k
     1  2  1  1.0890e-01  2.8577e+05 ; C6N - H26
     1  3  1  1.3980e-01  3.8585e+05 ; C6N - C5N

[ angles ]
     1  3  2  1  1.1988e+02  4.0334e+02

[ dihedrals ] ; propers
     1  2  3  1  9  0.00  0.50000  1
     1  2  3  1  9  180.00  1.00000  2

[ moleculetype ]
 AKG 3
[ atoms ]
     1 AKG_c  1 AKG  C1  1  0.8000  12.010
[ bonds ]
     1  1  1
"""
FITTED = ORIG.replace("-0.2000  12.010 ; qtot -0.2", "-0.246791  12.010") \
    .replace("1.3980e-01  3.8585e+05", "0.1398       96462.5") \
    .replace("180.00  1.00000  2", "180.00  0.80000  2") \
    .replace("C1  1  0.8000", "C1  1  0.7500")


def test_parse_itp_atoms_and_bonded_real_layout():
    atoms = parse_itp_atoms(ORIG).value
    assert list(atoms) == ["NDP", "AKG"]
    assert atoms["NDP"][0] == {"nr": 1, "type": "NDP_CA", "name": "C6N", "charge": -0.2}
    bonded = parse_itp_bonded(ORIG).value
    assert bonded["NDP"]["bonds"][(1, 3, 1, 0)] == [0.1398, 385850.0]
    assert bonded["NDP"]["angles"][(1, 3, 2, 1, 0)] == [119.88, 403.34]
    # both multiplicities kept, disambiguated by occurrence
    assert bonded["NDP"]["dihedrals"][(1, 2, 3, 1, 9, 0)] == [0.0, 0.5, 1.0]
    assert bonded["NDP"]["dihedrals"][(1, 2, 3, 1, 9, 1)] == [180.0, 1.0, 2.0]
    # a bond row without parameters (force-field types) is not a fitted term
    assert "AKG" not in bonded


def test_charge_and_bonded_diff():
    c = charge_diff(parse_itp_atoms(ORIG).value, parse_itp_atoms(FITTED).value)
    assert c["n_atoms_compared"] == 4 and c["n_changed"] == 2
    assert c["rows"][0]["atom"] == "C1" and c["rows"][0]["dq"] == pytest.approx(-0.05)
    assert c["max_abs_dq"] == pytest.approx(0.05)
    assert {t["type"] for t in c["by_type"]} == {"AKG_c", "NDP_CA"}
    b = bonded_diff(parse_itp_bonded(ORIG).value, parse_itp_bonded(FITTED).value,
                    parse_itp_atoms(FITTED).value,
                    floor_fraction=0.25)
    assert b["n_terms_compared"] == 5 and b["n_changed"] == 2
    kb = next(r for r in b["rows"] if r["section"] == "bonds")
    assert kb["atoms"] == "C6N-C5N" and kb["param"] == "kb"
    assert kb["rel_change"] == pytest.approx(-0.75) and kb["at_floor"] is True
    kd = next(r for r in b["rows"] if r["section"] == "dihedrals")
    assert kd["param"] == "kd" and kd["before"] == 1.0 and kd["after"] == 0.8
    assert b["n_at_floor"] == 1 and b["changed_by_section"] == {"bonds": 1, "dihedrals": 1}


def _force_events(ws_ctx, observables):
    """A force comparison measured for each (label, Observable), each its data file."""
    import json

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observable import Measurement
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    events = []
    for label, observable in observables:
        path = ws.stage("analysis") / f"{label}_force_compare.json"
        path.write_text(json.dumps({"label": label, "rmse": 0.01, "ref_rms": 0.05}))
        events.append(ProvenanceEvent(
            tool="observable_measure", params={"property": "force_rmse", "topology": label},
            outputs=[ArtifactRef.from_path(path, "data", root=ws.root)],
            result=Measurement.of(observable)))
    return events


def test_topologies_measured_as_one_observable_are_compared(ws_ctx):
    from myrmidon.core.observable import Observable
    from myrmidon.orchestration.fit_report import _comparison_block

    events = _force_events(ws_ctx, [
        ("stock", Observable(property="force_rmse", over="rerun_stock")),
        ("fitted", Observable(property="force_rmse", over="rerun_fitted"))])
    block = _comparison_block(ws_ctx.workspace.root, events)
    assert (set(block["forces"]), block["not_compared"]) == ({"stock", "fitted"}, [])


def test_a_topology_measured_as_another_observable_is_left_out_and_named(ws_ctx):
    from myrmidon.core.observable import Observable
    from myrmidon.orchestration.fit_report import _comparison_block

    events = _force_events(ws_ctx, [
        ("stock", Observable(property="force_rmse", over="rerun_stock")),
        ("fitted", Observable(property="force_rmse", over="rerun_fitted", target="ligand"))])
    block = _comparison_block(ws_ctx.workspace.root, events)
    assert (set(block["forces"]), [r["topology"] for r in block["not_compared"]]) == (
        {"stock"}, ["fitted"])


def test_an_incomplete_parameter_comparison_is_rendered_without_its_charges(ws_ctx):
    from myrmidon.orchestration.fit_report import build_fit_report, render_fit_report

    data = build_fit_report(ws_ctx.workspace)
    data["rounds"] = [{
        "stage": "fit", "timestamp": "", "clean": True, "notes": [],
        "dataset": {}, "plan": {}, "fit": {},
        "parameters": [{"fitted": {"path": "fitted.itp", "sha256": "a" * 64},
                        "original": {"path": "original.itp", "sha256": "b" * 64},
                        "unread": [{"message": "Unread atom evidence"}]}],
    }]
    assert "> Unread atom evidence" in render_fit_report(data)


def test_a_script_output_directory_is_not_a_minimisation(tmp_path):
    from types import SimpleNamespace

    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.fit_report import _comparison_block

    stage = SimpleNamespace(kind="energy_minimization", scan=SimpleNamespace(parameter="frames",
                                                                             values=[0]))
    mandate = SimpleNamespace(method=SimpleNamespace(stage=lambda name: stage))
    event = ProvenanceEvent(tool="script_run", params={"stage": "scan", "inputs": ["coords.gro"]})
    assert _comparison_block(tmp_path, [event], mandate)["minimisations"] == []


def test_a_stage_execution_requires_its_recorded_reference():
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.fit_report import _booked_stage

    event = ProvenanceEvent(tool="script_run", params={"stage": "reference"})
    assert not _booked_stage(event)


def test_an_alternate_stage_booking_is_recognised_by_its_reference(monkeypatch):
    from dataclasses import replace

    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration.fit_report import _booked_stage

    spec, fn = REGISTRY._tools["stage_run"]
    monkeypatch.setitem(REGISTRY._tools, "other_run", (replace(spec, name="other_run"), fn))
    event = ProvenanceEvent(tool="other_run", knowledge_refs=["stage:run"])
    assert _booked_stage(event)


def test_a_minimisation_reads_inputs_from_recorded_artifact_kinds(tmp_path):
    from types import SimpleNamespace

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.fit_report import _comparison_block

    stage = SimpleNamespace(kind="energy_minimization",
                            scan=SimpleNamespace(parameter="frames", values=[0, 2]))
    mandate = SimpleNamespace(method=SimpleNamespace(stage=lambda name: stage))
    event = ProvenanceEvent(tool="stage_run", knowledge_refs=["stage:scan"], inputs=[
        ArtifactRef(path="system.top", role="inputs.topology", sha256="top", size_bytes=0),
        ArtifactRef(path="frames.xtc", role="inputs.trajectory", sha256="frames", size_bytes=0)])
    assert _comparison_block(tmp_path, [event], mandate)["minimisations"] == [{
        "topology": "system.top", "trajectory": "frames.xtc", "frames": [0, 2],
        "event": event.event_id}]
