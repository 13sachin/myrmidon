import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from myrmidon.core.observation import Observation, model_view
from myrmidon.engines.mimic.adapter import (
    ADAPTER,
    OBSERVABLE_READERS,
    _boundary_atoms,
    _stage_text,
)
from myrmidon.engines.registry import StageRender

CPMD = Path(__file__).parents[3] / "fixtures" / "cpmd"
COUPLED = Path(__file__).parents[3] / "fixtures" / "mimic_stage" / "coupled_excerpt"


@pytest.fixture
def coupled_log(ws_ctx):
    """A real coupled production's log in a study, the first 82 steps and its closing lines,
    with the DIPOLE file it wrote beside it (tests/fixtures/mimic_stage/README.md)."""
    stage = ws_ctx.workspace.stage("run")
    for name in ("cpmd.out", "DIPOLE"):
        shutil.copy(COUPLED / name, stage / name)
    return ws_ctx, ws_ctx.workspace.relpath(stage / "cpmd.out")


@pytest.mark.parametrize("name", list(OBSERVABLE_READERS))
def test_each_quantity_the_adapter_declares_is_read_from_the_recorded_log(coupled_log, name):
    ctx, log = coupled_log
    found = ADAPTER.observable_reader(name).series(ctx, SimpleNamespace(log_file=log))
    assert (found.ok, len(found.series[""].values)) == (True, 82)


def test_a_property_no_log_states_has_no_reader():
    assert ADAPTER.observable_reader("rmsd") is None


# (a property, whether segments' logs one after another state it as one log does)
@pytest.mark.parametrize("name,joined", [("temperature", True), ("dipole_moment", True),
                                         ("conserved_energy", False)])
def test_a_slope_over_steps_is_not_read_from_segments_logs_joined(name, joined):
    assert ADAPTER.observable_reader(name).over_segments is joined


def test_the_cut_bonds_are_read_from_the_partition_recorded_for_the_stage(tmp_path, pp_potentials):
    """A stage rendered from a partition (its CPMD input, the record the partition wrote
    beside it, as qm_region writes them) states the region's cut bonds."""
    from myrmidon.engines.mimic.partition_record import region_chemistry

    for header in pp_potentials.iterdir():
        if header.name != "README.md":
            shutil.copyfile(header, tmp_path / header.name)
    source = tmp_path / "qm.inp"
    source.write_text("&CPMD\n&END\n&SYSTEM\n CHARGE\n 0\n&END\n"
                      "&ATOMS\n*C_MT_BLYP.psp\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n")
    chemistry, _ = region_chemistry({}, 0, ["add resname is LIG", "add-bound resid is 5"], {})
    source.with_name("qm.inp.myrmidon.json").write_text(json.dumps(
        {"written_by": "qm_region", **chemistry}))
    stage = SimpleNamespace(qm_region=SimpleNamespace(charge=0, multiplicity=1))
    rendered = _stage_text(StageRender(stage, {}, {}, [], {"cpmd_input": source}))
    assert rendered.sidecar["cut_bonds"] == 1


@pytest.mark.parametrize("text", ["{", "[]"])
def test_unread_boundary_metadata_keeps_independent_pp_count_evidence(tmp_path, text,
                                                                    pp_potentials):
    for header in pp_potentials.iterdir():
        if header.name != "README.md":
            shutil.copyfile(header, tmp_path / header.name)
    source = tmp_path / "qm.inp"
    source.write_text("&CPMD\n&END\n&SYSTEM\n CHARGE\n 0\n&END\n"
                      "&ATOMS\n*C_MT_BLYP.psp\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n")
    side = source.with_name(source.name + ".myrmidon.json")
    side.write_text(text)
    reading = _boundary_atoms(source)
    assert reading.value is None
    assert reading.unread[0].section == "boundary atoms"
    stage = SimpleNamespace(qm_region=SimpleNamespace(charge=0, multiplicity=1))
    rendered = _stage_text(StageRender(stage, {}, {}, [], {"cpmd_input": source}))
    assert rendered.sidecar["electrons"] == 4
    assert rendered.sidecar["electrons_all"] == 6
    view = model_view(Observation(ok=True, summary="rendered", findings=rendered.findings))
    unread = [f for f in view["findings"] if f["id"] == "READER_DATA_UNREAD"]
    assert unread[0]["details"]["file"] == str(side)
    assert unread[0]["details"]["first_row"] == text
    side.write_text('{"boundary_atoms": []}')
    known = _stage_text(StageRender(stage, {}, {}, [], {"cpmd_input": source}))
    assert known.sidecar["electrons"] == 4
    assert known.sidecar["electrons_all"] == 6


def test_absent_boundary_metadata_and_explicit_empty_selection_are_readable(tmp_path):
    source = tmp_path / "qm.inp"
    reading = _boundary_atoms(source)
    assert reading.value is False and not reading.unread
    source.with_name(source.name + ".myrmidon.json").write_text('{"boundary_atoms": []}')
    reading = _boundary_atoms(source)
    assert reading.value is False and not reading.unread


@pytest.mark.parametrize("boundary,valence,total", [(False, 24, 32), (True, 24, 32)])
def test_a_sidecars_electrons_are_the_valence_count_with_all_electrons_beside(
        tmp_path, boundary, valence, total, pp_potentials):
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from myrmidon.engines.mimic.adapter import ADAPTER
    from myrmidon.engines.registry import StageRender

    prepqm = Path(__file__).parents[3] / "fixtures" / "mimicpy"
    for header in pp_potentials.iterdir():
        if header.name != "README.md":
            shutil.copyfile(header, tmp_path / header.name)
    inp = tmp_path / "input.inp"
    inp.write_text((prepqm / "prepqm_acetone.inp").read_text())
    inp.with_name(inp.name + ".myrmidon.json").write_text(json.dumps({"boundary_atoms": boundary}))
    stage = SimpleNamespace(qm_region=SimpleNamespace(charge=0, multiplicity=None))
    rendered = ADAPTER.stage_text(StageRender(stage, {}, {}, [], {"cpmd_input": inp}))
    assert rendered.sidecar["electrons"] == valence
    assert rendered.sidecar["electrons_all"] == total


def test_the_element_guess_check_is_declared_with_its_sources():
    check = next(check for check in ADAPTER.checks if check.id == "QM_ELEMENT_GUESS_DIFFERS")
    assert check.sources
    assert not check.stops


@pytest.fixture
def restarting_input(ws_ctx, monkeypatch):
    from myrmidon.core import mandate as mandates
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    inp = ws.root / "next.inp"
    inp.write_text("&CPMD\n RESTART WAVEFUNCTION\n&END\n&MIMIC\n PATHS\n 1\n .\n"
                   "&END\n&SYSTEM\n CHARGE\n 0\n MULTIPLICITY\n 1\n&END\n")
    restart = ws.root / "previous.restart"
    restart.write_text("recorded wavefunction")
    tpr = ws.root / "next.tpr"
    tpr.write_text("compiled input")
    ws.ledger.append(ProvenanceEvent(tool="inputset_apply",
        knowledge_refs=["inputset:dynamics@v1", "stage:next"],
        outputs=[ArtifactRef.from_path(inp, "cpmd_input", root=ws.root)]))
    submitted = ProvenanceEvent(tool="stage_run", knowledge_refs=["stage:previous"])
    ws.ledger.append(submitted)
    ws.ledger.append(ProvenanceEvent(tool="job_status",
        knowledge_refs=[f"collects:{submitted.event_id}"],
        outputs=[ArtifactRef.from_path(restart, "restart", root=ws.root)]))
    stage = SimpleNamespace(name="next", kind="dynamics", scan=None)
    mandate = SimpleNamespace(system=SimpleNamespace(files=[]), method=SimpleNamespace(
        stage=lambda name: stage, starts_from=lambda stage: SimpleNamespace(name="previous")))
    monkeypatch.setattr(mandates, "read_mandate", lambda ws: mandate)
    return inp, tpr, restart


def test_input_check_resolves_the_recorded_predecessors_restart(ws_ctx, restarting_input):
    inp, tpr, _ = restarting_input
    checked = ADAPTER.input_findings(ws_ctx, inp.name, inp, tpr.name)
    assert "CPMD_RESTART_FILE_MISSING" not in {f.id for f in checked.findings}


def test_input_check_refuses_a_resolved_restart_missing_on_disk(ws_ctx, restarting_input):
    inp, tpr, restart = restarting_input
    restart.unlink()
    checked = ADAPTER.input_findings(ws_ctx, inp.name, inp, tpr.name)
    assert "INPUT_MISSING_RESTART" in {f.id for f in checked.findings}


def test_input_check_refuses_a_resolved_restart_with_changed_bytes(ws_ctx, restarting_input):
    inp, tpr, restart = restarting_input
    restart.write_text("different wavefunction")
    checked = ADAPTER.input_findings(ws_ctx, inp.name, inp, tpr.name)
    assert "RESTART_NOT_AS_RECORDED" in {f.id for f in checked.findings}


def test_unrecorded_input_does_not_borrow_a_stages_restart(ws_ctx, restarting_input):
    inp, tpr, _ = restarting_input
    other = inp.with_name("unrecorded.inp")
    other.write_text(inp.read_text() + "\n")
    checked = ADAPTER.input_findings(ws_ctx, other.name, other, tpr.name)
    assert "CPMD_RESTART_FILE_MISSING" in {f.id for f in checked.findings}


def test_a_coupled_logs_series_are_stated_with_their_units():
    cpmd = Path(__file__).parents[3] / "fixtures" / "cpmd"
    found = ADAPTER.log_series(cpmd / "mimic_nve_finished.out")
    assert {name: unit for name, (_, unit) in found.items()} == {
        "temperature": "K", "potential_energy": "Ha", "conserved_energy": "Ha"}



def test_capped_species_parity_uses_actual_valence(tmp_path, pp_potentials):
    for header in pp_potentials.iterdir():
        if header.name != "README.md":
            shutil.copyfile(header, tmp_path / header.name)
    source = tmp_path / "qm.inp"
    source.write_text("&CPMD\n&END\n&SYSTEM\n CHARGE\n 1\n&END\n"
                      "&ATOMS\n*C_MT_BLYP\n LMAX=P\n 2\n 0 0 0\n 1 0 0\n"
                      "*C_CAP_BLYP_KOMIN\n LMAX=P\n 1\n 2 0 0\n&END\n")
    stage = SimpleNamespace(qm_region=SimpleNamespace(charge=1, multiplicity=1))
    rendered = _stage_text(StageRender(stage, {}, {}, [], {"cpmd_input": source}))
    assert (rendered.sidecar["electrons"], rendered.sidecar["electrons_all"]) == (8, 17)
    assert "QM_MULTIPLICITY_PARITY" not in {f.id for f in rendered.findings}
    assert [row["metadata"]["valence"] for row in
            rendered.sidecar["pseudopotentials"]] == [4, 1]
