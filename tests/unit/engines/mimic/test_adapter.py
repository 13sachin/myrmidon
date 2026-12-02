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
from myrmidon.engines.mimic.simulated import _temperature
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


def _debye(row: str, omega_bohr3: float = 14612.18759) -> float:
    """A DIPOLE row's total dipole in debye: its density (e bohr / bohr^3, the first three
    columns after the step) over the log's cell volume, at 2.541746 D per e bohr."""
    x, y, z = (float(v) for v in row.split()[1:4])
    return (x * x + y * y + z * z) ** 0.5 * omega_bohr3 * 2.541746


# each quantity the adapter declares: its value at the excerpt's first and its 82nd step, as
# cpmd.out's step table, its SUBSYSTEM TEMPERATURES block and DIPOLE state them
OBSERVED = {
    "temperature": (294.8, 297.8),
    "potential_energy": (-248.396, -247.52644),
    "conserved_energy": (-212.416, -212.41627),
    "qm_temperature": (23.61, 34.4),
    "mm_temperature": (295.01, 297.91),
    "dipole_moment": (_debye("1 -7.329018E-05 -8.820418E-05 -1.719347E-04"),
                      _debye("82 -7.051257E-05 -8.267346E-05 -1.696542E-04")),
}


@pytest.mark.parametrize("name", list(OBSERVABLE_READERS))
def test_each_quantity_the_adapter_declares_is_read_from_the_recorded_log(coupled_log, name):
    """A coupled run's series on CPMD's clock: TIMESTEP 10 a.u. between its steps."""
    ctx, log = coupled_log
    found = ADAPTER.observable_reader(name).series(ctx, SimpleNamespace(log_file=log))
    series, (first, last) = found.series[""], OBSERVED[name]
    assert (found.ok, len(series.values), series.values[0], series.values[-1],
            series.time_ps[1] - series.time_ps[0]) == (
        True, 82, pytest.approx(first, rel=1e-6), pytest.approx(last, rel=1e-6),
        pytest.approx(10 * 2.418884326505e-5))


# (a property, whether segments' logs one after another state it as one log does)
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


@pytest.fixture
def restarting_input(ws_ctx, monkeypatch):
    from myrmidon.core import simulation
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
    stage = SimpleNamespace(name="next", kind="molecular_dynamics", scan=None)
    spec = SimpleNamespace(system=SimpleNamespace(files=[]), stage=lambda name: stage,
                           starts_from=lambda stage: SimpleNamespace(name="previous"))
    monkeypatch.setattr(simulation, "read_protocol", lambda ws: spec)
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


# (the seed deck's own &ATOMS, what rendering it on the partition says): the partition's
# species replace a seed's, and a pseudopotential and its channel are physics, so a seed that
# stated its own is told they were replaced
SEED_ATOMS = [
    ("&ATOMS\n*C_SG_BLYP.psp\n LMAX=P\n 1\n 0. 0. 0.\n&END\n", ["SEED_SPECIES_FROM_PARTITION"]),
    ("&CPMD\n MIMIC\n OPTIMIZE GEOMETRY XYZ\n&END\n", []),
]


@pytest.mark.parametrize("atoms,said", SEED_ATOMS)
def test_a_seeds_own_species_replaced_by_the_partitions_are_said(tmp_path, atoms, said):
    from myrmidon.core.simulation import Stage
    from myrmidon.engines.mimic.adapter import _seed_species

    deck = tmp_path / "optimise.inp"
    deck.write_text(atoms)
    stage = Stage(name="opt", kind="task", regime="qmmm", qm_region={
        "components": ["solute"], "charge": 0, "multiplicity": 1}, seed={"files": [
            {"source": "optimise.inp", "destination": "optimise.inp", "role": "cpmd_input"}]})
    assert [f.id for f in _seed_species(stage, deck)] == said


def test_a_coupled_logs_series_are_the_quantities_its_run_wrote(coupled_log):
    """The series an inspection offers of a coupled log: its step table's, its subsystem
    temperatures', and the dipole of the DIPOLE file beside it."""
    ctx, log = coupled_log
    assert set(ADAPTER.log_series(ctx.workspace.resolve(log))) == set(OBSERVED)


# (the &CPMD block's thermostat lines; the target the simulated run holds): a local thermostat's
# target is its chains' row, never the count of chains
@pytest.mark.parametrize("thermostat,target", [
    (" NOSE IONS\n  310. 4000.\n", 310.0),
    (" NOSE IONS LOCAL\n  2\n  305. 4000.\n  305. 4000.\n  2\n  1 1 20\n  2 21 400\n", 305.0),
])
def test_a_simulated_thermostat_holds_the_target_its_deck_states(tmp_path, thermostat, target):
    text = f"&CPMD\n MOLECULAR DYNAMICS BO\n{thermostat}&END\n"
    run, control = _temperature(text, tmp_path, 10)
    assert abs(run(3) - target) < 1 and "NOSE-HOOVER" in control
