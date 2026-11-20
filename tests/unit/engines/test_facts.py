import pytest

from myrmidon.engines.facts import system_facts

TOPOLOGY = '#include "amber99sb-ildn.ff/forcefield.itp"\n[ system ]\nx\n[ molecules ]\n'
CPMD_INPUT = ("&SYSTEM\n CELL ABSOLUTE\n  20.0 21.0 22.0 0 0 0\n CUTOFF\n  70.0\n"
              " CHARGE\n  0\n&END\n\n&MIMIC\n OVERLAPS\n  1\n  2 1 1 1\n&END\n\n"
              "&ATOMS\n*C_MT_BLYP.psp\n LMAX=P\n 1\n 1.0 2.0 3.0\n&END\n")


@pytest.fixture
def files(tmp_path):
    (tmp_path / "system.top").write_text(TOPOLOGY)
    (tmp_path / "cpmd.inp").write_text(CPMD_INPUT)
    return {"topology": tmp_path / "system.top", "cpmd_input": tmp_path / "cpmd.inp"}


# (the fact, its value): the union of what each file's engine reads from it
@pytest.mark.parametrize("key,value", [("forcefield", "amber99sb-ildn"), ("qm_atoms", "1"),
                                       ("cell_bohr", "20.0 21.0 22.0"), ("cutoff_ry", "70.0"),
                                       ("&SYSTEM/CHARGE", "0")])
def test_a_systems_facts_are_read_by_the_engine_each_file_belongs_to(files, key, value):
    assert system_facts(files).value[key].value == value


def test_a_qm_regions_atoms_are_a_fact_of_its_input(files):
    assert "1.0 2.0 3.0" in system_facts(files).value["&ATOMS"].value


def test_the_facts_asked_by_rule_are_those_alone(files):
    assert set(system_facts({"cpmd_input": files["cpmd_input"]}, rules={"qm_size"}).value) == {
        "qm_atoms", "cell_bohr", "cutoff_ry"}


def test_a_logs_statement_of_a_quantity_is_the_series_its_engine_reads(ws_ctx):
    import shutil
    from pathlib import Path

    from myrmidon.engines.facts import log_statement
    from myrmidon.engines.mimic.adapter import _log_series

    log = ws_ctx.workspace.stage("run") / "cpmd.out"
    shutil.copy(Path(__file__).parents[2] / "fixtures" / "cpmd" / "mimic_nve_finished.out", log)
    stated = log_statement(ws_ctx, log, _log_series("temperature"))
    assert (stated.ok, list(stated.series)) == (True, [""])


def test_a_logs_statement_counts_the_steps_it_is_over(ws_ctx):
    import shutil
    from pathlib import Path

    from myrmidon.engines.facts import log_statement
    from myrmidon.engines.mimic.adapter import _log_series
    from myrmidon.engines.mimic.diagnostics import parse_cpmd_series

    log = ws_ctx.workspace.stage("run") / "cpmd.out"
    shutil.copy(Path(__file__).parents[2] / "fixtures" / "cpmd" / "mimic_nve_finished.out", log)
    found = log_statement(ws_ctx, log, _log_series("temperature"))
    assert found.frames == len(parse_cpmd_series(log.read_text()))


def test_system_fact_aggregation_keeps_reader_evidence(monkeypatch):
    from types import SimpleNamespace

    from myrmidon.engines import facts
    from myrmidon.engines.reading import Reading

    reading = Reading({})
    reading.skip("CELL", "bad", "invalid cell", file="run.inp")
    monkeypatch.setattr(facts, "adapters_reading", lambda files: [
        SimpleNamespace(system_facts=lambda *args: reading)])
    result = facts.system_facts({})
    assert result.value == {}
    assert result.findings("system")[0].details["file"] == "run.inp"


def test_unread_qm_cell_reaches_system_and_layout_readings(files):
    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.mimic.layout import layout_facts

    source = files["cpmd_input"]
    source.write_text(CPMD_INPUT.replace("20.0 21.0 22.0", "bad 21.0 22.0"))
    for reading in (system_facts(files), layout_facts(files)):
        assert "cell_bohr" not in reading.value
        shown = model_view(Observation(
            ok=True, summary="read", findings=reading.findings("system")))
        assert shown["findings"][0]["details"]["file"] == str(source)
        assert shown["findings"][0]["details"]["section"] == "&SYSTEM/CELL"


def test_unread_dipole_reaches_observable_notes_and_report_values(ws_ctx):
    import shutil
    from pathlib import Path

    from myrmidon.engines.facts import companion_values, log_statement
    from myrmidon.engines.mimic.adapter import _dipole_series

    log = ws_ctx.workspace.stage("run") / "cpmd.out"
    shutil.copy(Path(__file__).parents[2] / "fixtures" / "cpmd" / "mimic_nve_finished.out", log)
    dipole = log.parent / "DIPOLE"
    dipole.write_text("bad row\n")
    stated = log_statement(ws_ctx, log, _dipole_series)
    assert not stated.ok
    assert any(f.details.get("file") == str(dipole) for f in stated.notes)
    read, source = companion_values(log)
    assert read.value == []
    assert source == dipole
    assert read.unread[0].first_row == "bad row"


def test_a_log_whose_engine_reads_nothing_beside_it_has_no_companion_values(tmp_path):
    import shutil
    from pathlib import Path

    from myrmidon.engines.facts import companion_values
    from myrmidon.engines.reading import Reading

    log = tmp_path / "md.log"
    shutil.copy(Path(__file__).parents[2] / "fixtures" / "gromacs" / "mdrun_npt_completed.log",
                log)
    (tmp_path / "DIPOLE").write_text("1 0.1 0.2 0.3 0.4 0.5 0.6\n")
    assert companion_values(log) == (Reading([]), None)


def test_unread_averages_survive_report_extraction(ws_ctx, monkeypatch):
    from myrmidon.orchestration import report

    log = ws_ctx.workspace.stage("run") / "md.log"
    log.write_text("GROMACS - gmx mdrun\nFinished mdrun on rank 0\n"
                   "A V E R A G E S\nEnergies (kJ/mol)\n"
                   f"{'Temperature':>15}{'Pressure':>15}\n"
                   f"{'300':>15}{'bad':>15}\n\n")
    monkeypatch.setattr(report, "engine_log", lambda rec: log)
    read = report.run_values_of(ws_ctx.workspace, "run", None, "event")
    assert read.value
    assert read.unread[0].file == str(log)
    assert "bad" in read.unread[0].first_row


@pytest.mark.parametrize("state", ["empty", "missing", "unknown"])
def test_environment_distinguishes_force_field_read_states(tmp_path, state):
    from myrmidon.core.observation import Observation, model_view
    from myrmidon.engines.discovery import EngineInfo
    from myrmidon.engines.facts import engine_environment

    data = tmp_path / "top"
    if state == "empty":
        data.mkdir()
    info = EngineInfo(name="gromacs", path="/opt/gmx", available=True,
                      data_dir=None if state == "unknown" else str(data))
    read = engine_environment({"gromacs": info})
    shown = model_view(Observation(ok=True, summary="environment",
                                   environment=read.value, findings=read.findings("engines")))
    found = shown["data"]["environment"]["gromacs"]
    assert found["force_fields_status"] == {
        "empty": "checked", "missing": "unreadable",
        "unknown": "not checked: no data directory"}[state]
    if state == "missing":
        assert shown["findings"][0]["details"]["file"] == str(data)
    else:
        assert not read.unread
