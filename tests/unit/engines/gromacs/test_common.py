"""The GROMACS helpers: an energy file's terms as gmx energy writes and lists them, or as a
simulated run states them beside its file; a structure's atoms with the run input's bonds."""

from pathlib import Path

import pytest

from myrmidon.core.tool import ToolContext
from myrmidon.engines.discovery import EngineInfo
from myrmidon.engines.registry import live_history
from myrmidon.execution.backend import JobSpec, JobState
from myrmidon.execution.jobstore import JobRecord

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


@pytest.mark.parametrize("checkpoint", ["Reading checkpoint file\n", ""])
def test_live_mdrun_history_uses_continuation_steps_and_instantaneous_tables(tmp_path, checkpoint):
    log = (GMX / "mdrun_npt_completed.log").read_text()
    before, _, after = log.partition("              0        0.00000\n")
    table, _, _ = after.partition("\n\n")
    continuation = (
        f"{checkpoint}Continuing from step 500\n"
        "           Step           Time\n            500        1.00000\n"
        f"{table.replace('2.98445e+02', '3.08445e+02')}\n\n"
        "Step 501  Warning: Pressure scaling more than 1%\n"
        "           Step           Time\n           1000        2.00000\n"
        f"{table}\n\n"
        "           Step           Time\n"
    )
    record = JobRecord(job_id="job-md", backend="synthetic", handle="md",
                       spec=JobSpec(argv=["gmx", "mdrun"], cwd=tmp_path), state=JobState.RUNNING,
                       submitted_at="synthetic", meta={"kind": "gromacs"})
    recent = live_history(record, log_text=log + continuation, header=before, offset=10)
    assert recent["available"]
    assert recent["frame_clock"] == "stored"
    assert recent["step_ps"] == pytest.approx(0.002)
    assert recent["sample_start"] == 10 + len(log.encode())
    assert recent["last_step"] == 1000
    assert recent["warnings"]["pressure_scaling_warnings"] == 1
    assert recent["series"]["temperature"] == {
        "term": "Temperature", "values": [308.445, 298.445], "steps": [500, 1000],
        "times_ps": [1.0, 2.0], "unit": "K",
    }
    assert recent["series"]["kinetic_energy"]["values"] == [9751.93, 9751.93]
    assert recent["series"]["total_energy"]["unit"] == "kJ/mol"
    assert recent["series"]["pressure"]["unit"] == "bar"

    original = live_history(record, log_text=log, header=before, offset=0)
    assert original["series"]["temperature"]["steps"] == [0]
    assert original["series"]["temperature"]["values"] == [298.445]


def test_live_mdrun_keeps_minimization_force_terms_without_an_assigned_time(tmp_path):
    log = (GMX / "mdrun_em_completed.log").read_text()
    record = JobRecord(job_id="job-em", backend="synthetic", handle="em",
                       spec=JobSpec(argv=["gmx", "mdrun"], cwd=tmp_path), state=JobState.RUNNING,
                       submitted_at="synthetic", meta={"kind": "gromacs"})
    recent = live_history(record, log_text=log, header="", offset=0)
    assert recent["step_ps"] is None
    assert recent["series"]["potential_energy"]["times_ps"] == [None, None]
    assert recent["force_terms"]["Maximum force"] == {
        "value": pytest.approx(997.662751903869), "unit": "kJ/(mol nm)", "step": None, "atom": 302,
    }


def _gmx(engine) -> ToolContext:
    return ToolContext(engines={"gromacs": EngineInfo(name="gromacs", path="gmx",
                                                      available=True)}, process=engine)


def test_atom_count_retains_unread_structure_header(tmp_path):
    from myrmidon.engines.gromacs.common import _atoms_in

    path = tmp_path / "system.gro"
    path.write_text("structure\ninvalid\n")
    result = _atoms_in(path)
    assert (result.value, result.unread[0].section) == (None, "atom_count")


def test_atom_count_reports_unsupported_format(tmp_path):
    from myrmidon.engines.gromacs.common import _atoms_in

    result = _atoms_in(tmp_path / "system.unknown")
    assert (result.value, result.unread[0].reason) == (None, "unsupported atom-count format")


def test_bonded_structure_keeps_atom_count_failure_without_running_engine(ws_ctx, tmp_path):
    from myrmidon.engines.gromacs.common import bonded_structure

    path = tmp_path / "system.gro"
    path.write_text("structure\ninvalid\n")
    result = bonded_structure(ws_ctx, tmp_path / "run.tpr", path, tmp_path / "bonded.pdb")
    assert (result.value, result.unread[0].section, ws_ctx.process.calls) == (
        None, "atom_count", [])


@pytest.mark.parametrize('suffix', ['.pdb', '.ent'])
def test_bonded_structure_converts_readable_pdb_atoms(tmp_path, engine, suffix):
    from myrmidon.engines.gromacs.common import bonded_structure

    recorded = GMX / 'trjconv_conect_acetone_alone.pdb'
    structure = tmp_path / f'input{suffix}'
    structure.write_bytes(recorded.read_bytes())
    output = tmp_path / 'bonded.pdb'
    engine.answer('gromacs', 'trjconv', writes={'-o': recorded})
    result = bonded_structure(_gmx(engine), tmp_path / 'run.tpr', structure, output)
    assert result.value == output and result.unread == []
    assert output.read_bytes() == recorded.read_bytes()
    argv = engine.argv('gromacs', 'trjconv')[0]
    assert argv[argv.index('-f') + 1] == str(structure) and '-conect' in argv


def test_bonded_structure_preserves_malformed_pdb_evidence(tmp_path, engine):
    from myrmidon.engines.gromacs.common import bonded_structure

    structure = tmp_path / 'input.pdb'
    structure.write_text('ATOM  invalid record\n')
    result = bonded_structure(_gmx(engine), tmp_path / 'run.tpr', structure,
                              tmp_path / 'bonded.pdb')
    assert result.value is None and engine.calls == []
    assert result.unread[0].section == 'ATOM'
    assert result.unread[0].first_row == 'ATOM  invalid record'


def test_bonded_structure_refuses_pdb_serial_overflow(tmp_path, engine):
    from myrmidon.engines.gromacs.common import bonded_structure

    row = next(line for line in (GMX / 'trjconv_conect_acetone_alone.pdb').read_text().splitlines()
               if line.startswith('ATOM'))
    structure = tmp_path / 'input.pdb'
    structure.write_text((row + '\n') * 100_000)
    result = bonded_structure(_gmx(engine), tmp_path / 'run.tpr', structure,
                              tmp_path / 'bonded.pdb')
    assert result.value is None and engine.calls == []
    assert result.unread[0].reason == 'atom count exceeds PDB serial capacity'


def test_an_energy_files_terms_are_its_menu_as_gmx_energy_lists_it(ws_ctx, engine):
    from dataclasses import replace

    from myrmidon.engines.gromacs.common import energy_terms

    (ws_ctx.workspace.root / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", returncode=1,
                  stderr=(GMX / "energy_npt_menu.err").read_text())
    terms = energy_terms(replace(ws_ctx, process=engine), ws_ctx.workspace.root / "md.edr")
    assert ({"Density", "Volume", "T-Water_and_ions"} <= set(terms.value), terms.unread) == (
        True, [])


def _read(xvg: Path):
    """The series gmx energy's .xvg holds, as the adapter reads them."""
    from myrmidon.engines.gromacs.common import read_energy_series
    from myrmidon.engines.process import Completed

    return read_energy_series(xvg, Completed(["energy"], 0), [])


def test_an_energy_series_mean_and_spread_are_those_gromacs_reports_for_the_file():
    """gmx energy's own summary of this file: average -61552.2, RMSD 715.861 over 1002
    frames spanning 1001 ps. Its RMSD is the population deviation; sd is the sample one."""
    from myrmidon.analysis.series import summarize_series

    (series,) = _read(GMX / "energy_potential.xvg").series.values()
    stated, _ = summarize_series(series, ["mean", "sd"])
    assert (round(stated["mean"], 1), round(stated["sd"] * (1001 / 1002) ** 0.5, 3)) == (
        -61552.2, 715.861)


def test_an_energy_term_is_read_as_a_series():
    (name, series), = _read(GMX / "energy_potential.xvg").series.items()
    assert (name, len(series.values), series.time_ps[-1] - series.time_ps[0]) == (
        "Potential", 1002, 1001.0)


# a last row a run cut off while writing: fewer columns, or a number cut in two
CUT_ROWS = ["1002.000000\n", "1002.000000  -615e\n"]


@pytest.mark.parametrize("row", CUT_ROWS)
def test_a_cut_off_row_of_an_energy_file_is_unread_and_the_rest_read(tmp_path, row):
    xvg = tmp_path / "energy.xvg"
    xvg.write_text((GMX / "energy_potential.xvg").read_text() + row)
    read = _read(xvg)
    (series,) = read.series.values()
    assert (len(series.values), [(u.section, u.count) for u in read.unread]) == (
        1002, [("data", 1)])


def test_extractions_from_one_energy_file_never_share_an_xvg(engine, tmp_path):
    """Two measurements at once each write their own file; a failed one leaves none."""
    from myrmidon.engines.gromacs.common import extract_energy_series

    edr = tmp_path / "md.edr"
    edr.write_bytes(b"energy file")
    ctx = _gmx(engine)
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    written = [extract_energy_series(ctx, edr, ["Potential"], tmp_path)[0] for _ in range(2)]
    engine.answer("gromacs", "energy", returncode=1)
    extract_energy_series(ctx, edr, ["Potential"], tmp_path)
    assert (len(set(written)), sorted(tmp_path.glob("*.xvg"))) == (2, sorted(written))


# (an .xvg's value axis line, the unit it states)
XVG_UNITS = [('@    yaxis  label "(kJ/mol)"', "kJ/mol"),
             ('@    yaxis  label "Density (kg/m^3)"', "kg/m^3"),
             ('@    yaxis  label "Energy"', ""), ("# no axis", "")]


@pytest.mark.parametrize("line,unit", XVG_UNITS)
def test_parse_xvg_unit_reads_yaxis_label(line, unit):
    from myrmidon.engines.gromacs.common import parse_xvg_unit

    assert parse_xvg_unit(line + "\n0.0 1.0\n") == unit


def test_the_unit_gromacs_wrote_on_the_axis_is_read():
    assert _read(GMX / "energy_total.xvg").unit == "kJ/mol"


# (the legends an energy file states, the menu labels asked, the names its series are kept
# under): a script asks for a term by the label the menu lists
LEGENDS = [
    (["Proper Dih.", "LJ (SR)", "Temperature"], ["Proper-Dih.", "LJ-(SR)", "Temperature"],
     ["Proper-Dih.", "LJ-(SR)", "Temperature"]),
    (["Bond", "Angle"], ["Bond", "Angle"], ["Bond", "Angle"]),
    (["a", "b"], ["first", "second"], ["first", "second"]),
    (["a"], ["first", "second"], ["a"]),
]


@pytest.mark.parametrize(("legends", "asked", "kept"), LEGENDS)
def test_energy_series_are_kept_under_the_labels_asked(legends, asked, kept):
    from myrmidon.engines.gromacs.common import _as_asked

    assert list(_as_asked({n: n for n in legends}, asked)) == kept
