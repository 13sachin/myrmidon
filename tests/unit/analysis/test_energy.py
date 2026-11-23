"""energy_term reads one term by the label the energy file gives it, as gmx energy answered
(tests/fixtures/gromacs/README.md)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from myrmidon.analysis.energy import energy_term, term_series

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def call(ws_ctx):
    """A measuring call naming a run's energy file."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    return SimpleNamespace(_series="", energy_file="01_run/md.edr")


def test_a_term_named_as_the_engine_labels_it_is_read_as_its_series(ws_ctx, engine, call):
    """Asked by its hyphenated label; the file's legend names it with a space."""
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_total.xvg"})
    found = energy_term(ws_ctx, call, "Total-Energy")
    assert (found.ok, list(found.series)) == (True, [""])


@pytest.fixture
def spaced(ws_ctx, engine, call):
    """gmx energy given a spaced name: nothing selected, its menu on stderr."""
    engine.answer("gromacs", "energy", returncode=1,
                  stderr=(GMX / "energy_spaced_term.err").read_text())
    return energy_term(ws_ctx, call, "Total Energy")


def test_a_term_the_energy_file_does_not_hold_is_said(spaced):
    assert (spaced.ok, "ENERGY_TERM_ABSENT" in {f.id for f in spaced.notes}) == (False, True)


def test_the_labels_the_energy_file_offers_come_back(spaced):
    assert {"Total-Energy", "Kinetic-En.", "Potential"} <= set(spaced.available_terms)


def test_an_energy_series_mean_and_spread_are_those_gromacs_reports_for_the_file():
    """gmx energy's own summary of this file: average -61552.2, RMSD 715.861 over 1002
    frames spanning 1001 ps. Its RMSD is the population deviation; sd is the sample one."""
    from myrmidon.analysis.series import summarize_series

    (series,) = term_series((GMX / "energy_potential.xvg").read_text()).values()
    stated, _ = summarize_series(series, ["mean", "sd"])
    assert (round(stated["mean"], 1), round(stated["sd"] * (1001 / 1002) ** 0.5, 3)) == (
        -61552.2, 715.861)


def test_an_energy_term_is_read_as_a_series():
    (name, series), = term_series((GMX / "energy_potential.xvg").read_text()).items()
    assert (name, len(series.values), series.time_ps[-1] - series.time_ps[0]) == (
        "Potential", 1002, 1001.0)


# (an .xvg's value axis line, the unit it states)
XVG_UNITS = [('@    yaxis  label "(kJ/mol)"', "kJ/mol"),
             ('@    yaxis  label "Density (kg/m^3)"', "kg/m^3"),
             ('@    yaxis  label "Energy"', ""), ("# no axis", "")]


@pytest.mark.parametrize("line,unit", XVG_UNITS)
def test_parse_xvg_unit_reads_yaxis_label(line, unit):
    from myrmidon.analysis.energy import parse_xvg_unit

    assert parse_xvg_unit(line + "\n0.0 1.0\n") == unit


def test_the_unit_gromacs_wrote_on_the_axis_is_read():
    from myrmidon.analysis.energy import parse_xvg_unit

    assert parse_xvg_unit((GMX / "energy_total.xvg").read_text()) == "kJ/mol"
