"""energy_statistics reads each term by the label the energy file gives it, as gmx energy
answered (tests/fixtures/gromacs/README.md)."""

from pathlib import Path

import pytest

from myrmidon.analysis.energy import energy_statistics

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def edr(ws_ctx):
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    return "01_run/md.edr"


def test_a_term_named_as_gromacs_labels_it_is_read(ws_ctx, engine, edr):
    """Asked by its hyphenated label; the file's legend names it with a space."""
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_total.xvg"})
    obs = energy_statistics(ws_ctx, edr, ["Total-Energy"])
    assert (obs.ok, [q.name for q in obs.quantities]) == (True, ["Total Energy"])


@pytest.fixture
def spaced(ws_ctx, engine, edr):
    """gmx energy given a spaced name: nothing selected, its menu on stderr."""
    engine.answer("gromacs", "energy", returncode=1,
                  stderr=(GMX / "energy_spaced_term.err").read_text())
    return energy_statistics(ws_ctx, edr, ["Total Energy"])


def test_a_spaced_name_gromacs_does_not_label_is_said(spaced):
    assert (spaced.ok, "ENERGY_TERM_NOT_IN_EDR" in {f.id for f in spaced.notes}) == (
        False, True)


def test_the_labels_the_energy_file_offers_come_back(spaced):
    assert {"Total-Energy", "Kinetic-En.", "Potential"} <= set(spaced.available_terms)


def test_an_energy_terms_statistics_are_those_gromacs_reports_for_the_file(ws_ctx, engine, edr):
    """gmx energy's own summary of this file: average -61552.2, RMSD 715.861 over 1002
    frames spanning 1001 ps. Its RMSD is the population deviation; sd is the sample one."""
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    (term,) = energy_statistics(ws_ctx, edr, ["Potential"]).quantities
    population = term.statistics["sd"] * (1001 / 1002) ** 0.5
    assert (round(term.statistics["mean"], 1), round(population, 3), term.unit) == (
        -61552.2, 715.861, "kJ/mol")


def test_a_term_is_stated_as_its_statistics_and_its_drift(ws_ctx, engine, edr):
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    stated = energy_statistics(ws_ctx, edr, ["Potential"]).quantities
    assert [(q.name, q.unit, set(q.statistics)) for q in stated] == [
        ("Potential", "kJ/mol", {"mean", "sd", "min", "max", "final", "drift"})]


def test_an_energy_term_is_read_as_a_series():
    from myrmidon.analysis.energy import term_series

    (name, series), = term_series((GMX / "energy_potential.xvg").read_text()).items()
    assert (name, len(series.values), series.time_ps[-1] - series.time_ps[0]) == (
        "Potential", 1002, 1001.0)


def test_a_terms_statistics_are_over_the_rows_the_file_holds(ws_ctx, engine, edr):
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    assert energy_statistics(ws_ctx, edr, ["Potential"]).frames == 1002
