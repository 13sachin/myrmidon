"""energy_statistics reads each term by the label the energy file gives it, as gmx energy
answered (tests/fixtures/gromacs/README.md)."""

from pathlib import Path

import pytest

from myrmidon.tools.analysis.energy import energy_statistics

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


@pytest.fixture
def edr(ws_ctx):
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    return "01_run/md.edr"


def test_a_term_named_as_gromacs_labels_it_is_read(ws_ctx, engine, edr):
    """Asked by its hyphenated label; the file's legend names it with a space."""
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_total.xvg"})
    obs = energy_statistics(ws_ctx, edr, ["Total-Energy"])
    assert (obs.ok, list(obs.terms)) == (True, ["Total Energy"])


@pytest.fixture
def spaced(ws_ctx, engine, edr):
    """gmx energy given a spaced name: nothing selected, its menu on stderr."""
    engine.answer("gromacs", "energy", returncode=1,
                  stderr=(GMX / "energy_spaced_term.err").read_text())
    return energy_statistics(ws_ctx, edr, ["Total Energy"])


def test_a_spaced_name_gromacs_does_not_label_is_said(spaced):
    assert (spaced.ok, "ENERGY_TERM_NOT_IN_EDR" in {f.id for f in spaced.findings}) == (
        False, True)


def test_the_labels_the_energy_file_offers_come_back(spaced):
    assert {"Total-Energy", "Kinetic-En.", "Potential"} <= set(spaced.available_terms)
