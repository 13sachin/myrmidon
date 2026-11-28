"""energy_term reads one term by the label the energy file gives it, as gmx energy answered
(tests/fixtures/gromacs/README.md)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from myrmidon.analysis.energy import energy_term

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def call(ws_ctx):
    """A measuring call naming a run's energy file."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    return SimpleNamespace(_series="", energy_file="01_run/md.edr")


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
