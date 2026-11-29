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


def test_a_quantitys_own_term_is_what_gmx_energy_is_given(ws_ctx, engine, call):
    """A potential energy measured from a run's energy file asks gmx energy for its
    Potential (energy_potential.xvg is what it wrote)."""
    from dataclasses import replace

    from myrmidon.analysis.measure import MeasurementSpec, execute_measurement

    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    execute_measurement(replace(ws_ctx, process=engine), MeasurementSpec(
        property="potential_energy", energy_file=call.energy_file))
    assert [stdin for _, a, stdin in engine.calls if a[1] == "energy"] == ["Potential\n\n"]
