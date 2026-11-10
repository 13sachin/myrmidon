from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from myrmidon.core.tool import REGISTRY

GMX = Path(__file__).parents[2] / "fixtures" / "gromacs"


@pytest.fixture
def energies(ws_ctx, engine):
    """A run's energy file, and what gmx energy wrote for its Potential
    (energy_potential.xvg)."""
    stage = ws_ctx.workspace.stage("run")
    (stage / "md.edr").write_bytes(b"energy file")
    engine.answer("gromacs", "energy", writes={"-o": GMX / "energy_potential.xvg"})
    return replace(ws_ctx, process=engine)


def _measure(ctx):
    return REGISTRY.call("observable_measure", ctx, {"edr": "01_run/md.edr",
                                                     "terms": ["Potential"]})


def test_the_terms_asked_are_the_ones_gmx_energy_is_given(energies, engine):
    _measure(energies)
    assert [stdin for _, a, stdin in engine.calls if a[1] == "energy"] == ["Potential\n\n"]


def test_an_energy_terms_statistics_are_those_gromacs_reports_for_the_file(energies):
    """gmx energy's own summary of this file: average -61552.2, RMSD 715.861 over 1002
    frames spanning 1001 ps."""
    term = _measure(energies).terms["Potential"]
    assert (round(term.mean, 1), round(term.std, 3), term.n_points, term.unit) == (
        -61552.2, 715.861, 1002, "kJ/mol")


def _ar1(n, seed):
    rng = np.random.default_rng(seed)
    x, e = np.zeros(n), rng.normal(size=n)
    for i in range(1, n):
        x[i] = 0.5 * x[i - 1] + e[i]
    return np.arange(n) * 2.0, x


def test_a_time_series_in_an_xvg_is_measured_without_a_verdict(ws_ctx):
    stage = ws_ctx.workspace.stage("analysis")
    t, y = _ar1(400, 1)
    (stage / "density.xvg").write_text('@    title "x"\n@ s0 legend "Density"\n' + "".join(
        f"{a:.1f} {b + 1000:.4f}\n" for a, b in zip(t, y, strict=True)))
    obs = REGISTRY.call("observable_measure", ws_ctx, {"data": "01_analysis/density.xvg"})
    assert (obs.series[0].criterion_met, obs.series[0].effective_samples > 10) == (None, True)


# (an array file's axis, whether it is a time series the sensor reads)
@pytest.mark.parametrize("axis,read", [("time_ps", True), ("atom_index", False)])
def test_an_array_is_measured_only_along_time(ws_ctx, axis, read):
    stage = ws_ctx.workspace.stage("analysis")
    t, y = _ar1(400, 1)
    np.savez(stage / "series.npz", **{axis: t, "series": y})
    obs = REGISTRY.call("observable_measure", ws_ctx, {"data": "01_analysis/series.npz"})
    assert obs.ok is read
