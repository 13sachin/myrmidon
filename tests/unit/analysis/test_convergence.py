import numpy as np
import pytest

from myrmidon.analysis.convergence import describe, series_settling, statistical_inefficiency


def _ar1(phi, n, seed, transient=0.0, tau_ps=0.0, dt_ps=2.0):
    rng = np.random.default_rng(seed)
    x, e = np.zeros(n), rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    t = np.arange(n) * dt_ps
    return t, x + (transient * np.exp(-t / tau_ps) if tau_ps else 0.0)


# (AR(1) coefficient, its exact statistical inefficiency (1 + phi) / (1 - phi))
INEFFICIENCY = [(0.0, 1.0), (0.5, 3.0), (0.8, 9.0)]


@pytest.mark.parametrize(("phi", "exact"), INEFFICIENCY)
def test_statistical_inefficiency_is_that_of_the_process(phi, exact):
    _, x = _ar1(phi, 50000, seed=3)
    assert statistical_inefficiency(x) == pytest.approx(exact, rel=0.15)


#: a relaxation of 50 units with a 400 ps time constant on top of noise
RELAXING = _ar1(0.5, 5000, seed=0, transient=50.0, tau_ps=400.0)


def test_the_settled_part_starts_once_the_transient_is_inside_the_noise():
    t, y = RELAXING
    assert 1200 <= describe("T", t, y, "K", None, None).equilibrated_from_ps <= 3600


@pytest.mark.parametrize(("drift", "spread", "met"), [(None, None, None), (1.0, 3.0, True)])
def test_the_verdict_is_the_criterions_and_none_without_one(drift, spread, met):
    t, y = RELAXING
    assert describe("T", t, y, "K", drift, spread).criterion_met is met


def test_a_ramp_is_mostly_discarded_and_its_flat_looking_end_is_no_verdict():
    t, y = RELAXING
    ramp = describe("T", t, y + 1e-3 * t, "K", 0.5, None)
    assert (ramp.discarded_fraction > 0.5, ramp.criterion_met) == (True, None)


def test_a_series_held_whole_has_a_verdict_however_little_of_it_settled():
    t, y = RELAXING
    assert describe("T", t, y + 1e-3 * t, "K", 0.5, None, min_settled=0.0).criterion_met \
        is not None


def test_a_settled_series_is_stated_as_its_mean_and_its_drift(ws_ctx):
    from types import SimpleNamespace

    t, y = _ar1(0.5, 400, seed=1)
    stage = ws_ctx.workspace.stage("analysis")
    (stage / "density.xvg").write_text('@ s0 legend "Density"\n' + "".join(
        f"{a:.1f} {b + 1000:.4f}\n" for a, b in zip(t, y, strict=True)))
    found = series_settling(ws_ctx, SimpleNamespace(
        data="01_analysis/density.xvg", series=[], max_drift_per_ns=None,
        max_halves_sigma=None, min_settled_fraction=0.5))
    assert [(q.name, set(q.statistics)) for q in found.quantities] == [
        ("Density, settled part", {"mean", "standard_error"}),
        ("Density, settled drift", {"value"})]
