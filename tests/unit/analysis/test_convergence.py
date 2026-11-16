import numpy as np
import pytest

from myrmidon.analysis.convergence import equilibration_start, statistical_inefficiency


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
    assert 1200 <= t[equilibration_start(y)[0]] <= 3600
