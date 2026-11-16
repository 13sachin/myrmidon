"""Where a time series becomes stationary, and how correlated it is: the numbers the one
reduction (analysis/reduce.py) states as equilibrated_from_ps, effective_samples and the
error of the mean.

Equilibration is detected as Chodera does (J. Chem. Theory Comput. 12, 1799 (2016),
doi:10.1021/acs.jctc.5b00784, the method of pymbar's ``detectEquilibration``): of every start
time t0, the one that leaves the most effectively uncorrelated samples, (T - t0 + 1) / g,
where g is the statistical inefficiency of the series from t0 (Chodera et al., J. Chem.
Theory Comput. 3, 26 (2007); ``statisticalInefficiency`` with mintime 3).

None of this says the run is equilibrated: that judgment is the researcher's and the
agent's.
"""

from __future__ import annotations

import numpy as np

#: candidate start times tried at most; the series is sampled evenly between them
MAX_START_TIMES = 200


def statistical_inefficiency(a: np.ndarray, mintime: int = 3) -> float:
    """g = 1 + 2 sum_t (1 - t/N) C(t), summed until C first drops to zero after mintime."""
    n = len(a)
    da = a - a.mean()
    var = float(np.mean(da * da))
    if n < 3 or var == 0.0:
        return 1.0
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(da, size)
    acov = np.fft.irfft(f * np.conj(f), size)[:n]  # sum_i da[i] da[i+t]
    t = np.arange(1, n - 1)
    c = acov[1:n - 1] / (n - t) / var
    stop = np.nonzero((c <= 0) & (t > mintime))[0]
    end = stop[0] if stop.size else len(t)
    return max(1.0, 1.0 + 2.0 * float(np.sum(c[:end] * (1.0 - t[:end] / n))))


def equilibration_start(a: np.ndarray) -> tuple[int, float, float]:
    """(t0 index, g from t0, effective samples from t0) maximising the effective samples."""
    n = len(a)
    best = (0, 1.0, 1.0)
    for t0 in range(0, n - 1, max(1, n // MAX_START_TIMES)):
        g = statistical_inefficiency(a[t0:])
        n_eff = (n - t0 + 1) / g
        if n_eff > best[2]:
            best = (t0, g, n_eff)
    return best
