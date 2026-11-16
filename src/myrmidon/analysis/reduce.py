"""The one place a series becomes statistics, the same on every engine and every reader.

A reader or an extractor returns a quantity's series (``core/observable.py::Series``);
:func:`reduce` gives the statistics asked of it, over a window of the run or the whole of
it. A statistic that cannot be estimated from what the window holds is absent, with its
reason, never a number.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from myrmidon.analysis.convergence import equilibration_start, statistical_inefficiency
from myrmidon.core.observable import Series, Window

#: each statistic, and what it means for any series on any engine
STATISTICS: dict[str, str] = {
    "mean": "the mean over the window",
    "sd": "the fluctuation: the sample standard deviation over the window, not the error "
          "of the mean",
    "min": "the smallest value over the window",
    "max": "the largest value over the window",
    "final": "the last value of the window",
    "drift": "the least-squares slope over the window, per the quantity's drift time unit; "
             "over one continuous segment only",
    "standard_error": "the error of the mean, counting the series' statistical inefficiency",
    "equilibrated_from_ps": "the time after which the series is stationary, by automated "
                            "equilibration detection",
    "effective_samples": "the number of uncorrelated samples after that time",
}
#: the statistics a deliverable that asks for none reports
DEFAULT_STATISTICS = ("mean", "sd", "final")
#: picoseconds in each time unit a drift may be stated per
PER = {"ps": 1.0, "ns": 1000.0}

#: the fewest values a slope, an error of the mean or an equilibration time is read from
FEWEST = 3


def statistic_unit(statistic: str, unit: str, drift_per: str) -> str:
    """The unit a statistic of a series in ``unit`` is stated in: a drift per its time unit,
    the equilibration time in ps, a count of samples in none, the rest in the series' own."""
    if statistic == "drift":
        return f"{unit}/{drift_per}" if unit else f"1/{drift_per}"
    if statistic == "equilibrated_from_ps":
        return "ps"
    if statistic == "effective_samples":
        return ""
    return unit


def windowed(series: Series, window: Window | None) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(times, values, the segment starts within) of the part of ``series`` the window
    holds: the closing ``last_ps`` of it, or everything from ``from_ps``; all of it
    without a window. A series' times rise across its segments."""
    t = np.asarray(series.time_ps, dtype=float)
    y = np.asarray(series.values, dtype=float)
    if window is None or not len(t):
        return t, y, list(series.segments)
    start = t[-1] - window.last_ps if window.last_ps is not None else window.from_ps
    first = int(np.searchsorted(t, start - 1e-9))
    starts = [0, *(s - first for s in series.segments if first < s < len(t))]
    return t[first:], y[first:], starts if first < len(t) else []


def reduce(series: Series, statistics: Sequence[str], drift_per: str = "ps",
           window: Window | None = None) -> tuple[dict[str, float], dict[str, str]]:
    """(each statistic asked that the window gives, each one it does not and why) of
    ``series``. ``drift_per`` is the time unit a drift is stated per (``PER``)."""
    t, y, segments = windowed(series, window)
    values: dict[str, float] = {}
    absent: dict[str, str] = {}
    if not len(y):
        return {}, {s: "the window holds no value of the series" for s in statistics}
    span = float(t[-1] - t[0])
    for stat in statistics:
        if stat == "mean":
            values[stat] = float(np.mean(y))
        elif stat == "min":
            values[stat] = float(np.min(y))
        elif stat == "max":
            values[stat] = float(np.max(y))
        elif stat == "final":
            values[stat] = float(y[-1])
        elif stat == "sd":
            if len(y) < 2:
                absent[stat] = "one value has no spread"
            else:
                values[stat] = float(np.std(y, ddof=1))
        elif stat == "drift":
            if len(segments) > 1:
                absent[stat] = (f"the window spans {len(segments)} segments whose step count "
                                "restarts; a slope is read over one continuous segment")
            elif len(y) < FEWEST or span <= 0:
                absent[stat] = (f"{len(y)} values over {span:g} ps: a slope needs at least "
                                f"{FEWEST} values over a time span")
            else:
                values[stat] = float(np.polyfit(t, y, 1)[0]) * PER[drift_per]
        elif stat == "standard_error":
            if len(y) < FEWEST:
                absent[stat] = f"{len(y)} values: an error of the mean needs at least {FEWEST}"
            else:
                g = statistical_inefficiency(y)
                values[stat] = float(np.std(y, ddof=1) * np.sqrt(g / len(y)))
        elif stat in ("equilibrated_from_ps", "effective_samples"):
            if len(y) < FEWEST or span <= 0:
                absent[stat] = (f"{len(y)} values over {span:g} ps: too few for a statistical "
                                "inefficiency")
            else:
                t0, _, n_eff = equilibration_start(y)
                values[stat] = float(t[t0]) if stat == "equilibrated_from_ps" else float(n_eff)
        else:
            absent[stat] = f"no statistic {stat!r}; statistics: " + ", ".join(STATISTICS)
    return values, absent
