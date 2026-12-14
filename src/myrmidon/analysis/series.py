"""The one place a time series becomes statistics, the same on every engine and every reader.

A reader or an extractor returns a quantity's series (``core/observable.py::Series``);
:func:`summarize_series` gives the statistics asked of it, over a window of the run or the
whole of it, and :func:`series_progress` how it moved across that window: its first and
last values, its extremes with their times, and the mean of each of four contiguous blocks.
A statistic that cannot be estimated from what the window holds is absent, with its reason,
never a number.

The error of the mean and the number of uncorrelated samples count the series' statistical
inefficiency g (Chodera et al., J. Chem. Theory Comput. 3, 26 (2007); pymbar's
``statisticalInefficiency`` with mintime 3), both over the same values of the window.
A periodic angle (a dihedral, in degrees on [-180, 180]) is summarised on the circle
(Mardia & Jupp, Directional Statistics, 2000): its mean is the circular mean, its spread the
circular standard deviation sqrt(-2 ln R) of the mean resultant length R, and its drift,
error of the mean, samples and block means are read from the series unwrapped, so a torsion
crossing ±180° is not read as a jump of 360° or as a mean of 0°.

Whether a run is equilibrated is not stated here: that judgment is the researcher's and
the agent's, read from the progress of several observables.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from myrmidon.core.observable import BlockSummary, Series, SeriesProgress, Window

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
    "effective_samples": "the number of uncorrelated samples in the window: its values over "
                         "the statistical inefficiency",
    "circular_concentration": "of a periodic angle: the mean resultant length R over the "
                              "window, 1 when it holds one direction, 0 when spread evenly "
                              "round the circle",
}
#: the statistics a deliverable that asks for none reports
DEFAULT_STATISTICS = ("mean", "sd", "final")
#: picoseconds in each time unit a drift may be stated per
PER = {"ps": 1.0, "ns": 1000.0}
#: the fewest values a slope, an error of the mean or a count of samples is read from
FEWEST = 3
#: the contiguous blocks a series' progress is told in, and the most a call may ask for
MAX_BLOCKS = 4
MOST_BLOCKS = 32
#: why an error of the mean is not estimated: the values are not equally spaced in time
IRREGULAR = "SERIES_IRREGULAR_OR_GAPPED"
#: the mean resultant length below which a periodic angle has no mean direction
NO_DIRECTION = 1e-6


def unwrapped(degrees: np.ndarray) -> np.ndarray:
    """A periodic angle's values (deg) with each jump across ±180° undone."""
    return np.rad2deg(np.unwrap(np.deg2rad(degrees)))


def wrapped(degrees: float) -> float:
    """An angle (deg) brought onto [-180, 180)."""
    return float((degrees + 180.0) % 360.0 - 180.0)


def irregular(time_ps: np.ndarray) -> str:
    """Why the values at ``time_ps`` are not one equally spaced series, which an error of the
    mean from their autocorrelation assumes: a gap or an uneven step; "" when they are."""
    t = np.asarray(time_ps, dtype=float)
    d = np.diff(t)
    # times a trajectory stores in single precision are resolved to a few ulps of the
    # largest: a spread within that is no uneven step
    stored = 4 * float(np.spacing(np.float32(np.abs(t).max()))) if len(t) else 0.0
    if len(d) and d.max() - d.min() > max(1e-3 * abs(float(np.median(d))), stored):
        return (f"{IRREGULAR}: the times step from {d.min():g} to {d.max():g} ps, so the "
                "values are not one equally spaced series")
    return ""


def statistic_unit(statistic: str, unit: str, drift_per: str) -> str:
    """The unit a statistic of a series in ``unit`` is stated in: a drift per its time unit,
    a count of samples in none, the rest in the series' own."""
    if statistic == "drift":
        return f"{unit}/{drift_per}" if unit else f"1/{drift_per}"
    if statistic in ("effective_samples", "circular_concentration"):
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


def closing_window(series: Series, fraction: float) -> Window | None:
    """The closing ``fraction`` of a series' N values as a window: its last
    max(1, floor(N × fraction)) values; None for a series of none."""
    if not series.values:
        return None
    count = max(1, int(len(series.values) * fraction))
    return Window(from_ps=series.time_ps[-count])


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


def summarize_series(series: Series, statistics: Sequence[str], drift_per: str = "ps",
                     window: Window | None = None, periodic_deg: bool = False
                     ) -> tuple[dict[str, float], dict[str, str]]:
    """(each statistic asked that the window gives, each one it does not and why) of
    ``series``. ``drift_per`` is the time unit a drift is stated per (``PER``);
    ``periodic_deg`` a series of a periodic angle in degrees, summarised on the circle."""
    t, raw, segments = windowed(series, window)
    values: dict[str, float] = {}
    absent: dict[str, str] = {}
    if not len(raw):
        return {}, {s: "the window holds no value of the series" for s in statistics}
    y = unwrapped(raw) if periodic_deg else raw
    rad = np.deg2rad(raw)
    resultant = float(np.hypot(np.mean(np.cos(rad)), np.mean(np.sin(rad))))
    undirected = periodic_deg and resultant < NO_DIRECTION
    span = float(t[-1] - t[0])
    g = statistical_inefficiency(y) if len(y) >= FEWEST and {
        "standard_error", "effective_samples"} & set(statistics) else None
    for stat in statistics:
        if undirected and stat in ("mean", "sd"):
            absent[stat] = ("the angles spread evenly round the circle (R ≈ 0): they hold no "
                            "mean direction")
        elif stat == "mean" and periodic_deg:
            values[stat] = float(np.rad2deg(np.arctan2(np.mean(np.sin(rad)),
                                                       np.mean(np.cos(rad)))))
        elif stat == "mean":
            values[stat] = float(np.mean(y))
        elif stat == "circular_concentration":
            if periodic_deg:
                values[stat] = resultant
            else:
                absent[stat] = "the quantity is no periodic angle"
        elif stat == "min":
            values[stat] = float(np.min(raw))
        elif stat == "max":
            values[stat] = float(np.max(raw))
        elif stat == "final":
            values[stat] = float(raw[-1])
        elif stat == "sd":
            if len(y) < 2:
                absent[stat] = "one value has no spread"
            elif periodic_deg:
                values[stat] = float(np.rad2deg(np.sqrt(-2.0 * np.log(min(resultant, 1.0)))))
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
        elif stat in ("standard_error", "effective_samples"):
            if len(y) < FEWEST:
                absent[stat] = (f"{len(y)} values: a statistical inefficiency needs at least "
                                f"{FEWEST}")
            elif why := irregular(t):
                absent[stat] = why
            else:
                values[stat] = (float(np.std(y, ddof=1) * np.sqrt(g / len(y)))
                                if stat == "standard_error" else float(len(y) / g))
        else:
            absent[stat] = f"no statistic {stat!r}; statistics: " + ", ".join(STATISTICS)
    return values, absent


def series_progress(series: Series, window: Window | None = None,
                    max_blocks: int = MAX_BLOCKS, periodic_deg: bool = False
                    ) -> SeriesProgress | None:
    """How ``series`` moved over the window: its first and final values, its extremes and
    when each fell, and the mean (and spread, of a block of two or more) of each of
    ``max_blocks`` contiguous blocks of its values, fewer when it holds fewer values; of a
    periodic angle, each block's read unwrapped, its mean brought back onto [-180, 180).
    None when the window holds none."""
    t, y, _ = windowed(series, window)
    if not len(y):
        return None
    line = unwrapped(y) if periodic_deg else y
    blocks = []
    for index in np.array_split(np.arange(len(y)), min(max_blocks, len(y))):
        part = line[index]
        mean = float(np.mean(part))
        blocks.append(BlockSummary(start_ps=float(t[index[0]]), end_ps=float(t[index[-1]]),
                                   mean=wrapped(mean) if periodic_deg else mean,
                                   sd=float(np.std(part, ddof=1)) if len(part) > 1 else None))
    low, high = int(np.argmin(y)), int(np.argmax(y))
    return SeriesProgress(points=len(y), start_ps=float(t[0]), end_ps=float(t[-1]),
                          first=float(y[0]), final=float(y[-1]),
                          min=float(y[low]), min_at_ps=float(t[low]),
                          max=float(y[high]), max_at_ps=float(t[high]), blocks=blocks)
