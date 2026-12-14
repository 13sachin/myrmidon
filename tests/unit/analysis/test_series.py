import numpy as np
import pytest

from myrmidon.analysis.series import series_progress, statistical_inefficiency, summarize_series
from myrmidon.core.observable import Series, Window

#: four values one picosecond apart, rising by one each
RISING = Series(time_ps=[0.0, 1.0, 2.0, 3.0], values=[1.0, 2.0, 3.0, 4.0])
#: eight values a picosecond apart: a dip at 2 ps and a peak at 6 ps
SWINGING = Series(time_ps=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                  values=[5.0, 4.0, 1.0, 3.0, 6.0, 7.0, 9.0, 8.0])

# (a statistic, what it is of the rising series)
EACH = [("mean", 2.5), ("sd", 1.2909944), ("min", 1.0), ("max", 4.0), ("final", 4.0),
        ("drift", 1.0)]


def _ar1(phi, n, seed, dt_ps=2.0):
    rng = np.random.default_rng(seed)
    x, e = np.zeros(n), rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return np.arange(n) * dt_ps, x


@pytest.mark.parametrize("statistic,expected", EACH)
def test_a_series_is_summarized_in_each_statistic(statistic, expected):
    values, _ = summarize_series(RISING, [statistic])
    assert values[statistic] == pytest.approx(expected)


def test_a_window_narrows_what_is_summarized():
    values, _ = summarize_series(RISING, ["mean"], window=Window(last_ps=1.0))
    assert values["mean"] == pytest.approx(3.5)


def test_drift_is_absent_across_multiple_segments():
    restarted = RISING.model_copy(update={"segments": [0, 2]})
    values, absent = summarize_series(restarted, ["drift"])
    assert ("drift" in values, "drift" in absent) == (False, True)


def test_a_series_too_short_gives_no_drift_error_or_sample_count():
    two = Series(time_ps=[0.0, 1.0], values=[1.0, 2.0])
    _, absent = summarize_series(two, ["drift", "standard_error", "effective_samples"])
    assert sorted(absent) == ["drift", "effective_samples", "standard_error"]


# (AR(1) coefficient, its exact statistical inefficiency (1 + phi) / (1 - phi))
INEFFICIENCY = [(0.0, 1.0), (0.5, 3.0), (0.8, 9.0)]


@pytest.mark.parametrize(("phi", "exact"), INEFFICIENCY)
def test_statistical_inefficiency_is_that_of_the_process(phi, exact):
    _, x = _ar1(phi, 50000, seed=3)
    assert statistical_inefficiency(x) == pytest.approx(exact, rel=0.15)


def test_effective_samples_and_standard_error_share_one_window():
    """The error of the mean is the spread over the root of the uncorrelated samples, both
    read from the same values of the window."""
    t, x = _ar1(0.8, 4000, seed=5)
    stated, _ = summarize_series(Series(time_ps=list(t), values=list(x)),
                                 ["sd", "standard_error", "effective_samples"],
                                 window=Window(last_ps=4000.0))
    assert stated["standard_error"] == pytest.approx(
        stated["sd"] / np.sqrt(stated["effective_samples"]))


def test_series_progress_splits_a_run_into_four_blocks():
    progress = series_progress(SWINGING)
    assert [(b.start_ps, b.end_ps, b.mean) for b in progress.blocks] == [
        (0.0, 1.0, 4.5), (2.0, 3.0, 2.0), (4.0, 5.0, 6.5), (6.0, 7.0, 8.5)]
    # as many blocks as asked, each the mean and spread of its own values
    t, x = _ar1(0.8, 640, seed=3)
    asked = series_progress(Series(time_ps=list(t), values=list(x)), max_blocks=32).blocks
    parts = np.asarray(x).reshape(32, 20)
    assert [(b.mean, b.sd) for b in asked] == [
        (pytest.approx(part.mean()), pytest.approx(part.std(ddof=1))) for part in parts]
    assert [(b.start_ps, b.end_ps) for b in asked] == [
        (t[20 * n], t[20 * n + 19]) for n in range(32)]


def test_series_progress_records_extremes_with_their_times():
    progress = series_progress(SWINGING)
    assert (progress.first, progress.final, progress.min, progress.min_at_ps, progress.max,
            progress.max_at_ps) == (5.0, 8.0, 1.0, 2.0, 9.0, 6.0)


def test_series_progress_is_over_the_window():
    progress = series_progress(SWINGING, Window(from_ps=4.0))
    assert (progress.points, progress.start_ps, len(progress.blocks)) == (4, 4.0, 4)


def test_a_block_of_one_value_states_no_spread():
    progress = series_progress(Series(time_ps=[0.0], values=[2.0]))
    assert [(b.mean, b.sd) for b in progress.blocks] == [(2.0, None)]


#: (the times of a series, whether its error of the mean is estimated): one equally spaced
#: series is; a gap or an uneven step is not one series to take an autocorrelation over
SPACINGS = [
    ([0, 1, 2, 3, 4, 5], True),
    ([0, 1, 2, 6, 7, 8], False),
    ([0, 1, 2.5, 3, 4, 5], False),
    ([0, 1], False),
]


@pytest.mark.parametrize(("times", "estimated"), SPACINGS)
def test_gapped_or_irregular_series_marks_continuous_error_ineligible(times, estimated):
    values, _ = summarize_series(Series(time_ps=times, values=[1.0, 2.0, 1.5, 2.5, 1.0, 2.0][
        :len(times)]), ["standard_error", "effective_samples"])
    assert sorted(values) == (["effective_samples", "standard_error"] if estimated else [])


#: a trans torsion fluctuating across the branch cut, ±178° ± 1°, one value per ps
ACROSS = Series(time_ps=[float(i) for i in range(12)],
                values=[-178.0, 178.0, -177.0, 179.0, -179.0, 177.0] * 2)


def test_periodic_dihedral_across_branch_cut_uses_circular_statistics():
    """Read on the circle the torsion is trans, spread by a few degrees and not drifting;
    read on the line it would be cis, spread by 178° and jumping by 356°."""
    values, _ = summarize_series(ACROSS, ["mean", "sd", "circular_concentration", "drift"],
                                 periodic_deg=True)
    blocks = series_progress(ACROSS, periodic_deg=True).blocks
    assert (abs(values["mean"]), values["sd"], values["circular_concentration"],
            values["drift"]) == (pytest.approx(180.0, abs=0.01), pytest.approx(2.16, abs=0.01),
                                 pytest.approx(0.9993, abs=1e-3), pytest.approx(0.0, abs=0.2))
    assert [abs(b.mean) for b in blocks] == pytest.approx([179.0, 179.0, 179.0, 179.0],
                                                          abs=1e-6)


def test_angles_spread_evenly_round_the_circle_have_no_mean_direction():
    even = Series(time_ps=[0.0, 1.0, 2.0, 3.0], values=[0.0, 90.0, 180.0, -90.0])
    values, absent = summarize_series(even, ["mean", "sd", "circular_concentration"],
                                      periodic_deg=True)
    assert (sorted(absent), values["circular_concentration"]) == (
        ["mean", "sd"], pytest.approx(0.0, abs=1e-9))
