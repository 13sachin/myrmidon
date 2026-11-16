import numpy as np
import pytest

from myrmidon.analysis.reduce import reduce
from myrmidon.core.observable import Series, Window

#: four values one picosecond apart, rising by one each
RISING = Series(time_ps=[0.0, 1.0, 2.0, 3.0], values=[1.0, 2.0, 3.0, 4.0])

# (a statistic, what it is of the rising series)
EACH = [("mean", 2.5), ("sd", 1.2909944), ("min", 1.0), ("max", 4.0), ("final", 4.0),
        ("drift", 1.0)]


@pytest.mark.parametrize("statistic,expected", EACH)
def test_a_series_reduces_to_each_statistic(statistic, expected):
    values, _ = reduce(RISING, [statistic])
    assert values[statistic] == pytest.approx(expected)


def test_a_window_narrows_what_is_reduced():
    values, _ = reduce(RISING, ["mean"], window=Window(last_ps=1.0))
    assert values["mean"] == pytest.approx(3.5)


def test_a_drift_across_restarting_segments_is_absent_with_its_reason():
    restarted = RISING.model_copy(update={"segments": [0, 2]})
    values, absent = reduce(restarted, ["drift"])
    assert ("drift" in values, "drift" in absent) == (False, True)


def test_a_series_too_short_gives_no_drift_or_standard_error():
    two = Series(time_ps=[0.0, 1.0], values=[1.0, 2.0])
    _, absent = reduce(two, ["drift", "standard_error"])
    assert sorted(absent) == ["drift", "standard_error"]


def test_the_equilibration_time_and_effective_samples_of_a_relaxing_series():
    """A density relaxing with a 10 ps time constant over 200 ps, with noise."""
    t = np.arange(0.0, 200.0, 0.5)
    y = 1000.0 + 50.0 * np.exp(-t / 10.0) + np.random.default_rng(7).normal(0, 1.0, len(t))
    values, _ = reduce(Series(time_ps=list(t), values=list(y)),
                       ["equilibrated_from_ps", "effective_samples"])
    assert (10.0 <= values["equilibrated_from_ps"] <= 80.0, values["effective_samples"] > 50) \
        == (True, True)
