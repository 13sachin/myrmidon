import pytest

from myrmidon.engines.mimic.adapter import ADAPTER
from myrmidon.engines.mimic.diagnostics import DIPOLE_FACTS, RUN_FACTS

# (an observable's property, the unit a coupled run's QM log states it in, its statistics)
READ_FROM_THE_LOG = [
    ("dipole", "D", {"mean", "sd", "final"}),
    ("thermodynamics", "K", {"mean", "sd", "final"}),
    ("energy_drift", "Ha/ps", {"value"}),
]


@pytest.mark.parametrize("name,unit,statistics", READ_FROM_THE_LOG)
def test_a_coupled_runs_log_states_the_property(name, unit, statistics):
    reader = ADAPTER.observable_reader(name)
    assert (reader.reads, reader.unit, set(reader.fields)) == ("run_log", unit, statistics)


@pytest.mark.parametrize("name", [name for name, _, _ in READ_FROM_THE_LOG])
def test_a_mean_a_log_reader_names_is_a_fact_the_log_is_read_into(name):
    reader = ADAPTER.observable_reader(name)
    assert reader.fields.get("mean", reader.fields.get("value")) in {**RUN_FACTS, **DIPOLE_FACTS}


def test_a_property_no_log_states_has_no_reader():
    assert ADAPTER.observable_reader("rmsd") is None


# (a property, whether segments' logs one after another state it as one log does)
@pytest.mark.parametrize("name,joined", [("thermodynamics", True), ("dipole", True),
                                         ("energy_drift", False)])
def test_a_slope_over_steps_is_not_read_from_segments_logs_joined(name, joined):
    assert ADAPTER.observable_reader(name).over_segments is joined
