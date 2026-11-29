import pytest

from myrmidon.analysis.observables import (
    OBSERVABLES,
    build_quantities,
    offered,
)
from myrmidon.core.observable import Extracted, Series


def test_every_property_is_stated_by_an_extractor_or_a_registered_engine():
    from typing import get_args

    from myrmidon.analysis.trajectory import TrajectoryRequest

    literal, _ = get_args(TrajectoryRequest.model_fields["metric"].annotation)  # Literal | None
    metrics = set(get_args(literal))
    unstated = [name for name, d in OBSERVABLES.items()
                if (d.stated_by == "extractor" and d.extractor not in metrics)
                or (d.stated_by == "engine" and name not in offered())]
    assert unstated == []


def test_a_measured_quantity_takes_its_name_and_unit_from_its_declaration():
    found = Extracted(series={"": Series(time_ps=[0.0, 1.0, 2.0], values=[1.0, 2.0, 3.0])})
    (quantity,), _ = build_quantities(OBSERVABLES["rmsd"], None, found, ["mean"])
    assert (quantity.name, quantity.unit, quantity.statistics) == ("rmsd", "Å", {"mean": 2.0})


def test_a_dihedral_is_summarised_on_the_circle_by_its_declaration():
    found = Extracted(series={"x": Series(time_ps=[0.0, 1.0, 2.0], values=[179.0, -179.0, 179.0])})
    (quantity,), _ = build_quantities(OBSERVABLES["dihedral"], None, found, ["mean"])
    assert abs(quantity.statistics["mean"]) == pytest.approx(179.67, abs=0.01)


def test_a_drift_is_stated_per_its_readers_time_unit():
    from myrmidon.engines.registry import ObservableReader

    reader = ObservableReader(reads="run_log", term="t", unit="Ha", drift_per="ps",
                              series=lambda ctx, params: None)
    found = Extracted(series={"": Series(time_ps=[0.0, 1.0, 2.0], values=[1.0, 2.0, 3.0])})
    (quantity,), _ = build_quantities(OBSERVABLES["conserved_energy"], reader, found, ["drift"])
    assert (quantity.unit, quantity.units) == ("Ha", {"drift": "Ha/ps"})


def test_a_statistic_the_series_cannot_give_is_said_not_estimated():
    """One value has a mean and no spread: the spread is a finding, never a number."""
    found = Extracted(series={"": Series(time_ps=[0.0], values=[1.0])})
    (quantity,), notes = build_quantities(OBSERVABLES["rmsd"], None, found, ["mean", "sd"])
    assert (quantity.statistics, [n.id for n in notes]) == (
        {"mean": 1.0}, ["STATISTIC_NOT_ESTIMATED"])


# (property, the engine that states it, statistics and the unit each is stated in): a
# drift per its reader's time unit, a count of samples in none, a profile in each value's
# own unit, a scalar in the property's
STATED_UNITS = [
    ("potential_energy", "cpmd", {"mean": "Ha", "drift": "Ha/ps", "effective_samples": ""}),
    ("temperature", "gromacs", {"final": "K", "drift": "K/ns", "effective_samples": ""}),
    ("rdf", "any engine", {"peak_position_a": "Å", "peak_height": ""}),
    ("contacts", "any engine", {"value": ""}),
]


@pytest.mark.parametrize("name,engine,units", STATED_UNITS)
def test_each_statistic_a_property_offers_is_stated_in_its_own_unit(name, engine, units):
    from myrmidon.analysis.observables import observable_contracts

    (contract,) = observable_contracts([name])
    (stated,) = [s for s in contract["stated_by"] if s["engine"] == engine]
    assert {k: stated["statistics"][k] for k in units} == units
