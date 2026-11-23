import pytest

from myrmidon.analysis.observables import (
    OBSERVABLES,
    build_quantities,
    measured_property,
    offered,
    property_named,
)
from myrmidon.core.observable import Extracted, Series


# (a property's name, the property it means): itself, or the one an alias names
@pytest.mark.parametrize("name,meant", [("min_distance", "min_distance"),
                                        ("mindist", "min_distance"), ("rmsd", "rmsd"),
                                        ("rg", "radius_of_gyration"), ("unknown", "unknown")])
def test_a_property_named_by_an_alias_is_the_one_meant(name, meant):
    assert property_named(name) == meant


# (a call's parameters, the property it measures): named, or by the file only one reads
@pytest.mark.parametrize("params,meant", [
    ({"property": "rmsd"}, "rmsd"), ({"property": "mindist"}, "min_distance"),
    ({"forces": "rerun.trr"}, "force_rmse"), ({}, "")])
def test_a_calls_property_is_the_one_its_parameters_name(params, meant):
    assert measured_property(params) == meant


def test_every_property_is_stated_by_an_extractor_or_a_registered_engine():
    from typing import get_args

    from myrmidon.analysis.trajectory import TrajectoryRequest

    literal, _ = get_args(TrajectoryRequest.model_fields["metric"].annotation)  # Literal | None
    metrics = set(get_args(literal))
    unstated = [name for name, d in OBSERVABLES.items()
                if (d.stated_by == "extractor" and d.extractor not in metrics)
                or (d.stated_by == "engine" and name not in offered())]
    assert unstated == []


def test_a_property_no_registered_engine_states_is_not_offered(monkeypatch):
    """With the classical engine alone registered, the quantum region's dipole moment, which
    only the coupled engine states, is not offered."""
    from myrmidon.engines import registry
    from myrmidon.engines.gromacs.adapter import ADAPTER

    monkeypatch.setattr(registry, "adapters", lambda: (ADAPTER,))
    assert "dipole_moment" not in offered()


def test_a_measured_quantity_takes_its_name_and_unit_from_its_declaration():
    found = Extracted(series={"": Series(time_ps=[0.0, 1.0, 2.0], values=[1.0, 2.0, 3.0])})
    (quantity,), _ = build_quantities(OBSERVABLES["rmsd"], None, found, ["mean"])
    assert (quantity.name, quantity.unit, quantity.statistics) == ("rmsd", "Å", {"mean": 2.0})


def test_a_drift_is_stated_per_its_readers_time_unit():
    from myrmidon.engines.registry import ObservableReader

    reader = ObservableReader(reads="run_log", term="t", unit="Ha", drift_per="ps",
                              series=lambda ctx, params: None)
    found = Extracted(series={"": Series(time_ps=[0.0, 1.0, 2.0], values=[1.0, 2.0, 3.0])})
    (quantity,), _ = build_quantities(OBSERVABLES["conserved_energy"], reader, found, ["drift"])
    assert (quantity.unit, quantity.units) == ("Ha", {"drift": "Ha/ps"})


def test_every_offered_observable_has_a_contract():
    from myrmidon.analysis.observables import observable_contracts

    assert sorted(c["name"] for c in observable_contracts()) == sorted(offered())


def test_a_series_quantity_carries_progress_and_a_scalar_does_not():
    series = Extracted(series={"": Series(time_ps=[0.0, 1.0, 2.0], values=[1.0, 2.0, 3.0])})
    (over_time,), _ = build_quantities(OBSERVABLES["rmsd"], None, series, [])
    (counted,), _ = build_quantities(OBSERVABLES["contacts"], None, Extracted(value=4.0), [])
    assert (over_time.progress.points, counted.progress) == (3, None)
