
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


def test_a_drift_is_stated_per_its_readers_time_unit():
    from myrmidon.engines.registry import ObservableReader

    reader = ObservableReader(reads="run_log", term="t", unit="Ha", drift_per="ps",
                              series=lambda ctx, params: None)
    found = Extracted(series={"": Series(time_ps=[0.0, 1.0, 2.0], values=[1.0, 2.0, 3.0])})
    (quantity,), _ = build_quantities(OBSERVABLES["conserved_energy"], reader, found, ["drift"])
    assert (quantity.unit, quantity.units) == ("Ha", {"drift": "Ha/ps"})
