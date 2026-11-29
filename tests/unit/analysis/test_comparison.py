"""Classical ensembles held to a reference ensemble (analysis/comparison.py)."""

import pytest

from myrmidon.core.observable import Measurement, Observable, Quantity


def _measured(prop, over, *stats, **data):
    return Measurement.of(Observable(property=prop, over=over), data=data, quantities=[
        Quantity(name=prop, statistics={"mean": mean, "sd": sd}) for mean, sd in stats])


# (the property, the reference's (mean, sd) per replica, the arm's) -> the arm's (mean
# deviation, fluctuation ratio)
@pytest.mark.parametrize("prop,reference,arm,found", [
    ("pair_distance", [(2.0, 0.1)], [(2.3, 0.2)], (0.3, 2.0)),
    # a periodic angle differs on the circle: 170° and -170° are 20° apart
    ("dihedral", [(170.0, 5.0)], [(-170.0, 5.0)], (20.0, 1.0)),
    # replicas pool: their means averaged, their spread the within and between variance
    ("pair_distance", [(2.0, 0.1)], [(2.0, 0.0), (2.2, 0.0)], (0.1, 1.0)),
])
def test_an_arm_is_compared_with_the_reference_by_its_mean_and_its_fluctuation(
        prop, reference, arm, found):
    from myrmidon.analysis.comparison import comparisons

    measured = [(_measured(prop, "qmmm", s), "qmmm", "") for s in reference]
    measured += [(_measured(prop, f"md{i}", s), "mm", "fit.top") for i, s in enumerate(arm)]
    (row,) = comparisons(measured)

    assert (row["arm"], row["classical"]["replicas"], row["retention_difference"]) == (
        "fit.top", len(arm), None)
    assert (row["mean_deviation"], row["fluctuation_ratio"]) == pytest.approx(found)


# (what the reference's shell held, what the arm's held) -> the retention difference
@pytest.mark.parametrize("prop,reference,arm,difference", [
    # four waters held throughout against four drawn from twelve in turn
    ("coordination_number", {"unique_coordinators": 4}, {"unique_coordinators": 12},
     4 / 12 - 1.0),
    # a hydrogen bond held 90% of the time against 30%, and one the arm alone forms at 20%
    ("hydrogen_bonds",
     {"hbonds": [{"donor": {"serial": 1}, "acceptor": {"serial": 2}, "occupancy": 0.9}]},
     {"hbonds": [{"donor": {"serial": 1}, "acceptor": {"serial": 2}, "occupancy": 0.3},
                 {"donor": {"serial": 3}, "acceptor": {"serial": 2}, "occupancy": 0.2}]},
     (0.6 + 0.2) / 2),
])
def test_how_much_of_a_shell_stays_is_compared_with_the_reference(prop, reference, arm,
                                                                  difference):
    from myrmidon.analysis.comparison import PARENT, comparisons

    (row,) = comparisons([(_measured(prop, "qmmm", (4.0, 0.5), **reference), "qmmm", ""),
                          (_measured(prop, "md", (4.0, 0.5), **arm), "mm", "")])
    assert (row["arm"], row["retention_difference"]) == (PARENT, pytest.approx(difference))


def test_measurements_of_different_observables_are_never_compared():
    from myrmidon.analysis.comparison import comparisons

    reference = _measured("pair_distance", "qmmm", (2.0, 0.1))
    other = Measurement.of(Observable(property="pair_distance", over="md", target="ligand"),
                           quantities=[Quantity(name="pair_distance",
                                                statistics={"mean": 2.1, "sd": 0.1})])
    assert comparisons([(reference, "qmmm", ""), (other, "mm", "")]) == []
