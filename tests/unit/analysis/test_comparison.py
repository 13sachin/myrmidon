"""Classical ensembles held to a reference ensemble (analysis/comparison.py)."""

import pytest

from myrmidon.core.observable import Measurement, Observable, Quantity
from myrmidon.core.simulation import Stage


def _stage(name, regime="mm", parameters="", **over):
    held = {"name": name, "kind": "molecular_dynamics", "ensemble": "NVT",
            "temperature_k": 300, "steps": 10, "regime": regime, "parameters_from": parameters,
            **({"qm_region": {"components": ["ligand"]}} if regime != "mm" else {}), **over}
    return Stage.model_validate(held)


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

    measured = [(_measured(prop, "qmmm", s), _stage("qmmm", "qmmm")) for s in reference]
    measured += [(_measured(prop, f"md{i}", s), _stage(f"md{i}", parameters="fit.top"))
                 for i, s in enumerate(arm)]
    (row,) = comparisons(measured)

    assert (row["arm"], row["classical"]["stages"], row["retention_difference"]) == (
        "fit.top", [f"md{i}" for i in range(len(arm))], None)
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

    (row,) = comparisons([(_measured(prop, "qmmm", (4.0, 0.5), **reference),
                           _stage("qmmm", "qmmm")),
                          (_measured(prop, "md", (4.0, 0.5), **arm), _stage("md"))])
    assert (row["arm"], row["retention_difference"]) == (PARENT, pytest.approx(difference))


def test_measurements_of_different_observables_are_never_compared():
    from myrmidon.analysis.comparison import comparisons

    reference = _measured("pair_distance", "qmmm", (2.0, 0.1))
    other = Measurement.of(Observable(property="pair_distance", over="md", target="ligand"),
                           quantities=[Quantity(name="pair_distance",
                                                statistics={"mean": 2.1, "sd": 0.1})])
    assert comparisons([(reference, _stage("qmmm", "qmmm")), (other, _stage("md"))]) == []


def test_a_stage_measured_again_heating_and_restrained_runs_are_no_replicas():
    """Only a stage's latest measurement counts, once; a heating ramp and a restrained run
    sample no one ensemble, and a coupled run at another temperature is not the reference."""
    from myrmidon.analysis.comparison import comparisons

    ramp = {"start_k": 100, "to_k": 300, "rate_k_per_au": 0.01}
    measured = [(_measured("pair_distance", "qmmm", (2.0, 0.1)), _stage("qmmm", "qmmm")),
                (_measured("pair_distance", "hot", (9.0, 0.1)),
                 _stage("hot", "qmmm", temperature_k=400)),
                (_measured("pair_distance", "heat", (9.0, 0.1)),
                 _stage("heat", temperature_k=ramp)),
                (_measured("pair_distance", "held", (9.0, 0.1)),
                 _stage("held", restraints=["ligand"])),
                (_measured("pair_distance", "md", (9.0, 0.1)), _stage("md")),
                (_measured("pair_distance", "md", (2.5, 0.1)), _stage("md"))]
    (row,) = comparisons(measured)
    assert (row["reference"]["stages"], row["classical"]["stages"], row["mean_deviation"]) == (
        ["qmmm"], ["md"], pytest.approx(0.5))
