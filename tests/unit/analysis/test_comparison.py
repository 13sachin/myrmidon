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


def _shell(*serials):
    """A coordination number held by ``serials``, most present first, over a run that saw
    no other."""
    return {"unique_coordinators": len(serials),
            "coordinators": [{"first_serial": s, "occupancy": 1.0} for s in serials]}


# (the property, the reference's shell, the bound (max change, direction), each reserved
# start -> arm -> (mean, data, stage fields); the starts paired, the mean change, the
# uncertainty, the starts left unpaired, the mean change in the bound's direction minus the
# bound, its standard error across starts, each start's (parent, fitted) share of the
# reference's fixed shell)
PAIRED = [
    # a contact lengthens by 0.6 Å at both starts, beside a 0.2 Å bound on a gain
    ("pair_distance", None, (0.2, "gain"),
     {"a": {"parent": (2.0,), "fitted": (2.6,)}, "b": {"parent": (2.1,), "fitted": (2.75,)}},
     (2, 0.625, "between_starts", [], 0.425, 0.025, [])),
    ("pair_distance", None, (0.2, "gain"),
     {"a": {"parent": (2.0,), "fitted": (2.05,)}, "b": {"parent": (2.1,), "fitted": (2.15,)}},
     (2, 0.05, "between_starts", [], -0.15, 0.0, [])),
    # a mean change above the bound by less than its standard error
    ("pair_distance", None, (0.2, "gain"),
     {"a": {"parent": (2.0,), "fitted": (2.1,)}, "b": {"parent": (2.0,), "fitted": (2.5,)}},
     (2, 0.3, "between_starts", [], 0.1, 0.2, [])),
    # a gain beside a bound on a loss: the change is taken in the bound's direction
    ("pair_distance", None, (0.2, "loss"),
     {"a": {"parent": (2.0,), "fitted": (2.6,)}, "b": {"parent": (2.1,), "fitted": (2.75,)}},
     (2, 0.625, "between_starts", [], -0.825, 0.025, [])),
    # one start carries no spread across starts
    ("pair_distance", None, (0.2, "either"), {"a": {"parent": (2.0,), "fitted": (2.6,)}},
     (1, 0.6, "unavailable", [], 0.4, None, [])),
    # a start lacking its fitted arm, and one whose arms ran at different temperatures
    ("pair_distance", None, (0.2, "either"),
     {"a": {"parent": (2.0,), "fitted": (2.05,)}, "b": {"parent": (2.0,)},
      "c": {"parent": (2.0,), "fitted": (2.0, {}, {"temperature_k": 310})}},
     (1, 0.05, "unavailable", ["b", "c"], -0.15, None, [])),
    # the measured change survives even when subtracting the bound loses it to rounding
    ("pair_distance", None, (1e16, "loss"),
     {"a": {"parent": (2.0,), "fitted": (1.75,)}},
     (1, -0.25, "unavailable", [], -1e16, None, [])),
    # a dihedral changes on the circle
    ("dihedral", None, (30.0, "either"),
     {"a": {"parent": (170.0,), "fitted": (-170.0,)}, "b": {"parent": (175.0,),
                                                            "fitted": (-175.0,)}},
     (2, 15.0, "between_starts", [], -15.0, 5.0, [])),
    # a change of exactly the bound, at angles whose sum and difference do not round-trip
    ("dihedral", None, (30.0, "either"),
     {"a": {"parent": (-126.8,), "fitted": (-156.8,)},
      "b": {"parent": (-126.8,), "fitted": (-156.8,)}},
     (2, -30.0, "between_starts", [], 0.0, 0.0, [])),
    # an arm whose mean is not a number pairs with nothing
    ("pair_distance", None, (0.2, "either"),
     {"a": {"parent": (float("nan"),), "fitted": (2.0,)},
      "b": {"parent": (2.0,), "fitted": (2.1,)}},
     (1, 0.1, "unavailable", ["a"], -0.1, None, [])),
    # the reference holds atoms 5, 9, 13 fixed; the fitted arm keeps the count with
    # another coordinator in place of 13 at one start, which the parent keeps
    ("coordination_number", _shell(5, 9, 13), (1.0, "either"),
     {"a": {"parent": (3.0, _shell(5, 9, 13)), "fitted": (3.0, _shell(5, 9, 21))},
      "b": {"parent": (3.0, _shell(5, 9, 13)), "fitted": (3.0, _shell(5, 9, 13))}},
     (2, 0.0, "between_starts", [], -1.0, 0.0, [(1.0, 2 / 3), (1.0, 1.0)])),
    # an exchanging reference shell is no fixed shell: only the count is held to the bound
    ("coordination_number", _shell(5, 9, 13, 21), (1.0, "either"),
     {"a": {"parent": (3.0, _shell(5, 9, 13)), "fitted": (3.0, _shell(5, 9, 21))},
      "b": {"parent": (3.0, _shell(5, 9, 13)), "fitted": (3.0, _shell(5, 9, 13))}},
     (2, 0.0, "between_starts", [], -1.0, 0.0, [])),
]


@pytest.mark.parametrize("prop,reference,bound,starts,found", PAIRED)
def test_a_candidate_is_held_to_its_parent_over_paired_starts(prop, reference, bound, starts,
                                                              found):
    """The fitted arm minus the parent's at each reserved start both start from, stated
    beside the design's bound; a fixed shell's coordinators counted by identity."""
    from myrmidon.analysis.comparison import paired_changes

    measured = [(_measured(prop, "qmmm", (3.0, 0.1), **(reference or {})),
                 _stage("qmmm", "qmmm"))]
    for start, arms in starts.items():
        for arm, (mean, *more) in arms.items():
            data, fields = (*more, {}, {})[:2]
            name = f"{arm}_{start}"
            measured.append((_measured(prop, name, (mean, 0.1), **data),
                             _stage(name, starts_from=start, **fields,
                                    parameters=("bundle/cand.top" if arm == "fitted" else ""))))
    (row,) = paired_changes(measured, measured[0][0].observable_digest, "bundle/cand.top",
                            {"observable": "x", "max_change": bound[0], "direction": bound[1]})
    assert "status" not in row
    if found[1] is not None:
        assert row["directed_change"] == pytest.approx(
            {"loss": -found[1], "gain": found[1], "either": abs(found[1])}[bound[1]])
    assert (row["n_starts"], row["mean_change"], row["uncertainty"], row["unpaired"],
            row["change_minus_bound"], row["standard_error"],
            [(r["retention"]["parent"], r["retention"]["fitted"]) for r in row["starts"]
             if "retention" in r]) == (
        found[0], pytest.approx(found[1]), found[2], found[3],
        pytest.approx(found[4], abs=1e-9), pytest.approx(found[5], abs=1e-9),
        [pytest.approx(pair) for pair in found[6]])
