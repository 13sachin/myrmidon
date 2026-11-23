"""A reference state is read from a mandate's words once, against the mandate's stages."""

import pytest

from myrmidon.core.mandate import Deliverable, Mandate, Method, Stage
from myrmidon.core.observable import Observable, StateRef


def _md(name: str) -> Stage:
    return Stage(name=name, kind="dynamics", ensemble="NVE", duration_ps=10)


@pytest.fixture
def mandate() -> Mandate:
    return Mandate(question="q", method=Method(stages=[
        Stage(name="em", kind="minimize"), _md("nvt"), _md("production"), _md("cool")]))


@pytest.mark.parametrize(("text", "expected"), [
    (None, StateRef(kind="stage_start", stage="production")),
    ("stage_start", StateRef(kind="stage_start", stage="production")),
    ("nvt", StateRef(kind="stage_end", stage="nvt")),
    ("production", StateRef(kind="stage_end", stage="production")),
    ("minimised", StateRef(kind="stage_end", stage="em")),
    ("minimized", StateRef(kind="stage_end", stage="em")),
    ("inputs/crystal.pdb", StateRef(kind="structure", path="inputs/crystal.pdb")),
    ("crystal.gro", StateRef(kind="structure", path="crystal.gro")),
])
def test_a_reference_frame_parses_to_the_state_it_names(mandate, text, expected):
    assert StateRef.parse(text, mandate, "production") == expected


@pytest.mark.parametrize("text", ["heating", "cool"])
def test_a_reference_frame_naming_no_earlier_stage_is_refused(mandate, text):
    with pytest.raises(ValueError):
        StateRef.parse(text, mandate, "production")


def test_minimised_is_refused_when_no_minimisation_precedes_the_stage():
    dynamics = Mandate(question="q", method=Method(stages=[_md("md")]))
    with pytest.raises(ValueError):
        StateRef.parse("minimised", dynamics, "md")


def test_a_deliverables_observable_carries_its_parsed_reference_state(mandate):
    d = Deliverable(name="lig", property="rmsd", target="ligand", over="production",
                    reference_frame="minimised", statistics=["mean"])
    assert d.observable(mandate) == Observable(
        property="rmsd", target="ligand", over="production", statistics=["mean"],
        reference_state=StateRef(kind="stage_end", stage="em"))


def test_two_observables_of_one_question_share_a_digest():
    assert Observable(property="rmsd", target="ligand").digest() == Observable(
        property="rmsd", target="ligand").digest()


def test_one_question_measured_over_two_stages_shares_a_digest():
    assert Observable(property="rmsd", target="ligand", over="nvt").digest() == Observable(
        property="rmsd", target="ligand", over="production").digest()


def test_each_stages_own_first_frame_is_one_reference_state_in_a_digest():
    first, second = (Observable(property="rmsd", target="ligand", over=stage,
                                reference_state=StateRef(kind="stage_start", stage=stage))
                     for stage in ("nvt", "production"))
    assert first.digest() == second.digest()


def test_the_ends_of_two_stages_are_two_reference_states_in_a_digest():
    first, second = (Observable(property="rmsd", target="ligand", over="production",
                                reference_state=StateRef(kind="stage_end", stage=stage))
                     for stage in ("em", "nvt"))
    assert first.digest() != second.digest()


def test_a_measurement_recorded_with_another_digest_of_one_definition_compares():
    from myrmidon.core.observable import Measurement, incomparable

    observable = Observable(property="force_rmse", over="a")
    recorded = Measurement(observable=observable, observable_digest="recorded otherwise")
    assert incomparable(recorded, Measurement.of(observable)) == ""


def test_observables_of_two_questions_differ_in_digest():
    assert Observable(property="rmsd", target="ligand").digest() != Observable(
        property="rmsf", target="ligand").digest()


# (the second measurement's Observable, whether it compares with a force error over stage a):
# one question over another stage compares; another property or other atoms does not
COMPARED = [
    ({"property": "force_rmse", "over": "b"}, True),
    ({"property": "rmsd", "over": "a"}, False),
    ({"property": "force_rmse", "over": "a", "target": "ligand"}, False),
]


@pytest.mark.parametrize("other,compares", COMPARED)
def test_two_measurements_compare_when_they_are_of_one_question(other, compares):
    from myrmidon.core.observable import Measurement, incomparable

    first = Measurement.of(Observable(property="force_rmse", over="a"))
    assert (incomparable(first, Measurement.of(Observable(**other))) == "") is compares


def test_an_observable_without_a_window_keeps_its_digest():
    """The digest of an Observable that states no window, as it was before windows."""
    from myrmidon.core.observable import Align, Observable

    observable = Observable(property="rmsd", target="ligand", align_to=Align(subsystem="protein"),
                            over="production", statistics=["mean", "final"])
    assert observable.digest() == (
        "7cfdef9cbd323869ca76930cf85f75e6973de3f5f4105d2f5cab6ab4cbc24b72")


# (the Observable, its words): its subsystems and their atoms, the superposition, the state
# it starts from, the stage and the part of its run
WORDS = [
    (Observable(property="rmsd", target="ligand", over="production",
                align_to={"subsystem": "protein", "atoms": "backbone"},
                reference_state=StateRef(kind="stage_end", stage="em")),
     "rmsd of ligand (heavy atoms), superposed on protein (backbone), from the end of em, "
     "over production"),
    (Observable(property="min_distance", target="ligand", reference="protein", atoms="all",
                over="npt", window={"from_ps": 200.0}),
     "min_distance between ligand and protein (all atoms), from 200 ps of npt"),
    (Observable(property="temperature", over="nvt", statistics=["mean", "drift"]),
     "temperature, over nvt, stating mean, drift"),
]


@pytest.mark.parametrize("observable,words", WORDS)
def test_observable_words_state_alignment_and_reference_in_english(observable, words):
    assert observable.words() == words


def test_shown_measurement_includes_words_progress_and_series_path():
    from myrmidon.core.observable import Measurement, Quantity, SeriesProgress

    progress = SeriesProgress(points=2, start_ps=0.0, end_ps=1.0, first=1.0, final=2.0,
                              min=1.0, min_at_ps=0.0, max=2.0, max_at_ps=1.0)
    observable = Observable(property="rmsd", target="ligand", over="production")
    shown = Measurement.of(observable, quantities=[Quantity(
        name="rmsd", unit="Å", statistics={"mean": 1.5}, series="09_analysis/rmsd.npz",
        progress=progress)]).shown()
    (quantity,) = shown["quantities"]
    assert (shown["measured"], quantity["series"], quantity["progress"]["points"]) == (
        observable.words(), "09_analysis/rmsd.npz", 2)
