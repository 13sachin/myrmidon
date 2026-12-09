"""A reference state is read from a protocol's words once, against the protocol's stages."""

import pytest

from myrmidon.core.observable import Observable, StateRef
from myrmidon.core.simulation import QMRegion, SimulationSpec, Stage, observable_of


def _md(name: str) -> Stage:
    return Stage(name=name, kind="molecular_dynamics", ensemble="NVE", duration_ps=10)


@pytest.fixture
def mandate() -> SimulationSpec:
    return SimulationSpec(stages=[
        Stage(name="em", kind="energy_minimization"), _md("nvt"), _md("production"), _md("cool")])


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
    dynamics = SimulationSpec(stages=[_md("md")])
    with pytest.raises(ValueError):
        StateRef.parse("minimised", dynamics, "md")


@pytest.mark.parametrize(("text", "expected"), [
    ("minimised", "minimise"), ("qm_minimise", "qm_minimise")])
def test_minimised_over_a_coupled_stage_is_the_classical_minimisation(text, expected):
    """A coupled minimisation writes no pose the classical production is measured
    against."""
    region = QMRegion(components=["ligand"])
    coupled = SimulationSpec(stages=[
        Stage(name="minimise", kind="energy_minimization"), _md("production"),
        Stage(name="qm_minimise", kind="energy_minimization", regime="qmmm",
              qm_region=region),
        Stage(name="qm_production", kind="molecular_dynamics", regime="qmmm",
              qm_region=region, ensemble="NVE", duration_ps=1)])
    assert StateRef.parse(text, coupled, "qm_production") == StateRef(
        kind="stage_end", stage=expected)


def test_a_deliverables_observable_carries_its_parsed_reference_state(mandate):
    d = {"name": "lig", "property": "rmsd", "target": "ligand", "over": "production",
         "reference_frame": "minimised", "statistics": ["mean"]}
    assert observable_of(d, mandate) == Observable(
        property="rmsd", target="ligand", over="production", statistics=["mean"],
        reference_state=StateRef(kind="stage_end", stage="em"))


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

    observable = Observable(property="radius_of_gyration", over="a")
    recorded = Measurement(observable=observable, observable_digest="recorded otherwise")
    assert incomparable(recorded, Measurement.of(observable)) == ""


def test_observables_of_two_questions_differ_in_digest():
    assert Observable(property="rmsd", target="ligand").digest() != Observable(
        property="rmsf", target="ligand").digest()


# (the second measurement's Observable, whether it compares with a radius of gyration over stage a):
# one question over another stage compares; another property or other atoms does not
COMPARED = [
    ({"property": "radius_of_gyration", "over": "b"}, True),
    ({"property": "rmsd", "over": "a"}, False),
    ({"property": "radius_of_gyration", "over": "a", "target": "ligand"}, False),
]


@pytest.mark.parametrize("other,compares", COMPARED)
def test_two_measurements_compare_when_they_are_of_one_question(other, compares):
    from myrmidon.core.observable import Measurement, incomparable

    first = Measurement.of(Observable(property="radius_of_gyration", over="a"))
    assert (incomparable(first, Measurement.of(Observable(**other))) == "") is compares


def test_an_observable_without_a_window_keeps_its_digest():
    """The digest of an Observable that states no window, as it was before windows."""
    from myrmidon.core.observable import Align, Observable

    observable = Observable(property="rmsd", target="ligand", align_to=Align(subsystem="protein"),
                            over="production", statistics=["mean", "final"])
    assert observable.digest() == (
        "7cfdef9cbd323869ca76930cf85f75e6973de3f5f4105d2f5cab6ab4cbc24b72")




@pytest.mark.parametrize(("written", "atom"), [
    ("protein A:219 O", {"of": "protein", "residue": "A:219", "name": "O"}),
    ("ligand N1", {"of": "ligand", "residue": "", "name": "N1"}),
    (7, 7),
])
def test_a_named_atom_reads_from_its_shorthand(written, atom):
    o = Observable(property="bond_angle", angles={"x": [written, 1, 2]})
    first = o.angles["x"][0]
    assert (first if isinstance(first, int) else first.model_dump()) == atom


def test_a_named_atom_of_one_word_is_refused():
    with pytest.raises(ValueError):
        Observable(property="pair_distance", pairs={"x": ["O", 1]})


def test_angles_and_dihedrals_pin_their_endpoints_and_speak_in_words(mandate):
    from myrmidon.analysis.selection import references
    from myrmidon.core.simulation import observable_words

    angle = Observable(property="bond_angle", over="production",
                       angles={"triad": ["protein A:57 NE2", 12, "ligand C7"]})
    spec = mandate.model_copy(update={"observables": {"a": angle}})
    assert len(references(spec)) == 3
    assert "protein A:57 NE2 - 12 - ligand C7" in observable_words(angle)

