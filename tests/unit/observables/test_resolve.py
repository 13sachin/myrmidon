import pytest

from myrmidon.analysis.selection import resolve as resolve_reference
from myrmidon.core.mandate import Deliverable, Mandate, Method, Stage, Subsystem, System
from myrmidon.core.manifest import Component, Manifest, ResolvedSelection, TemplateAtom
from myrmidon.core.observable import Observable, StateRef
from myrmidon.observables.resolve import (
    resolve,
    resolve_deliverable,
    side_names,
    sides_of,
    state_file,
)


def _atoms(resname, *names):
    return [TemplateAtom(name=n, resname=resname, resnr=1, charge=0.0) for n in names]


#: two protein chains and a ligand
TEMPLATES = {"Protein_chain_A": _atoms("ALA", "N", "CA", "C", "H"),
             "Protein_chain_B": _atoms("GLY", "N", "CA", "C", "O"),
             "JZ4": _atoms("JZ4", "C1", "C2", "H1")}
MANIFEST = Manifest(n_atoms=11, templates=TEMPLATES, components=[
    Component(id=f"{m}#1", molecule=m, kind=k, index=1, start=start,
              atoms_per_copy=len(TEMPLATES[m]))
    for m, k, start in (("Protein_chain_A", "protein", 1), ("Protein_chain_B", "protein", 5),
                        ("JZ4", "ligand", 9))]).sealed()
#: the atoms each side of a deliverable names; ``pocket`` resolved to none
SIDES = {"receptor": resolve_reference(MANIFEST, "Protein_chain_A#1"),
         "peptide": resolve_reference(MANIFEST, "Protein_chain_B#1"),
         "ligand": resolve_reference(MANIFEST, "JZ4"),
         "pocket": resolve_reference(MANIFEST, "pocket")}
BACKBONE = "name N CA C O P O5' C5' C3' O3'"


def _compiled(deliverable):
    return resolve_deliverable(Mandate(question="q"), Deliverable(name="d", **deliverable),
                               SIDES, MANIFEST)


def test_named_atom_pair_resolves_to_its_pinned_ordinals(ws_ctx):
    observable = Observable(property="pair_distance", pairs={"contact": [
        {"of": "JZ4#1", "name": "C1"}, {"of": "Protein_chain_A#1", "name": "N"}]})
    sides = sides_of(ws_ctx, None, MANIFEST, observable)
    result = resolve(observable, None, MANIFEST, sides)
    assert (result.problems, result.params["pairs"]) == ([], {"contact": (9, 1)})


def test_atom_pair_with_a_missing_pin_is_not_resolved_again(ws_ctx):
    from myrmidon.core.mandate import pin_manifest

    mandate = Mandate(question="q", system=System(
        manifest=pin_manifest(ws_ctx.workspace, MANIFEST)))
    observable = Observable(property="pair_distance", pairs={"contact": [
        {"of": "JZ4#1", "name": "C1"}, {"of": "Protein_chain_A#1", "name": "N"}]})
    sides = sides_of(ws_ctx, mandate, MANIFEST, observable)
    assert {s.code for s in sides.values()} == {"SELECTION_NOT_PINNED"}


def test_ordinal_pair_is_shown_with_resolved_atom_names(ws_ctx):
    observable = Observable(property="pair_distance", pairs={"contact": [9, 1]})
    sides = sides_of(ws_ctx, None, MANIFEST, observable)
    result = resolve(observable, None, MANIFEST, sides)
    assert result.description == (
        "pair_distance of contact: JZ4#1 1 C1 (atom 9) to Protein_chain_A#1 1 N (atom 1)")


def test_pair_endpoint_matching_multiple_atoms_is_refused(ws_ctx):
    manifest = MANIFEST.model_copy(deep=True)
    manifest.groups["protein"] = ["Protein_chain_A#1", "Protein_chain_B#1"]
    manifest = manifest.sealed()
    observable = Observable(property="pair_distance", pairs={"contact": [
        {"of": "protein", "name": "N"}, 9]})
    sides = sides_of(ws_ctx, None, manifest, observable)
    assert len(resolve(observable, None, manifest, sides).problems) == 1


# (the deliverable, a parameter it compiles to). Each side is the atoms its reference resolved
# to, by their ordinals 0-based, held to one atom filter; a superposed ligand by its heavy
# atoms on the receptor's backbone from the stage's first frame
COMPILED = [
    ({"property": "min_distance", "target": "peptide", "reference": "receptor"},
     ("selection2", "index 0:3 and not name H*")),
    ({"property": "rmsd", "target": "peptide", "atoms": "backbone"},
     ("selection", f"index 4:7 and {BACKBONE}")),
    ({"property": "temperature"}, ("property", "temperature")),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy",
      "align_to": {"subsystem": "receptor", "atoms": "backbone"}},
     ("fit_selection", f"index 0:3 and {BACKBONE}")),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy",
      "align_to": {"subsystem": "ligand", "atoms": "heavy"}},
     ("fit_selection", "index 8:10 and not name H*")),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy"}, ("reference_frame", 0)),
    ({"property": "min_distance", "target": "ligand", "reference": "receptor",
      "atoms": "heavy"}, ("selection", "index 8:10 and not name H*")),
]


@pytest.mark.parametrize("deliverable,compiles", COMPILED)
def test_a_deliverable_compiles_to_the_measurement_of_the_atoms_it_names(deliverable, compiles):
    out = _compiled(deliverable)
    key, value = compiles
    assert (out.problems, out.params[key]) == ([], value)


# a filter a side has no atoms for, a reference that resolved to none, a minimisation the
# mandate has none of, and a measurement it cannot make are each said
UNMEASURABLE = [
    {"property": "rmsd", "target": "ligand", "atoms": "backbone"},
    {"property": "rmsd", "target": "pocket"},
    {"property": "rmsd", "target": "ligand", "reference_frame": "minimised"},
    {"property": "pair_distance", "target": "ligand"},
    {"property": "min_distance", "target": "ligand"},
]


@pytest.mark.parametrize("deliverable", UNMEASURABLE)
def test_a_deliverable_that_cannot_be_measured_as_stated_says_why(deliverable):
    assert len(_compiled(deliverable).problems) == 1


@pytest.mark.parametrize("align_to,noted", [("ligand", True), ("receptor", False)])
def test_a_ligand_superposed_on_itself_is_measured_as_its_change_of_shape(align_to, noted):
    out = _compiled({"property": "rmsd", "target": "ligand", "atoms": "heavy",
                     "align_to": {"subsystem": align_to, "atoms": "heavy"}})
    assert bool(out.notes) is noted


def test_an_ad_hoc_observable_resolves_to_the_selection_its_deliverable_does():
    deliverable = {"property": "rmsd", "target": "peptide", "atoms": "backbone"}
    ad_hoc = resolve(Observable(**deliverable), None, MANIFEST, SIDES)
    assert ad_hoc.params["selection"] == _compiled(deliverable).params["selection"]


def test_an_ad_hoc_observable_with_no_subsystem_leaves_the_selection_to_the_call():
    assert "selection" not in resolve(Observable(property="rmsd"), None, MANIFEST, {}).params


@pytest.mark.parametrize("observable", [
    {"property": "temperature", "target": "ligand"},
    {"property": "radius_of_gyration", "target": "ligand", "reference": "receptor"},
    {"property": "min_distance", "target": "ligand", "reference": "receptor",
     "align_to": {"subsystem": "receptor"}},
])
def test_a_field_an_observables_property_does_not_take_is_set_aside_with_a_note(observable):
    out = resolve(Observable(**observable), None, MANIFEST, SIDES)
    assert (out.problems, len(out.notes)) == ([], 1)


def test_an_ad_hoc_superposition_resolves_without_a_target():
    observable = Observable(property="rmsd", align_to={"subsystem": "receptor"})
    out = resolve(observable, None, MANIFEST, SIDES)
    assert out.params["fit_selection"] == f"index 0:3 and {BACKBONE}"


@pytest.mark.parametrize("regime,region,reads", [
    ("mm", None, "energy"), ("qmmm", {"components": ["ligand"]}, "run_log")])
def test_a_stages_property_is_read_as_the_engine_that_runs_it_states_it(regime, region, reads):
    stage = Stage(name="md", kind="dynamics", regime=regime, qm_region=region,
                  ensemble="NVE", duration_ps=1)
    mandate = Mandate(question="q", method=Method(stages=[stage]))
    observable = Observable(property="temperature", over="md")
    assert resolve(observable, mandate, None, {}).reads == reads


# (the property, the regime of the stage it is measured over, whether the engine running it
# states none): a classical run states no QM dipole
@pytest.mark.parametrize("prop,regime,region,refused", [
    ("dipole_moment", "mm", None, True),
    ("dipole_moment", "qmmm", {"components": ["ligand"]}, False),
    ("temperature", "mm", None, False)])
def test_a_property_the_engine_running_the_stage_states_none_of_is_unmeasurable(
        prop, regime, region, refused):
    stage = Stage(name="md", kind="dynamics", regime=regime, qm_region=region,
                  ensemble="NVE", duration_ps=1)
    mandate = Mandate(question="q", method=Method(stages=[stage]))
    out = resolve(Observable(property=prop, over="md"), mandate, None, {})
    assert len(out.problems) == int(refused)


def _stages() -> Mandate:
    md = Stage(name="production", kind="dynamics", ensemble="NVE", duration_ps=1)
    return Mandate(question="q", method=Method(stages=[Stage(name="em", kind="minimize"), md]))


@pytest.mark.parametrize("reference_frame", ["minimised", "em", "inputs/crystal.gro"])
def test_a_mandate_states_a_reference_state_before_any_stage_has_run(reference_frame):
    d = Deliverable(name="d", property="rmsd", target="ligand", over="production",
                    reference_frame=reference_frame)
    assert resolve_deliverable(_stages(), d, SIDES, MANIFEST).problems == []


def _gro(names: list[str]) -> str:
    rows = [f"{1:5d}{'X':<5s}{n:>5s}{i + 1:5d}{0.0:8.3f}{0.0:8.3f}{0.0:8.3f}"
            for i, n in enumerate(names)]
    return "\n".join(["reference", f"{len(rows):5d}", *rows, "   3.0 3.0 3.0"]) + "\n"


#: the manifest's atom names, ordinal by ordinal
NAMES = ["N", "CA", "C", "H", "N", "CA", "C", "O", "C1", "C2", "H1"]


def test_a_stage_that_has_not_run_is_no_state_to_measure_from(ws_ctx):
    path, _ = state_file(StateRef(kind="stage_end", stage="em"), ws_ctx.workspace, MANIFEST)
    assert path == ""


@pytest.mark.parametrize("names,taken", [(NAMES, True), (NAMES[:-1], False),
                                         (NAMES[1:] + NAMES[:1], False)])
def test_a_structure_is_a_state_only_with_the_manifests_atoms_in_order(ws_ctx, names, taken):
    (ws_ctx.workspace.root / "reference.gro").write_text(_gro(names))
    path, _ = state_file(StateRef(kind="structure", path="reference.gro"), ws_ctx.workspace,
                         MANIFEST)
    assert bool(path) is taken


def test_an_ad_hoc_relation_takes_the_calls_own_second_selection():
    observable = Observable(property="min_distance", target="ligand")
    assert resolve(observable, None, MANIFEST, SIDES).problems == []


def test_only_the_subsystems_a_property_takes_are_resolved():
    observable = Observable(property="radius_of_gyration", target="ligand", reference="nowhere")
    assert side_names(observable) == ["ligand"]


def test_an_older_mandates_subsystem_is_read_through_the_manifest(ws_ctx):
    older = Mandate(question="q", system=System(subsystems={
        "lig": Subsystem(kind="ligand", resnames=["JZ4"])}))
    sides = sides_of(ws_ctx, older, MANIFEST, Observable(property="rmsd", target="lig"))
    assert isinstance(sides["lig"], ResolvedSelection)


@pytest.mark.parametrize("reference_frame", ["missing.gro", "0"])
def test_a_structure_to_measure_from_is_held_to_the_study_as_the_mandate_is_written(
        ws_ctx, reference_frame):
    d = Deliverable(name="d", property="rmsd", target="ligand", over="production",
                    reference_frame=reference_frame)
    out = resolve_deliverable(_stages(), d, SIDES, MANIFEST, ws=ws_ctx.workspace, ran=False)
    assert len(out.problems) == 1


def test_a_stages_end_is_read_not_sought_as_the_mandate_is_written(ws_ctx):
    d = Deliverable(name="d", property="rmsd", target="ligand", over="production",
                    reference_frame="minimised")
    out = resolve_deliverable(_stages(), d, SIDES, MANIFEST, ws=ws_ctx.workspace, ran=False)
    assert out.problems == []


def _over(stage_fields: dict, **observable) -> list[str]:
    """The problems of ``observable`` resolved over one stage ``md`` of a mandate."""
    stage = Stage(name="md", kind="dynamics", ensemble="NVE", **stage_fields)
    mandate = Mandate(question="q", method=Method(stages=[stage]))
    return resolve(Observable(over="md", **observable), mandate, MANIFEST, SIDES).problems


#: a coupled stage, its quantum region the ligand
COUPLED = {"regime": "qmmm", "qm_region": {"components": ["ligand"]}, "duration_ps": 1}


# (the stage, the property asked over it, whether it is a problem): a coupled run states no
# pressure (its cell is fixed), its temperature it does
@pytest.mark.parametrize("stage,prop,refused", [(COUPLED, "pressure", True),
                                                (COUPLED, "temperature", False)])
def test_a_quantity_the_stages_engine_does_not_state_is_a_problem(stage, prop, refused):
    assert bool(_over(stage, property=prop)) is refused


#: two sides of a relation between subsystems
TWO = {"target": "ligand", "reference": "receptor"}


# (a single number's deliverable, whether it is a problem): with statistics or a window, or
# with neither
@pytest.mark.parametrize("observable,refused", [
    ({"property": "force_rmse", "statistics": ["mean"]}, True),
    ({"property": "force_rmse"}, False),
    ({"property": "contacts", **TWO, "window": {"last_ps": 0.5}}, True),
    ({"property": "contacts", **TWO}, False)])
def test_statistics_or_a_window_asked_of_a_single_number_are_a_problem(observable, refused):
    assert bool(_over({"duration_ps": 1}, **observable)) is refused


# (a profile's deliverable, whether it is a problem): a time statistic, or one it states
@pytest.mark.parametrize("observable,statistic,refused", [
    ({"property": "rmsf", "target": "ligand"}, "final", True),
    ({"property": "rmsf", "target": "ligand"}, "max", False),
    ({"property": "rdf", **TWO}, "mean", True),
    ({"property": "rdf", **TWO}, "peak_position_a", False)])
def test_a_time_statistic_of_a_profile_is_a_problem(observable, statistic, refused):
    assert bool(_over({"duration_ps": 1}, statistics=[statistic], **observable)) is refused


# (a profile's window, whether it is a problem): the frames from a time, or a closing part
@pytest.mark.parametrize("window,refused", [({"last_ps": 0.5}, True), ({"from_ps": 0.5}, False)])
def test_a_profiles_window_states_the_time_its_frames_start(window, refused):
    assert bool(_over({"duration_ps": 1}, property="rmsf", target="ligand",
                      window=window)) is refused


# (a series' statistic, whether it is a problem): one no series gives, or one it does
@pytest.mark.parametrize("statistic,refused", [("peak_height", True), ("drift", False)])
def test_a_statistic_a_series_does_not_give_is_a_problem(statistic, refused):
    assert bool(_over({"duration_ps": 1}, property="temperature",
                      statistics=[statistic])) is refused


# (a dipole moment's target, whether it is a problem): another subsystem than the stage's
# quantum region, the region, or none
@pytest.mark.parametrize("target,refused", [("receptor", True), ("ligand", False), ("", False)])
def test_a_dipole_moment_of_a_target_the_engine_does_not_state_is_a_problem(target, refused):
    assert bool(_over(COUPLED, property="dipole_moment", target=target)) is refused


# (a window over a 1 ps stage, whether it is a problem)
@pytest.mark.parametrize("window,refused", [({"last_ps": 2.0}, True), ({"from_ps": 1.5}, True),
                                            ({"last_ps": 0.5}, False), ({"from_ps": 0.5}, False)])
def test_a_window_outside_the_stage_is_a_problem(window, refused):
    assert bool(_over({"duration_ps": 1}, property="temperature", window=window)) is refused


def test_the_measured_line_states_quantity_unit_statistics_window_and_source():
    stage = Stage(name="heat", kind="dynamics", ensemble="NVT", temperature_k=300,
                  **COUPLED)
    mandate = Mandate(question="q", method=Method(stages=[stage]))
    out = resolve(Observable(property="temperature", over="heat", statistics=["final"],
                             window={"last_ps": 0.05}), mandate, MANIFEST, SIDES)
    assert out.line() == ("temperature (K): final over the last 0.05 ps of heat; read from "
                          "the run log as TEMPP (ionic temperature)")
