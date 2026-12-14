"""The simulation protocol as typed physics: what a stage, a Hamiltonian, a selection and a
seed accept, and the protocol a study reads from its own file or an older mandate."""

from pathlib import Path

import pytest

from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.simulation import Hamiltonian, Stage

# (a Hamiltonian as a call writes it, the MM method it names — "" left to the topology)
HAMILTONIANS = [("mm", ""), (" MM ", ""), ("classical", ""), ("amber", "amber"),
                ({"mm": "amber"}, "amber"), ({"mm": "amber99sb-ildn"}, "amber99sb-ildn")]


@pytest.mark.parametrize("given,mm", HAMILTONIANS)
def test_a_hamiltonian_named_in_a_word_is_read_as_its_method(given, mm):
    assert Hamiltonian.model_validate(given).mm == mm


# (a selection's residues as a call writes them, as read): a number or a range, as words
@pytest.mark.parametrize("given", [["1"], ["1-163"], ["A:57", "A:HIS57"]])
def test_a_selections_residues_are_read_as_written(given):
    assert SelectionDefinition.model_validate({"of": "protein", "residues": given}).residues \
        == given


def test_qm_region_accepts_an_inline_residue_selection():
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.simulation import QMRegion

    region = QMRegion.model_validate({"components": ["ligand", {
        "of": "protein", "residues": ["A:42A"], "atoms": "sidechain"}]})
    assert region.components[1] == SelectionDefinition(
        of="protein", residues=["A:42A"], atoms="sidechain")


@pytest.mark.parametrize("destinations,valid", [
    (["input.inp", "run.tpr", "data/one.psp", "data/two.psp"], True),
    (["../input.inp"], False), (["/input.inp"], False), (["a\\b"], False),
    (["a//b"], False), (["a/./b"], False), (["."], False), ([""], False),
    (["same", "same"], False), (["a", "a/b"], False),
])
def test_supplied_destinations(destinations, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import StageSeed

    with nullcontext() if valid else pytest.raises(ValidationError):
        StageSeed(files=[{"source": "source", "destination": name, "role": "companion"}
                         for name in destinations])



@pytest.mark.parametrize("fields", [{"steps": 10}, {"ensemble": "NVE"},
                                     {"starts_from": "previous"}, {"parameters_from": "other"},
                                     {"qm_region": {"components": ["solute"], "charge": 0}}])
def test_a_compiled_seed_does_not_silently_transform_its_bundle(fields):
    from pydantic import ValidationError

    from myrmidon.core.simulation import Stage

    stage = {"name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
        {"source": "a", "destination": "a", "role": "cpmd_input"},
        {"source": "b", "destination": "b", "role": "tpr"}]}}
    with pytest.raises(ValidationError):
        Stage.model_validate({**stage, **fields, "kind": "molecular_dynamics" if "steps" in fields
                              or "ensemble" in fields else "task"})



def test_empty_boundary_schema_preserves_legacy_body_and_explicit_pairs_roundtrip():
    from myrmidon.core.simulation import QMRegion

    region = QMRegion(components=["solute"], charge=0)
    assert "boundaries" not in region.model_dump(mode="json")
    pair = {"core": {"of": "fragment", "name": "CB"},
            "cap": {"of": "fragment", "name": "CA"}}
    specified = QMRegion(components=["solute"], boundaries=[pair])
    assert specified.model_dump(mode="json")["boundaries"] == [
        {key: {**value, "residue": ""} for key, value in pair.items()}]
    assert specified.charge is None and specified.multiplicity is None


DECK = {"source": "run.mdp", "destination": "run.mdp", "role": "mdp"}
TPR = {"source": "run.tpr", "destination": "run.tpr", "role": "tpr"}


# (a stage's kind, its seed's files, what else it carries; whether a mandate can hold it)
@pytest.mark.parametrize("kind, files, extra, valid", [
    ("task", [DECK], {}, True),
    ("energy_minimization", [DECK, {**DECK, "destination": "x.dat", "role": "companion"}], {},
     True),
    ("task", [{**DECK, "role": "companion"}], {}, False),
    ("energy_minimization", [DECK, {**DECK, "destination": "other.mdp"}], {}, False),
    ("task", [DECK, TPR], {}, False),
    ("task", [TPR], {}, True),
    ("task", [TPR, {**DECK, "role": "cpmd_input", "destination": "a.inp"}],
     {"regime": "qmmm", "qm_region": {"components": ["ligand"]}}, False),
    ("task", [TPR], {"regime": "qmmm"}, False),
    ("task", [TPR, {**DECK, "role": "cpmd_input", "destination": "a.inp"}], {}, False),
    ("single_point_calculation", [TPR], {"temperature_k": 300}, False),
    ("task", [TPR, {**DECK, "role": "qm_input", "destination": "a.inp"}], {"regime": "qmmm"},
     True),
    ("task", [{**DECK, "role": "qm_input", "destination": "a.inp"},
              {**DECK, "role": "cpmd_input", "destination": "b.inp"}], {"regime": "qmmm"},
     False),
], ids=["task_with_deck", "deck_and_companion", "task_without_deck", "two_decks_of_one_engine",
        "an_mdp_beside_its_tpr", "compiled_tpr", "a_qm_region_beside_a_compiled_seed",
        "coupled_regime_without_a_cpmd_input", "classical_regime_with_a_cpmd_input",
        "a_term_its_files_state", "coupled_regime_with_a_qm_input", "two_qm_inputs"])
def test_a_seed_states_one_deck_per_engine_and_a_compiled_one_its_own_system(kind, files,
                                                                              extra, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import Stage

    with nullcontext() if valid else pytest.raises(ValidationError):
        Stage.model_validate({"name": "s", "kind": kind, "seed": {"files": files}, **extra})



@pytest.mark.parametrize("lmax", [{"C": "p"}, {"C": "X"}])
def test_an_lmax_cpmd_reads_as_no_channel_is_refused(lmax):
    """CPMD reads the channel letter case-sensitively: a lowercase one is no channel."""
    from pydantic import ValidationError

    from myrmidon.core.simulation import QM

    with pytest.raises(ValidationError):
        QM(method="blyp_mt", pseudopotential_lmax=lmax)



# (the mandate file an older study holds, what its restraint named by target alone holds):
# a schema 3 mandate wrote out heavy atoms; a schema 2 one kept the topology's switches
LEGACY = [(2, None), (3, "heavy")]


@pytest.mark.parametrize("schema,restrained", LEGACY)
def test_an_older_study_reads_its_protocol_from_its_mandate(ws_ctx, schema, restrained):
    import yaml

    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.workspace import MANDATE_FILE

    (ws_ctx.workspace.root / MANDATE_FILE).write_text(yaml.safe_dump({
        "schema": schema, "question": "q",
        "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [
            {"name": "em", "kind": "minimize", "restraints": ["protein"]},
            {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVE", "steps": 10}]},
        "deliverables": [{"name": "pose", "property": "rmsd", "target": "protein",
                          "over": "md", "reference_frame": "minimised"}]}))
    spec = read_protocol(ws_ctx.workspace)
    assert ([s.kind for s in spec.stages], spec.stages[0].restraints[0].atoms,
            spec.hamiltonian.mm, spec.observables["pose"].reference_state.stage) == (
        ["energy_minimization", "molecular_dynamics"], restrained, "amber", "em")


ONE_STATE = {"kind": "single_state", "state": "bound", "production": ["sampled"],
             "primary": [{"stage": "sampled", "deliverable": "energy"}]}


# (the guided design a protocol states): the file names a design only where one is stated,
# so a protocol written before designs were is the same file, and either reads back whole
@pytest.mark.parametrize("design", [None, {**ONE_STATE, "production": ["em"],
                                           "primary": [{"stage": "em",
                                                        "deliverable": "energy"}]}])
def test_a_protocol_file_is_read_back_as_written_and_stands_over_the_mandate(ws_ctx, design):
    import yaml

    from myrmidon.core.observable import Observable
    from myrmidon.core.simulation import (
        SimulationSpec,
        Stage,
        read_protocol,
        write_protocol,
    )
    from myrmidon.core.workspace import MANDATE_FILE, PROTOCOL_FILE

    (ws_ctx.workspace.root / MANDATE_FILE).write_text(
        "schema: 3\nquestion: q\nmethod: {stages: [{name: other, kind: energy_minimization}]}\n")
    written = write_protocol(ws_ctx.workspace, SimulationSpec(
        hamiltonian=Hamiltonian(mm="amber"),
        stages=[Stage(name="em", kind="energy_minimization", restraints=["protein"])],
        observables={"energy": Observable(property="potential_energy", over="em")},
        active_site=design))
    on_file = yaml.safe_load((ws_ctx.workspace.root / PROTOCOL_FILE).read_text())
    assert (read_protocol(ws_ctx.workspace), on_file.get("active_site")) == (written, design)


def _pin(name: str, digit: str) -> dict:
    return {"path": f"system/{name}.json", "sha256": digit * 64}


MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 10, "restraints": ["protein"]}
SAMPLED = {**MD, "name": "sampled", "sampling_ps": 1}
HELD = {"hamiltonian": {"mm": "amber"}, "system": {"resolved": {"protein": _pin("protein", "0")}},
        "stages": [MD, SAMPLED]}


# (the protocol's part written again, as it is then; whether a stage prepared before stands):
# what is measured over a stage that states its sampling, the atoms only a measurement
# names, or the question asked, is not what is run; an observable over a stage that states
# none sets its frames; the guided design says what answers the question, not what is run
@pytest.mark.parametrize("part,written,stands", [
    ("active_site", ONE_STATE, True),
    ("observables", {"energy": {"property": "potential_energy", "over": "sampled"}}, True),
    ("observables", {"energy": {"property": "potential_energy", "over": "md"}}, False),
    ("system", {"selections": {"pocket": {"of": "protein", "residues": ["57"]}},
                "resolved": {"protein": _pin("protein", "0"), "pocket": _pin("pocket", "1")}},
     True),
    ("system", {"resolved": {"protein": _pin("protein", "2")}}, False),
    ("stages", [{**MD, "temperature_k": 310}, SAMPLED], False),
    ("hamiltonian", {"mm": "charmm36"}, False),
    ("question", "Another question", True),
])
def test_a_stage_prepared_stands_while_what_is_simulated_is_unchanged(ws_ctx, part, written,
                                                                       stands):
    from myrmidon.core.simulation import SimulationSpec, protocol_digest, write_protocol

    ws = ws_ctx.workspace
    write_protocol(ws, SimulationSpec.model_validate(HELD))
    under = protocol_digest(ws)
    write_protocol(ws, SimulationSpec.model_validate({**HELD, part: written}))
    assert (protocol_digest(ws) == under) == stands


# (a stage's list value, the lock stated, whether it holds): a mapping is compared by its
# content, whatever the order of its keys
LIST_LOCKS = [
    ([{"core": "C1", "cap": "H1"}], [{"cap": "H1", "core": "C1"}], True),
    ([{"core": "C1", "cap": "H1"}], [{"core": "C2", "cap": "H1"}], False),
    ([{"a": {"y": 1, "x": [{"q": 1, "p": 2}]}}], [{"a": {"x": [{"p": 2, "q": 1}], "y": 1}}],
     True),
    ([{"target": "protein", "atoms": "heavy"}], ["protein"], True),
    ([{"target": "protein", "atoms": None}], [{"target": "protein"}], True),
    ([{"target": "protein", "atoms": "heavy", "k_kj_mol_nm2": 1000.0}],
     [{"atoms": "heavy", "k_kj_mol_nm2": 1000, "target": "protein"}], True),
    ([1000.0], [1000], True),
    ([{"target": "protein", "atoms": "heavy", "k_kj_mol_nm2": 1000.0}],
     [{"target": "protein", "atoms": "heavy", "k_kj_mol_nm2": 500}], False),
]


@pytest.mark.parametrize("value,constraint,held", LIST_LOCKS)
def test_a_list_lock_holds_whatever_the_key_order_of_its_mappings(value, constraint, held):
    from myrmidon.core.simulation import holds

    assert holds(value, constraint) is held


# (the lock's constraint, the field it is on, whether it reads as a list)
LOCK_WORDS = [
    (["protein"], "restraints", True),
    ([{"core": "C1", "cap": "H1"}], "qm_region.boundaries", True),
    (["ligand", "protein"], "qm_region.components", True),
    (["NVT", "NPT"], "ensemble", False),
    ([{"core": "C1", "cap": "H1"}], "", True),
]


@pytest.mark.parametrize("constraint,field,listed", LOCK_WORDS)
def test_a_lock_on_a_list_field_reads_as_that_list_and_a_choice_as_one_of(
        constraint, field, listed):
    from myrmidon.core.simulation import constraint_words

    words = constraint_words(constraint, field)
    assert (words.startswith("["), words.startswith("one of")) == (listed, not listed)


_MD = {"name": "run", "kind": "molecular_dynamics", "duration_ps": 1.0}


@pytest.mark.parametrize("stage,holds", [
    ({**_MD, "ensemble": "NVT", "temperature_k": 300.0}, True),
    ({**_MD, "ensemble": "NPT", "temperature_k": 300.0, "pressure_bar": 1.0}, True),
    ({**_MD, "ensemble": "NVT", "temperature_k": {"to_k": 300.0}}, False),
    ({**_MD, "ensemble": "NVE"}, False),
    ({"name": "relax", "kind": "energy_minimization"}, False),
])
def test_a_stage_holds_a_temperature_when_thermostatted_at_a_constant_target(stage, holds):
    assert Stage.model_validate(stage).holds_temperature is holds


_ARMS = [{**_MD, "ensemble": "NVE", "name": name} for name in ("prot_a", "deprot_a")]
_COMPARISON = {"hypothesis": "the protonated arm holds the near-attack geometry more often",
               "competing_explanation": "the two arms sample different starting conformers",
               "observable": "nac", "arms": ["prot", "deprot"],
               "matched_starts": [{"id": "a", "independence": "independent_conformer",
                                   "stages": {"prot": "prot_a", "deprot": "deprot_a"}}]}

# (what a comparison states beyond _COMPARISON, whether a protocol of the two arm stages
# holds it): its arms and matched starts are each named once, every start runs each arm on a
# stage of the protocol and no two arms on one and states how independent it is, its
# contrast is between two of its arms, a start is of a follow-up it allows, and its roles
# name a proton only where one transfers
_START = _COMPARISON["matched_starts"][0]

COMPARISONS = [
    ({}, True),
    ({"contrast": "deprot_minus_prot"}, True),
    ({"contrast": "prot_minus_apo"}, False),
    ({"arms": ["prot", "prot"]}, False),
    ({"arms": ["prot", "deprot", "apo"]}, False),
    ({"matched_starts": [{**_START, "stages": {"prot": "prot_a"}}]}, False),
    ({"matched_starts": [{**_START, "stages": {"prot": "prot_a", "deprot": "prot_a"}}]},
     False),
    ({"matched_starts": [{**_START, "stages": {"prot": "prot_a", "deprot": "deprot_b"}}]},
     False),
    ({"matched_starts": [_START] * 2}, False),
    ({"matched_starts": [{**_START, "followup": "repeat"}]}, False),
    ({"roles": {"kind": "nucleophilic_attack", "donor": "protein A:195 OG", "acceptor": 12,
                "proton": "protein A:195 HG"}}, False),
]


@pytest.mark.parametrize("stated,valid", COMPARISONS)
def test_a_comparison_names_its_arms_once_and_a_stage_for_each_at_every_start(stated, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import SimulationSpec

    with nullcontext() if valid else pytest.raises(ValidationError):
        SimulationSpec.model_validate({"stages": _ARMS,
                                       "comparisons": {"state": {**_COMPARISON, **stated}}})


# (the arm stages' lengths, the start's independence, what the comparison declares; the
# starts by independence, each arm's planned length and unit, the shorter over the longer
# length, the sign and smallest effect declared): a length in steps beside one in ps has
# no ratio, and what is not declared is None
DESIGNS = [
    ([{"duration_ps": 2.0}, {"duration_ps": 100.0}], "shared_start", {},
     {"shared_start": ["a"]}, [(2.0, "ps"), (100.0, "ps")], 0.02, (None, None)),
    ([{"duration_ps": 5.0}, {"duration_ps": 5.0}], "independent_conformer",
     {"expected_sign": "positive", "meaningful_effect": 0.1},
     {"independent_conformer": ["a"]}, [(5.0, "ps"), (5.0, "ps")], 1.0, ("positive", 0.1)),
    ([{"duration_ps": None, "steps": 500}, {"duration_ps": 1.0}], "velocity_seed", {},
     {"velocity_seed": ["a"]}, [(500, "steps"), (1.0, "ps")], None, (None, None)),
]


@pytest.mark.parametrize("lengths,independence,declared,starts,planned,ratio,effect", DESIGNS,
                         ids=["shared-unequal-undeclared", "independent-equal-declared",
                              "an-arm-in-steps"])
def test_a_comparison_states_its_planned_design_as_facts(lengths, independence, declared,
                                                         starts, planned, ratio, effect):
    from myrmidon.core.simulation import SimulationSpec, comparison_facts

    spec = SimulationSpec.model_validate({
        "stages": [{**arm, **length} for arm, length in zip(_ARMS, lengths, strict=True)],
        "comparisons": {"state": {**_COMPARISON, **declared, "matched_starts": [
            {**_START, "independence": independence}]}}})
    (facts,) = comparison_facts(spec)
    assert (facts["comparison"], facts["starts"],
            [(row["start"], row["arm"], row["stage"]) for row in facts["planned"]],
            [(row["length"], row["unit"]) for row in facts["planned"]],
            facts["shorter_over_longer"], (facts["expected_sign"], facts["meaningful_effect"]),
            facts["competing_explanation"]) == (
        "state", starts, [("a", "prot", "prot_a"), ("a", "deprot", "deprot_a")], planned,
        {"a": ratio}, effect, _COMPARISON["competing_explanation"])


# (the QM part as stated, as the approval reads it): a choice per element reads element=value
QM_WORDS = [
    ({"functional": "BLYP", "cutoff_ry": 70}, "functional BLYP at 70 Ry"),
    ({"method": "blyp_mt", "pseudopotential_species": {"Mg": "Mg_MT.psp", "O": "O_MT.psp"}},
     "blyp_mt species Mg=Mg_MT.psp, O=O_MT.psp"),
]


@pytest.mark.parametrize("stated,words", QM_WORDS)
def test_the_qm_part_reads_each_elements_choice_as_element_and_value(stated, words):
    from myrmidon.core.simulation import QM

    assert QM.model_validate(stated).describe() == words


def test_a_qm_region_the_stage_before_stated_reads_as_the_same_region():
    from myrmidon.core.simulation import stage_words

    stage = Stage.model_validate({"name": "anneal", "kind": "molecular_dynamics",
                                  "regime": "qmmm", "ensemble": "NVE", "steps": 10,
                                  "qm_region": {"components": ["ligand"], "charge": 0}})
    alone = stage_words(stage.model_copy(update={"qm_region": None}))
    assert (stage_words(stage).startswith(alone + ", QM: ligand, charge 0"),
            stage_words(stage, same_qm=True)) == (True, alone + ", same QM region")


CALIBRATION = {"targets": ["LIG"], "net_charge": -1,
               "applicability": "the ligand in its one bonding and coordination topology",
               "endpoint": {"atoms": "all_qm", "metric": "relative_force_rmse",
                            "required_improvement": 0.2},
               "stages": ["charges", "lj"],
               "split": {"groups": {"a": {"role": "training", "conformer": "c1"},
                                    "b": {"role": "selection", "conformer": "c2"},
                                    "c": {"role": "final", "conformer": "c3"}}}}
_BOUND = {"observable": "contact", "max_change": 0.1, "direction": "loss"}


# (the calibration design stated, whether it holds): each fit stage and each bounded
# observable is named once
@pytest.mark.parametrize("stated,valid", [
    ({}, True),
    ({"non_regression": [_BOUND]}, True),
    ({"stages": ["charges", "charges"]}, False),
    ({"non_regression": [_BOUND, {**_BOUND, "max_change": 0.2}]}, False),
])
def test_a_calibration_design_names_each_stage_and_bounded_observable_once(stated, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import ForceMatchingDesign

    with nullcontext() if valid else pytest.raises(ValidationError):
        ForceMatchingDesign.model_validate({**CALIBRATION, **stated})


def _pose_stages(release_from: str = "A_on", extra: list[dict] | None = None) -> list[dict]:
    """Two candidates' density-guided refinements and their releases, A's release starting
    from ``release_from``."""
    md = {"kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
          "duration_ps": 10}
    return [{**md, "name": "A_on"}, {**md, "name": "A_off", "starts_from": release_from},
            {**md, "name": "B_on"}, {**md, "name": "B_off", "starts_from": "B_on"},
            *(extra or [])]


def _ligand_placement(**stated) -> dict:
    """A pose screen over the stages of ``_pose_stages``, as ``stated`` words it otherwise."""
    return {"ligand": "ligand", "pocket": "pocket",
            "candidates": {"A": {"refine": "A_on", "release": ["A_off"]},
                           "B": {"refine": "B_on", "release": ["B_off"]}},
            "maps": "half_maps", "work_map": "maps/half1.mrc", "reserved_map": "maps/half2.mrc",
            **stated}


_HELD_BY_RESTRAINT = _pose_stages(extra=[])
_HELD_BY_RESTRAINT[1] = {**_HELD_BY_RESTRAINT[1], "restraints": [{"target": "protein"}]}

# (the stages, the pose screen stated over them; whether the protocol holds): each release
# continues from its own candidate's refinement and restrains nothing, each stage is a
# candidate's alone and exists, and the maps are two files for half-maps and one for a full map
@pytest.mark.parametrize("stages,screen,valid", [
    (_pose_stages(), _ligand_placement(), True),
    (_pose_stages("B_on"), _ligand_placement(), False),
    (_HELD_BY_RESTRAINT, _ligand_placement(), False),
    (_pose_stages(), _ligand_placement(candidates={
        "A": {"refine": "A_on", "release": ["A_off"]},
        "B": {"refine": "B_on", "release": ["B_gone"]}}), False),
    (_pose_stages(), _ligand_placement(maps="full_map"), False),
    (_pose_stages(), _ligand_placement(reserved_map="maps/half1.mrc"), False),
    (_pose_stages(), _ligand_placement(reserved_map="./maps/half1.mrc"), False),
    (_pose_stages(), _ligand_placement(candidates={
        "A": {"refine": "A_on", "release": ["A_off"]},
        "B": {"refine": "A_on", "release": ["A_off"]}}), False),
])
def test_a_ligand_placement_releases_each_candidate_from_its_own_refinement(stages, screen, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.core.simulation import SimulationSpec

    with nullcontext() if valid else pytest.raises(ValidationError):
        spec = SimulationSpec.model_validate({"stages": stages, "cryoem_pose": screen})
        assert sorted(spec.guided_design()) == ["cryoem_pose"]


def test_a_ligand_placement_names_each_map_by_one_workspace_path():
    from myrmidon.workflows.ligand_placement.spec import CryoEMPoseDesign

    design = CryoEMPoseDesign.model_validate(_ligand_placement(
        work_map="./maps/half_1.mrc", reserved_map="./maps/half_2.mrc"))
    assert (design.work_map, design.reserved_map) == ("maps/half_1.mrc", "maps/half_2.mrc")


# (the active-site design, the calibration design a protocol states; the parts of the guided
# design an approval keeps): a protocol stating neither keeps none, so its baseline is the
# one it was approved with before calibration designs were, and a calibration design is
# kept whole
@pytest.mark.parametrize("active_site,force_matching,kept", [
    (None, None, None),
    (ONE_STATE, None, ["design"]),
    (None, CALIBRATION, ["force_matching"]),
    (ONE_STATE, CALIBRATION, ["design", "force_matching"]),
])
def test_an_approval_keeps_each_guided_design_a_protocol_states(active_site, force_matching,
                                                                 kept):
    from myrmidon.core.simulation import ForceMatchingDesign, SimulationSpec

    spec = SimulationSpec.model_validate({
        "stages": [{"name": "sampled", "kind": "energy_minimization"}],
        "active_site": active_site, "force_matching": force_matching})
    design = spec.guided_design()
    restated = (design or {}).get("force_matching")
    assert (sorted(design) if design is not None else None,
            restated and ForceMatchingDesign.model_validate(restated)) == (
        kept, spec.force_matching)


LAYOUTS = Path(__file__).parents[2] / "fixtures" / "protocol_layouts"


# (a protocol file as it was written before the file stated a schema, by the design it
# states): it reads to the design an approval kept, the baseline, the stage digest and the
# review digests it had, each recorded beside it, and a write of it as read is the same bytes
@pytest.mark.parametrize("name", ["no_design", "single_state", "comparison",
                                  "active_site_with_force_matching", "placement"])
def test_a_protocol_on_disk_keeps_its_bytes_design_and_digests(ws_ctx, name):
    import json

    from myrmidon.core import mandate
    from myrmidon.core.simulation import read_protocol, write_protocol
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.orchestration.report import review_snapshot

    ws = ws_ctx.workspace
    held = json.loads((LAYOUTS / "expected.json").read_text())[name]
    written = (LAYOUTS / f"{name}.yaml").read_bytes()
    (ws.root / PROTOCOL_FILE).write_bytes(written)

    spec = read_protocol(ws)
    assert {"guided_design": spec.guided_design(), "baseline": mandate.protocol_baseline(ws),
            "simulation_digest": spec.simulation_digest(),
            "reviews": {checkpoint: review_snapshot(ws_ctx, checkpoint)["digest"]
                        for checkpoint in ("pre_spend", "post_analysis")}} == {
        key: held[key] for key in ("guided_design", "baseline", "simulation_digest", "reviews")}
    write_protocol(ws, spec)
    assert (ws.root / PROTOCOL_FILE).read_bytes() == written


# (the schema a protocol is written with, the key its workflow's design is then under, what
# the file is edited to state besides, whether it is read): a file that states no schema
# names the design by the field of its kind, one written with the schema names it under its
# workflow section, and both give an approval the same design; a file of a later schema,
# however the number is spelled, or one stating the designs of two workflows, is refused
# and left as it is
@pytest.mark.parametrize("schema,field,edit,read", [
    (None, "active_site", {}, True),
    (2, "workflow", {}, True),
    (2, "workflow", {"schema": 3}, False),
    (2, "workflow", {"schema": "3"}, False),
    (None, "active_site", {"cryoem_pose": _ligand_placement()}, False),
])
def test_a_protocol_schema_is_written_and_a_later_one_refused(ws_ctx, schema, field, edit,
                                                              read):
    from contextlib import nullcontext

    import yaml

    from myrmidon.core.simulation import SimulationSpec, read_protocol, write_protocol
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.errors import WorkspaceError

    ws = ws_ctx.workspace
    path = ws.root / PROTOCOL_FILE
    write_protocol(ws, SimulationSpec.model_validate({
        "stages": [{"name": "sampled", "kind": "energy_minimization"}],
        "active_site": ONE_STATE, **({"schema": schema} if schema else {})}))
    on_file = yaml.safe_load(path.read_text())
    assert (on_file.get("schema"), on_file.get(field) is not None) == (schema, True)
    path.write_text(yaml.safe_dump({**on_file, **edit}, sort_keys=False))
    written = path.read_bytes()

    with nullcontext() if read else pytest.raises(WorkspaceError):
        assert read_protocol(ws).guided_design() == {"design": ONE_STATE}
    assert path.read_bytes() == written
