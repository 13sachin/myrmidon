"""A QM/MM study's spec is checked before anything is built: what keeps it from an approval
is named by its field. Its system is bound to the spec's labels and atoms as the build named
them, and a spec on disk that states an older kind name reads as it did."""

import copy
from pathlib import Path

import pytest
from tests.unit.orchestration.test_report import (
    INCOMPLETE,
    OBSERVED,
    PRIMARY,
    SHELL,
    _single_state_study,
)

#: a coupled study of a metal site, as a researcher writes its spec
SITE = {
    "schema": 1, "aim": "Which oxygens coordinate the resting-state metal?",
    "system": {
        "source": {"pdb": "2CHE"},
        "keep": {"chains": ["A"], "hetero": ["A:MG130"], "waters": ["A:HOH131"]},
        "states": {"A:ASP57": {"form": "ASP"}, "A:MG130": {"charge": 2}},
        "model": {"force_field": "amber99sb-ildn", "water": "tip3p",
                  "box": {"shape": "cubic", "clearance_nm": 1.2}},
        "conditions": {"temperature_k": 300, "pressure_bar": 1}},
    "design": {"kind": "site", "state": "resting", "primary": "shell",
               "site": {"metal": "A:MG130", "residues": ["A:ASP57"]}},
    "method": {"preset": "blyp_mt", "region": {"residues": ["A:ASP57"], "waters": ["A:HOH131"],
                                               "hetero": ["A:MG130"], "cuts": "sidechain"}},
    "sampling": {"classical": {"equilibration_ps": 200}, "coupled": {"production_ps": 0.12}},
    "measure": {"shell": {"quantity": "coordination_number", "of": "A:MG130",
                          "candidates": {"groups": ["protein"]}, "over": "coupled_production",
                          "distance": {"cutoff_angstrom": 2.8}}},
    "budget": {"ceiling_core_h": 1000}}

#: a ligand's salt bridge under the coupled and the classical Hamiltonian
BASELINE = {
    "schema": 1, "aim": "Does polarisation shorten the salt bridge?",
    "system": {
        "source": {"pdb": "3PTB"},
        "keep": {"chains": ["A"], "ligands": ["A:BEN1"], "hetero": ["A:CA480"]},
        "states": {"A:BEN1": {"smiles": "NC(=[NH2+])c1ccccc1", "net_charge": 1,
                              "atom_types": "gaff2", "charge_method": "bcc"},
                   "A:CA480": {"charge": 2}},
        "model": {"force_field": "amber99sb-ildn", "water": "tip3p",
                  "box": {"shape": "cubic", "clearance_nm": 1.2}},
        "conditions": {"temperature_k": 300, "pressure_bar": 1}},
    "design": {"kind": "comparison", "mode": "classical_baseline", "arms": ["qmmm", "mm"],
               "primary": "salt_bridge", "hypothesis": "polarisation shortens it",
               "competing_explanation": "one conformer's fluctuation spans it"},
    "method": {"preset": "blyp_mt", "region": {"residues": ["A:ASP189"], "ligands": ["A:BEN1"],
                                               "cuts": "sidechain", "charge": 0}},
    "sampling": {"classical": {"equilibration_ps": 100, "production_ps": 100},
                 "coupled": {"production_ps": 0.25, "reference_frames": 30}},
    "measure": {"salt_bridge": {"quantity": "pair_distance", "over": "each_arm",
                                "pairs": {"n1_od1": ["BEN:N1", "A:ASP189:OD1"]}}},
    "budget": {"ceiling_core_h": 300}}

#: two protonation states of one residue, compared under the coupled Hamiltonian
STATES = {**copy.deepcopy(SITE), "design": {
    "kind": "comparison", "mode": "chemical_state", "primary": "shell",
    "arms": {"asp": {"states": {"A:ASP57": {"form": "ASP"}}},
             "ash": {"states": {"A:ASP57": {"form": "ASH"}}}},
    "hypothesis": "a neutral aspartate releases the metal",
    "competing_explanation": "the shell exchanges water either way"}}
STATES["measure"]["shell"]["over"] = "each_arm"
#: the comparison whose arms set the ion's charge, not a residue's form
IONS = {**copy.deepcopy(STATES), "design": {**STATES["design"], "arms": {
    "dication": {"states": {"A:MG130": {"charge": 2}}},
    "cation": {"states": {"A:MG130": {"charge": 1}}}}}}
#: one solute studied in its own state, the QM region the solute alone: no site, no residue
SOLUTE = {**copy.deepcopy(SITE), "aim": "How long is the solute's carbonyl bond?",
          "system": {**copy.deepcopy(SITE["system"]),
                     "keep": {"chains": ["A"], "hetero": ["A:MOL1"]}, "states": {}},
          "design": {"kind": "qmmm", "state": "neutral", "primary": "bond"},
          "method": {"preset": "blyp_mt", "region": {"hetero": ["A:MOL1"]}},
          "measure": {"bond": {"quantity": "pair_distance", "over": "coupled_production",
                               "pairs": {"co": ["MOL:C", "MOL:O"]}}}}
#: three charge states of the solute, each charged one contrasted with the neutral one
CONTRASTED = {**copy.deepcopy(SOLUTE), "aim": "How does the charge change the carbonyl bond?",
              "design": {"kind": "qmmm", "mode": "chemical_state", "primary": "bond",
                         "arms": {arm: {"states": {"A:MOL1": {"charge": charge}}} for arm, charge
                                  in (("neutral", 0), ("cation", 1), ("anion", -1))},
                         "contrasts": [
                             {"contrast": "cation_minus_neutral", "expected_sign": "negative",
                              "hypothesis": "a positive charge shortens it",
                              "competing_explanation": "the bond fluctuates as much"},
                             {"contrast": "anion_minus_neutral", "meaningful_effect": 0.01,
                              "hypothesis": "a negative charge lengthens it",
                              "competing_explanation": "the solvent screens the charge"}]}}
CONTRASTED["sampling"]["protocol"] = "qmmm_solvated_solute"
CONTRASTED["measure"] = {name: {"quantity": "pair_distance", "over": "each_arm",
                                "pairs": {name: ["MOL:C", pair]}}
                         for name, pair in (("bond", "MOL:O"), ("ch", "MOL:H"))}


def _with(path: str, value, base=SITE):
    data = copy.deepcopy(base)
    *parents, last = path.split(".")
    node = data
    for part in parents:
        node = node[part]
    if value is None:
        node.pop(last)
    else:
        node[last] = value
    return data


# (where the spec differs from the site's, the fields named as keeping it from compiling)
CHECKS = [
    ("aim", "another question", set()),
    ("measure.shell.identity", "atom", {"measure.shell.identity"}),
    ("measure.shell.candidates", {"groups": ["protein", "water"]},
     {"measure.shell.candidates.groups"}),
    ("budget", None, {"budget.ceiling_core_h"}),
    ("system.model.water", None, {"system.model.water"}),
    ("method.preset", "b3lyp_nonesuch", {"method.preset"}),
    ("method.region.waters", ["A:HOH999"], {"method.region"}),
    ("measure.shell.over", "nowhere", {"measure.shell.over"}),
    ("design", {"kind": "calibration", "primary": "shell"}, {"design.kind"}),
    ("locks", [{"field": "method.preset", "said": "this method"}], {"locks"}),
    ("locks", [{"field": "measure.shell.distance", "said": "this cutoff"}], {"locks"}),
    ("locks", [{"field": "system.conditions.temperature_k", "said": "body heat"}], set()),
    ("locks", [{"field": "design.site", "said": "this site"}], {"locks"}),
    ("locks", [{"field": "system.states.A:MG130", "said": "this ion"}], set()),
    ("system.states.A:MG130", {"charge": 2, "multiplicity": 3}, {"system.states.A:MG130"}),
    ("system.source", {"files": {"structure": "a.gro", "topology": "a.top"}},
     {"system.states.A:ASP57.form"}),
    ("design.primary", "elsewhere", {"spec"}),
    ("measure.shell.quantity", "donor_occupancy", {"measure.shell.of"}),
    ("measure.shell.of", "A:MG130:MG", {"measure.shell.of"}),
    ("measure.shell", {**SITE["measure"]["shell"], "quantity": "donor_occupancy", "of": "MG"},
     {"measure.shell.of"}),
    ("system.states.A:ASP57", {"form": "ASH", "charge": 0}, {"system.states.A:ASP57"}),
    ("system.keep.waters", ["A:HOH131", "A:MG130"], {"system.keep"}),
    ("design.hypothesis", "stated where nothing is compared", {"design"}),
    ("sampling.protocol", "nonesuch", {"sampling.protocol"}),
    ("sampling.protocol", "protein_ligand_complex_in_water", {"sampling.protocol"}),
    ("sampling", {**SITE["sampling"], "protocol": "qmmm_solvated_solute",
                  "classical": {"equilibration_ps": 200, "restrained_nvt_ps": 50}},
     {"sampling.classical.restrained_nvt_ps"}),
    ("criteria", {"set": "qmmm-reporting@1", "overrides": {"min_effective_samples": 20}}, set()),
    ("criteria", {"set": "nonesuch@1"}, {"criteria.set"}),
    ("criteria", {"overrides": {"nonesuch": 1}}, {"criteria.overrides.nonesuch"}),
    ("criteria", {"overrides": {"window_match_fraction": None}},
     {"criteria.window_match_fraction"}),
]

#: (the comparison, where it differs, the fields named as keeping it from compiling)
COMPARISONS = [
    (BASELINE, "aim", "another question", set()),
    (STATES, "aim", "another question", set()),
    (BASELINE, "design.arms", ["qmmm", "qmmm"], {"design"}),
    (BASELINE, "design.arms", ["qmmm", "mm", "qm"], {"design"}),
    (BASELINE, "design.contrast", "qmmm_minus_qmmm", {"design"}),
    (BASELINE, "design.hypothesis", None, {"design"}),
    (BASELINE, "sampling.classical.production_ps", None, {"sampling.classical.production_ps"}),
    (BASELINE, "system.keep.ligands", [], {"spec"}),
    (BASELINE, "system.states.A:BEN1.charge_method", None, {"system.states.A:BEN1"}),
    (BASELINE, "measure.salt_bridge.over", "coupled_production", set()),
    (BASELINE, "measure.salt_bridge.over", "equilibrate", {"measure.salt_bridge.over"}),
    (BASELINE, "method.region.ligands", ["A:BEN2"], {"method.region"}),
    (STATES, "design.arms.ash.states.A:ASP57.form", "ASP", {"design"}),
    (STATES, "design.arms", ["asp", "ash"], {"design"}),
    (STATES, "overrides", {"each_arm": {"emtol": 500}}, set()),
    (STATES, "overrides", {"each_arm": {"emtl": 500}}, {"overrides.each_arm"}),
    (BASELINE, "overrides", {"mm_production": {"tau_tt": 1}}, {"overrides.mm_production"}),
    (STATES, "overrides", {"each_arm": {"nsteps": 1000, "&CPMD/MAXSTEP": 10}},
     {"overrides.each_arm.nsteps", "overrides.each_arm.&CPMD/MAXSTEP"}),
    (STATES, "system.source", {"files": {"structure": "a.gro", "topology": "a.top"}},
     {"system.source", "system.states.A:ASP57.form"}),
    (STATES, "locks", [{"field": "design.arms", "said": "these arms"}], set()),
    (BASELINE, "measure.salt_bridge.pairs.second", ["A:ASP189:OD2", "BEN:N2"],
     {"measure.salt_bridge.pairs"}),
    (BASELINE, "measure.salt_bridge", {**BASELINE["measure"]["salt_bridge"],
                                       "quantity": "pair_minimum", "pairs": {
        "n1_od1": ["BEN:N1", "A:ASP189:OD1"], "n2_od2": ["BEN:N2", "A:ASP189:OD2"]}}, set()),
    (BASELINE, "measure.salt_bridge.quantity", "pair_difference", {"measure.salt_bridge"}),
    (BASELINE, "measure.salt_bridge", {**BASELINE["measure"]["salt_bridge"],
                                       "quantity": "pair_minimum"}, {"measure.salt_bridge"}),
    (STATES, "measure.shell", {"quantity": "pair_difference", "over": "each_arm", "arm_pairs": {
        arm: {"oh": ["A:ASP57:OD1", "A:ASP57:HD2"], "ho": ["A:ASP57:HD2", "A:MG130:MG"]}
        for arm in ("asp", "ash")}}, set()),
    (STATES, "measure.shell", {"quantity": "pair_distance", "over": "each_arm", "arm_pairs": {
        "ash": {"oh": ["A:ASP57:OD1", "A:ASP57:HD2"]}}}, {"spec"}),
    (STATES, "measure.shell", {"quantity": "pair_distance", "over": "each_arm", "arm_pairs": {
        arm: {"oh": ["A:ASP57:OD1", "A:ASP57:HD2"]} for arm in ("asp", "ash")},
        "pairs": {"oh": ["A:ASP57:OD1", "A:ASP57:HD2"]}}, set()),
    (BASELINE, "measure.salt_bridge.arm_pairs", {"qmmm": {
        "n1_od1": ["BEN:N1", "A:ASP189:OD1"]}}, {"spec"}),
    (STATES, "method.region.charge", 2, {"method.region.charge"}),
    (BASELINE, "method.region.charge", 2, set()),
    (IONS, "method.region.charge", 2, {"method.region.charge"}),
    (IONS, "aim", "another question", set()),
    (STATES, "locks", [{"field": "budget", "said": "this budget"}], set()),
    (STATES, "overrides", {"mm_production": {"emtol": 500}}, {"overrides.mm_production"}),
    (STATES, "sampling.coupled.stages", {"anneal": {"annealing_factor": 0.99}}, set()),
    (STATES, "sampling.classical", {"equilibration_ps": 200, "restrained_npt_ps": 50}, set()),
    (STATES, "sampling.classical", {"equilibration_ps": 200, "restrained_npt_ps": 0},
     {"sampling.classical.restrained_npt_ps"}),
    (STATES, "sampling.coupled.stages", {"nve_check": {"annealing_factor": 0.99}},
     {"sampling.coupled.stages.nve_check.annealing_factor"}),
    (STATES, "design.arms.ash.states.A:ASP57", {"form": "ASH", "proton_on": "OD1"}, set()),
    (STATES, "design.arms.ash.states.A:ASP57", {"form": "ASH", "proton_on": "CG"},
     {"design.arms.ash.states.A:ASP57.proton_on"}),
    (STATES, "design.arms.asp.states.A:ASP57", {"form": "ASP", "proton_on": "OD1"},
     {"design.arms.asp.states.A:ASP57.proton_on"}),
]

#: (the state's proton, the deposited atom measured, the atom the built system names it)
EXCHANGED = [("OD1", "OD1", "OD2"), ("OD1", "OD2", "OD1"), ("OD2", "OD1", "OD1"),
             (None, "OD2", "OD2")]


@pytest.mark.parametrize("path,value,fields", CHECKS)
def test_a_spec_is_held_from_approval_by_each_field_it_cannot_compile(
        ctx, path, value, fields):
    _held_by(ctx, _with(path, value), fields)


#: (where the spec of several contrasts differs, the fields named as keeping it from compiling)
CONTRAST_CHECKS = [
    ("aim", "another question", set()),
    ("design.hypothesis", "stated beside the contrasts", {"design"}),
    ("design.kind", "comparison", {"design"}),
    ("design.contrasts", [], {"design.contrasts"}),
    ("design.contrasts", [{"contrast": "cation_minus_cation", "hypothesis": "h",
                           "competing_explanation": "e"}], {"design"}),
    ("design.contrasts", [{"contrast": "cation_minus_neutral", "hypothesis": " ",
                           "competing_explanation": "e"}], {"design"}),
    ("design.contrasts", 2 * [{"contrast": "cation_minus_neutral", "hypothesis": "h",
                               "competing_explanation": "e"}], {"design"}),
    ("design.contrasts", [{"contrast": pair, "hypothesis": "h", "competing_explanation": "e"}
                          for pair in ("cation_minus_neutral", "neutral_minus_cation")],
     {"design"}),
    ("measure.bond_anion_minus_neutral", {"quantity": "pair_distance", "over": "each_arm",
                                          "pairs": {"oh": ["MOL:O", "MOL:H"]}}, {"spec"}),
]


@pytest.mark.parametrize("base,path,value,fields", COMPARISONS + [
    (CONTRASTED, *row) for row in CONTRAST_CHECKS])
def test_a_comparison_is_held_from_approval_by_each_field_it_cannot_compile(
        ctx, base, path, value, fields):
    _held_by(ctx, _with(path, value, base), fields)


def _held_by(ctx, data, fields):
    from myrmidon.core.study_spec import spec_errors, spec_model
    from myrmidon.orchestration.spec import spec_problems

    problems = spec_errors(data) or spec_problems(spec_model(data).model_validate(data), ctx)
    assert {p.split(": ")[0] for p in problems} == fields, problems


@pytest.mark.parametrize("proton_on,measured,built", EXCHANGED)
def test_a_measurement_keeps_the_deposited_atom_the_build_renamed_to_place_the_proton(
        proton_on, measured, built):
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.study_spec import State
    from myrmidon.workflows.qmmm.binding import _atom, _System, proton_exchanges

    state = State(form="ASH", **({"proton_on": proton_on} if proton_on else {}))
    held = _System(files={}, manifest=None, kept=[], region={},
                   labelled=lambda label: SelectionDefinition(of="protein", residues=[label]),
                   renamed=proton_exchanges({"A:ASP25": state}))
    assert _atom(f"A:ASP25:{measured}", held)["name"] == built


@pytest.mark.parametrize("arm,expected", [
    ("ash", []),
    ("asp", ["measure.shell.pairs.a: A:ASP57:HD2 is no atom of the built system of arm asp"])])
def test_a_measurement_of_an_atom_an_arms_system_lacks_is_refused_naming_the_arm_and_atom(
        arm, expected):
    from myrmidon.core.manifest import SelectionDefinition
    from myrmidon.core.study_spec import Measure
    from myrmidon.workflows.qmmm.binding import _observable, _System

    absent = {"ash": set(), "asp": {"HD2"}}[arm]
    held = _System(files={}, manifest=None, kept=[], region={}, holds=lambda a: a["name"] not in
                   absent, labelled=lambda label: SelectionDefinition(of="protein",
                                                                      residues=[label]))
    measure = Measure(quantity="pair_distance", over="each_arm",
                      pairs={"a": ("A:ASP57:HD2", "A:ASP57:OD1")})
    problems = []
    _observable("shell", measure, held, {}, problems, arm)
    assert problems == expected


#: each template, the older kind name of its shape, and the schema 1 scientific digest under
#: that name
TEMPLATES = {
    "qmmm": ("site", "8ff81b11c351461ad3afa3ffcace88166d7cb1cb92280f4125060b50a71c080a"),
    "qmmm_comparison": ("comparison",
                        "5337b51448e70a57b3903c17eb8d3cf9b966962ecc2158bb96d7d7a7081f23d7")}


@pytest.mark.parametrize("template", list(TEMPLATES))
@pytest.mark.parametrize("kind", ["site", "comparison", "qmmm"])
def test_a_template_reads_to_the_same_study_under_its_older_kind_name_or_qmmm(template, kind):
    import yaml

    from myrmidon.core.study_spec import scientific_digest, spec_errors, spec_model
    from myrmidon.workflows import qmmm

    data = yaml.safe_load((Path(qmmm.__file__).parent / "specs" / f"{template}.yaml")
                          .read_text())
    older, digest = TEMPLATES[template]
    stated = {**data, "design": {**data["design"], "kind": kind}}
    if kind not in (older, "qmmm"):  # an older name requires the shape it names
        assert [e.split(": ")[0] for e in spec_errors(stated)] == ["design"]
        return
    read, as_written = (spec_model(d).model_validate(d) for d in (stated, data))
    assert read.model_dump(exclude={"design": {"kind"}}) == as_written.model_dump(
        exclude={"design": {"kind"}})
    if kind == older:
        earlier = spec_model(stated).model_validate({**stated, "schema": 1})
        assert scientific_digest(earlier) == digest


def test_a_qmmm_study_of_one_state_needs_no_site(ws_ctx):
    from tests.conftest import planted_system

    from myrmidon.core.study_spec import spec_errors, spec_model
    from myrmidon.orchestration.spec import archive_spec, compile_spec, spec_problems

    spec = spec_model(SOLUTE).model_validate(SOLUTE)
    out = compile_spec(ws_ctx, spec, {"": planted_system(ws_ctx)},
                       archive_spec(ws_ctx.workspace, "spec"))
    assert (spec_errors(SOLUTE), spec_problems(spec, ws_ctx), out.problems) == ([], [], [])
    regions = [stage["qm_region"] for stage in out.protocol["stages"] if "qm_region" in stage]
    assert out.protocol["workflow"]["design"]["kind"] == "single_state" and regions
    assert all((r["components"], r["charge"], r.get("boundaries", [])) == (
        [{"of": "MOL#1"}], 0, []) for r in regions), regions


def test_a_site_spec_still_names_its_site():
    from myrmidon.core.study_spec import spec_errors

    assert spec_errors(_with("design.site", None)) == [
        "design: Value error, a site design names its state and its site"]


@pytest.mark.parametrize("protocol", ["qmmm_covalent_region", "qmmm_ligand_in_protein"])
def test_length_rows_name_the_chosen_template(protocol):
    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import spec_rows
    from myrmidon.workflows.qmmm.compile import DEFAULT, coupled_stages

    data = _with("sampling.protocol", protocol)
    rows = [r for r in spec_rows(None, spec_model(data).model_validate(data))
            if r["field"].startswith("sampling.") and r["origin"] == "default"]
    restrained = {"sampling.classical.restrained_nvt_ps", "sampling.classical.restrained_npt_ps"}
    assert {r["basis"] for r in rows} == {f"{DEFAULT} ({protocol})"}
    assert {r["field"] for r in rows} == {f"sampling.coupled.stages.{name}"
                                          for name in coupled_stages(protocol)} | (
        restrained if protocol == "qmmm_covalent_region" else set())


@pytest.mark.parametrize("skill,topic,read", [
    ("qmmm-simulation", "", "skills/qmmm-simulation/SKILL.md"),
    ("", "pseudopotentials-and-cutoff", "topics/pseudopotentials-and-cutoff.md"),
    ("", "qmmm-region-preparation", "topics/qmmm-region-preparation.md"),
    ("annealing", "", "skills/qmmm-simulation/SKILL.md"),
    ("", "NVE check", "skills/qmmm-simulation/SKILL.md"),
])
def test_workflow_guidance_is_hashed_into_the_call(ctx, skill, topic, read):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.tool import REGISTRY
    from myrmidon.workflows.qmmm import WORKFLOW

    obs = REGISTRY.call("skill_lookup", ctx, {"skill": skill, "topic": topic})
    assert obs.error is None, obs.summary
    assert obs.inputs == [ArtifactRef.from_path(WORKFLOW.knowledge.root / read, "skill")]


@pytest.mark.parametrize("protocol", [None, "qmmm_covalent_region", "qmmm_ligand_in_protein",
                                      "qmmm_solvated_solute"])
def test_a_study_compiles_from_the_template_it_names(ws_ctx, protocol):
    from tests.conftest import planted_system

    from myrmidon.core.study_spec import spec_model
    from myrmidon.knowledge.methods import ProtocolStore
    from myrmidon.orchestration.spec import archive_spec, compile_spec, spec_problems

    def compiled(data):
        spec = spec_model(data).model_validate(data)
        out = compile_spec(ws_ctx, spec, {"": planted_system(ws_ctx)},
                           archive_spec(ws_ctx.workspace, "spec"))
        assert (spec_problems(spec, ws_ctx), out.problems) == ([], [])
        return out.protocol

    if protocol is None:  # a spec naming none compiles as one naming the workflow's own
        assert compiled(SOLUTE) == compiled(_with("sampling.protocol", "qmmm_covalent_region",
                                                  SOLUTE))
        return
    published = ProtocolStore.default().get(protocol)
    held = compiled(_with("sampling.protocol", protocol, SOLUTE))
    assert (held["protocol"], [s["name"] for s in held["stages"]]) == (
        published.ref, [s.name for s in published.stages])



def _compiled(ctx, data) -> dict:
    from tests.conftest import planted_system

    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import archive_spec, compile_spec, spec_problems

    spec = spec_model(data).model_validate(data)
    systems = {arm: planted_system(ctx, stage=arm) for arm in spec.design.arms}
    out = compile_spec(ctx, spec, systems, archive_spec(ctx.workspace, "spec"))
    assert (spec_problems(spec, ctx), out.problems) == ([], [])
    return {"protocol": out.protocol, "mandate": out.mandate}


def test_each_contrast_compiles_to_its_own_comparison(ws_ctx):
    protocol = _compiled(ws_ctx, CONTRASTED)["protocol"]
    stated = {(c["observable"], c["contrast"], c["hypothesis"], c.get("expected_sign"),
               c.get("meaningful_effect"), bool(c.get("allowed_followups")))
              for c in protocol["comparisons"].values()}
    assert (sorted(protocol["comparisons"]), protocol["workflow"]["design"]["comparison"]) == (
        ["bond", "bond_anion_minus_neutral", "ch", "ch_anion_minus_neutral"], "bond")
    assert stated == {
        ("bond", "cation_minus_neutral", "a positive charge shortens it", "negative", None, True),
        ("ch", "cation_minus_neutral", "a positive charge shortens it", "negative", None, False),
        ("bond", "anion_minus_neutral", "a negative charge lengthens it", None, 0.01, False),
        ("ch", "anion_minus_neutral", "a negative charge lengthens it", None, None, False)}


def test_one_contrast_compiles_as_before(ws_ctx):
    first = CONTRASTED["design"]["contrasts"][0]
    own = {**CONTRASTED["design"], **first}
    own.pop("contrasts")
    stated = _with("design.contrasts", [first], CONTRASTED)
    as_before = _with("design", own, CONTRASTED)
    assert _compiled(ws_ctx, stated) == _compiled(ws_ctx, as_before)


def test_a_field_an_override_names_outside_its_criterion_is_shown_on_its_row():
    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import spec_problems, spec_rows

    data = {**SITE, "criteria": {"set": "qmmm-reporting@1", "overrides": {
        "qm_temperature": {"tail_fracton": 0.5}}}}
    spec = spec_model(data).model_validate(data)
    row = next(r for r in spec_rows(None, spec) if r["field"] == "criteria.qm_temperature")
    assert row["origin"] == "researcher"
    assert "field not in the criterion: tail_fracton" in row["basis"]
    # a fact on the approval, never a stop
    assert not [p for p in spec_problems(spec) if "tail_fracton" in p]


def test_a_reason_on_one_contrast_is_shown_beside_that_contrasts_field():
    from myrmidon.core.study_spec import spec_model
    from myrmidon.orchestration.spec import spec_rows

    reasons = {"design.contrasts.0.hypothesis": "the cation pulls on the oxygen",
               "design.contrasts.2.hypothesis": "no third contrast"}
    data = {**CONTRASTED, "reasons": reasons}
    rows = spec_rows(None, spec_model(data).model_validate(data))
    assert {r["field"]: (r["value"], r["origin"]) for r in rows if r["reason"]} == {
        "design.contrasts.0.hypothesis": ("a positive charge shortens it", "researcher"),
        "design.contrasts.2.hypothesis": (None, "no such field in the spec")}


@pytest.mark.parametrize("path,value,same", [
    ("design.contrasts.1.hypothesis", "reworded", True),
    ("design.contrasts.1.competing_explanation", "reworded", True),
    ("design.contrasts.1.contrast", "cation_minus_anion", False),
    ("design.contrasts.1.contrast", "neutral_minus_anion", False),
    ("design.contrasts", CONTRASTED["design"]["contrasts"][::-1], False),
    ("design.arms", dict(reversed(CONTRASTED["design"]["arms"].items())), True)])
def test_a_contrasts_prose_stays_out_of_the_digest_and_its_arms_in_it(path, value, same):
    from myrmidon.core.study_spec import scientific_digest, spec_model

    *parents, last = path.split(".")
    data = copy.deepcopy(CONTRASTED)
    node = data
    for part in parents:
        node = node[int(part)] if isinstance(node, list) else node[part]
    node[last] = value
    digests = {scientific_digest(spec_model(d).model_validate(d)) for d in (CONTRASTED, data)}
    assert (len(digests) == 1) == same


def test_scientific_identity_follows_the_effective_contrast():
    """A comparison stating no contrast reads the first arm listed minus the second: it is
    the study that states that contrast, and listing its arms the other way round is another
    study of the opposite sign. Stated, the contrast holds whatever order the arms are listed
    in. The approval shows the contrast in effect, an inferred one as a default."""
    from myrmidon.core.study_spec import scientific_digest, spec_model
    from myrmidon.orchestration.spec import spec_rows

    def read(contrast=None, reverse=False):
        data = copy.deepcopy(STATES)
        if reverse:
            data["design"]["arms"] = dict(reversed(data["design"]["arms"].items()))
        if contrast:
            data["design"]["contrast"] = contrast
        spec = spec_model(data).model_validate(data)
        row = next(r for r in spec_rows(None, spec) if r["field"] == "design.contrast")
        return (scientific_digest(spec), spec.design.all_contrasts()[0].contrast,
                row["value"], row["origin"])

    implicit, stated = read(), read("asp_minus_ash")
    assert [implicit[1:], stated[1:], read(reverse=True)[1:]] == [
        ("asp_minus_ash", "asp_minus_ash", "default"),
        ("asp_minus_ash", "asp_minus_ash", "researcher"),
        ("ash_minus_asp", "ash_minus_asp", "default")]
    assert implicit[0] == stated[0] == read("asp_minus_ash", reverse=True)[0] != read(
        reverse=True)[0]


#: a coupled run's log of the recorded excerpt (tests/fixtures/mimic_stage/) up to its first
#: subsystem temperatures, and its closing lines
_EXCERPT = Path(__file__).parents[2] / "fixtures" / "mimic_stage" / "coupled_excerpt" / "cpmd.out"


def _coupled_log(steps: list[tuple[int, float]]) -> str:
    """The excerpt's log with these (step, T(QM) in K) as its steps, each after its
    subsystem temperatures as CPMD prints them."""
    text = _EXCERPT.read_text()
    head, tail = text[:text.index("        SUBSYSTEM TEMPERATURES:")], text[text.index(" ortho"):]
    rows = "".join(f"        SUBSYSTEM TEMPERATURES:\n        T(QM) = {t:20.2f}\n"
                   f"        T(MM) = {300.0:20.2f}\n"
                   f"{n:>10}   300.0    -248.39600    -212.41600   0.411E-04    1.69\n"
                   for n, t in steps)
    return head + rows + tail


EIGHT = [100.0, 100.0, 100.0, 100.0, 200.0, 200.0, 300.0, 300.0]
# each segment's logged steps: a continuation that keeps the step count, one that runs the
# boundary step again (the first segment's own value of it is displaced), one counted afresh
SEGMENTS = {
    "count_kept": [list(zip(range(1, 5), EIGHT[:4], strict=True)),
                   list(zip(range(5, 9), EIGHT[4:], strict=True))],
    "boundary_repeated": [[*zip(range(1, 5), EIGHT[:4], strict=True), (5, 999.0)],
                          list(zip(range(5, 9), EIGHT[4:], strict=True))],
    "counted_afresh": [list(zip(range(1, 5), EIGHT[:4], strict=True)),
                       list(zip(range(1, 5), EIGHT[4:], strict=True))],
}


@pytest.mark.parametrize("segments", SEGMENTS.values(), ids=SEGMENTS)
def test_temperature_evidence_uses_the_resolved_window(ws_ctx, segments):
    """A study that asks T(QM) over the closing half of a constant-temperature coupled stage
    is shown, by the stage's inspection, the last four of the run's eight values over both
    segments joined (250 K), with the run and the segments it covers; the engine's own facts
    over their fixed fraction cover the last segment's log alone (300 K) and say so."""
    from tests.conftest import _qmmm, coupled_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol, write_protocol
    from myrmidon.core.stage_run import StageRun
    from myrmidon.core.study_spec import spec_model
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration.spec import resolved_criteria

    data = {**SITE, "criteria": {"set": "qmmm-reporting@1", "overrides": {
        "qm_temperature": {"tail_fraction": 0.5}}}}
    criteria, _, problems = resolved_criteria(spec_model(data).model_validate(data))
    assert not [p for p in problems if "qm_temperature" in p]
    # the field the override leaves out keeps the set's value
    assert criteria.criteria["qm_temperature"].value == {"tolerance_sd": 3, "tail_fraction": 0.5}
    coupled_study(ws_ctx, [_qmmm("equil", ensemble="NVT", temperature_k=300)])
    ws = ws_ctx.workspace
    write_protocol(ws, read_protocol(ws).model_copy(update={"criteria": criteria}))
    for n, steps in enumerate(segments, start=1):
        where = ws.stage("equil") / f"{n:02d}_equil"
        where.mkdir(parents=True)
        (where / "cpmd.out").write_text(_coupled_log(steps))
        submitted = ws.ledger.append(ProvenanceEvent(
            tool="stage_run", knowledge_refs=["stage:equil"],
            params={"stage": "equil", **({"continue_run": True} if n > 1 else {})}))
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", knowledge_refs=[f"collects:{submitted}"],
            outputs=[ArtifactRef.from_path(where / "cpmd.out", "qm_log", root=ws.root)]))
    run = StageRun.of(ws, "equil")
    obs = REGISTRY.call("stage_inspect", ws_ctx, {"stage": "equil"})
    (window,) = obs.over_requested_window
    assert (window["run"], window["segments"], window["tail_fraction"], window["values"],
            window["values_used"], window["mean"], window["units"]["mean"]) == (
        run.run_id, 2, 0.5, 8, 4, pytest.approx(250.0), "K")
    assert (obs.tail_fraction, obs.t_qm_tail_mean, obs.tail_log) == (
        0.25, pytest.approx(300.0), run.file("log").path)


# (how the study's primary measurement differs from a current one of thirty uncorrelated
# samples, the observation a supported claim rests on beyond OBSERVED, what refuses the
# claim: (id, reason, and the state and stage observed where they are what refuses it); what
# the harness states of it: the estimate, its uncertainty, the
# window and frames sampled, why it states no result, the findings it carries). The numbers
# are the measurement's; an uncertainty it did not estimate stays None. Conditioning is no
# evidence of the state, nor is another state's label, a deliverable nothing measured, a
# measurement of another definition, of an earlier run or of the run before it was extended,
# or a finding left open on its provenance; how many effective samples a claim needs is the
# approved criteria's, never the gate's
WITHIN = [
    ({}, {}, [], (5.6, None, (0.0, 4.0), 5, "", [])),
    ({"statistics": {"mean": 5.6, "standard_error": 0.2, "effective_samples": 30.0}}, {}, [],
     (5.6, 0.2, (0.0, 4.0), 5, "", [])),
    ({}, {"stage": "settle", "deliverable": "settling"},
     [("CLAIM_UNKNOWN_DELIVERABLE", "not_production", "resting", "settle")],
     (None, None, (0.0, 4.0), 5, "not_production", [])),
    ({}, {"state": "oxidised"},
     [("CLAIM_UNKNOWN_DELIVERABLE", "state_unbound", "oxidised", "sample")],
     (None, None, (0.0, 4.0), 5, "state_unbound", [])),
    ({}, {"deliverable": "never"}, [(INCOMPLETE, "unmeasured")],
     (None, None, None, None, "unmeasured", [])),
    ({"measured_as": {**SHELL, "cutoff_angstrom": 3.4}}, {},
     [(INCOMPLETE, "other_definition_or_run")],
     (None, None, (0.0, 4.0), 5, "other_definition_or_run", [])),
    ({"on_run": "sample@ev-earlier"}, {}, [(INCOMPLETE, "other_definition_or_run")],
     (None, None, (0.0, 4.0), 5, "other_definition_or_run", [])),
    ({"extended": True}, {}, [(INCOMPLETE, "other_definition_or_run")],
     (None, None, (0.0, 4.0), 5, "other_definition_or_run", [])),
    ({"statistics": {"mean": 5.6, "effective_samples": 4.0}}, {}, [],
     (5.6, None, (0.0, 4.0), 5, "", [])),
    ({"finding": "LEFT_FOR_A_PERSON"}, {}, [(INCOMPLETE, "open_finding")],
     (5.6, None, (0.0, 4.0), 5, "",
      [("LEFT_FOR_A_PERSON", "sample", "provenance")])),
]


@pytest.mark.parametrize("study,observed,refused,stated", WITHIN)
def test_one_states_observation_is_its_measurement_over_the_interval_sampled(
        ws_ctx, study, observed, refused, stated):
    from myrmidon.orchestration.report import ClaimVerdict, claim_findings, claim_results

    ws = ws_ctx.workspace
    _single_state_study(ws_ctx, **study)
    claims = [ClaimVerdict(**{**PRIMARY, "evidence": {**OBSERVED, **observed}})]
    found = claim_findings(ws, claims)
    (result,) = claim_results(ws, claims, {})
    window = result["window"]
    assert ([(f.id, f.details["reason"],
              *(f.details[k] for k in ("state", "stage") if "state" in f.details))
             for f in found],
            (result["estimate"], result["uncertainty"],
             window and (window["start_ps"], window["end_ps"]), result["frames"],
             result["reason"], [(f["id"], f["stage"], f["source"])
                                for f in result["findings"]])) == (refused, stated)


@pytest.mark.parametrize("fields", [{"steps": 10}, {"ensemble": "NVE"},
                                     {"starts_from": "previous"}, {"parameters_from": "other"},
                                     {"qm_region": {"components": ["solute"], "charge": 0}}])
def test_a_compiled_seed_does_not_silently_transform_its_bundle(fields):
    from myrmidon.core.simulation import QMRegion, Stage, StageSeed
    from myrmidon.engines.registry import validate_stage_seed

    stage = {"name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
        {"source": "a", "destination": "a", "role": "cpmd_input"},
        {"source": "b", "destination": "b", "role": "tpr"}]}}
    # Exercise the compiled-input rule even where a dynamics stage also lacks ordinary
    # physical terms. The stage and supplied-input fixtures are the same in every row.
    stage["seed"] = StageSeed.model_validate(stage["seed"])
    stage.update(fields)
    if "steps" in fields or "ensemble" in fields:
        stage["kind"] = "molecular_dynamics"
    if "qm_region" in fields:
        stage["qm_region"] = QMRegion.model_validate(fields["qm_region"])
    with pytest.raises(ValueError):
        validate_stage_seed(Stage.model_construct(**stage))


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

    from myrmidon.core.simulation import Stage
    from myrmidon.engines.registry import validate_stage_seed

    stage = Stage.model_validate({"name": "s", "kind": kind, "seed": {"files": files}, **extra})
    with nullcontext() if valid else pytest.raises(ValueError):
        validate_stage_seed(stage)
