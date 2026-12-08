"""A study spec is checked before anything is built: what keeps it from an approval is named
by its field."""

import copy

import pytest

#: a coupled study of a metal site, as a researcher writes its spec
SITE = {
    "schema": 1, "aim": "Which oxygens coordinate the resting-state metal?",
    "system": {
        "source": {"pdb": "2CHE"},
        "keep": {"chains": ["A"], "hetero": ["A:MG130"], "waters": ["A:HOH131"]},
        "states": {"A:ASP57": {"form": "ASP"}, "A:MG130": {"charge": 2, "multiplicity": 1}},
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

#: the measurement as the occupancy of each donor atom is asked for
PER_ATOM = {"quantity": "fraction_of_frames_within_cutoff", "of": "A:MG130",
            "candidates": {"element": "O", "groups": ["protein", "water"]}, "identity": "atom",
            "over": "coupled_production", "distance": {"cutoff_angstrom": 2.8}}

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
    ("measure.shell", PER_ATOM, {"measure.shell.quantity"}),
    ("measure.shell.identity", "atom", {"measure.shell.identity"}),
    ("measure.shell.candidates", {"groups": ["protein", "water"]},
     {"measure.shell.candidates.groups"}),
    ("budget", None, {"budget.ceiling_core_h"}),
    ("system.model.water", None, {"system.model.water"}),
    ("method.preset", "b3lyp_nonesuch", {"method.preset"}),
    ("method.region.waters", ["A:HOH999"], {"method.region"}),
    ("measure.shell.over", "nowhere", {"measure.shell.over"}),
    ("design.kind", "pose_screen", {"design.kind"}),
    ("locks", [{"field": "method.preset", "said": "this method"}], {"locks"}),
    ("system.model.box.clearance_nm", -1.0, {"system.model.box.clearance_nm"}),
    ("design.primary", "elsewhere", {"spec"}),
    ("measure.shell.quantity", "donor_occupancy", set()),
    ("measure.shell.of", "A:MG130:MG", {"measure.shell.of"}),
    ("measure.shell", {**SITE["measure"]["shell"], "quantity": "donor_occupancy", "of": "MG"},
     {"measure.shell.of"}),
    ("system.states.A:ASP57", {"form": "ASH", "charge": 0}, {"system.states.A:ASP57"}),
    ("system.keep.waters", ["A:HOH131", "A:MG130"], {"system.keep"}),
    ("design.hypothesis", "stated where nothing is compared", {"design"}),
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
    (STATES, "system.source", {"files": {"structure": "a.gro", "topology": "a.top"}},
     {"system.source"}),
    (STATES, "overrides", {"mm_production": {"emtol": 500}}, {"overrides.mm_production"}),
]


@pytest.mark.parametrize("path,value,fields", CHECKS)
def test_a_spec_is_held_from_approval_by_each_field_it_cannot_compile(path, value, fields):
    _held_by(_with(path, value), fields)


@pytest.mark.parametrize("base,path,value,fields", COMPARISONS)
def test_a_comparison_is_held_from_approval_by_each_field_it_cannot_compile(
        base, path, value, fields):
    _held_by(_with(path, value, base), fields)


def _held_by(data, fields):
    from myrmidon.core.study_spec import StudySpec, spec_errors
    from myrmidon.orchestration.spec import spec_problems

    problems = spec_errors(data) or spec_problems(StudySpec.model_validate(data))
    assert {p.split(": ")[0] for p in problems} == fields, problems
