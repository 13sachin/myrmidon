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


def _with(path: str, value):
    data = copy.deepcopy(SITE)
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
]


@pytest.mark.parametrize("path,value,fields", CHECKS)
def test_a_spec_is_held_from_approval_by_each_field_it_cannot_compile(path, value, fields):
    from myrmidon.core.study_spec import StudySpec, spec_errors
    from myrmidon.orchestration.spec import spec_problems

    data = _with(path, value)
    problems = spec_errors(data) or spec_problems(StudySpec.model_validate(data))
    assert {p.split(":")[0] for p in problems} == fields, problems
