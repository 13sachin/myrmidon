import re
from pathlib import Path

import pytest

from myrmidon.core.mandate import Mandate
from myrmidon.knowledge.methods import (
    PS_PER,
    MethodStore,
    TemplateStore,
    methods_for,
    templates_for,
)

FIXTURES = Path(__file__).parents[2] / "fixtures"


NVT_100PS = {"name": "nvt", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
             "duration_ps": 100}


# decisions on one stage's step that cannot be applied: zero, a range, two values
@pytest.mark.parametrize("decisions", [
    [{"said": "a", "target": "nvt", "keys": {"dt": 0}}],
    [{"said": "a", "target": "nvt", "keys": {"dt": {"min": 0.0005, "max": 0.001}}}],
    [{"said": "a", "target": "*", "keys": {"dt": 0.002}},
     {"said": "b", "target": "nvt", "keys": {"dt": 0.001}}]])
def test_a_step_that_is_not_one_positive_number_is_said_before_anything_is_rendered(decisions):
    from myrmidon.knowledge.methods import step_problems

    mandate = Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [NVT_100PS]}, "decisions": {"yours": decisions}})
    assert len(step_problems(mandate, TemplateStore.builtin())) == 1


# (a template, the key and unit it writes the integration step in)
@pytest.mark.parametrize("template,written", [("gromacs.dynamics", ("dt", "ps")),
                                              ("cpmd.dynamics", ("&CPMD/TIMESTEP", "au")),
                                              ("gromacs.minimize", None)])
def test_a_template_writes_the_step_under_the_key_it_takes_from_the_method(template, written):
    from myrmidon.knowledge.methods import timestep_key

    templates = TemplateStore.builtin()
    assert timestep_key(templates.get(template), templates) == written


def test_a_settled_timestep_of_a_coupled_stage_is_read_in_its_engines_unit():
    """Four atomic units of time a step: 2 ps is the steps of that step."""
    from myrmidon.knowledge.methods import effective_step_ps

    stage = {**_qmmm_stage(), "steps": None, "duration_ps": 2.0}
    mandate = Mandate.model_validate({
        "question": "q", "system": QMMM, "method": {"stages": [stage]},
        "decisions": {"yours": [{"said": "their step", "target": stage["name"],
                                 "keys": {"&CPMD/TIMESTEP": 4}}]}})
    templates = TemplateStore.builtin()
    (template,) = templates_for(mandate.method.stages[0].model_dump(mode="json"), templates,
                                "cpmd")
    step, origin = effective_step_ps(mandate, mandate.method.stages[0], template,
                                     methods_for(mandate, MethodStore.builtin()), templates)
    assert (step, origin) == (4 * PS_PER["au"], "mandate:their step")


QMMM = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                        "coupling": {"scheme": "mimic"}}}


def _qmmm_stage(**over):
    return {"name": "prod", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT",
            "temperature_k": 300, "steps": 1000,
            "qm_region": {"components": ["solute"], "charge": 0}, **over}


# (what the mandate names the MM Hamiltonian, the force field the topology includes, the
# method that computes it — or None, said as missing). A name must agree with the topology;
# one that resolves to nothing falls back to it; the longest prefix wins.
RESOLUTIONS = [
    ("amber", "amber99sb-ildn", "amber"),
    ("charmm36", "amber99sb-ildn", None),  # an id must agree too
    ("amber99sb-ildn", "amber99sb-ildn", "amber"),
    ("amber99sb-ildn", "charmm36-jul2022", None),
    ("ambr", "amber99sb-ildn", "amber"),
    ("", "oplsaa", None),
    ("amber14sb-foo", "", "amber14sb"),
]


@pytest.mark.parametrize("named,included,resolved", RESOLUTIONS)
def test_the_force_field_resolves_to_the_method_that_computes_it(tmp_path, named, included,
                                                                 resolved):
    site = tmp_path / "methods"
    site.mkdir()
    text = (MethodStore.builtin_dir() / "amber.yaml").read_text()
    (site / "amber14sb.yaml").write_text(text.replace("id: amber", "id: amber14sb").replace(
        "forcefields: [amber]", "forcefields: [amber14sb]"))
    mandate = Mandate.model_validate({"question": "q",
                                      "system": {"hamiltonian": {"mm": named}}})
    methods = methods_for(mandate, MethodStore(site_path=site), included or None)
    assert ((methods.specs["mm"].id if "mm" in methods.specs else None),
            bool(methods.missing)) == (resolved, resolved is None)


def test_the_templates_interval_multiple_is_the_energy_interval_grompp_computes_at():
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_37.err").read_text()
    computed = int(re.search(r"Setting nstcalcenergy \((\d+)\)", said).group(1))
    assert TemplateStore.builtin().get("gromacs.dynamics").sampling_multiple == computed


def test_grompp_moves_an_interval_off_the_templates_multiple_to_the_next_one_up():
    multiple = TemplateStore.builtin().get("gromacs.dynamics").sampling_multiple
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_150.err").read_text()
    kept = int(re.search(r"changing nstenergy to (\d+)", said).group(1))
    assert kept == -(-150 // multiple) * multiple  # grompp takes the next multiple up


@pytest.mark.parametrize("stated,expected", [(None, 1), (1, 1), (3, 3)])
def test_spin_multiplicity_defaults_only_when_unstated(stated, expected):
    from myrmidon.knowledge.methods import spin_multiplicity

    assert spin_multiplicity(stated) == expected


def _qm_method(**fields):
    return {"id": "qm", "title": "test method", "kind": "qm", "elements": ["H", "C"],
            "sources": [{"kind": "in_house", "text": "test", "evidence": ["ev-1"]}], **fields}


def test_a_qm_method_states_the_elements_it_covers():
    from myrmidon.knowledge.methods import MethodSpec

    assert MethodSpec.model_validate(_qm_method()).elements == ["H", "C"]


@pytest.mark.parametrize("elements", [None, []])
def test_a_qm_method_without_element_coverage_does_not_load(elements):
    from pydantic import ValidationError

    from myrmidon.knowledge.methods import MethodSpec

    with pytest.raises(ValidationError, match="elements"):
        MethodSpec.model_validate(_qm_method(elements=elements))


def test_a_method_value_naming_a_source_out_of_range_fails_to_load():
    from pydantic import ValidationError

    from myrmidon.knowledge.methods import MethodSpec

    with pytest.raises(ValidationError, match="source"):
        MethodSpec.model_validate(_qm_method(parameters={"cutoff": {"value": 70, "source": 1}}))


def test_every_shipped_method_value_an_engine_key_reads_states_a_source():
    templates = TemplateStore.builtin().all()
    names = {form.from_method for template in templates for form in template.parameters.values()
             if form.from_method and (form.of or template.reads) == "qm"}
    for method in MethodStore.builtin().all():
        if method.kind == "qm":
            assert all(method.parameters[name].source is not None for name in names)


def test_method_value_preserves_its_stated_validation():
    from myrmidon.knowledge.methods import MethodValue

    value = MethodValue(value=70, validated_on="Small closed-shell light-element regions.")
    assert value.validated_on == "Small closed-shell light-element regions."


def test_template_form_preserves_its_stated_validation():
    from myrmidon.knowledge.methods import Form

    form = Form(value=500, validated_on="A short heating ramp of a small QM region.")
    assert form.validated_on == "A short heating ramp of a small QM region."
