import re
import shutil
from pathlib import Path

import pytest

from myrmidon.config import ComputeDefaults
from myrmidon.core.lineage import satisfies
from myrmidon.core.mandate import Mandate, Ramp, Stage
from myrmidon.core.manifest import ResolvedSelection
from myrmidon.engines.facts import system_facts
from myrmidon.engines.mimic.diagnostics import seconds_per_step
from myrmidon.knowledge.catalog import SystemFact
from myrmidon.knowledge.methods import (
    PS_PER,
    MethodStore,
    TemplateStore,
    methods_for,
    templates_for,
)
from myrmidon.knowledge.stage import (
    Frames,
    Pace,
    Sampled,
    booked_minutes,
    compile_mandate,
    compile_stage,
    expected_keys,
    price_stage,
    qm_walltime,
    ramp_started,
)

FIXTURES = Path(__file__).parents[2] / "fixtures"

#: a protein and a ligand, each with the position restraints its own switch turns on
COMPLEX_TOP = """#include "amber03.ff/forcefield.itp"

[ moleculetype ]
Protein_chain_A  3
[ atoms ]
1  CT  1  ALA  CA  1  0.10  12.01
2  CT  1  ALA  CB  2 -0.10  12.01
#ifdef POSRES
[ position_restraints ]
1  1  1000  1000  1000
2  1  1000  1000  1000
#endif

[ moleculetype ]
JZ4  3
[ atoms ]
1  c3  1  JZ4  C1  1  0.05  12.01
2  c3  1  JZ4  C2  2 -0.05  12.01
#ifdef POSRES_LIG
[ position_restraints ]
1  1  1000  1000  1000
2  1  1000  1000  1000
#endif

[ system ]
complex in vacuum

[ molecules ]
Protein_chain_A  1
JZ4              1
"""
#: the complex at rest, and as a run leaves it, moving
AT_REST = ("complex\n    4\n"
           "    1ALA     CA    1   1.000   1.000   1.000\n"
           "    1ALA     CB    2   1.100   1.000   1.000\n"
           "    2JZ4     C1    3   1.500   1.000   1.000\n"
           "    2JZ4     C2    4   1.600   1.000   1.000\n"
           "   3.00000   3.00000   3.00000\n")
MOVING = "".join(line + ("  0.1000  0.1000  0.1000" if line.startswith("    ") else "") + "\n"
                 for line in AT_REST.splitlines())

STAGES = [
    {"name": "em", "kind": "minimize"},
    {"name": "nvt", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
     "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "npt", "kind": "dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "production", "kind": "dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 1000, "sampling_ps": 2},
]
LOCKS = [{"said": "over 1 ns", "locks": {"production.duration_ps": 1000}},
         {"said": "300 K", "locks": {"*.temperature_k": 300}}]
EQUILIBRATION = Mandate.model_validate({
    "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
    "method": {"stages": STAGES}, "decisions": {"yours": LOCKS}})


def _compiled(mandate, stage, facts, overrides=None, engine="gromacs"):
    templates = TemplateStore.builtin()
    methods = methods_for(mandate, MethodStore.builtin(), "amber03")
    (template,) = templates_for(mandate.method.stage(stage).model_dump(mode="json"), templates,
                                engine)
    return compile_stage(mandate, stage, template, templates=templates, methods=methods,
                         facts=facts, overrides=overrides)


def _system(tmp_path, gro):
    (tmp_path / "topol.top").write_text(COMPLEX_TOP)
    shutil.copytree(FIXTURES / "acetone" / "amber03.ff", tmp_path / "amber03.ff")
    (tmp_path / "conf.gro").write_text(gro)
    return system_facts({"topology": tmp_path / "topol.top",
                         "structure": tmp_path / "conf.gro"}).value


def test_a_duration_without_a_method_time_step_cannot_wait_for_rendering():
    from myrmidon.knowledge.methods import Methods

    mandate = Mandate.model_validate({"question": "q", "method": {"stages": [
        {"name": "sample", "kind": "dynamics", "duration_ps": 10,
         "ensemble": "NVE"}]}})
    templates = TemplateStore.builtin()
    compiled = compile_stage(mandate, "sample", templates.get("gromacs.dynamics"),
                             templates=templates, methods=Methods(), facts={})
    assert "nsteps" in compiled.unbuildable


# (the structure the stage starts from, the stage, what its file holds): production continues
# the moving box under Parrinello-Rahman; from rest it relaxes first; a temperature is set for
# each coupling group
RENDERED = [
    (MOVING, "production", {"nsteps": 500000, "dt": 0.002, "pcoupl": "Parrinello-Rahman",
                            "continuation": "yes"}),
    (AT_REST, "production", {"pcoupl": "C-rescale", "gen-vel": "yes"}),
    (AT_REST, "nvt", {"nsteps": 50000, "ref-t": "300 300"}),
]


@pytest.mark.parametrize("gro,stage,holds", RENDERED)
def test_a_stage_compiles_to_what_its_engine_reads(tmp_path, gro, stage, holds):
    values = _compiled(EQUILIBRATION, stage, _system(tmp_path, gro)).values
    assert {key: values[key] for key in holds} == holds


# (the stage, what the call overrides, the value its file holds, whether it breaks what the
# researcher locked): any spelling of a key is the key
OVERRIDDEN = [
    ("production", {"nsteps": 125000}, ("nsteps", 125000), True),
    ("npt", {"ref-t": 310}, ("ref-t", "310 310"), True),
    ("npt", {"ref_t": 310}, ("ref-t", "310 310"), True),
    ("npt", {"tau-t": 0.5}, ("tau-t", "0.5 0.5"), False),
]


@pytest.mark.parametrize("stage,overrides,held,breaks", OVERRIDDEN)
def test_an_override_is_written_and_held_to_the_locks_on_its_key(tmp_path, stage, overrides,
                                                                 held, breaks):
    facts = _system(tmp_path, AT_REST)
    compiled = _compiled(EQUILIBRATION, stage, facts, overrides)
    key, value = held
    locked, _ = expected_keys(EQUILIBRATION, stage, "gromacs", templates=TemplateStore.builtin(),
                              methods=methods_for(EQUILIBRATION, MethodStore.builtin(),
                                                  "amber03"), facts=facts)
    assert (compiled.values[key], key in locked and not satisfies(value, locked[key][0])) == (
        value, breaks)


def _stepped(target: str, keys: dict, stage: dict, system: dict, engine: str):
    """One stage compiled under a decision of the researcher's on its integration step."""
    mandate = Mandate.model_validate({
        "question": "q", "system": system, "method": {"stages": [stage]},
        "decisions": {"yours": [{"said": "their step", "target": target, "keys": keys}]}})
    templates = TemplateStore.builtin()
    (template,) = templates_for(mandate.method.stages[0].model_dump(mode="json"), templates,
                                engine)
    return compile_stage(mandate, stage["name"], template, templates=templates,
                         methods=methods_for(mandate, MethodStore.builtin()))


NVT_100PS = {"name": "nvt", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
             "duration_ps": 100}


# where the decision is held: on every parameter file, on the stage, on the stage's template
@pytest.mark.parametrize("target", ["*", "nvt", "gromacs.dynamics"])
def test_a_settled_timestep_renders_and_sets_the_steps_of_a_duration(target):
    res = _stepped(target, {"dt": 0.001}, NVT_100PS, {"hamiltonian": {"mm": "amber"}}, "gromacs")
    assert (res.values["dt"], res.values["nsteps"], res.origin["dt"]) == (
        0.001, 100000, "mandate:their step")


# a step as a model may write it: as text, in another spelling of the key, as a list of one
@pytest.mark.parametrize("keys", [{"dt": "0.001"}, {"DT": 0.001}, {"dt": [0.001]}])
def test_a_settled_timestep_is_read_however_its_key_and_value_are_spelled(keys):
    res = _stepped("nvt", keys, NVT_100PS, {"hamiltonian": {"mm": "amber"}}, "gromacs")
    assert (float(res.values["dt"]), res.values["nsteps"]) == (0.001, 100000)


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


def test_a_stage_stated_in_steps_is_priced_at_the_settled_step():
    """Half the step over the same steps is half the simulated time."""
    def priced(decisions):
        mandate = Mandate.model_validate({
            "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
            "method": {"stages": [{**NVT_100PS, "duration_ps": None, "steps": 50000000}]},
            "decisions": {"yours": decisions}})
        return price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                           methods=methods_for(mandate, MethodStore.builtin()), atoms=10000,
                           paces=[], compute=ComputeDefaults()).walltime_min

    assert priced([{"said": "a", "target": "nvt", "keys": {"dt": 0.001}}]) < priced([])


def test_a_locked_duration_is_held_at_the_steps_of_the_settled_step():
    mandate = Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [NVT_100PS]},
        "decisions": {"yours": [{"said": "100 ps at 1 fs", "locks": {"nvt.duration_ps": 100},
                                 "target": "nvt", "keys": {"dt": 0.001}}]}})
    expected, _ = expected_keys(mandate, "nvt", "gromacs", templates=TemplateStore.builtin(),
                                methods=methods_for(mandate, MethodStore.builtin()))
    assert expected["nsteps"][0] == 100000


def test_a_timestep_settled_for_another_stage_leaves_the_methods():
    res = _stepped("production", {"dt": 0.001}, NVT_100PS, {"hamiltonian": {"mm": "amber"}},
                   "gromacs")
    assert (res.values["dt"], res.values["nsteps"]) == (0.002, 50000)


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


def _locked(system, stage, locks, engine, kinds):
    mandate = Mandate.model_validate({"question": "q", "system": system,
                                      "method": {"stages": [stage]},
                                      "decisions": {"yours": [{"said": "theirs", "locks": locks}]}})
    facts = {"component_kinds": SystemFact(key="component_kinds", value=kinds, rule="test")}
    templates = TemplateStore.builtin()
    methods = methods_for(mandate, MethodStore.builtin())
    view = mandate.method.stage(stage["name"]).model_dump(mode="json")
    (template,) = templates_for(view, templates, engine)
    compiled = compile_stage(mandate, stage["name"], template, templates=templates,
                             methods=methods, facts=facts)
    expected, _ = expected_keys(mandate, stage["name"], engine, templates=templates,
                                methods=methods, facts=facts)
    return compiled.values, {k: c for k, (c, _, _) in expected.items()}


# (the system — its components' kinds as its manifest reads them —, the stage, its locks, the
# engine, what it compiles to, what a file must hold there, a value a file may hold, a value
# it may not). A lock binds the keys whose value follows the locked field — a length binds
# the step too —, on a CPMD line its first number only, the thermostat's frequency after it
# the template's.
COMPILES = [
    ({"hamiltonian": {"mm": "amber"}}, "protein solvent", STAGES[3],
     {"production.duration_ps": 1000}, "gromacs",
     {"nsteps": 500000, "dt": 0.002}, ("dt", 0.002), "0.002", "0.004"),
    (QMMM, "", _qmmm_stage(), {"prod.temperature_k": {"min": 290, "max": 310}}, "cpmd",
     {"&CPMD/NOSE IONS": "300 4000", "&CPMD/MAXSTEP": 1000},
     ("&CPMD/NOSE IONS", {"min": [290, None], "max": [310, None]}), "300 2500", "320 4000"),
    (QMMM, "", _qmmm_stage(qm_region={"components": ["solute"], "charge": 0, "multiplicity": 2}),
     {"prod.qm_region": {"multiplicity": 2}}, "cpmd",
     {"&CPMD/LSD": True, "&SYSTEM/MULTIPLICITY": 2},
     ("&SYSTEM/MULTIPLICITY", 2), "2", "1"),
    ({"hamiltonian": {"mm": "charmm36"}}, "membrane solvent", STAGES[3],
     {"production.pressure_bar": 1}, "gromacs",
     {"pcoupltype": "semiisotropic", "ref-p": "1 1", "compressibility": "4.5e-05 4.5e-05",
      "rcoulomb": 1.2, "vdw-modifier": "force-switch"}, ("ref-p", 1), "1 1", "1 2"),
]


@pytest.mark.parametrize("system,kinds,stage,locks,engine,compiles,expects,meets,breaks",
                         COMPILES)
def test_a_stage_compiles_for_its_system_and_engine(system, kinds, stage, locks, engine,
                                                    compiles, expects, meets, breaks):
    values, _ = _locked(system, stage, locks, engine, kinds)
    assert {key: values[key] for key in compiles} == compiles


@pytest.mark.parametrize("system,kinds,stage,locks,engine,compiles,expects,meets,breaks",
                         COMPILES)
def test_a_lock_binds_the_keys_that_follow_the_locked_field(system, kinds, stage, locks, engine,
                                                            compiles, expects, meets, breaks):
    _, expected = _locked(system, stage, locks, engine, kinds)
    key, constraint = expects
    assert (expected[key], satisfies(meets, constraint), satisfies(breaks, constraint)) == (
        constraint, True, False)


def _anywhere(locks, key):
    mandate = Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": STAGES},
        "decisions": {"yours": [{"said": "theirs", "locks": locks}]}})
    facts = {"define": SystemFact(key="define", value="", rule="restraint_coverage",
                                  parts={"protein:heavy": "-DPOSRES",
                                         "ligand:heavy + protein:heavy": "-DPOSRES -DPOSRES_LIG"})}
    expected, unresolved = expected_keys(
        mandate, None, "gromacs", templates=TemplateStore.builtin(),
        methods=methods_for(mandate, MethodStore.builtin()), facts=facts)
    return expected[key], unresolved


# (an every-stage lock, the key a file of no named stage is held on, what it must hold, whose
# words, whether leaving it unset breaks it): a range binds every group's number and a file
# need not thermostat; a restraint list binds the switch that holds exactly those atoms, an
# empty one no switch at all
ANYWHERE = [
    ({"*.temperature_k": {"min": 290, "max": 310}}, "ref-t",
     ({"min": 290, "max": 310}, "theirs", False)),
    ({"*.restraints": ["protein"]}, "define", ("-DPOSRES", "theirs", True)),
    ({"*.restraints": []}, "define", ("", "theirs", True)),
]


@pytest.mark.parametrize("locks,key,holds", ANYWHERE)
def test_a_run_of_no_named_stage_is_held_to_every_stages_locks_as_stated(locks, key, holds):
    assert _anywhere(locks, key) == (holds, [])


def test_a_temperature_range_is_met_by_every_group_within_it():
    (constraint, _, _), _ = _anywhere({"*.temperature_k": {"min": 290, "max": 310}}, "ref-t")
    assert (satisfies("300 300", constraint), satisfies("320", constraint)) == (True, False)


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


# (the stage's temperature ramp, the ramp a render tells the engine): a ramp starts where its
# stage-before ended and reaches the target its template's hold (5000 a.u.) before the end of
# 1500 steps of 10 a.u.; a stated start or rate stands
RAMPS = [({"to_k": 300}, (3.4, 300, 0.02966)),
         ({"to_k": 300, "rate_k_per_au": 0.05}, (3.4, 300, 0.05)),
         ({"to_k": 300, "start_k": 10}, (10, 300, 0.029))]


def _heated(temperature):
    stage = Stage.model_validate(_qmmm_stage(name="heat", temperature_k=temperature,
                                             steps=1500))
    return ramp_started(stage, 3.4, 10 * PS_PER["au"], hold_au=5000).temperature_k


@pytest.mark.parametrize("temperature,ramp", RAMPS)
def test_a_ramp_starts_where_the_stage_before_ended(temperature, ramp):
    out = _heated(temperature)
    assert (out.start_k, out.to_k, out.rate_k_per_au) == ramp


def test_a_stage_held_at_one_temperature_is_not_ramped():
    assert not isinstance(_heated(300), Ramp)


#: the real step lines of a CPMD log: 15.27 s and 14.46 s
SECONDS = seconds_per_step((FIXTURES / "cpmd" / "nose_steps.out").read_text()).value

# (the paces measured here, whether the price is measured, the walltime booked on 48 cores):
# unmeasured, the machine's reference step of this region, 3.2 s on 5 cores, scaled to the
# node's 48; measured, 1000 steps × 15.27 s × 1.5; another region's pace prices nothing; a
# pace on 12 cores scales to 48 by the catalog's exponent, half the seconds; all in the
# scheduler's 5-min steps
COUPLED_PRICES = [
    ([], False, 30),
    ([Pace(engine="cpmd", atoms=10, cores=48, s_per_step=SECONDS, cutoff_ry=70.0)], True, 385),
    ([Pace(engine="cpmd", atoms=3, cores=48, s_per_step=0.05)], False, 30),
    ([Pace(engine="cpmd", atoms=10, cores=12, s_per_step=SECONDS, cutoff_ry=70.0)], True, 195),
]


@pytest.mark.parametrize("paces,measured,minutes", COUPLED_PRICES)
def test_a_coupled_stage_is_priced_from_the_seconds_a_qmmm_step_took_here(paces, measured,
                                                                          minutes):
    mandate = Mandate.model_validate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    priced = price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                         methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                         paces=paces, qm_atoms=10,
                         compute=ComputeDefaults(cores_per_node=48, node_exclusive=True))
    assert (priced.measured, priced.walltime_min) == (measured, minutes)


def test_a_coupled_run_is_booked_in_the_schedulers_steps():
    booked, _ = qm_walltime(engine="cpmd", steps=1000, qm_atoms=10, cutoff_ry=70.0,
                             cores=48, paces=[
        Pace(engine="cpmd", atoms=10, cores=12, s_per_step=SECONDS, cutoff_ry=70.0)])
    assert booked_minutes(booked) == 195


#: coupled stages that state no sampling, or their own; a deliverable reads the frames of the
#: one measured, of the minimisation and of the single point
STRIDED = Mandate.model_validate({"question": "q", "system": QMMM, "deliverables": [
    {"name": name, "property": "rmsd", "target": "solute", "over": name}
    for name in ("measured", "cool", "single")],
                                  "method": {"stages": [
    _qmmm_stage(name="cool", kind="minimize", ensemble=None),
    _qmmm_stage(name="stated", sampling_ps=0.0483776865),
    {"name": "single", "kind": "single_point", "regime": "qmmm",
     "qm_region": {"components": ["solute"], "charge": 0}},
    _qmmm_stage(), _qmmm_stage(name="measured")]}})


def _by_engine(stage: str) -> dict[str, dict]:
    templates = TemplateStore.builtin()
    view = STRIDED.method.stage(stage).model_dump(mode="json")
    return {t.engine: compile_stage(STRIDED, stage, t, templates=templates,
                                    methods=methods_for(STRIDED, MethodStore.builtin())).values
            for t in templates_for(view, templates)}


@pytest.mark.parametrize("stage", ["cool", "stated", "single", "prod"])
def test_a_coupled_stage_is_told_to_its_two_engines_and_no_rerun(stage):
    assert sorted(_by_engine(stage)) == ["cpmd", "gromacs"]


# (the stage, its stride): its kind's from the method, its own, or its 1000 steps divided
# into the method's default count of frames where a deliverable reads them
@pytest.mark.parametrize("stage,stride", [("cool", 10), ("stated", 200), ("single", 1),
                                          ("prod", 100), ("measured", 10)])
def test_both_engines_write_a_coupled_stage_at_one_stride(stage, stride):
    cpmd, gromacs = _by_engine(stage)["cpmd"], _by_engine(stage)["gromacs"]
    assert (cpmd.get("&CPMD/FORCE_MATCHING", cpmd.get("&CPMD/TRAJECTORY SAMPLE")),
            gromacs["nstxout"], gromacs["nstenergy"]) == (stride, stride, stride)


#: 10 ps stages: one a trajectory deliverable reads, one an energy deliverable reads, one
#: stating its sampling, one no deliverable reads, one only a log deliverable reads
MEASURED = Mandate.model_validate({
    "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
    "method": {"stages": [
        {"name": "em", "kind": "minimize"},
        *(
        {"name": name, "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
         "duration_ps": 10, **({"sampling_ps": 2} if name == "stated" else {})}
        for name in ("nvt", "energy", "stated", "unread"))]},
    "deliverables": [
        {"name": "pose", "property": "rmsd", "target": "protein", "over": "nvt"},
        {"name": "temperature", "property": "temperature", "over": "energy"},
        {"name": "held", "property": "rmsd", "target": "protein", "over": "stated"}]})


# (the stage, the steps between its frames, where that interval came from)
@pytest.mark.parametrize("stage,stride,origin", [
    ("nvt", 50, "default"), ("energy", 50, "default"), ("stated", 1000, "stage"),
    ("unread", 5000, "template")])
def test_a_stage_whose_frames_a_deliverable_reads_is_sampled_by_default_unless_stated(
        stage, stride, origin):
    res = _compiled(MEASURED, stage, {})
    assert (res.values["nstxout-compressed"],
            res.origin["nstxout-compressed"].partition(":")[0]) == (stride, origin)


@pytest.mark.parametrize("stage,frames", [("nvt", Frames(101, 0.1)), ("stated", Frames(6, 2.0)),
                                          ("unread", Frames(2, 10.0))])
def test_a_stages_compile_states_the_frames_its_run_writes(stage, frames):
    assert _compiled(MEASURED, stage, {}).frames == frames


def _mandate_compiled(mandate):
    return compile_mandate(
        mandate, templates=TemplateStore.builtin(),
        methods=methods_for(mandate, MethodStore.builtin(), "amber03"), facts={}, atoms=None,
        paces=[], compute=ComputeDefaults(),
        sides={"protein": ResolvedSelection(manifest="m", spans=[(1, 10)])})


# (the deliverable, what its stage writes for it): the frames of the file it reads, and
# whether the stage's sampling is a default
@pytest.mark.parametrize("name,reads,frames,by_default", [
    ("pose", "trajectory", Frames(101, 0.1), True), ("held", "trajectory", Frames(6, 2.0), False),
    ("temperature", "energy", Frames(101, 0.1), True)])
def test_a_deliverable_is_approved_with_the_frames_its_stage_writes_for_it(name, reads, frames,
                                                                           by_default):
    sampled = _mandate_compiled(MEASURED).sampled[name]
    assert (sampled.reads, sampled.frames, sampled.by_default) == (reads, frames, by_default)


# (what the stage writes, how the approval line states it)
@pytest.mark.parametrize("sampled,words", [
    (Sampled(reads="trajectory", frames=Frames(6, 2.0), origin="stage:md.sampling_steps"),
     "6 trajectory frames, one every 2 ps"),
    (Sampled(reads="energy", frames=Frames(101, 0.1), terms=["Temperature"],
             origin="default:amber@v1.default_frames_per_deliverable_stage"),
     "101 energy frames of Temperature, one every 0.1 ps (a default: the stage states no "
     "sampling_ps)")])
def test_what_a_stage_writes_for_a_deliverable_reads_as_its_frames_and_their_spacing(sampled,
                                                                                    words):
    assert sampled.words() == words


def _measured_over(duration_ps: float) -> Mandate:
    return Mandate.model_validate({
        "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [{"name": "md", "kind": "dynamics", "ensemble": "NVT",
                               "temperature_k": 300, "duration_ps": duration_ps}]},
        "deliverables": [{"name": "pose", "property": "rmsd", "target": "protein",
                          "over": "md"}]})


# (the stage's length in ps, the steps between its frames): a hundredth of its 2 fs steps,
# the nearer whole step (above 100 steps, multiple of 100), one dividing the steps first, the
# finer on a tie
@pytest.mark.parametrize("duration_ps,stride", [(10, 50), (5.1, 25), (30, 100), (50, 200),
                                                (70, 300)])
def test_a_default_interval_is_a_hundredth_of_the_stage_in_steps_its_engine_keeps(duration_ps,
                                                                                  stride):
    assert _compiled(_measured_over(duration_ps), "md", {}).values["nstxout-compressed"] == stride


@pytest.mark.parametrize("duration_ps", [1000, 2000])
def test_a_deliverable_never_thins_what_a_stage_writes_by_its_templates_default(duration_ps):
    res = _compiled(_measured_over(duration_ps), "md", {})
    assert (res.values["nstxout-compressed"],
            res.origin["nstxout-compressed"].partition(":")[0]) == (5000, "template")


def test_the_templates_interval_multiple_is_the_energy_interval_grompp_computes_at():
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_37.err").read_text()
    computed = int(re.search(r"Setting nstcalcenergy \((\d+)\)", said).group(1))
    assert TemplateStore.builtin().get("gromacs.dynamics").sampling_multiple == computed


def test_grompp_moves_an_interval_off_the_templates_multiple_to_the_next_one_up():
    multiple = TemplateStore.builtin().get("gromacs.dynamics").sampling_multiple
    said = (FIXTURES / "gromacs" / "grompp_nstenergy_150.err").read_text()
    kept = int(re.search(r"changing nstenergy to (\d+)", said).group(1))
    assert kept == -(-150 // multiple) * multiple  # grompp takes the next multiple up


# (the coupled stage, where its interval came from): the method's by kind, or its own
@pytest.mark.parametrize("stage,origin", [("prod", "default"), ("stated", "stage")])
def test_a_coupled_stages_unstated_interval_is_the_methods_default(stage, origin):
    view = STRIDED.method.stage(stage).model_dump(mode="json")
    (gromacs,) = templates_for(view, TemplateStore.builtin(), "gromacs")
    res = compile_stage(STRIDED, stage, gromacs, templates=TemplateStore.builtin(),
                        methods=methods_for(STRIDED, MethodStore.builtin()))
    assert res.origin["nstxout"].partition(":")[0] == origin


# a minimisation's frames are its optimiser's steps, a single point's its given frames: no
# time between them to state
@pytest.mark.parametrize("stage", ["cool", "single"])
def test_a_coupled_stage_that_is_no_dynamics_states_no_frames_over_time(stage):
    view = STRIDED.method.stage(stage).model_dump(mode="json")
    (gromacs,) = templates_for(view, TemplateStore.builtin(), "gromacs")
    assert compile_stage(STRIDED, stage, gromacs, templates=TemplateStore.builtin(),
                         methods=methods_for(STRIDED, MethodStore.builtin())).frames is None


def test_a_qm_step_is_not_priced_from_a_charge_calculations_pace():
    """A ligand's charge calculation of as many atoms is no measure of a coupled step."""
    from myrmidon.knowledge.stage import Pace, measured_s_per_step

    charges = Pace(engine="acpype", atoms=10, cores=1, s_per_step=40.0)
    assert measured_s_per_step([charges], 10, None, 1, engine="cpmd") == (None, 0.0)


@pytest.mark.parametrize("shape,code", [
    ("cubic", None), ("rectangular", None), ("triclinic", "QMMM_BOX_NOT_RECTANGULAR"),
])
def test_a_coupled_mandate_checks_the_system_box(shape, code):
    from tests.conftest import QM_HAMILTONIAN, REGION

    mandate = Mandate.model_validate({"question": "coupled dynamics",
        "system": {"hamiltonian": QM_HAMILTONIAN},
        "method": {"stages": [{"name": "production", "kind": "dynamics",
        "regime": "qmmm", "ensemble": "NVE", "steps": 10, "qm_region": REGION}]}})
    compiled = compile_mandate(
        mandate, templates=TemplateStore.builtin(),
        methods=methods_for(mandate, MethodStore.builtin(), "amber03"),
        facts={"box_shape": SystemFact(key="box_shape", value=shape, rule="box",
                                       read=[], sha256="")},
        atoms=None, paces=[], compute=ComputeDefaults())
    assert [f.id for f in compiled.requirements] == ([code] if code else [])


def test_a_coupled_stage_is_priced_from_its_own_engines_cost_model(monkeypatch):
    from myrmidon.knowledge import stage as pricing
    from myrmidon.knowledge.catalog import Catalog

    mandate = Mandate.model_validate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    template = TemplateStore.builtin().get("cpmd.dynamics").model_copy(update={
        "engine": "another", "pricing": {"throughput": "s_per_step"}})
    monkeypatch.setattr(pricing, "templates_for", lambda *args: [template])
    seen = []

    def cost_model(engine):
        seen.append(engine)
        assert engine == "another"
        return Catalog(engine=engine, version="1", key_syntax="flat", sources=[], keys={},
                       decomposition={"qm_step_scaling": {"cores": 0.0}})

    monkeypatch.setattr(pricing, "load", cost_model)
    priced = price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                         methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                         paces=[Pace(engine="another", atoms=10, cores=12, s_per_step=4,
                                     cutoff_ry=70.0)], qm_atoms=10,
                         compute=ComputeDefaults(cores_per_node=48, node_exclusive=True))
    assert priced.measured
    assert priced.walltime_min == 105
    assert seen


def test_a_price_states_the_unread_evidence_of_its_measured_rate():
    from myrmidon.core.validation import Finding

    pace = Pace(engine="cpmd", atoms=2, cores=1, s_per_step=2, cutoff_ry=80,
                findings=[Finding(id="READER_DATA_UNREAD", message="bad timing")])
    _, why = qm_walltime(engine="cpmd", steps=10, qm_atoms=2, cutoff_ry=80, cores=1, paces=[pace])
    assert "bad timing" in why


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


def test_the_poisson_solver_is_read_from_the_qm_method():
    mandate = Mandate.model_validate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage()]}})
    templates = TemplateStore.builtin()
    methods = methods_for(mandate, MethodStore.builtin())
    _, origin = methods.values["qm"]["poisson_solver"]
    methods.values["qm"]["poisson_solver"] = ("HOCKNEY", origin)
    compiled = compile_stage(mandate, "prod", templates.get("cpmd.dynamics"),
                             templates=templates, methods=methods)
    assert compiled.values["&SYSTEM/POISSON SOLVER HOCKNEY"] is True
    assert "&SYSTEM/POISSON SOLVER TUCKERMAN" not in compiled.values


@pytest.fixture
def coupled_compilation():
    templates = TemplateStore.builtin()
    return compile_stage(STRIDED, "prod", templates.get("cpmd.dynamics"),
                         templates=templates, methods=methods_for(STRIDED, MethodStore.builtin()))


def test_a_key_fed_by_a_method_resolves_with_the_methods_source(coupled_compilation):
    compiled = coupled_compilation
    basis = compiled.evidence["&SYSTEM/CUTOFF"]
    method = MethodStore.builtin().get("blyp_mt")
    cutoff = method.parameters["cutoff_ry"]
    assert compiled.origin["&SYSTEM/CUTOFF"] == f"method:{method.ref}"
    assert compiled.sources[basis.source] == method.sources[cutoff.source]
    assert basis.validated_on == cutoff.validated_on


def test_an_inherited_constant_keeps_its_templates_evidence(coupled_compilation):
    compiled = coupled_compilation
    parent = TemplateStore.builtin().get("cpmd.mimic")
    constant = compiled.evidence["&CPMD/MIMIC"]
    assert compiled.sources[constant.source] == parent.sources[0]
    assert constant.validated_on == "not stated"
    assert compiled.origin["&CPMD/MIMIC"] == f"template:{parent.ref}"


def test_an_engine_override_does_not_inherit_the_defaults_validation():
    templates = TemplateStore.builtin()
    compiled = compile_stage(STRIDED, "prod", templates.get("cpmd.dynamics"),
                             templates=templates,
                             methods=methods_for(STRIDED, MethodStore.builtin()),
                             overrides={"&SYSTEM/CUTOFF": 85})
    assert compiled.values["&SYSTEM/CUTOFF"] == 85
    assert compiled.origin["&SYSTEM/CUTOFF"] == "user"
    assert compiled.evidence["&SYSTEM/CUTOFF"].source is None
    assert compiled.evidence["&SYSTEM/CUTOFF"].validated_on == "not stated"


def test_a_template_constant_keeps_its_validation_statement():
    templates = TemplateStore.builtin()
    template = templates.get("cpmd.dynamics")
    mandate = STRIDED.model_copy(deep=True)
    mandate.method.stage("prod").ensemble = "NVE"
    compiled = compile_stage(mandate, "prod", template, templates=templates,
                             methods=methods_for(mandate, MethodStore.builtin()))
    key = "&CPMD/CONVERGENCE ORBITALS"
    assert compiled.evidence[key].validated_on == template.parameters[key].validated_on


def test_in_key_method_evidence_survives_rendering(coupled_compilation):
    compiled = coupled_compilation
    solver = "&SYSTEM/POISSON SOLVER TUCKERMAN"
    assert compiled.evidence[solver].source is not None
    assert compiled.sources[compiled.evidence[solver].source].kind == "doi"


def test_a_mandate_cutoff_keeps_no_validation_claim_from_the_default():
    mandate = STRIDED.model_copy(deep=True)
    mandate.system.hamiltonian.qm.cutoff_ry = 85
    templates = TemplateStore.builtin()
    compiled = compile_stage(mandate, "prod", templates.get("cpmd.dynamics"),
                             templates=templates,
                             methods=methods_for(mandate, MethodStore.builtin()))
    assert compiled.values["&SYSTEM/CUTOFF"] == 85
    assert compiled.evidence["&SYSTEM/CUTOFF"].source is None
    assert compiled.evidence["&SYSTEM/CUTOFF"].validated_on == "not stated"


def test_an_unpartitioned_region_is_priced_on_its_atoms_in_the_manifest():
    from myrmidon.core.manifest import Component, Manifest

    manifest = Manifest(n_atoms=18, components=[Component(
        id="region", molecule="solute", kind="ligand", index=1, start=1, atoms_per_copy=18)])
    selection = ResolvedSelection(manifest=manifest.digest, reference="region", spans=[(1, 18)])
    mandate = Mandate.model_validate({"question": "q", "system": QMMM, "method": {"stages": [
        _qmmm_stage(qm_region={"components": ["region", "overlap"], "charge": 0})]}})
    methods = methods_for(mandate, MethodStore.builtin())
    templates = TemplateStore.builtin()
    compute = ComputeDefaults()
    compiled = compile_mandate(mandate, templates=templates, methods=methods, facts={},
                               atoms=18, paces=[], compute=compute, manifest=manifest,
                               sides={"region": selection, "overlap": selection.model_copy(
                                   update={"reference": "overlap", "spans": [(1, 4)]})})
    price = compiled.prices["prod"]
    expected = price_stage(mandate, mandate.method.stage("prod"), templates=templates,
                           methods=methods, atoms=18, paces=[], compute=compute, qm_atoms=18)
    assert price == expected
    assert "to 18 QM atoms" in price.basis
    assert "exponents are unmeasured" in price.basis
