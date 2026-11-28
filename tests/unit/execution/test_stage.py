import shutil

import pytest
from tests.conftest import FIXTURES, NVT_100PS, QMMM, RENDERS, _approved, _qmmm_stage

from myrmidon.config import ComputeDefaults
from myrmidon.core.lineage import satisfies
from myrmidon.core.mandate import LockRule
from myrmidon.core.manifest import ResolvedSelection
from myrmidon.core.simulation import Ramp, SimulationSpec, Stage, spec_of_mandate
from myrmidon.engines.facts import system_facts
from myrmidon.execution.pace import price_stage
from myrmidon.execution.stage import (
    Frames,
    compile_protocol,
    compile_stage,
    expected_keys,
    ramp_started,
)
from myrmidon.knowledge.catalog import SystemFact
from myrmidon.knowledge.methods import (
    PS_PER,
    MethodStore,
    TemplateStore,
    methods_for,
    templates_for,
)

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

MOVING = "".join(line + ("  0.1000  0.1000  0.1000" if line.startswith("    ")
                          and len(line) > len("    4") else "") + "\n"
                 for line in AT_REST.splitlines())

STAGES = [
    {"name": "em", "kind": "energy_minimization"},
    {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
     "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "npt", "kind": "molecular_dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 100, "restraints": ["protein", "ligand"]},
    {"name": "production", "kind": "molecular_dynamics", "ensemble": "NPT", "temperature_k": 300,
     "pressure_bar": 1, "duration_ps": 1000, "sampling_ps": 2},
]

LOCKS = [{"said": "over 1 ns", "locks": {"production.duration_ps": 1000}},
         {"said": "300 K", "locks": {"*.temperature_k": 300}}]

def _protocol(data: dict) -> tuple[SimulationSpec, list[LockRule]]:
    """(the protocol, the researcher's lock rules) a mandate-shaped mapping states."""
    return spec_of_mandate(data), [LockRule.model_validate(d)
                                   for d in data.get("decisions", {}).get("yours", [])]


EQUILIBRATION, EQUILIBRATION_LOCKS = _protocol({
    "system": {"hamiltonian": {"mm": "amber"}}, "method": {"stages": STAGES},
    "decisions": {"yours": LOCKS}})


def _compiled(spec, stage, facts, overrides=None, engine="gromacs", rules=()):
    templates = TemplateStore.builtin()
    methods = methods_for(spec, MethodStore.builtin(), "amber03")
    (template,) = templates_for(spec.stage(stage).model_dump(mode="json"), templates, engine)
    return compile_stage(spec, stage, template, templates=templates, methods=methods,
                         facts=facts, overrides=overrides, rules=rules)


def _system(tmp_path, gro):
    (tmp_path / "topol.top").write_text(COMPLEX_TOP)
    shutil.copytree(FIXTURES / "acetone" / "amber03.ff", tmp_path / "amber03.ff")
    (tmp_path / "conf.gro").write_text(gro)
    return system_facts({"topology": tmp_path / "topol.top",
                         "structure": tmp_path / "conf.gro"}).value


def test_a_duration_without_a_method_time_step_cannot_wait_for_rendering():
    from myrmidon.knowledge.methods import Methods

    mandate = spec_of_mandate({"question": "q", "method": {"stages": [
        {"name": "sample", "kind": "molecular_dynamics", "duration_ps": 10,
         "ensemble": "NVE"}]}})
    templates = TemplateStore.builtin()
    compiled = compile_stage(mandate, "sample", templates.get("gromacs.molecular_dynamics"),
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
    values = _compiled(EQUILIBRATION, stage, _system(tmp_path, gro),
                       rules=EQUILIBRATION_LOCKS).values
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
    compiled = _compiled(EQUILIBRATION, stage, facts, overrides, rules=EQUILIBRATION_LOCKS)
    key, value = held
    locked, _ = expected_keys(EQUILIBRATION, EQUILIBRATION_LOCKS, stage, "gromacs",
                              templates=TemplateStore.builtin(),
                              methods=methods_for(EQUILIBRATION, MethodStore.builtin(),
                                                  "amber03"), facts=facts)
    assert (compiled.values[key], key in locked and not satisfies(value, locked[key][0])) == (
        value, breaks)


def _stepped(target: str, keys: dict, stage: dict, system: dict, engine: str):
    """One stage compiled under a decision of the researcher's on its integration step."""
    spec, rules = _protocol({
        "system": system, "method": {"stages": [stage]},
        "decisions": {"yours": [{"said": "their step", "target": target, "keys": keys}]}})
    templates = TemplateStore.builtin()
    (template,) = templates_for(spec.stages[0].model_dump(mode="json"), templates, engine)
    return compile_stage(spec, stage["name"], template, templates=templates,
                         methods=methods_for(spec, MethodStore.builtin()), rules=rules)


# where the decision is held: on every parameter file, on the stage, on the stage's template
# by its id or the one an older mandate names it by
@pytest.mark.parametrize("target", ["*", "nvt", "gromacs.molecular_dynamics", "gromacs.dynamics"])
def test_a_settled_timestep_renders_and_sets_the_steps_of_a_duration(target):
    res = _stepped(target, {"dt": 0.001}, NVT_100PS, {"hamiltonian": {"mm": "amber"}}, "gromacs")
    assert (res.values["dt"], res.values["nsteps"], res.origin["dt"]) == (
        0.001, 100000, "mandate:their step")


# a step as a model may write it: as text, in another spelling of the key, as a list of one
@pytest.mark.parametrize("keys", [{"dt": "0.001"}, {"DT": 0.001}, {"dt": [0.001]}])
def test_a_settled_timestep_is_read_however_its_key_and_value_are_spelled(keys):
    res = _stepped("nvt", keys, NVT_100PS, {"hamiltonian": {"mm": "amber"}}, "gromacs")
    assert (float(res.values["dt"]), res.values["nsteps"]) == (0.001, 100000)


def test_a_locked_duration_is_held_at_the_steps_of_the_settled_step():
    spec, rules = _protocol({
        "system": {"hamiltonian": {"mm": "amber"}}, "method": {"stages": [NVT_100PS]},
        "decisions": {"yours": [{"said": "100 ps at 1 fs", "locks": {"nvt.duration_ps": 100},
                                 "target": "nvt", "keys": {"dt": 0.001}}]}})
    expected, _ = expected_keys(spec, rules, "nvt", "gromacs", templates=TemplateStore.builtin(),
                                methods=methods_for(spec, MethodStore.builtin()))
    assert expected["nsteps"][0] == 100000


def test_a_timestep_settled_for_another_stage_leaves_the_methods():
    res = _stepped("production", {"dt": 0.001}, NVT_100PS, {"hamiltonian": {"mm": "amber"}},
                   "gromacs")
    assert (res.values["dt"], res.values["nsteps"]) == (0.002, 50000)


def _locked(system, stage, locks, engine, kinds):
    spec, rules = _protocol({"system": system, "method": {"stages": [stage]},
                             "decisions": {"yours": [{"said": "theirs", "locks": locks}]}})
    facts = {"component_kinds": SystemFact(key="component_kinds", value=kinds, rule="test")}
    templates = TemplateStore.builtin()
    methods = methods_for(spec, MethodStore.builtin())
    view = spec.stage(stage["name"]).model_dump(mode="json")
    (template,) = templates_for(view, templates, engine)
    compiled = compile_stage(spec, stage["name"], template, templates=templates,
                             methods=methods, facts=facts, rules=rules)
    expected, _ = expected_keys(spec, rules, stage["name"], engine, templates=templates,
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
    spec, rules = _protocol({
        "system": {"hamiltonian": {"mm": "amber"}}, "method": {"stages": STAGES},
        "decisions": {"yours": [{"said": "theirs", "locks": locks}]}})
    facts = {"define": SystemFact(key="define", value="", rule="restraint_coverage",
                                  parts={"protein:heavy": "-DPOSRES",
                                         "ligand:heavy + protein:heavy": "-DPOSRES -DPOSRES_LIG"})}
    expected, unresolved = expected_keys(
        spec, rules, None, "gromacs", templates=TemplateStore.builtin(),
        methods=methods_for(spec, MethodStore.builtin()), facts=facts)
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


#: coupled stages that state no sampling, or their own; a deliverable reads the frames of the
#: one measured, of the minimisation and of the single point
STRIDED = spec_of_mandate({"question": "q", "system": QMMM, "deliverables": [
    {"name": name, "property": "rmsd", "target": "solute", "over": name}
    for name in ("measured", "cool", "single")],
                                  "method": {"stages": [
    _qmmm_stage(name="cool", kind="energy_minimization", ensemble=None),
    _qmmm_stage(name="stated", sampling_ps=0.0483776865),
    {"name": "single", "kind": "single_point_calculation", "regime": "qmmm",
     "qm_region": {"components": ["solute"], "charge": 0}},
    _qmmm_stage(), _qmmm_stage(name="measured")]}})


def _by_engine(stage: str) -> dict[str, dict]:
    templates = TemplateStore.builtin()
    view = STRIDED.stage(stage).model_dump(mode="json")
    return {t.engine: compile_stage(STRIDED, stage, t, templates=templates,
                                    methods=methods_for(STRIDED, MethodStore.builtin())).values
            for t in templates_for(view, templates)}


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
MEASURED = spec_of_mandate({
    "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
    "method": {"stages": [
        {"name": "em", "kind": "energy_minimization"},
        *(
        {"name": name, "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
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
    return compile_protocol(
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


def _measured_over(duration_ps: float) -> SimulationSpec:
    return spec_of_mandate({
        "question": "q", "system": {"hamiltonian": {"mm": "amber"}},
        "method": {"stages": [{"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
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


# (the coupled stage, where its interval came from): the method's by kind, or its own
@pytest.mark.parametrize("stage,origin", [("prod", "default"), ("stated", "stage")])
def test_a_coupled_stages_unstated_interval_is_the_methods_default(stage, origin):
    view = STRIDED.stage(stage).model_dump(mode="json")
    (gromacs,) = templates_for(view, TemplateStore.builtin(), "gromacs")
    res = compile_stage(STRIDED, stage, gromacs, templates=TemplateStore.builtin(),
                        methods=methods_for(STRIDED, MethodStore.builtin()))
    assert res.origin["nstxout"].partition(":")[0] == origin


# a minimisation's frames are its optimiser's steps, a single point's its given frames: no
# time between them to state
@pytest.mark.parametrize("stage", ["cool", "single"])
def test_a_coupled_stage_that_is_no_dynamics_states_no_frames_over_time(stage):
    view = STRIDED.stage(stage).model_dump(mode="json")
    (gromacs,) = templates_for(view, TemplateStore.builtin(), "gromacs")
    assert compile_stage(STRIDED, stage, gromacs, templates=TemplateStore.builtin(),
                         methods=methods_for(STRIDED, MethodStore.builtin())).frames is None


def test_a_coupled_stage_is_priced_by_the_engine_its_template_runs(monkeypatch):
    """With no pricer bound to the study, the template's engine prices its QM steps."""
    from types import SimpleNamespace

    from myrmidon.engines import registry
    from myrmidon.engines.qm import PricedSteps
    from myrmidon.execution import pace as pricing

    mandate = spec_of_mandate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    template = TemplateStore.builtin().get("cpmd.molecular_dynamics").model_copy(update={
        "engine": "another", "pricing": {"throughput": "s_per_step"}})
    monkeypatch.setattr(pricing, "templates_for", lambda *args: [template])
    asked = []

    class Pricer:
        def price(self, stage, steps, cores, compute, margin):
            asked.append((stage.name, steps, cores))
            return PricedSteps(100.0, "its own model", True)

    owner = SimpleNamespace(qm_method=SimpleNamespace(pricer=lambda *args: Pricer()))
    monkeypatch.setattr(registry, "adapter", lambda name: owner if name == "another" else None)
    priced = price_stage(mandate, mandate.stages[0], templates=TemplateStore.builtin(),
                         methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                         paces=[], compute=ComputeDefaults(cores_per_node=48, node_exclusive=True))
    assert (priced.measured, priced.walltime_min, asked) == (True, 105, [("prod", 1000, 48)])


def test_the_poisson_solver_is_read_from_the_qm_method():
    mandate = spec_of_mandate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage()]}})
    templates = TemplateStore.builtin()
    methods = methods_for(mandate, MethodStore.builtin())
    _, origin = methods.values["qm"]["poisson_solver"]
    methods.values["qm"]["poisson_solver"] = ("HOCKNEY", origin)
    compiled = compile_stage(mandate, "prod", templates.get("cpmd.molecular_dynamics"),
                             templates=templates, methods=methods)
    assert compiled.values["&SYSTEM/POISSON SOLVER HOCKNEY"] is True
    assert "&SYSTEM/POISSON SOLVER TUCKERMAN" not in compiled.values


@pytest.fixture
def coupled_compilation():
    templates = TemplateStore.builtin()
    return compile_stage(STRIDED, "prod", templates.get("cpmd.molecular_dynamics"),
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
    compiled = compile_stage(STRIDED, "prod", templates.get("cpmd.molecular_dynamics"),
                             templates=templates,
                             methods=methods_for(STRIDED, MethodStore.builtin()),
                             overrides={"&SYSTEM/CUTOFF": 85})
    assert compiled.values["&SYSTEM/CUTOFF"] == 85
    assert compiled.origin["&SYSTEM/CUTOFF"] == "user"
    assert compiled.evidence["&SYSTEM/CUTOFF"].source is None
    assert compiled.evidence["&SYSTEM/CUTOFF"].validated_on == "not stated"


def test_a_template_constant_keeps_its_validation_statement():
    templates = TemplateStore.builtin()
    template = templates.get("cpmd.molecular_dynamics")
    mandate = STRIDED.model_copy(deep=True)
    mandate.stage("prod").ensemble = "NVE"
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
    mandate.hamiltonian.qm.cutoff_ry = 85
    templates = TemplateStore.builtin()
    compiled = compile_stage(mandate, "prod", templates.get("cpmd.molecular_dynamics"),
                             templates=templates,
                             methods=methods_for(mandate, MethodStore.builtin()))
    assert compiled.values["&SYSTEM/CUTOFF"] == 85
    assert compiled.evidence["&SYSTEM/CUTOFF"].source is None
    assert compiled.evidence["&SYSTEM/CUTOFF"].validated_on == "not stated"


_RESTART_HEADER = "&CPMD/RESTART COORDINATES VELOCITIES WAVEFUNCTION"


@pytest.mark.parametrize("stage,overrides,expected", [
    ("fresh", {"&CPMD/TEMPERATURE": 300}, {"&CPMD/TEMPERATURE": 300}),
    ("fresh", {"&CPMD/TEMPERATURE RAMP": [300, 400, .1]},
     {"&CPMD/TEMPERATURE RAMP": "300 400 0.1"}),
    ("fresh", {"&CPMD/TEMPERATURE": 300, "&CPMD/TEMPERATURE ELECTRONS": 1000},
     {"&CPMD/TEMPERATURE": 300, "&CPMD/TEMPERATURE ELECTRONS": 1000}),
    ("prod", {"&cpmd/restart  coordinates velocities  wavefunction": False},
     {_RESTART_HEADER: False}),
    ("prod", {_RESTART_HEADER: False, "&CPMD/RESTART COORDINATES": True},
     {_RESTART_HEADER: False, "&CPMD/RESTART COORDINATES": True}),
])
def test_explicit_override_preserves_its_complete_header(stage, overrides, expected):
    mandate = spec_of_mandate({"question": "q", "system": QMMM,
        "method": {"stages": [_qmmm_stage(name="fresh", ensemble="NVE"),
                               _qmmm_stage(name="prod", ensemble="NVE")]}})
    compiled = _compiled(mandate, stage, {}, overrides, engine="cpmd")
    held = {key: value for key, value in compiled.values.items()
            if "TEMPERATURE" in key or "RESTART" in key}
    assert held == expected
    assert {key: compiled.origin[key] for key in held} == dict.fromkeys(expected, "user")
    assert all(compiled.evidence[key].source is None for key in held)


def test_a_compiled_seed_is_previewed_unpriced():
    from myrmidon.knowledge.methods import Methods

    mandate = spec_of_mandate({"question": "q", "method": {"stages": [{
        "name": "supplied", "kind": "task", "regime": "qmmm", "seed": {"files": [
            {"source": "a", "destination": "a", "role": "cpmd_input"},
            {"source": "b", "destination": "b", "role": "tpr"}]}}]}})
    result = compile_protocol(mandate, templates=TemplateStore.builtin(), methods=Methods(),
                            facts={}, atoms=None, paces=[], compute=ComputeDefaults())
    assert result.problems == [] and result.requirements == []
    assert result.unpriced == ["supplied"] and result.estimate_core_h == 0


@pytest.mark.parametrize("regimes,blocked", [(["qmmm"], True), (["mm", "qmmm"], False)])
def test_fresh_solvent_requires_a_classical_first_stage(regimes, blocked):
    from myrmidon.core.manifest import FileRead, Manifest, SolventReplacement
    from myrmidon.execution.stage import solvent_findings

    spec = SimulationSpec.model_validate({"stages": [
        {"name": f"stage{i}", "kind": "molecular_dynamics", "regime": regime, "ensemble": "NVE",
         "steps": 10, "qm_region": {"components": ["solute"], "charge": 0}}
        for i, regime in enumerate(regimes)]})
    manifest = Manifest(solvent_replacement=SolventReplacement(
        mapping=FileRead(role="atom_mapping", path="mapping.json", sha256="abc")))
    assert [f.id for f in solvent_findings(spec, manifest)] == (
        ["SYSTEM_SOLVENT_NOT_EQUILIBRATED"] if blocked else [])


def _stage_prepared(ctx, system, switches, **call):
    """The stage prepared on ``system``, grompp answering with the -pp it wrote for the
    restraint ``switches`` that stage's mdp turns on, held to the researcher's locks."""
    from tests.conftest import GROMACS_FIXTURES, compiles

    from myrmidon.core.mandate import researcher_locks
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    compiles(ctx.process, GROMACS_FIXTURES / f"grompp_pp_complex_{switches}.top")
    prepared = prepare_stage(ctx, StagePrepareRequest(**{
        "structure": system["structure"], "topology": system["topology"], **call}),
        rules=researcher_locks(ctx.workspace))
    assert prepared.ok, prepared.summary
    return prepared


# the call's overrides that break what the researcher locked are said at preparation, so a
# job on the file is refused at submission (tests/conftest.py RENDERS)
@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS)
def test_a_preparation_that_breaks_a_lock_on_its_stage_says_so(ws_ctx, complex_system, stage,
                                                               call, switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    prepared = _stage_prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    assert ("MANDATE_LOCK_OVERRIDDEN" in {f.id for f in prepared.findings}) is breaks


def test_a_protocol_change_leaves_a_stages_preparation_stale(ws_ctx, nvt_system):
    """A preparation is made under the protocol's digest: what the protocol simulates
    changed, and the preparation stands for the protocol it was made under."""
    from myrmidon.core.simulation import (
        SimulationSpec,
        protocol_digest,
        read_protocol,
        write_protocol,
    )

    prepared = _stage_prepared(ws_ctx, nvt_system, "none", stage="nvt")
    ws = ws_ctx.workspace
    held = protocol_digest(ws)
    data = read_protocol(ws).model_dump(mode="json")
    next(s for s in data["stages"] if s["name"] == "nvt")["temperature_k"] = 310
    write_protocol(ws, SimulationSpec.model_validate(data))
    assert (prepared.result.protocol_digest == held,
            prepared.result.protocol_digest == protocol_digest(ws)) == (True, False)


def test_a_system_whose_manifest_blocks_is_not_prepared(ws_ctx, complex_system, monkeypatch):
    """A blocking finding on the system's manifest (a moleculetype its bonds leave in pieces,
    engines/gromacs/manifest.py holds that rule) refuses every stage on that system."""
    from myrmidon.analysis import selection
    from myrmidon.core.validation import Precondition
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    _approved(ws_ctx, complex_system)
    held = selection.protocol_manifest

    def fragmented(ctx, spec):
        made = held(ctx, spec)
        apart = Precondition(id="TOPOLOGY_MOLECULE_FRAGMENTED", message="LIG: 2 pieces")
        return made.model_copy(update={"findings": [*made.findings, apart]})

    monkeypatch.setattr(selection, "protocol_manifest", fragmented)
    prepared = prepare_stage(ws_ctx, StagePrepareRequest(
        stage="nvt", structure=complex_system["structure"],
        topology=complex_system["topology"]))
    assert (prepared.ok, prepared.error.code) == (False, "TOPOLOGY_MOLECULE_FRAGMENTED")
