import shutil

import pytest
from tests.conftest import (
    FIXTURES,
    NVT_100PS,
    QMMM,
    REGION,
    RENDERS,
    RESTRAINED,
    _approved,
    _qmmm_stage,
)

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
    derived,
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


#: a classical rerun of the production frames: forces and energies at each, no step taken
RERUN = {"name": "rerun", "kind": "single_point_calculation", "starts_from": "production"}

EQUILIBRATION, EQUILIBRATION_LOCKS = _protocol({
    "system": {"hamiltonian": {"mm": "amber"}}, "method": {"stages": [*STAGES, RERUN]},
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


#: what every classical stage's file holds of the interactions, and from where
INTERACTIONS = {"cutoff-scheme": ("Verlet", "template:gromacs.interactions@v1"),
                "coulombtype": ("PME", "method:amber@v1"),
                "rcoulomb": (1, "method:amber@v1"), "rvdw": (1, "method:amber@v1"),
                "DispCorr": ("EnerPres", "method:amber@v1"),
                "constraint-algorithm": ("lincs", "template:gromacs.interactions@v1"),
                "pbc": ("xyz", "template:gromacs.interactions@v1")}
EM = "template:gromacs.energy_minimization@v1"
SP = "template:gromacs.single_point_calculation@v1"

# (the structure the stage starts from, the stage, what its file holds and the origin of each
# value): production continues the moving box under Parrinello-Rahman; from rest it relaxes
# first; a temperature is set for each coupling group; a minimisation and a rerun take their
# integrator and counts from their kind's template and the interactions from the force field's
# method, a rerun writing forces and energies at every frame without a step
RENDERED = [
    (MOVING, "production", {"nsteps": (500000, "stage:production.steps"),
                            "dt": (0.002, "method:amber@v1"),
                            "pcoupl": ("Parrinello-Rahman", "stage:production.barostat"),
                            "continuation": ("yes", "system:starting_state:velocities")}),
    (AT_REST, "production", {"pcoupl": ("C-rescale", "stage:production.barostat"),
                             "gen-vel": ("yes", "system:starting_state:at_rest")}),
    (AT_REST, "nvt", {"nsteps": (50000, "stage:nvt.steps"),
                      "ref-t": ("300 300", "stage:nvt.temperature_k")}),
    (AT_REST, "em", {**INTERACTIONS, "integrator": ("steep", EM), "nsteps": (50000, EM),
                     "emtol": (1000, EM), "emstep": (0.01, EM), "constraints": ("none", EM)}),
    (MOVING, "rerun", {**INTERACTIONS, "integrator": ("md", SP), "nsteps": (0, SP),
                       "nstxout": (1, SP), "nstfout": (1, SP), "nstcalcenergy": (1, SP),
                       "constraints": ("none", SP), "continuation": ("yes", SP)}),
]


@pytest.mark.parametrize("gro,stage,holds", RENDERED, ids=[
    "production_moving", "production_at_rest", "nvt", "energy_minimization", "rerun"])
def test_a_stage_compiles_to_what_its_engine_reads(tmp_path, gro, stage, holds):
    compiled = _compiled(EQUILIBRATION, stage, _system(tmp_path, gro), rules=EQUILIBRATION_LOCKS)
    assert {key: (compiled.values[key], compiled.origin[key]) for key in holds} == holds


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


# (the keys a decision of the researcher's settles on the stage; the key written as the
# file holds it, or None where the file is only bounded). A key settled on one value is
# written as that value, in its engine's spelling, whose words it holds; a list of values or
# a range only bounds what the file may hold
SETTLED = [
    ({"nstcalcenergy": 50}, ("nstcalcenergy", 50)),
    ({"NSTCALCENERGY": "50"}, ("nstcalcenergy", 50)),
    ({"nstcalcenergy": [50, 100]}, None),
    ({"nstcalcenergy": {"min": 10}}, None),
]


@pytest.mark.parametrize("keys,written", SETTLED)
def test_an_engine_key_settled_on_one_value_is_written_as_the_researcher_said(keys, written):
    res = _stepped("nvt", keys, NVT_100PS, {"hamiltonian": {"mm": "amber"}}, "gromacs")
    held = [(k, int(v)) for k, v in res.values.items() if k.lower() == "nstcalcenergy"
            and res.origin.get(k) == "mandate:their step"]
    assert held == ([written] if written else [])


def _locked(system, stage, locks, engine, kinds, counts=()):
    spec, rules = _protocol({"system": system, "method": {"stages": [stage]},
                             "decisions": {"yours": [{"said": "theirs", "locks": locks}]}})
    facts = {"component_kinds": SystemFact(key="component_kinds", value=kinds, rule="test"),
             **{k: SystemFact(key=k, value=str(v), rule="test") for k, v in counts}}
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
# the template's. A range with one end bounds a key on that side only, and a key the field
# does not move (the step under a length) holds as compiled.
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
    *[({"hamiltonian": {"mm": "amber"}}, "protein solvent", STAGES[3],
       {"production.duration_ps": {"min": 100}}, "gromacs", {"nsteps": 500000, "dt": 0.002},
       expects, meets, breaks)
      for expects, meets, breaks in [(("nsteps", {"min": 50000}), "75000", "25000"),
                                     (("dt", {"min": 0.002, "max": 0.002}), "0.002", "0.004")]],
    (QMMM, "", _qmmm_stage(), {"prod.temperature_k": {"max": 310}}, "cpmd",
     {"&CPMD/NOSE IONS": "300 4000"}, ("&CPMD/NOSE IONS", {"max": [310, None]}), "290 2500",
     "320 4000"),
    *[(QMMM, "", _qmmm_stage(qm_region={"components": ["solute"], "charge": -1}),
       {"prod.qm_region.charge": bound}, "cpmd", {"&SYSTEM/CHARGE": -1},
       ("&SYSTEM/CHARGE", bound), meets, breaks)
      for bound, meets, breaks in [({"max": -1}, "-2", "2"), ({"min": -3}, "-1", "-5")]],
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


def test_a_range_with_one_end_holds_a_run_of_no_named_stage_as_each_template_compiles_it():
    """Each template read on its own: one following the length bounds it on the lock's side,
    one that does not hold as it compiles."""
    spec, rules = _protocol({
        "system": {"hamiltonian": {"mm": "amber"}}, "method": {"stages": [NVT_100PS]},
        "decisions": {"yours": [{"said": "theirs", "locks": {"duration_ps": {"max": 100}}}]}})
    expected, _ = expected_keys(spec, rules, None, "gromacs", templates=TemplateStore.builtin(),
                                methods=methods_for(spec, MethodStore.builtin()))
    assert [satisfies(n, expected["nsteps"][0]) for n in ("30000", "60000", "100000")] == [
        True, False, True]


def test_a_range_with_one_end_bounds_each_row_of_a_thermostat_on_that_side():
    """Rows one per region: each temperature bounded above, the rest as compiled."""
    _, expected = _locked(QMMM, _qmmm_stage(), {"prod.temperature_k": {"max": 310}}, "cpmd",
                          "", (("atoms", 400), ("qm_atoms", 20)))
    rows = "2\n{} 4000\n{} 4000\n2\n1 1 20\n2 21 400"
    assert [satisfies(rows.format(*t), expected["&CPMD/NOSE IONS LOCAL"])
            for t in [(290, 300), (310, 250), (320, 300), (300, 311)]] == [
                True, True, False, False]


# (the stage, the system's atom facts; whether it thermostats the QM atoms apart, the block it
# states). QM atoms come first in CPMD's order and every MM atom after them; without both
# counts, with the QM atoms all of the system, or off a constant temperature, one chain
CHAINS = [
    (_qmmm_stage(), {"atoms": 400, "qm_atoms": 20}, True,
     "2\n300 4000\n300 4000\n2\n1 1 20\n2 21 400"),
    (_qmmm_stage(), {"atoms": 400}, False, None),
    (_qmmm_stage(), {"qm_atoms": 20}, False, None),
    (_qmmm_stage(), {"atoms": 20, "qm_atoms": 20}, False, None),
    (_qmmm_stage(regime="mm"), {"atoms": 400, "qm_atoms": 20}, False, None),
    (_qmmm_stage(temperature_k={"start_k": 15, "to_k": 300}), {"atoms": 400, "qm_atoms": 20},
     True, None),
    (_qmmm_stage(ensemble="NVE", temperature_k=None), {"atoms": 400, "qm_atoms": 20}, True,
     None),
]


@pytest.mark.parametrize("stage,counts,local,block", CHAINS)
def test_a_coupled_constant_temperature_stage_thermostats_its_qm_atoms_apart(
        stage, counts, local, block):
    spec = SimulationSpec.model_validate({"stages": [stage]})
    facts = {k: SystemFact(key=k, value=str(v), rule="test") for k, v in counts.items()}
    found = derived(stage, spec, 0.0005, facts)
    assert (found["local_thermostat"], found["nose_ions_local"]) == (local, block)


# a coupled constant-temperature stage whose QM atoms and total are known thermostats the two
# apart (QM atoms first in CPMD's order): the lock on its temperature binds that block and
# not the one chain over every atom; a range holds each chain's temperature within it and
# the chain count and atom ranges as compiled
@pytest.mark.parametrize("lock,written,holds", [
    (300, "2\n300 4000\n300 4000\n2\n1 1 20\n2 21 40000", True),
    ({"min": 290, "max": 310}, "2\n300 4000\n300 4000\n2\n1 1 20\n2 21 40000", True),
    ({"min": 290, "max": 310}, "2\n320 4000\n320 4000\n2\n1 1 20\n2 21 40000", False),
    ({"min": 290, "max": 310}, "2\n300 4000\n300 4000\n2\n1 1 25\n2 26 40000", False),
])
def test_a_lock_on_temperature_binds_the_block_of_a_local_thermostat(lock, written, holds):
    values, expected = _locked(QMMM, _qmmm_stage(), {"prod.temperature_k": lock}, "cpmd", "",
                               counts=(("atoms", 40000), ("qm_atoms", 20)))
    assert ("&CPMD/NOSE IONS" in values,
            satisfies(written, expected["&CPMD/NOSE IONS LOCAL"])) == (False, holds)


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
#: one measured, of the annealing and of the single point
STRIDED = spec_of_mandate({"question": "q", "system": QMMM, "deliverables": [
    {"name": name, "property": "rmsd", "target": "solute", "over": name}
    for name in ("measured", "cool", "single")],
                                  "method": {"stages": [
    _qmmm_stage(name="cool", ensemble=None, annealing_factor=0.95),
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


# a single point's frames are its given frames: no time between them to state
@pytest.mark.parametrize("stage", ["single"])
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


@pytest.mark.parametrize("stages,expected", [
    ([("md", "molecular_dynamics", "qmmm")],
     [("SYSTEM_SOLVENT_NOT_EQUILIBRATED", "info")]),
    ([("eq", "molecular_dynamics", "mm"), ("md", "molecular_dynamics", "qmmm")], []),
    ([("padding_study", "single_point_calculation", "qmmm")], []),
])
def test_unequilibrated_solvent_is_reported_for_coupled_dynamics_without_a_classical_ancestor(
        stages, expected):
    from myrmidon.core.manifest import FileRead, Manifest, SolventReplacement
    from myrmidon.execution.stage import solvent_findings

    spec = SimulationSpec.model_validate({"stages": [
        {"name": name, "kind": kind, "regime": regime, "ensemble": "NVE", "steps": 10,
         "qm_region": {"components": ["solute"], "charge": 0}}
        for name, kind, regime in stages]})
    manifest = Manifest(solvent_replacement=SolventReplacement(
        mapping=FileRead(role="atom_mapping", path="mapping.json", sha256="abc")))
    assert [(f.id, f.severity) for f in solvent_findings(spec, manifest)] == expected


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


def _bare(ctx):
    """A study holding nothing the render reads."""


def _including(forcefield):
    def plant(ctx):
        (ctx.workspace.stage("input") / "topol.top").write_text(
            f'#include "{forcefield}.ff/forcefield.itp"\n')
    return plant


def _ramping(ctx):
    """A coupled study whose heating ramps from where its annealing ends, not yet run."""
    from tests.conftest import REGION, coupled_study

    coupled_study(ctx, [
        {"name": "anneal", "kind": "molecular_dynamics", "annealing_factor": 0.95,
         "regime": "qmmm", "steps": 300,
         "temperature_k": 300, "qm_region": REGION},
        {"name": "heat", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
         "steps": 1500, "starts_from": "anneal", "temperature_k": {"to_k": 300},
         "qm_region": REGION}])


MINIMISE = {"inputset": "gromacs.minimise", "method": "forcefield.amber"}
BOX = {"inputset": "box_qmmm_solute", "overrides": {"distance_nm": 1.2}}

# (what the study holds, the call, what the render's gate says): an input set or its method
# named at a version renders only at the version here, by its id with or without its kind; a
# purpose set's method is the one covering the force field the topology includes, and one
# for another force field is refused; a validated value the caller replaces is on record; a
# ramp from a stage not yet run says why its keys are missing
INPUTSET_GATE = [
    (_bare, {**BOX, "inputset": "box_qmmm_solute@v2"}, []),
    (_bare, {**BOX, "inputset": "inputset:box_qmmm_solute@v2"}, []),
    (_bare, {**BOX, "inputset": "box_qmmm_solute@v99"}, ["INPUTSET_OTHER_VERSION"]),
    (_bare, {**MINIMISE, "method": "forcefield.amber@v9"}, ["INPUTSET_OTHER_VERSION"]),
    (_bare, MINIMISE, []),
    (_bare, {**MINIMISE, "overrides": {"rvdw": 1.4}}, ["INPUTSET_VALUE_OVERRIDDEN"]),
    (_including("amber03"), {"inputset": "gromacs.minimise", "topology": "01_input/topol.top"},
     ["INPUTSET_METHOD_READ"]),
    (_including("charmm36"), {**MINIMISE, "topology": "01_input/topol.top"},
     ["INPUTSET_METHOD_MISMATCH"]),
    (_ramping, {"stage": "heat", "output": "02_run/heat.inp"},
     ["STAGE_RAMP_FROM_RUN", "INPUTSET_REQUIRED_PARAM_MISSING",
      "INPUTSET_REQUIRED_PARAM_MISSING"]),
    (_ramping, {"stage": "anneal", "output": "02_run/anneal.inp"}, []),
]


@pytest.mark.parametrize("study,call,said", INPUTSET_GATE)
def test_an_input_set_renders_at_its_version_with_its_method_and_says_what_changed(
        ws_ctx, study, call, said):
    from myrmidon.execution.prepare import InputSetRequest, inputset_apply_gate

    study(ws_ctx)
    found, _ = inputset_apply_gate(ws_ctx, InputSetRequest.model_validate(call))
    assert [f.id for f in found] == said


def test_a_compiled_seed_is_prepared_as_approved_without_rendering_or_compiling(
        supplied_study):
    """A compiled seed is copied as approved, nothing rendered, partitioned or compiled for
    it; it carries its own system, so a structure named beside it is refused."""
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    ws = supplied_study.workspace
    prepared = prepare_stage(supplied_study, StagePrepareRequest(stage="supplied"))
    refused = prepare_stage(supplied_study, StagePrepareRequest(stage="supplied",
                                                                structure="supplied.inp"))
    assert (prepared.result.stage, ws.resolve(prepared.files["cpmd_input"]).read_bytes(),
            refused.error.code) == (
        "supplied", (ws.root / "supplied.inp").read_bytes(), "SEED_SYSTEM_COMPILED")
    assert not any(event.tool in {"grompp", "qm_region", "inputset_apply"}
                   for event in ws.ledger.events())


#: a geometry optimisation no stage template states, as the researcher writes it: its own
#: species, no &MIMIC (the partition writes both)
OPTIMISATION = """&CPMD
 MIMIC
 OPTIMIZE GEOMETRY XYZ
 CONVERGENCE GEOMETRY
  1.0E-4
 LSD
&END
&DFT
 FUNCTIONAL BLYP
&END
&SYSTEM
 CUTOFF
  70.
&END
&ATOMS
*C_SG_BLYP.psp
 LMAX=P
 1
 0. 0. 0.
&END
"""


def test_a_seeded_coupled_task_is_partitioned_and_compiled(ws_ctx):
    """The seed's science and the call's override, on the partition's &MIMIC and species,
    its companion beside the run input."""
    from tests.conftest import coupled_study

    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.mimic.cpmd_deck import atoms_species, keyword_value, section_blocks
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    ws = ws_ctx.workspace
    (ws.root / "optimise.inp").write_text(OPTIMISATION)
    (ws.root / "plumed.dat").write_text("DISTANCE ATOMS=1,2 LABEL=d\n")
    coupled_study(ws_ctx, [{
        "name": "opt", "kind": "task", "regime": "qmmm",
        "qm_region": {"components": ["solute"], "charge": 0, "multiplicity": 1},
        "seed": {"files": [
            {"source": "optimise.inp", "destination": "optimise.inp", "role": "cpmd_input"},
            {"source": "plumed.dat", "destination": "plumed.dat", "role": "companion"}]}}])
    system = parse_cpmd(ws.resolve(next(f.path for f in read_protocol(ws).system.files
                                        if f.kind == "cpmd_input")).read_text())
    prepared = prepare_stage(ws_ctx, StagePrepareRequest(stage="opt", overrides={
        "&SYSTEM/CUTOFF": "80."}))
    assert prepared.ok, prepared.summary
    sections = parse_cpmd(ws.resolve(prepared.files["cpmd_input"]).read_text())
    companion = next(a for a in prepared.artifacts if a.role == "companion:plumed.dat")
    assert ({key: keyword_value(sections, key) for key in (
        "&CPMD/OPTIMIZE GEOMETRY XYZ", "&CPMD/LSD", "&SYSTEM/CUTOFF", "&MIMIC/PATHS")},
        [b.lines for b in section_blocks(sections, "CPMD") if b.keyword in ("MIMIC", "LSD")],
        atoms_species(sections), sorted(prepared.files), ws.resolve(companion.path).read_text(),
    ) == ({"&CPMD/OPTIMIZE GEOMETRY XYZ": "True", "&CPMD/LSD": "True", "&SYSTEM/CUTOFF": "80.",
           "&MIMIC/PATHS": keyword_value(system, "&MIMIC/PATHS")},
          [(" LSD",), (" MIMIC",)], atoms_species(system),
          ["cpmd_input", "mdp", "provenance", "tpr"], "DISTANCE ATOMS=1,2 LABEL=d\n")


def test_a_render_on_a_potential_the_library_cannot_read_is_refused_with_its_files_kept(
        ws_ctx, pp_potentials, tmp_path, monkeypatch):
    """A stage rendered on the partition its region reused, after a potential in the library
    became unreadable: refused, the file it wrote and its record kept for the reader."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.mandate import researcher_locks
    from myrmidon.execution.prepare import InputSetRequest, apply_inputset

    library = tmp_path / "potentials"
    shutil.copytree(pp_potentials, library)
    monkeypatch.setenv("PP_LIBRARY_PATH", str(library))
    coupled_study(ws_ctx, [{"name": "prod", "kind": "molecular_dynamics", "regime": "qmmm",
                           "ensemble": "NVE", "steps": 10, "qm_region": REGION}])
    (library / "C_MT_BLYP").write_text("unsupported header")
    result = apply_inputset(ws_ctx, InputSetRequest(stage="prod", output="render/prod.inp"),
                            rules=researcher_locks(ws_ctx.workspace))
    assert (result.ok, "READER_DATA_UNREAD" in {f.id for f in result.findings},
            {a.role for a in result.artifacts}) == (False, True, {"cpmd_input", "provenance"})
    assert all(ws_ctx.workspace.resolve(a.path).is_file() for a in result.artifacts)


def test_a_coupled_stage_rendered_by_name_alone_thermostats_its_qm_atoms_apart(ws_ctx):
    """A constant-temperature coupled stage rendered with no structure named counts the
    system's atoms from the protocol's structure, so its QM atoms keep a chain of their own."""
    from tests.conftest import coupled_study

    from myrmidon.execution.prepare import InputSetRequest, apply_inputset

    coupled_study(ws_ctx, [{"name": "equilibrate", "kind": "molecular_dynamics",
                            "regime": "qmmm", "ensemble": "NVT", "temperature_k": 300,
                            "steps": 10, "qm_region": REGION}])
    resolved = apply_inputset(ws_ctx, InputSetRequest(stage="equilibrate",
                                                      output="render/equilibrate.inp"))
    assert (resolved.ok, "&CPMD/NOSE IONS LOCAL" in resolved.values) == (True, True)


# (the researcher's locks, what stops the preparation): what an engine says stops a stage's
# render refuses its preparation by that code, here a charge acetone's atoms do not carry,
# until the researcher locks it
@pytest.mark.parametrize("decisions,code", [
    ([], "QM_CHARGE_DISAGREES"),
    ([{"said": "the anion", "locks": {"run.qm_region.charge": -1}}], None)])
def test_a_stage_an_engine_says_cannot_render_is_not_prepared(ws_ctx, decisions, code):
    from tests.conftest import coupled_study

    from myrmidon.core.mandate import researcher_locks
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    coupled_study(ws_ctx, [{"name": "run", "kind": "molecular_dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 50, "qm_region": {
                                "components": ["solute"], "charge": -1, "multiplicity": 1}}],
                  locks=decisions)
    prepared = prepare_stage(ws_ctx, StagePrepareRequest(stage="run"),
                             rules=researcher_locks(ws_ctx.workspace))
    assert (prepared.error.code if prepared.error else None) == code


# --- a stage prepared on the study's ledger ----------------------------------------------

def _prepare(ctx, stage, **call):
    """The stage prepared as its call states it, held to the researcher's locks."""
    from myrmidon.core.mandate import researcher_locks
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    return prepare_stage(ctx, StagePrepareRequest(stage=stage, **call),
                         rules=researcher_locks(ctx.workspace))


def test_a_stages_compile_is_recorded_as_that_stages(ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    _stage_prepared(ws_ctx, complex_system, "none", stage="production")
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "inputset_apply"][-1]
    assert "stage:production" in event.knowledge_refs


def _record_recovery_parent(ws, stage, inputs, receipts):
    from myrmidon.core.lineage import COLLECTS
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.backend import JobSpec, JobState
    from myrmidon.execution.jobstore import open_jobstore

    digest = read_mandate(ws).digest
    submission = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": stage}, ok=True, mandate=digest,
        inputs=inputs))
    collection = ws.ledger.append(ProvenanceEvent(
        tool="job_status", ok=False, knowledge_refs=[f"{COLLECTS}{submission}"]))
    store = open_jobstore(ws)
    job = store.add("simulated", "1", JobSpec(argv=["engine"], cwd=ws.root,
                                               receipt_inputs=list(receipts)),
                    label=f"stage:{stage}", meta={"event_id": submission, "mandate": digest,
                        "collection_event": collection, "collected": True,
                        "input_hashes": receipts})
    store.update(job, JobState.FAILED)
    return submission, collection, digest


@pytest.mark.parametrize(("legacy", "change"), [
    (True, "parent-deck"), (False, "parent-tpr"), (False, "replacement-tpr"),
    (False, "sidecar-link"), (False, "manifest"), (False, "intervening-run"),
    (False, "mandate"), (False, "unexpected-file"), (False, "missing-directory"),
    (False, "replacement-submitted"),
], ids=["shared-tpr", "attempt-copy", "replacement", "sidecar-link", "manifest", "stale",
        "mandate", "unexpected-file", "missing-directory", "replacement-submitted"])
def test_a_recovery_revision_preserves_the_original_tpr_even_on_compile_failure(
        ws_ctx, nvt_system, legacy, change):
    import json
    from dataclasses import replace
    from pathlib import Path

    from tests.conftest import GROMACS_FIXTURES, wait_for

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.lineage import (
        RECOVERY_CANDIDATE,
        RECOVERY_CANDIDATE_PREFIX,
        RECOVERY_MANIFEST,
        latest_outputs,
        lineage,
        recovery_revision,
        stage_files,
    )
    from myrmidon.core.tool import REGISTRY, RecoveryAssignment
    from myrmidon.core.workspace import MANDATE_FILE, Workspace
    from myrmidon.execution import receipt
    from myrmidon.execution.jobs import StageRunRequest, existing_jobstore, submit_stage
    from myrmidon.execution.simulated import Completed, Failed

    original = _prepare(ws_ctx, "nvt")
    assert original.ok, original.summary
    ws = ws_ctx.workspace
    canonical = stage_files(ws, "nvt")
    latest = latest_outputs(ws, "stage_prepare", "nvt")
    tpr = ws.resolve(original.files["tpr"])
    original_hash = sha256_file(tpr)
    if legacy:
        submitted = tpr
        receipts = {str(tpr): original_hash}
        submission, collection, digest = _record_recovery_parent(ws, "nvt", [
            ArtifactRef.from_path(tpr, "inputs.tpr", root=ws.root)], receipts)
    else:
        ws_ctx.backend.outcomes = lambda spec: Failed(GROMACS_FIXTURES / "mdrun_settle_crash.log")
        first = submit_stage(ws_ctx, StageRunRequest(stage="nvt"))
        assert first.ok, first.summary
        assert not wait_for(ws_ctx, first.job_id).ok
        job = existing_jobstore(ws).get(first.job_id)
        submission = first.provenance_id
        collection, digest = job.meta["collection_event"], job.meta["mandate"]
        argv = job.spec.argv
        submitted = job.spec.cwd / argv[argv.index("-s") + 1]
        assert submitted.parent == job.spec.cwd and job.spec.cwd.parent == tpr.parent
        assert not submitted.samefile(tpr)
        receipts = job.meta["input_hashes"]
        assert str(tpr) not in receipts and receipts[str(submitted)] == original_hash
        assert receipt.read_hashes(Path(job.spec.receipt) / receipt.BEFORE) == receipts
        event = ws.ledger.get(submission)
        assert sorted((Path(p).name, h) for p, h in receipts.items()) == sorted(
            (Path(a.path).name, a.sha256) for a in event.inputs)
        evidence = {str(ws.root / a.path): a.sha256 for a in event.outputs}
        assert evidence[str(submitted)] == original_hash
        assert evidence[f"{submitted}.myrmidon.json"] == sha256_file(
            tpr.with_name(tpr.name + ".myrmidon.json"))
    ctx = replace(ws_ctx, recovery=RecoveryAssignment("nvt", submission, digest, lambda: ""))
    args = {"stage": "nvt", "recovery": True}
    key = dict(stage="nvt", submission=submission, mandate_digest=digest)
    assert recovery_revision(ws, **key) is None
    ctx.process.answer("gromacs", "grompp", returncode=1, writes={"-o": "partial"})
    stopped = REGISTRY.call("stage_prepare", ctx, args)
    assert stopped.error.code == "GROMPP_FAILED"
    assert not stopped.artifacts and stopped.files is None
    assert not list((tpr.parent / "revisions").iterdir())
    assert sha256_file(tpr) == original_hash
    assert all(sha256_file(Path(path)) == saved for path, saved in receipts.items())
    assert stage_files(ws, "nvt") == canonical

    ctx.process.answer("gromacs", "grompp", writes={
        "-o": "regenerated input", "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp",
        "-pp": GROMACS_FIXTURES / "grompp_pp_complex_none.top"})
    candidate = REGISTRY.call("stage_prepare", ctx, args)
    assert candidate.ok, candidate.summary
    private = ws.resolve(candidate.candidate)
    assert private.parent == tpr.parent / "revisions"
    assert not list(private.parent.glob(f"{RECOVERY_CANDIDATE_PREFIX}*"))
    assert ws.resolve(candidate.files["tpr"]).read_text() == "regenerated input"
    event = ws.ledger.get(candidate.provenance_id)
    assert {RECOVERY_CANDIDATE, f"recovery-submission:{submission}",
            f"recovery-mandate:{digest}",
            f"recovery-source:{original.provenance_id}"} <= set(event.knowledge_refs)
    assert {"mdp", "tpr", "provenance"} <= {a.role for a in event.outputs}
    assert all(sha256_file(ws.resolve(a.path)) == a.sha256 for a in event.outputs)
    assert lineage(ws).rendered_from(canonical["mdp"], sha256_file(ws.resolve(canonical["mdp"])))
    assert stage_files(ws, "nvt") == canonical
    assert latest_outputs(ws, "stage_prepare", "nvt") == latest
    assert sha256_file(tpr) == original_hash
    assert all(sha256_file(Path(path)) == saved for path, saved in receipts.items())

    reopened = Workspace.open(ws.root)
    revision = recovery_revision(reopened, **key)
    assert revision == {**key, "directory": candidate.candidate, "collection": collection,
                        "source_preparation": original.provenance_id, "files": candidate.files,
                        "hashes": {a.path: a.sha256 for a in candidate.artifacts},
                        "receipts": receipts}
    assert recovery_revision(reopened, **{**key, "submission": "another"}) is None
    assert recovery_revision(reopened, **{**key, "mandate_digest": "another"}) is None
    assert recovery_revision(reopened, **{**key, "stage": "sibling"}) is None
    again = REGISTRY.call("stage_prepare", replace(ctx, workspace=reopened), args)
    assert again.ok
    assert (again.candidate, again.files, again.artifacts, again.provenance_id) == (
        candidate.candidate, candidate.files, candidate.artifacts, candidate.provenance_id)
    assert list(private.parent.iterdir()) == [private]

    run_input = ws.resolve(revision["files"]["tpr"])
    sidecar = run_input.with_name(run_input.name + ".myrmidon.json")
    assert ws.relpath(sidecar) in revision["hashes"]
    processed = json.loads(sidecar.read_text())["preprocessed"]
    assert processed in revision["hashes"]

    def link_sidecar():
        copy = private.parent / sidecar.name
        sidecar.rename(copy)
        sidecar.symlink_to(copy)

    def run_again():
        ws_ctx.backend.outcomes = lambda spec: Completed()
        other = submit_stage(ws_ctx, StageRunRequest(stage="nvt"))
        assert other.ok, other.summary
        # A queued run must survive the removal of its preparation file.
        moved = tpr.rename(tpr.with_suffix(".saved"))
        assert wait_for(ws_ctx, other.job_id).ok
        moved.rename(tpr)
        assert all(sha256_file(Path(path)) == saved for path, saved in receipts.items())

    def submit_replacement():
        ctx.backend.outcomes = lambda spec: Completed()
        replacement = submit_stage(ctx, StageRunRequest(stage="nvt"))
        assert replacement.ok, replacement.summary
        assert wait_for(ws_ctx, replacement.job_id).ok
        record = existing_jobstore(ws).get(replacement.job_id)
        assert record.meta["recovery_parent"] == submission
        assert record.spec.cwd.parent == tpr.parent and record.spec.cwd != submitted.parent
        launch = record.spec.cwd / record.spec.argv[record.spec.argv.index("-s") + 1]
        assert launch.parent == record.spec.cwd and not launch.samefile(run_input)
        assert record.meta["input_hashes"] == {
            str(launch): revision["hashes"][ws.relpath(run_input)],
            f"{launch}.myrmidon.json": revision["hashes"][ws.relpath(sidecar)]}
        assert all(sha256_file(Path(path)) == saved for path, saved in receipts.items())

    paths = {"parent-deck": ws.resolve(canonical["mdp"]), "parent-tpr": submitted,
             "replacement-tpr": run_input, "manifest": private / RECOVERY_MANIFEST,
             "mandate": ws.root / MANDATE_FILE, "unexpected-file": private / "unbound.dat"}
    changes = {key: lambda p=path: p.write_text("changed evidence")
               for key, path in paths.items()}
    changes.update({
        "sidecar-link": link_sidecar,
        "replacement-submitted": submit_replacement,
        "missing-directory": lambda: private.rename(private.parent / "moved"),
        "intervening-run": run_again,
    })
    changes[change]()
    with pytest.raises(ValueError):
        recovery_revision(reopened, **key)
    published = list(private.parent.iterdir())
    assert not REGISTRY.call("stage_prepare", ctx, args).ok
    assert list(private.parent.iterdir()) == published


@pytest.mark.parametrize(("assigned", "args", "reason", "code"), [
    (False, {"stage": "nvt", "recovery": True}, "", "RECOVERY_PREPARATION_DENIED"),
    (True, {"stage": "sibling", "recovery": True}, "", "RECOVERY_PREPARATION_DENIED"),
    (True, {"stage": "nvt"}, "", "RECOVERY_PREPARATION_DENIED"),
    (True, {"stage": "nvt", "recovery": True, "overrides": {}}, "",
     "RECOVERY_PREPARATION_DENIED"),
    # a key stage_prepare does not take is set aside: the assignment names the submission
    (True, {"stage": "nvt", "recovery": True, "submission": "attempt-b"}, "",
     "RECOVERY_SOURCE_UNVERIFIED"),
    (True, {"stage": "nvt", "recovery": True}, "the recorded tpr changed",
     "RECOVERY_PREPARATION_DENIED"),
])
def test_recovery_preparation_requires_current_server_authority(
        ws_ctx, assigned, args, reason, code):
    from dataclasses import replace

    from myrmidon.core.lineage import RECOVERY_CANDIDATE_PREFIX
    from myrmidon.core.tool import REGISTRY, RecoveryAssignment

    assignment = RecoveryAssignment("nvt", "attempt-a", "digest", lambda: reason)
    ctx = replace(ws_ctx, recovery=assignment if assigned else None)
    result = REGISTRY.call("stage_prepare", ctx, args)
    assert not result.ok and result.error.code == code
    assert (getattr(result, "ignored_parameters", None) or []) == sorted(
        set(args) - {"stage", "recovery", "overrides"})
    assert not list(ctx.workspace.root.glob(f"{RECOVERY_CANDIDATE_PREFIX}*"))
    assert not ctx.process.argv("gromacs", "grompp")


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_stage_holds_exactly_the_atoms_its_restraints_ask(ws_ctx, complex_system, restraints,
                                                            switches, define, held, generated):
    """tests/conftest.py RESTRAINED: what the stage's run input restrains, as its record says,
    and the topology derived beside the stage where no switch holds the atoms asked."""
    import json

    from tests.conftest import COMPLEX_STAGES

    _approved(ws_ctx, complex_system,
              stages=[COMPLEX_STAGES[0], {**COMPLEX_STAGES[1], "restraints": restraints}],
              locks=[{"said": "held as asked", "locks": {"nvt.restraints": [
                  r if isinstance(r, str) else r["target"] for r in restraints]}}])
    prepared = _stage_prepared(ws_ctx, complex_system, switches, stage="nvt")
    record = json.loads(ws_ctx.workspace.resolve(prepared.files["tpr"] + ".myrmidon.json")
                        .read_text())
    assert (prepared.values["mdp"]["define"], record["layout"], record["restraints"],
            record["restrained_atoms"], {"topology", "itp"} <= {
                a.role for a in prepared.artifacts}) == (
        define, "verified", "exact", held, generated)


#: a coupled study's stages: an annealing, a check, a heating ramp and production
COUPLED = [
    {"name": "anneal", "kind": "molecular_dynamics", "annealing_factor": 0.95,
     "regime": "qmmm", "steps": 300,
     "temperature_k": 300, "qm_region": REGION},
    {"name": "nve_check", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
     "steps": 1000, "starts_from": "anneal", "qm_region": REGION},
    {"name": "heat", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
     "steps": 1500,
     "starts_from": "anneal", "temperature_k": {"to_k": 300, "start_k": 3.4},
     "qm_region": REGION},
    {"name": "production", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
     "steps": 5000, "temperature_k": 300, "qm_region": REGION}]


@pytest.mark.parametrize("stage", [s["name"] for s in COUPLED])
def test_a_coupled_stage_is_prepared_in_one_call_from_the_mandate_alone(ws_ctx, stage):
    """A complete run input and its compiled MM half; the charge and spin are the stage's."""
    import json

    from tests.conftest import coupled_study

    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    coupled_study(ws_ctx, COUPLED)
    obs = _prepare(ws_ctx, stage)
    ws = ws_ctx.workspace
    sections = parse_cpmd(ws.resolve(obs.files["cpmd_input"]).read_text())
    sidecar = json.loads(ws.resolve(obs.files["cpmd_input"] + ".myrmidon.json").read_text())
    assert ({"cpmd_input", "mdp", "tpr"} <= set(obs.files),
            any(line.startswith("*C_MT") for line in sections["ATOMS"]),
            keyword_value(sections, "&MIMIC/BOX") is not None,
            keyword_value(sections, "&SYSTEM/CHARGE"),
            (sidecar["charge"], sidecar["multiplicity"], sidecar["stage"])) == (
        True, True, True, "0", (0, 1, stage))


def test_a_staged_run_input_is_rendered_from_its_stages_template(ws_ctx):
    """A coupled run input is compiled from its stage's template onto what the QM selection
    wrote: the decision for that stage reads it, and no other stage's."""
    from tests.conftest import coupled_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import lineage

    coupled_study(ws_ctx, [{"name": "reference", "kind": "single_point_calculation",
                            "regime": "qmmm", "qm_region": REGION}])
    prepared = _prepare(ws_ctx, "reference")
    assert prepared.ok, prepared.summary
    ws = ws_ctx.workspace
    run_input = ArtifactRef.from_path(ws.resolve(prepared.files["cpmd_input"]), "cpmd_input",
                                      root=ws.root)
    assert lineage(ws).rendered_from(run_input.path, run_input.sha256).startswith(
        "cpmd.single_point_calculation@v")


def test_recovery_preparation_reuses_the_recorded_qm_partition(ws_ctx):
    from dataclasses import replace

    from tests.conftest import coupled_study

    from myrmidon.core.artifacts import ArtifactRef, sha256_file
    from myrmidon.core.lineage import recovery_revision, stage_files
    from myrmidon.core.tool import RecoveryAssignment

    stage = "anneal"
    ws = ws_ctx.workspace
    companion = ws.root / "companion.dat"
    companion.write_bytes(b"companion data\n")
    coupled_study(ws_ctx, [{**COUPLED[0], "seed": {"files": [{
        "source": companion.name, "destination": "data/companion.dat", "role": "companion",
    }]}}])
    original = _prepare(ws_ctx, stage)
    assert original.ok, original.summary
    prepared = stage_files(ws, stage)
    inputs = {role: ws.resolve(original.files[role]) for role in ("tpr", "cpmd_input")}
    submission, _, digest = _record_recovery_parent(ws, stage, [
        ArtifactRef.from_path(path, f"inputs.{role}", root=ws.root)
        for role, path in inputs.items()], {str(p): sha256_file(p) for p in inputs.values()})
    partitions = [e.event_id for e in ws.ledger.events() if e.tool == "qm_region"]
    assigned = replace(ws_ctx, recovery=RecoveryAssignment(
        stage, submission, digest, lambda: ""))
    candidate = _prepare(assigned, stage, recovery=True)
    assert candidate.ok, candidate.summary
    assert {"index", "mdp", "cpmd_input", "tpr", "provenance"} <= {
        a.role for a in candidate.artifacts}
    revision = recovery_revision(ws, stage=stage, submission=submission, mandate_digest=digest)
    copy = revision["files"]["companion:data/companion.dat"]
    assert revision["hashes"][copy] == sha256_file(companion)
    assert revision["hashes"][f"{copy}.myrmidon.json"] == sha256_file(
        ws.root / f"{copy}.myrmidon.json")
    assert stage_files(ws, stage) == prepared
    assert [e.event_id for e in ws.ledger.events() if e.tool == "qm_region"] == partitions


def test_a_region_no_selection_made_is_partitioned_once_at_its_first_preparation(ws_ctx):
    """No selection before the mandate: preparing the first coupled stage partitions the
    region from its components, as a qm_region call of its own whose method table the
    preparation holds; the next stage reads that partition."""
    from tests.conftest import _qmmm, _study_before_selecting, prepqm_answers, write_study

    call, mandates = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]}),
        _qmmm("second", qm_region={"components": ["ligand"]})])  # the manifest's group
    assert write_study(ws_ctx, call).ok
    ws = ws_ctx.workspace
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")
    prepqm_answers(ws_ctx.process, "ids_table")
    first, second = _prepare(ws_ctx, "first"), _prepare(ws_ctx, "second")
    partitions = [e for e in ws.ledger.events() if e.tool == "qm_region"]
    table = next(i for i in partitions[0].inputs if i.path.endswith("pp_info.dat"))
    assert (first.ok, second.ok, first.partition["qm_atoms"],
            first.partition["declared_charge"],
            [ws.resolve(next(a.path for a in p.outputs if a.role == "qm_selection"))
             .read_text().splitlines() for p in partitions],
            table.sha256 in {a.sha256 for a in ws.ledger.get(first.provenance_id).outputs}) == (
        True, True, 10, 0, [["add id >= 1 and id <= 10"]], True)


def test_preparation_records_the_derived_index_and_both_source_hashes(ws_ctx):
    from tests.conftest import _select_on, coupled_study

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import latest_outputs
    from myrmidon.core.simulation import SystemFile, read_protocol, write_protocol
    from myrmidon.engines.mimic.partition_prepare import region_settings

    coupled_study(ws_ctx, [{"name": "production", "kind": "molecular_dynamics",
                            "regime": "qmmm", "ensemble": "NVE", "steps": 10,
                            "qm_region": REGION}])
    ws = ws_ctx.workspace
    spec = read_protocol(ws)
    table = ws.root / "current_pp_info.dat"
    table.write_text(region_settings(ws_ctx, spec, spec.stages[0]).pp_table)
    _select_on(ws_ctx, "01_input/acetone_equilibrated.gro", pp_info=ws.relpath(table))
    own = ws.stage("input") / "own.ndx"
    own.write_text("[ Custom ]\n1 2\n")
    region = ws.resolve(latest_outputs(ws, "qm_region")["index"])
    spec = read_protocol(ws)
    spec.system.files = [f for f in spec.system.files if f.kind != "index"]
    spec.system.files.append(SystemFile(path=ws.relpath(own), kind="index"))
    write_protocol(ws, spec)
    prepared = _prepare(ws_ctx, "production")
    assert prepared.ok, prepared.summary
    event = ws.ledger.get(prepared.provenance_id)
    made = next(a for a in event.outputs if a.role == "index")
    assert (made.sha256, {(a.path, a.sha256) for a in event.inputs if a.role == "index"}) == (
        sha256_file(ws.resolve(made.path)),
        {(ws.relpath(p), sha256_file(p)) for p in (own, region)})


#: a classical stage of the coupled study
MD = {"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "steps": 100}


def test_a_classical_stage_after_a_coupled_one_compiles_on_what_that_left(ws_ctx):
    from tests.conftest import _qmmm, coupled_study, prepare_and_run, wait_for

    from myrmidon.core.lineage import stage_run

    coupled_study(ws_ctx, [_qmmm("hot"), MD])
    _, hot = prepare_and_run(ws_ctx, "hot")
    assert wait_for(ws_ctx, hot.job_id).ok
    prepared = _prepare(ws_ctx, "md")
    left = next(a.path for a in stage_run(ws_ctx.workspace, "hot")[0] if a.role == "structure")
    assert left in {i.path for i in ws_ctx.workspace.ledger.get(prepared.provenance_id).inputs}


def test_a_coupled_stage_after_a_classical_run_starts_with_a_fresh_wavefunction(ws_ctx):
    """A coupled stage continues a run's restart, unless the run it starts from left none: a
    classical stage, before its run as after it, leaves no wavefunction."""
    from tests.conftest import coupled_study, prepare_and_run, wait_for

    from myrmidon.core.lineage import stage_run
    from myrmidon.engines.mimic.cpmd_deck import keyword_value
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.qm import PartitionRequest
    from myrmidon.execution.qm_region import partition_region

    coupled_study(ws_ctx, [
        {"name": "em", "kind": "energy_minimization", "steps": 100},
        {"name": "first", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10, "qm_region": REGION}])
    ws = ws_ctx.workspace
    restart = "&CPMD/RESTART COORDINATES VELOCITIES WAVEFUNCTION"

    def restarts():
        prepared = _prepare(ws_ctx, "first")
        assert prepared.ok, prepared.summary
        sections = parse_cpmd(ws.resolve(prepared.files["cpmd_input"]).read_text())
        return keyword_value(sections, restart)

    before = restarts()
    _, em = prepare_and_run(ws_ctx, "em", walltime_min=5)
    assert wait_for(ws_ctx, em.job_id).ok
    left = next(a.path for a in stage_run(ws, "em")[0] if a.role == "structure")
    assert partition_region(ws_ctx, PartitionRequest(
        topology="01_input/acetone_equilibrated.top", coords=left,
        selections=["add resname is ACT"], padding_nm=0.4)).ok
    assert (before, restarts()) == (None, None)


def test_an_input_set_that_renders_no_file_is_resolved_with_each_values_origin(ws_ctx):
    """A value an input set states for a tool's argument (a QM region's padding) is read as
    any rendered value is: with its origin, nothing written, the call on the ledger."""
    from myrmidon.execution.prepare import InputSetRequest, apply_inputset

    resolved = apply_inputset(ws_ctx, InputSetRequest(inputset="mimic_qm_region", overrides={
        "selections": ["add resname is LIG"], "padding_nm": 0.4}))
    event = ws_ctx.workspace.ledger.get(resolved.provenance_id)
    assert (resolved.ok, resolved.values["padding_nm"], resolved.origin["selections"],
            resolved.origin["padding_nm"], event.tool, event.outputs) == (
        True, 0.4, "user", "user", "inputset_apply", [])


def _second_complex(ctx, built: bool, stage: str = "other") -> dict[str, str]:
    """A second system in the study, the complex with another ligand, in ``stage``: written
    by a recorded build (``built``), or files no recorded call wrote. Its topology is the
    same bytes in every stage; its structure is that stage's own."""
    from tests.conftest import ACETONE, COMPLEX_GRO, COMPLEX_TOP, complex_manifest, planted_system

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.manifest import Manifest
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ctx.workspace
    shutil.copytree(ACETONE / "amber03.ff", ws.stage(stage) / "amber03.ff")
    manifest = Manifest.model_validate_json(
        complex_manifest().model_dump_json().replace("JZ4", "LIG"))
    files = planted_system(ctx, manifest, COMPLEX_TOP.replace("JZ4", "LIG"),
                           COMPLEX_GRO.replace("JZ4", "LIG").replace("complex", stage, 1),
                           stage=stage)
    if built:
        ws.ledger.append(ProvenanceEvent(tool="system_build", outputs=[
            ArtifactRef.from_path(ws.resolve(files[kind]), kind, root=ws.root)
            for kind in ("structure", "topology")]))
    return files


# (whether a recorded build wrote the second system, why its stage is refused): a stage on
# the topology of another system the study built is compiled on that system's structure and
# held to that system's manifest, kept in the study for its measurements; a topology of
# other atoms that no recorded call built is not the protocol's system; a later build of
# another pose, whose topology is the same bytes at another path, is not the stage's system
@pytest.mark.parametrize("built,later,refused", [
    (True, [], None), (False, [], "RUN_INPUT_LAYOUT"), (True, ["another_pose"], None)])
def test_a_stage_on_another_built_system_is_held_to_that_systems_manifest(
        ws_ctx, complex_system, built, later, refused):
    import json

    from tests.conftest import GROMACS_FIXTURES, compiles, write_study

    from myrmidon.core.manifest import read_manifest
    from myrmidon.engines.facts import manifest_location
    from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage

    ws = ws_ctx.workspace
    other = _second_complex(ws_ctx, built)
    for stage in later:
        _second_complex(ws_ctx, True, stage)
    own = read_manifest(manifest_location(ws, ws.resolve(other["topology"])))
    em = {"kind": "energy_minimization"}
    assert write_study(ws_ctx, {
        "system_files": [{"path": system[kind], "kind": kind}
                         for system in (complex_system, other)
                         for kind in ("structure", "topology")],
        "hamiltonian": {"mm": "amber"},
        "stages": [{"name": "em", **em},
                   {"name": "em_other", "parameters_from": other["topology"], **em}]}).ok
    preprocessed = ws.root / "other.pp.top"
    preprocessed.write_text(
        (GROMACS_FIXTURES / "grompp_pp_complex_none.top").read_text().replace("JZ4", "LIG"))
    compiles(ws_ctx.process, preprocessed)
    prepared = prepare_stage(ws_ctx, StagePrepareRequest(
        stage="em_other", **({} if built else {"structure": other["structure"]})))
    record = json.loads(sorted(ws.stage("em_other").glob("*.tpr.myrmidon.json"))[-1].read_text())
    assert (prepared.error.code if prepared.error else None, record["manifest"] == own.digest,
            (ws.root / "system" / f"{own.digest}.system.json").is_file(),
            other["structure"] in {i.path for i in prepared.inputs} or not built) == (
        refused, built, built, True)


# (the system whose topology the second stage names, the structure it is compiled against):
# the first stage on another built system starts from that system's structure; a stage that
# names the protocol's own topology still starts from what the stage before it leaves, none
# while that stage has not run
@pytest.mark.parametrize("names,starts_on", [("other", "other"), ("first", None)])
def test_a_stage_naming_the_protocols_own_topology_still_starts_from_the_run_before(
        ws_ctx, complex_system, names, starts_on):
    from tests.conftest import write_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.prepare import _own_system, _starting_structure

    ws = ws_ctx.workspace
    systems = {"first": complex_system, "other": _second_complex(ws_ctx, True)}
    ws.ledger.append(ProvenanceEvent(tool="system_build", outputs=[
        ArtifactRef.from_path(ws.resolve(complex_system[kind]), kind, root=ws.root)
        for kind in ("structure", "topology")]))
    em = {"kind": "energy_minimization"}
    assert write_study(ws_ctx, {
        "system_files": [{"path": system[kind], "kind": kind} for system in systems.values()
                         for kind in ("structure", "topology")],
        "hamiltonian": {"mm": "amber"},
        "stages": [{"name": "em", **em},
                   {"name": "next", "parameters_from": systems[names]["topology"], **em}]}).ok
    spec = read_protocol(ws)
    stage = spec.stage("next")
    assert _starting_structure(ws_ctx, spec, stage, _own_system(ws_ctx, spec, stage))[0] == (
        systems[starts_on]["structure"] if starts_on else None)


# (the regimes of the stage started from and of the stage, whether they are one stage; whether
# it says its coordinates come from the restart, not the classical structure)
@pytest.mark.parametrize("regimes,itself,said", [
    (("qmmm", "qmmm"), False, True),
    (("qmmm", "qmmm"), True, False),
    (("mm", "qmmm"), False, False),
    (("qmmm", "mm"), False, False),
])
def test_a_coupled_stage_continuing_a_coupled_one_says_where_its_coordinates_come_from(
        ws_ctx, regimes, itself, said):
    from types import SimpleNamespace as NS

    from myrmidon.execution.prepare import _handoff_findings

    stage = NS(name="prod", regime=regimes[1])
    before = stage if itself else NS(name="heat", regime=regimes[0])
    found = _handoff_findings(ws_ctx, NS(starts_from=lambda s: before), stage, "mm.gro")
    assert [f.id for f in found] == (["COUPLED_RESTART_HANDOFF"] if said else [])
