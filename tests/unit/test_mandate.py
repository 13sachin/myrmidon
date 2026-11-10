"""The mandate's stages in physical terms: compiled into what each engine reads, held at
submission to what the researcher locked, and measured over the stage a deliverable names."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import ACETONE, REGION, coupled_study
from tests.unit.findings_catalog import blocking

from myrmidon.core.mandate import Mandate, read_mandate
from myrmidon.core.tool import REGISTRY
from myrmidon.knowledge.stage import templates_for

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
         {"said": "300 K", "locks": {"*.temperature_k": 300}},
         {"said": "restrained equilibration",
          "locks": {"nvt.restraints": ["protein", "ligand"],
                    "npt.restraints": ["protein", "ligand"]}}]


@pytest.fixture
def complex_system(ws_ctx):
    stage = ws_ctx.workspace.stage("input")
    (stage / "topol.top").write_text(COMPLEX_TOP)
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    (stage / "conf.gro").write_text(
        "complex\n    4\n"
        "    1ALA     CA    1   1.000   1.000   1.000\n"
        "    1ALA     CB    2   1.100   1.000   1.000\n"
        "    2JZ4     C1    3   1.500   1.000   1.000\n"
        "    2JZ4     C2    4   1.600   1.000   1.000\n"
        "   3.00000   3.00000   3.00000\n")
    # the same atoms as an earlier run leaves them: moving
    (stage / "moving.gro").write_text("".join(
        line + ("  0.1000  0.1000  0.1000" if line.startswith("    ") and "." in line else "")
        + "\n" for line in (stage / "conf.gro").read_text().splitlines()))
    rel = ws_ctx.workspace.relpath
    return {"topology": rel(stage / "topol.top"), "structure": rel(stage / "conf.gro")}


def _write(ws_ctx, system, **params):
    call = {"question": "Equilibrate the complex and run 1 ns of production at 300 K",
            "ceiling_core_h": 500.0,
            "system_files": [{"path": system["structure"], "kind": "structure"},
                             {"path": system["topology"], "kind": "topology"}],
            "stages": STAGES, "decisions_yours": LOCKS, **params}
    return REGISTRY.call("mandate_write", ws_ctx, call)


def _approved(ws_ctx, system, **params):
    from myrmidon.core import mandate as mandates

    written = _write(ws_ctx, system, **params)
    assert written.ok and written.status == "ready", written.summary
    ws = ws_ctx.workspace
    mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                             via="terminal")
    return written


def _run_input(ws_ctx, system, mdp_call: dict, name: str) -> tuple:
    """A stage prepared on the system: its call's outcome, and the run input it compiled."""
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {
        "structure": system["structure"], "topology": system["topology"], **mdp_call})
    assert prepared.ok, prepared.summary
    return prepared, prepared.files["tpr"]


# (the stage rendered, what else the call says, what the file holds, whether the job is
# refused at submission). A stage's file is compiled from the mandate, whatever input set
# the call also names; one that breaks what the researcher locked on that stage is refused.
MOVING = "01_input/moving.gro"  # complex_system's structure with velocities

RENDERS = [
    # production continues the moving box under Parrinello-Rahman; from rest it relaxes first
    ("production", {"structure": MOVING},
     {"nsteps": 500000, "dt": 0.002, "pcoupl": "Parrinello-Rahman", "continuation": "yes"},
     False),
    ("production", {}, {"pcoupl": "C-rescale", "gen-vel": "yes"}, False),
    ("production", {"overrides": {"nsteps": 125000}}, {"nsteps": 125000}, True),
    ("nvt", {}, {"define": "-DPOSRES -DPOSRES_LIG", "nsteps": 50000}, False),
    ("nvt", {"overrides": {"define": "-DPOSRES"}}, {"define": "-DPOSRES"}, True),
    ("npt", {"overrides": {"ref-t": 310}}, {"ref-t": "310 310"}, True),  # per group
    ("npt", {"overrides": {"ref_t": 310}}, {"ref-t": "310 310"}, True),  # any spelling
]


@pytest.mark.parametrize("stage,call,holds,refused", RENDERS)
def test_a_stage_compiles_from_the_mandate_and_is_held_to_its_locks(
        ws_ctx, complex_system, stage, call, holds, refused):
    _approved(ws_ctx, complex_system)
    rendered, tpr = _run_input(ws_ctx, complex_system, {"stage": stage, **call}, stage)
    for key, value in holds.items():
        assert rendered.values["mdp"][key] == value, rendered.values
    assert "ref_t" not in rendered.values["mdp"]
    assert ("MANDATE_LOCK_OVERRIDDEN" in {f.id for f in rendered.findings}) is refused
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "inputset_apply"][-1]
    assert f"stage:{stage}" in event.knowledge_refs
    if "structure" in call:
        return  # a run built from a structure outside the approved system is refused anyway

    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "preview": True})
    assert [w.id for w in blocking(obs)] == (["MANDATE_DECISION"] if refused else []), obs.summary


# (what the stage restrains, the define its file holds, how many atoms its run input
# restrains, whether rows were generated for it). The switches the manifest verified hold
# exactly what is asked; atoms none holds get rows of their own, in a topology derived beside
# the stage; the compile's own preprocessing is held to the request, atom by atom, and a lock
# naming the targets alone holds the stage's restraints as it states them.
RESTRAINED = [
    (["protein", "ligand"], "-DPOSRES -DPOSRES_LIG", 4, False),
    ([{"target": "ligand", "atoms": "all"}], "-DPOSRES_LIG", 2, False),
    ([{"target": "protein", "atoms": "backbone"}], "-DMYRMIDON_POSRES", 1, True),
    ([{"target": "protein", "atoms": "backbone", "k_kj_mol_nm2": 400}, "ligand"],
     "-DPOSRES_LIG -DMYRMIDON_POSRES", 3, True),
]


@pytest.mark.parametrize("restraints,define,held,generated", RESTRAINED)
def test_a_stage_holds_exactly_the_atoms_its_restraints_ask(ws_ctx, complex_system,
                                                            restraints, define, held, generated):
    stages = [STAGES[0], {**STAGES[1], "restraints": restraints}]
    targets = [r if isinstance(r, str) else r["target"] for r in restraints]
    _approved(ws_ctx, complex_system, stages=stages, decisions_yours=[
        {"said": "held as asked", "locks": {"nvt.restraints": targets}}])
    prepared, tpr = _run_input(ws_ctx, complex_system, {"stage": "nvt"}, "nvt")
    assert prepared.values["mdp"]["define"] == define
    record = json.loads(ws_ctx.workspace.resolve(tpr + ".myrmidon.json").read_text())
    assert (record["layout"], record["restraints"], record["restrained_atoms"]) == (
        "verified", "exact", held)
    made = {a.role for a in prepared.artifacts}  # a derived topology, made from the system's
    assert ({"topology", "itp"} <= made) is generated
    preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert [w.id for w in blocking(preview)] == [], preview.summary


QMMM_WRITE = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                              "coupling": {"scheme": "mimic"}},
              "stages": [{"name": "hot", "kind": "dynamics", "regime": "qmmm",
                          "ensemble": "NVT", "temperature_k": 300, "steps": 100,
                          "qm_region": {"components": ["ligand"], "charge": 0,
                                        "padding_nm": 0.4}}]}

# (what the call adds to an honest mandate, the code it is refused with, and how many of
# its checks say why — one unless stated). A mandate whose stages, references and locks do
# not bind together is never put to the researcher; nor is a compiled engine file, which
# is the harness's, never the model's.
UNWRITTEN = [
    ({"stages": [{**STAGES[0], "compiled": {"nsteps": 100}}, *STAGES[1:]]}, "INVALID_PARAMS"),
    ({"stages": [*STAGES[:3], {**STAGES[3], "restraints": ["water"]}]},
     "MANDATE_STAGE"),  # no water in this system
    ({"decisions_yours": [{"said": "half a nanosecond",
                           "locks": {"production.duration_ps": 500}}]}, "MANDATE_STAGE"),
    ({"decisions_yours": [{"said": "x", "locks": {"heat.duration_ps": 500}}]}, "MANDATE_STAGE"),
    ({"decisions_yours": [{"said": "x", "locks": {"nvt.production_ns": 1}}]}, "MANDATE_STAGE"),
    ({"stages": [*STAGES[:3], {**STAGES[3], "steps": 100}]}, "INVALID_PARAMS"),
    ({"stages": [*STAGES[:3], {**STAGES[3], "fit_mode": "charges"}]}, "INVALID_PARAMS"),
    # a stage runs on a parameter fit's topology or a system topology, not on another stage's
    ({"stages": [*STAGES[:3], {**STAGES[3], "parameters_from": "em"}]}, "MANDATE_STAGE"),
    # a lock that contradicts its stage is refused, whether or not anything compiled reads it
    ({"decisions_yours": [{"said": "the em as dynamics", "locks": {"em.kind": "dynamics"}}]},
     "MANDATE_STAGE", 2),  # it disagrees with the stage, and binds nothing compiled
    # residues the selection's component does not have, by either numbering, select nothing
    ({"selections": {"site": {"of": "protein", "residues": ["500-510"]}},
      "deliverables": [{"name": "RMSD", "property": "rmsd", "target": "site",
                        "over": "production"}]},
     "MANDATE_STAGE"),
    ({"selections": {"site": {"of": "protein", "residues": ["A:ALA167"],
                              "numbering": "deposit"}}}, "MANDATE_STAGE"),
    ({"stages": [{**s, "restraints": []} for s in STAGES], "decisions_yours": [],
      "deliverables": [{"name": "RMSD", "property": "rmsd", "target": "Protein_chain_B#1",
                        "over": "production"}]},
     "MANDATE_STAGE"),

    ({"deliverables": [{"name": "pocket RMSD", "property": "rmsd", "target": "pocket",
                        "over": "production"}]}, "MANDATE_STAGE"),
    ({"deliverables": [{"name": "RMSD", "property": "rmsd", "target": "ligand",
                        "over": "prod"}]}, "MANDATE_STAGE"),
    # a ramp needs a thermostat to carry it (GROMACS has none), and an earlier stage to
    # ramp from
    ({"stages": [STAGES[0], {**STAGES[1], "temperature_k": {"to_k": 300}},
                 *STAGES[2:]], "decisions_yours": []}, "MANDATE_STAGE"),
    ({**QMMM_WRITE, "decisions_yours": [], "stages": [
        {**QMMM_WRITE["stages"][0], "temperature_k": {"to_k": 300}},
        {**QMMM_WRITE["stages"][0], "name": "cool"}]}, "MANDATE_STAGE"),
    # a stage starts from an earlier stage, or itself to extend its run
    ({**QMMM_WRITE, "decisions_yours": [], "stages": [
        {**QMMM_WRITE["stages"][0], "starts_from": "cool"},
        {**QMMM_WRITE["stages"][0], "name": "cool"}]}, "MANDATE_STAGE"),
    ({"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                      "coupling": {"scheme": "mimic"}},
      "stages": [{"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NPT",
                  "temperature_k": 300, "pressure_bar": 1, "steps": 100,
                  "qm_region": {"components": ["ligand"], "charge": 0}}],
      "decisions_yours": []}, "MANDATE_STAGE"),
    # residues are words, a number or a range
    ({"selections": {"site": {"of": "protein", "residues": [[1, "x"]]}}}, "INVALID_PARAMS"),
]


@pytest.mark.parametrize("change,code,said", [(*row, 1)[:3] for row in UNWRITTEN])
def test_a_mandate_that_cannot_bind_is_not_written(ws_ctx, complex_system, change, code,
                                                   said):
    from myrmidon.core import mandate as mandates

    obs = _write(ws_ctx, complex_system, **change)
    assert (obs.ok, obs.error.code) == (False, code), obs.summary
    assert [f.id for f in obs.findings] == ([code] * said if code != "INVALID_PARAMS"
                                            else []), obs.summary
    assert mandates.read_mandate(ws_ctx.workspace) is None


# (what happens after the mandate is written, whether its approval holds, the pinned file
# it names as changed). The approval binds the manifest and the atoms each reference resolved
# to by their bytes, kept apart under system/; the discovery cache beside the topology is not
# what it binds, and producing it again from the same files is the same manifest.
PINNED = [
    ("cache rewritten", True, None),
    ("cache regenerated", True, None),
    ("manifest edited", False, "manifest"),
    ("selection edited", False, "ligand"),
    ("selection deleted", False, "ligand"),
]


@pytest.mark.parametrize("change,holds,moved", PINNED)
def test_an_approval_binds_the_atoms_its_references_resolved_to(ws_ctx, complex_system,
                                                                 change, holds, moved):
    from myrmidon.analysis.selection import SelectionFinding, mandate_selection
    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    first = _write(ws_ctx, complex_system)
    cache = ws.resolve(complex_system["topology"] + ".system.json")
    if change == "cache regenerated":
        cache.unlink()
        assert _write(ws_ctx, complex_system).digest == first.digest
    mandates.record_approval(ws, read_mandate(ws), approver="researcher", via="terminal")
    held = read_mandate(ws).system
    pinned = held.manifest.path if moved == "manifest" else (
        held.resolved[moved].path if moved else None)
    if change == "cache rewritten":
        cache.write_text("{}")
    elif change == "selection deleted":
        ws.resolve(pinned).unlink()
    elif pinned:
        ws.resolve(pinned).write_text(ws.resolve(pinned).read_text() + " ")
    assert (mandates.holding(ws) is not None) is holds
    assert mandates.pinned_changes(ws, read_mandate(ws)) == ([pinned] if pinned else [])
    found = mandate_selection(ws_ctx, read_mandate(ws), "ligand")
    assert isinstance(found, SelectionFinding) is (moved == "ligand")


def test_a_run_of_another_stage_stands_in_for_no_deliverable_and_no_stage(
        ws_ctx, complex_system):
    from myrmidon.core.mandate import deliverable_findings

    ws = ws_ctx.workspace
    _approved(ws_ctx, complex_system, deliverables=[
        {"name": "potential energy", "tool": "observable_measure", "over": "production",
         "params": {"terms": ["Potential"]}}])
    _run_input(ws_ctx, complex_system, {"stage": "em"}, "em")
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "em"})
    assert job.ok, job.summary
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    edr = next(a.path for a in done.artifacts if a.path.endswith(".edr"))

    said = deliverable_findings(ws, "observable_measure", {"edr": edr, "terms": ["Potential"]})
    assert [f.id for f in said] == ["DELIVERABLE_STAGE_MISMATCH"]
    report = REGISTRY.call("study_report", ws_ctx, {})
    # every locked stage that never ran is said; one nothing locks (em) is not
    assert {v.step for v in report.values if v.label == "never ran"} == {
        "stage:nvt", "stage:npt", "stage:production"}


def test_a_schema_1_file_reads_and_hashes_as_it_was_written():
    from myrmidon.core.mandate import Mandate

    written = {"schema": 1, "question": "q",
               "system": {"description": "", "files": [
                   {"path": "01_input/topol.top", "kind": "topology", "sha256": "a" * 64}]},
               "method": {"protocol": "", "stages": ["minimise", "NPT 200 ps"]},
               "decisions": {"yours": [{"said": "300 K", "target": "gromacs.npt",
                                        "keys": {"ref_t": 300}}], "proposed": []},
               "deliverables": [{"name": "density", "tool": "observable_measure", "over": "npt"}],
               "cost": {"estimate_core_h": 1.0, "ceiling_core_h": 10.0},
               "recovery": {"reruns": 1, "model_fixes": 2, "deadline_h": None},
               "status": "ready", "questions": [], "revision": 1, "reason": ""}
    mandate = Mandate.model_validate({**written, "digest": "d"})
    assert mandate.method.described == ["minimise", "NPT 200 ps"]
    assert mandate.body() == written


def _compiler(mandate, stage, engine, **facts):
    from myrmidon.knowledge.catalog import SystemFact
    from myrmidon.knowledge.stage import (
        MethodStore,
        TemplateStore,
        compile_stage,
        expected_keys,
        methods_for,
        templates_for,
    )

    templates = TemplateStore.builtin()
    methods = methods_for(mandate, MethodStore.builtin())
    facts = {k: SystemFact(key=k, value=v, rule="test") for k, v in facts.items()}
    view = mandate.method.stage(stage).model_dump(mode="json")
    (template,) = templates_for(view, templates, engine)
    compiled = compile_stage(mandate, stage, template, templates=templates, methods=methods,
                             facts=facts)
    expected, _ = expected_keys(mandate, stage, engine, templates=templates, methods=methods,
                                facts=facts)
    return compiled.values, {k: c for k, (c, _, _) in expected.items()}


QMMM = {"hamiltonian": {"mm": "amber", "qm": {"method": "blyp_mt"},
                        "coupling": {"scheme": "mimic"}}}


def _qmmm_stage(**over):
    return {"name": "prod", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT",
            "temperature_k": 300, "steps": 1000,
            "qm_region": {"components": ["solute"], "charge": 0}, **over}


# (the system — its components' kinds as its manifest reads them —, the stage, its locks,
# the engine, what it compiles to, what a file must hold
# there, a value a file may hold, a value it may not). A lock binds the keys whose value
# follows the locked field — a length binds the step too —, on a CPMD line its first number
# only, the thermostat's frequency after it the template's.
COMPILES = [
    ({"hamiltonian": {"mm": "amber"}}, {**STAGES[3]},
     {"production.duration_ps": 1000}, "gromacs",
     {"nsteps": 500000, "dt": 0.002}, ("dt", 0.002), "0.002", "0.004"),
    (QMMM, _qmmm_stage(), {"prod.temperature_k": {"min": 290, "max": 310}}, "cpmd",
     {"&CPMD/NOSE IONS": "300 4000", "&CPMD/MAXSTEP": 1000},
     ("&CPMD/NOSE IONS", {"min": [290, None], "max": [310, None]}), "300 2500", "320 4000"),
    (QMMM, _qmmm_stage(qm_region={"components": ["solute"], "charge": 0, "multiplicity": 2}),
     {"prod.qm_region": {"multiplicity": 2}}, "cpmd",
     {"&CPMD/LSD": True, "&SYSTEM/MULTIPLICITY": 2},
     ("&SYSTEM/MULTIPLICITY", 2), "2", "1"),
    ({"hamiltonian": {"mm": "charmm36"}, "kinds": "membrane solvent"},
     {**STAGES[3], "name": "production"}, {"production.pressure_bar": 1}, "gromacs",
     {"pcoupltype": "semiisotropic", "ref-p": "1 1", "compressibility": "4.5e-05 4.5e-05",
      "rcoulomb": 1.2, "vdw-modifier": "force-switch"}, ("ref-p", 1), "1 1", "1 2"),
]


@pytest.mark.parametrize("system,stage,locks,engine,compiles,expects,meets,breaks", COMPILES)
def test_a_stage_compiles_and_its_locks_bind_what_follows_them(
        system, stage, locks, engine, compiles, expects, meets, breaks):
    from myrmidon.core.lineage import satisfies
    from myrmidon.core.mandate import Mandate

    mandate = Mandate.model_validate({
        "question": "q", "system": {k: v for k, v in system.items() if k != "kinds"},
        "method": {"stages": [stage]},
        "decisions": {"yours": [{"said": "theirs", "locks": locks}]}})
    kinds = {"component_kinds": system["kinds"]} if "kinds" in system else {}
    values, expected = _compiler(mandate, stage["name"], engine, **kinds)
    for key, value in compiles.items():
        assert values[key] == value, values
    key, constraint = expects
    assert expected[key] == constraint, expected
    assert satisfies(meets, constraint) and not satisfies(breaks, constraint)


# (an every-stage lock, the key a file of no named stage is held on, (what it must hold,
# whose words, whether leaving it unset breaks it), a value that meets it, one that breaks
# it): a range binds every group's number and a file need not thermostat; a restraint list
# binds the switch that holds exactly those atoms, an empty one no switch at all
ANYWHERE = [
    ({"*.temperature_k": {"min": 290, "max": 310}}, "ref-t",
     ({"min": 290, "max": 310}, "theirs", False), "300 300", "320"),
    ({"*.restraints": ["protein"]}, "define", ("-DPOSRES", "theirs", True), None, None),
    ({"*.restraints": []}, "define", ("", "theirs", True), None, None),
]


@pytest.mark.parametrize("locks,key,holds,meets,breaks", ANYWHERE)
def test_a_run_of_no_named_stage_is_held_to_every_stages_locks_as_stated(
        locks, key, holds, meets, breaks):
    from myrmidon.core.lineage import satisfies
    from myrmidon.core.mandate import Mandate
    from myrmidon.knowledge.catalog import SystemFact
    from myrmidon.knowledge.stage import MethodStore, TemplateStore, expected_keys, methods_for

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
    assert unresolved == [] and expected[key] == holds, expected[key]
    assert meets is None or (satisfies(meets, holds[0]) and not satisfies(breaks, holds[0]))


def test_a_stage_file_edited_by_hand_is_still_held_to_its_stage(ws_ctx, complex_system):
    import re

    _approved(ws_ctx, complex_system)
    prepared, _ = _run_input(ws_ctx, complex_system, {"stage": "production"}, "production")
    path = prepared.files["mdp"]
    short = re.sub(r"(?m)^nsteps\s*=.*$", "nsteps = 125000",
                   ws_ctx.workspace.resolve(path).read_text())
    edited = REGISTRY.call("file_write", ws_ctx, {"path": path, "content": short})
    assert edited.ok, edited.summary
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "production", "preview": True})
    assert {w.id for w in blocking(obs)} == {"MANDATE_DECISION"}, obs.summary


DELIVERABLES = [
    {"name": "ligand pocket RMSD", "property": "rmsd", "target": "ligand", "atoms": "heavy",
     "align_to": {"subsystem": "protein", "atoms": "backbone"}, "over": "production",
     "statistics": ["mean", "max"]},
    {"name": "protein-ligand minimum distance", "property": "min_distance",
     "target": "ligand", "reference": "protein", "over": "production",
     "statistics": ["mean", "min"]},
]


def _two_chains():
    """A manifest of two protein chains and a ligand, and the atoms each side names."""
    from myrmidon.analysis.selection import resolve
    from myrmidon.core.manifest import Component, Manifest, TemplateAtom

    def atoms(resname, *names):
        return [TemplateAtom(name=n, resname=resname, resnr=1, charge=0.0) for n in names]

    templates = {"Protein_chain_A": atoms("ALA", "N", "CA", "C", "H"),
                 "Protein_chain_B": atoms("GLY", "N", "CA", "C", "O"),
                 "JZ4": atoms("JZ4", "C1", "C2", "H1")}
    comps = [Component(id=f"{m}#1", molecule=m, kind=k, index=1, start=start,
                       atoms_per_copy=len(templates[m]))
             for m, k, start in (("Protein_chain_A", "protein", 1),
                                 ("Protein_chain_B", "protein", 5), ("JZ4", "ligand", 9))]
    manifest = Manifest(n_atoms=11, templates=templates, components=comps).sealed()
    sides = {"receptor": resolve(manifest, "Protein_chain_A#1"),
             "peptide": resolve(manifest, "Protein_chain_B#1"),
             "ligand": resolve(manifest, "JZ4"), "pocket": resolve(manifest, "pocket")}
    return manifest, sides


BACKBONE = "name N CA C O P O5' C5' C3' O3'"
# (the deliverable, a parameter it compiles to — or None, a problem keeps it from being
# measured as stated). Each side is the atoms its reference resolved to, by their ordinals
# 0-based, held to one atom filter; a superposed ligand by its heavy atoms on the receptor's
# backbone from the stage's first frame; a filter a side has no atoms for, a reference that
# resolved to none, and a measurement the harness cannot make, are said.
OBSERVABLES = [
    ({"property": "min_distance", "target": "peptide", "reference": "receptor"},
     ("selection2", "index 0:3 and not name H*")),
    ({"property": "rmsd", "target": "peptide", "atoms": "backbone"},
     ("selection", f"index 4:7 and {BACKBONE}")),
    ({"property": "rmsd", "target": "ligand", "atoms": "backbone"}, None),
    ({"property": "rmsd", "target": "pocket"}, None),
    ({"property": "rmsd", "target": "ligand", "reference_frame": "minimised"},
     None),
    ({"property": "pair_distance", "target": "ligand"}, None),
    ({"property": "thermodynamics"}, ("terms", ["Temperature", "Pressure", "Density",
                                                "Potential"])),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy",
      "align_to": {"subsystem": "receptor", "atoms": "backbone"}},
     ("fit_selection", f"index 0:3 and {BACKBONE}")),
    # superposed on itself, a ligand's RMSD is its change of shape: measured, and noted
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy",
      "align_to": {"subsystem": "ligand", "atoms": "heavy"}},
     ("fit_selection", "index 8:10 and not name H*")),
    ({"property": "rmsd", "target": "ligand", "atoms": "heavy"}, ("reference_frame", 0)),
    ({"property": "min_distance", "target": "ligand", "reference": "receptor",
      "atoms": "heavy"}, ("selection", "index 8:10 and not name H*")),
]


@pytest.mark.parametrize("deliverable,compiles", OBSERVABLES)
def test_a_deliverable_compiles_to_its_measurement_or_says_why_it_cannot(deliverable,
                                                                         compiles):
    from myrmidon.core.mandate import Deliverable, Mandate
    from myrmidon.knowledge.observables import compile_deliverable

    manifest, sides = _two_chains()
    out = compile_deliverable(Mandate(question="q"), Deliverable(name="d", **deliverable),
                              sides, manifest)
    if compiles is None:
        assert len(out.problems) == 1, out.problems
    else:
        assert out.problems == [] and out.params[compiles[0]] == compiles[1], out
        assert bool(out.notes) is (deliverable.get("align_to", {}).get("subsystem")
                                   == deliverable.get("target") == "ligand")


def test_a_deliverable_is_measured_as_approved_over_its_stages_run(ws_ctx, complex_system,
                                                                     monkeypatch, tmp_path):
    """Named, a deliverable takes the mandate's selections and the trajectory its stage's
    collected run wrote, found in the ledger; the call reports the statistics asked for."""
    mda = pytest.importorskip("MDAnalysis")
    import numpy as np

    ws = ws_ctx.workspace
    _approved(ws_ctx, complex_system, deliverables=DELIVERABLES[1:])
    before = REGISTRY.call("observable_measure", ws_ctx, {
        "deliverable": DELIVERABLES[1]["name"], "structure": complex_system["structure"]})
    assert not before.ok  # no run of its stage is collected yet

    frames = tmp_path / "frames.xtc"
    u = mda.Universe(str(ws.root / complex_system["structure"]))
    with mda.Writer(str(frames), n_atoms=len(u.atoms)) as w:
        for i in range(5):  # the ligand moves away along x, 1 Å a frame
            pos = u.atoms.positions.copy()
            pos[2:, 0] += float(i)
            u.atoms.positions = pos
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)
    monkeypatch.setenv("MOCK_GMX_XTC", str(frames))  # the frames the run writes
    _run_input(ws_ctx, complex_system, {"stage": "production"}, "production")
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "production"})
    assert job.ok, job.summary
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    xtc = next(a.path for a in done.artifacts if a.path.endswith(".xtc"))

    obs = REGISTRY.call("observable_measure", ws_ctx, {
        "deliverable": DELIVERABLES[1]["name"], "structure": complex_system["structure"],
        "selection": "all"})
    assert obs.ok, obs.summary
    assert obs.selection == "index 2:3 and not name H*"  # the mandate's, not the call's
    assert "DELIVERABLE_MEASURED_AS_APPROVED" in {f.id for f in obs.findings}
    event = ws.ledger.get(obs.provenance_id)
    [quantity] = event.measured["quantities"]  # the ledger keeps what was read
    assert set(quantity["statistics"]) == {"mean", "min"}
    assert np.isclose(quantity["statistics"]["min"], 4.0, atol=1e-3)  # C2 to C1, frame 0
    assert event.mandate == read_mandate(ws).digest
    assert any(i.path == xtc for i in event.inputs)
    # the ledger records what was measured, not what the call left unset
    assert event.params["selection"] == "index 2:3 and not name H*"
    assert event.params["trajectory"] == xtc
    # each side by the atoms the mandate pinned for it, in the manifest it pins
    held = read_mandate(ws).system
    assert event.measured["selections"]["ligand"] == {
        "sha256": held.resolved["ligand"].sha256, "manifest": held.manifest.digest}

    # bytes changed since the run wrote them are not that run's
    (ws.root / xtc).write_bytes((ws.root / xtc).read_bytes() + b"\0")
    stale = REGISTRY.call("observable_measure", ws_ctx, {
        "deliverable": DELIVERABLES[1]["name"], "structure": complex_system["structure"]})
    assert not stale.ok
    (ws.root / xtc).write_bytes(frames.read_bytes())
    report = REGISTRY.call("study_report", ws_ctx, {})
    measured = {v.label: v for v in report.values
                if v.step == f"deliverable:{DELIVERABLES[1]['name']}"}
    assert set(measured) == {"mean", "min"} and np.isclose(measured["min"].value, 4.0, atol=1e-3)
    assert measured["min"].event == obs.provenance_id
    stated = json.loads((ws.root / "report.json").read_text())["deliverables"][
        DELIVERABLES[1]["name"]]
    assert (stated["of"]["protein"], stated["manifest"]) == (
        held.resolved["protein"].sha256, held.manifest.digest)


# (the stage run, the paces this machine measured, the ranks the call books, the walltime
# booked on one exclusive 48-core node). A minimisation books the template's walltime;
# dynamics its length at the measured pace scaled to the system, else at the plausible pace,
# with a margin, in the scheduler's 5-min steps. Ranks left unset fill the node.
PACE = {"engine": "gromacs", "atoms": 4, "cores": 48, "ns_per_day": 10.0}
SIZINGS = [
    ("em", [], 48, 5),
    ("nvt", [], 48, 10),  # unmeasured: the plausible pace is a floor, a margin books
    ("nvt", [PACE], 48, 25),
    ("nvt", [{**PACE, "atoms": 8}], 48, 15),  # a pace measured on twice the atoms
    ("nvt", [PACE], None, 25),
]


@pytest.mark.parametrize("stage,paces,ntasks,minutes", SIZINGS)
def test_a_run_books_the_walltime_its_length_needs_at_the_measured_pace(
        ws_ctx, complex_system, stage, paces, ntasks, minutes):
    from myrmidon.execution.pace import record_pace
    from myrmidon.knowledge.stage import Pace

    compute = ws_ctx.config.compute
    compute.cores_per_node, compute.node_exclusive = 48, True
    for pace in paces:
        record_pace(ws_ctx.config.studies_root, Pace(**pace, where="measured"))
    _approved(ws_ctx, complex_system)
    _run_input(ws_ctx, complex_system, {"stage": stage}, stage)
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "preview": True})
    assert (obs.ok, obs.walltime_min) == (True, minutes), obs.summary


def test_a_coupled_stage_is_priced_from_the_seconds_a_qmmm_step_took_here():
    from pathlib import Path

    from myrmidon.config import ComputeDefaults
    from myrmidon.core.mandate import Mandate
    from myrmidon.engines.mimic.diagnostics import seconds_per_step
    from myrmidon.knowledge.stage import (
        MethodStore,
        Pace,
        TemplateStore,
        booked_minutes,
        methods_for,
        price_stage,
        qm_walltime,
    )

    log = Path(__file__).parents[1] / "fixtures" / "cpmd" / "nose_steps.out"
    seconds = seconds_per_step(log.read_text())  # the real step lines: 15.27 s and 14.46 s
    mandate = Mandate.model_validate({"question": "q", "system": QMMM,
                                      "method": {"stages": [_qmmm_stage(steps=1000)]}})
    priced = [price_stage(mandate, mandate.method.stages[0], templates=TemplateStore.builtin(),
                          methods=methods_for(mandate, MethodStore.builtin()), atoms=None,
                          paces=paces, qm_atoms=10, compute=ComputeDefaults(cores_per_node=48,
                                                                            node_exclusive=True))
              for paces in ([], [Pace(engine="cpmd", atoms=10, cores=48, s_per_step=seconds,
                                      cutoff_ry=70.0)],
                            [Pace(engine="cpmd", atoms=3, cores=48, s_per_step=0.05)],
                            [Pace(engine="cpmd", atoms=10, cores=12, s_per_step=seconds,
                                  cutoff_ry=70.0)])]
    # unmeasured, the machine's reference step of this region, 3.2 s on 5 cores, scaled to the
    # node's 48; measured, 1000 steps × 15.27 s × 1.5; another region's pace prices nothing; a
    # pace on 12 cores scales to 48 by the catalog's exponent, half the seconds, and books the
    # same; all in the scheduler's 5-min steps
    assert [p.measured for p in priced] == [False, True, False, True]
    assert [p.walltime_min for p in priced] == [30, 385, 30, 195]
    booked, _ = qm_walltime(steps=1000, qm_atoms=10, cutoff_ry=70.0, cores=48, paces=[
        Pace(engine="cpmd", atoms=10, cores=12, s_per_step=seconds, cutoff_ry=70.0)])
    assert booked_minutes(booked) == 195


@pytest.mark.parametrize("home", ["study", "earlier study"])
def test_a_file_the_topology_includes_is_the_system_and_an_input(ws_ctx, complex_system, home):
    """A molecule's .itp the topology includes is in the mandate's system files and among
    the inputs of each call that reads the topology: editing it lapses the approval. A system
    adopted from an earlier study of the project, named <study>/<path>, records where it came
    from and runs as the study's own does."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.workspace import Workspace

    ws = ws_ctx.workspace
    top = ws.root / complex_system["topology"]
    if home == "earlier study":
        earlier = Workspace.create(ws.root.parent / "equil", "equil", origin=ws.origin)
        shutil.move(top.parent, earlier.root / top.parent.name)
        complex_system = {kind: f"equil/{path}" for kind, path in complex_system.items()}
        top = earlier.root / top.relative_to(ws.root)
    text = top.read_text()
    head, ligand = text.split("[ moleculetype ]\nJZ4")
    ligand, rest = ligand.split("[ system ]")
    (top.parent / "jz4.itp").write_text("[ moleculetype ]\nJZ4" + ligand)
    top.write_text(head + '#include "jz4.itp"\n\n[ system ]' + rest)
    itp = ws.relpath(top.parent / "jz4.itp")

    written = _approved(ws_ctx, complex_system)
    held = mandates.holding(ws)
    assert {f.path: f.kind for f in held.system.files}[itp] == "itp"
    assert {f.kind: f.source for f in held.system.files if f.kind != "itp"} == (
        complex_system if home == "earlier study" else {"structure": "", "topology": ""})
    _run_input(ws_ctx, complex_system, {"stage": "nvt"}, "nvt")
    prepared = [e for e in ws.ledger.events() if e.tool == "stage_prepare"][-1]
    assert {i.path: i.role for i in prepared.inputs}[itp] == "topology.include"
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert obs.ok, obs.summary

    (top.parent / "jz4.itp").write_text((top.parent / "jz4.itp").read_text() + "\n")
    assert mandates.holding(ws) is None
    assert "jz4.itp" in mandates.why_not_holding(ws) and written.ok



# (where a component system_build places comes from, whether the built system descends
# from the deposit): each file of a listed component is read as its kind, so a molecule file
# no recorded call made from the deposit is outside the system, as a structure would be
DESCENTS = [("parametrised", True), ("brought from elsewhere", False)]


@pytest.mark.parametrize("itp,descends", DESCENTS)
def test_a_built_system_descends_from_the_deposit_through_each_component(ws_ctx, itp,
                                                                         descends):
    from tests.conftest import NVT_STAGE, approved_study
    from tests.unit.test_gromacs_tools import LIGAND_FIXTURES

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import lineage

    ws = ws_ctx.workspace
    deposit = ws.stage("fetch") / "3htb.pdb"
    deposit.write_text((LIGAND_FIXTURES / "3htb_excerpt.pdb").read_text())
    sel = REGISTRY.call("structure_select", ws_ctx, {"structure": ws.relpath(deposit),
                                                     "chains": ["A"], "ligand": "JZ4"})
    par = REGISTRY.call("ligand_parametrize", ws_ctx, {
        "structure": sel.artifacts[1].path, "net_charge": 0, "hydrogens": "add_by_valence",
        "atom_types": "gaff2", "charge_method": "bcc"})
    made = {a.role: a.path for a in par.artifacts}
    if itp == "brought from elsewhere":
        brought = ws.stage("input") / "jz4.itp"
        brought.write_text("; written by hand\n" + ws.resolve(made["itp"]).read_text())
        made["itp"] = ws.relpath(brought)
    built = REGISTRY.call("system_build", ws_ctx, {
        "structure": sel.artifacts[0].path, "forcefield": "amber99sb-ildn", "water": "tip3p",
        "box_type": "cubic", "distance_nm": 1.0, "ligands": [{
            "structure": made["structure"], "itp": made["itp"],
            "restraints": made["position_restraints"]}]})
    assert built.ok, built.summary
    gro = ws.resolve(built.structure)
    found = lineage(ws).fits(built.structure, sha256_file(gro), "structure",
                             {sha256_file(deposit)})
    assert found.ok is descends
    assert descends or found.chain[-1] == (made["itp"], "itp")
    if descends:  # and a mandate over the built system runs on it
        approved_study(ws_ctx, built.structure, built.topology, [NVT_STAGE])
        assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
        preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
        assert preview.ok, preview.summary


# (what the call writes, what the written mandate holds): priced on this machine; every
# reference pinned and the force field's method read from the topology when left unstated;
# a Hamiltonian in one word, a residue range however spelled, a lock of nothing on a list
# field, a property by its tool's name — each read as meant
#: a coupled stage with no length nothing can price
QM_STAGE = {"name": "qmmm", "kind": "minimize", "regime": "qmmm",
            "qm_region": {"components": ["ligand"], "charge": 0}}

WRITTEN = [
    ({}, lambda m, o: m.cost.estimate_core_h > 0 and not o.findings),
    # a lock that binds no compiled key is dropped, its words kept, and said: on a field of
    # the mandate outside the stages, on one nothing compiled reads, on a mapping's item
    *(({**over, "decisions_yours": [{"said": "as stated", "locks": locks}]},
       lambda m, o, kept=kept: m.decisions.yours[0].locks == kept
       and "MANDATE_NOTE" in [f.id for f in o.findings])
      for over, locks, kept in (
          ({}, {"ceiling_core_h": 500}, {}),
          ({}, {"em.kind": "minimize"}, {}),
          (QMMM_WRITE, {"hot.qm_region.padding_nm": 0.4}, {}),
          (QMMM_WRITE, {"*.qm_region": {"components": ["ligand"], "charge": 0}},
           {"*.qm_region": {"charge": 0}}))),
    # a topology a stage runs on, by the path its system file is held at
    ({"stages": [*STAGES[:3], {**STAGES[3], "parameters_from": "01_input/./topol.top"}]},
     lambda m, o: m.method.stages[3].parameters_from == "01_input/topol.top"),
    # the estimate names what it leaves out
    ({"stages": [*STAGES, QM_STAGE]},
     lambda m, o: m.cost.unpriced == ["qmmm"] and m.cost.estimate_core_h > 0),
    # every reference pinned, the atoms it holds beside it; the force field read
    ({}, lambda m, o: o.facts and m.system.manifest.digest == o.manifest["digest"] and (
        {k: p.atoms for k, p in m.system.resolved.items()}, m.system.hamiltonian.mm,
        [r.atoms for r in m.method.stages[1].restraints]) == (
            {"protein": 2, "ligand": 2}, "amber", ["heavy", "heavy"])),
    # the system's manifest beside it: its components, and what each restraint switch holds
    ({}, lambda m, o: (
        [c["id"] for c in o.manifest["components"]], o.manifest["groups"]["ligand"],
        o.manifest["coverage"]["gromacs:define:POSRES_LIG"]["atoms"],
        o.manifest["correspondence"]["structure"]) == (
            ["Protein_chain_A#1", "JZ4#1"], ["JZ4#1"], {"JZ4": 2}, "verified")),
    # a selection's residues however spelled: a number, a range, as the structure numbers
    *(({"selections": {"site": {"of": "protein", "residues": given}}},
       lambda m, o: m.system.resolved["site"].atoms == 2) for given in (["1"], ["1-163"])),
    *(({"hamiltonian": given}, lambda m, o: m.system.hamiltonian.mm == "amber")
      for given in ("mm", " MM ", "amber", {"mm": "amber"}, {"mm": "amber99sb-ildn"})),
    ({"decisions_yours": [*LOCKS, {"said": "unrestrained production",
                                   "locks": {"production.restraints": None}}]},
     lambda m, o: m.decisions.yours[-1].locks == {"production.restraints": []}),
    ({"deliverables": [{"name": "contact", "property": "mindist", "target": "ligand",
                        "reference": "protein", "over": "production"}]},
     lambda m, o: m.deliverables[0].property == "min_distance"),
]


@pytest.mark.parametrize("change,holds", WRITTEN)
def test_a_mandate_spelled_otherwise_is_written_as_meant(ws_ctx, complex_system, change,
                                                         holds):
    from myrmidon.core.mandate import read_mandate

    written = _write(ws_ctx, complex_system, **change)
    assert written.ok, written.summary
    assert holds(read_mandate(ws_ctx.workspace), written)


# (what the mandate names the MM Hamiltonian, the force field the topology includes, the
# method that computes it — or None, said as missing). A name must agree with the
# topology; one that resolves to nothing falls back to it; the longest prefix wins.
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
    import shutil

    from myrmidon.core.mandate import Mandate
    from myrmidon.knowledge.stage import MethodStore, methods_for

    site = tmp_path / "methods"
    site.mkdir()
    shutil.copy(MethodStore.builtin_dir() / "amber.yaml", site / "amber14sb.yaml")
    text = (site / "amber14sb.yaml").read_text()
    (site / "amber14sb.yaml").write_text(text.replace("id: amber", "id: amber14sb").replace(
        "forcefields: [amber]", "forcefields: [amber14sb]"))
    store = MethodStore(site_path=site)
    mandate = Mandate.model_validate({"question": "q",
                                      "system": {"hamiltonian": {"mm": named}}})
    methods = methods_for(mandate, store, included or None)
    assert (methods.specs["mm"].id if "mm" in methods.specs else None) == resolved
    assert bool(methods.missing) is (resolved is None)


# (the stage's temperature, the ramp a render tells the engine): a ramp starts where its
# stage-before ended and reaches the target its template's hold (5000 a.u.) before the end
# of 1500 steps of 10 a.u.; a stated start or rate stands
RAMPS = [({"to_k": 300}, (3.4, 300, 0.02966)),
         ({"to_k": 300, "rate_k_per_au": 0.05}, (3.4, 300, 0.05)),
         ({"to_k": 300, "start_k": 10}, (10, 300, 0.029)),
         (300, None)]


@pytest.mark.parametrize("temperature,ramp", RAMPS)
def test_a_ramp_starts_where_the_stage_before_ended(temperature, ramp):
    from myrmidon.core.mandate import Ramp, Stage
    from myrmidon.knowledge.stage import PS_PER, ramp_started

    stage = Stage.model_validate(_qmmm_stage(name="heat", temperature_k=temperature,
                                             steps=1500))
    out = ramp_started(stage, 3.4, 10 * PS_PER["au"], hold_au=5000).temperature_k
    assert ((out.start_k, out.to_k, out.rate_k_per_au) if isinstance(out, Ramp)
            else None) == ramp






def test_a_coupled_stage_is_prepared_in_one_call_from_the_mandate_alone(ws_ctx):
    """Each stage of a coupled study gets a complete run input and its compiled MM half, the
    selection's files are the mandate's system, and the charge and spin are the stage's."""
    from myrmidon.engines.mimic.cpmd_input import keyword_value, parse_cpmd

    held = coupled_study(ws_ctx, [
        {"name": "anneal", "kind": "minimize", "regime": "qmmm", "steps": 300,
         "temperature_k": 300, "qm_region": REGION},
        {"name": "nve_check", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 1000, "starts_from": "anneal", "qm_region": REGION},
        {"name": "heat", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT", "steps": 1500,
         "starts_from": "anneal", "temperature_k": {"to_k": 300, "start_k": 3.4},
         "qm_region": REGION},
        {"name": "production", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT",
         "steps": 5000, "temperature_k": 300, "qm_region": REGION}])
    assert {f.kind for f in held.system.files} >= {"cpmd_input", "index", "qm_selection"}
    assert held.method.starts_from("heat").name == "anneal"
    assert held.method.starts_from("production").name == "heat"
    ws = ws_ctx.workspace
    for name in ("anneal", "nve_check", "heat", "production"):
        obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert obs.ok, obs.summary
        assert {"cpmd_input", "mdp", "tpr"} <= set(obs.files)
        sections = parse_cpmd(ws.resolve(obs.files["cpmd_input"]).read_text())
        assert any(line.startswith("*C_MT") for line in sections["ATOMS"])
        assert keyword_value(sections, "&MIMIC/BOX") is not None
        assert keyword_value(sections, "&SYSTEM/CHARGE") == "0"
        sidecar = json.loads(ws.resolve(obs.files["cpmd_input"] + ".myrmidon.json").read_text())
        assert (sidecar["charge"], sidecar["multiplicity"]) == (0, 1)
        assert sidecar["stage"] == name
    tools = {ev.tool for ev in ws.ledger.events()}
    assert {"stage_prepare", "qm_region"} <= tools
    from myrmidon.engines.file_origin import edit_findings

    assert not edit_findings(ws_ctx, obs.files["cpmd_input"])


def test_a_stage_after_a_classical_run_starts_with_a_fresh_wavefunction(ws_ctx):
    """A coupled stage continues a run's restart, unless the run it starts from left none."""
    from myrmidon.core.lineage import stage_run as collected
    from myrmidon.engines.mimic.cpmd_input import keyword_value, parse_cpmd

    coupled_study(ws_ctx, [
        {"name": "em", "kind": "minimize", "steps": 100},
        {"name": "first", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE",
         "steps": 10, "qm_region": REGION}])
    restart = "&CPMD/RESTART COORDINATES VELOCITIES WAVEFUNCTION"
    ws = ws_ctx.workspace
    assert collected(ws, "em") is None
    before = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert before.ok, before.summary
    sections = parse_cpmd(ws.resolve(before.files["cpmd_input"]).read_text())
    assert keyword_value(sections, restart) == "True"  # what the run before leaves is not known
    em = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "em"})
    assert em.ok, em.summary
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "em", "walltime_min": 5})
    assert run.ok, run.summary
    assert REGISTRY.call("job_status", ws_ctx, {"job_id": run.job_id,
                                                "wait_seconds": 15}).ok
    left = next(a.path for a in collected(ws, "em")[0] if a.role == "structure")
    selected = REGISTRY.call("qm_region", ws_ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": left,
        "selections": ["add resname is ACT"], "padding_nm": 0.4})
    assert selected.ok, selected.summary
    after = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert after.ok, after.summary
    sections = parse_cpmd(ws.resolve(after.files["cpmd_input"]).read_text())
    assert keyword_value(sections, restart) is None


def test_a_fit_stage_is_compiled_to_its_input_over_the_collected_dataset(ws_ctx):
    """A parameter_fit stage compiles to fminput.dat in one call: its charge is the stage's QM
    region's, its stride every frame of the dataset a collection registered."""
    from pydantic import BaseModel

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observation import Observation
    from myrmidon.core.tool import ToolRegistry, tool
    from myrmidon.engines.mimic.fm import parse_fminput

    coupled_study(ws_ctx, [
        {"name": "reference", "kind": "single_point", "regime": "qmmm", "qm_region": REGION},
        {"name": "fit", "kind": "parameter_fit", "qm_region": {**REGION, "charge": -1}}],
        decisions_yours=[{"said": "the anion", "locks": {"fit.qm_region.charge": -1}}])
    ws = ws_ctx.workspace
    no_data = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit"})
    assert not no_data.ok and "stride" in no_data.error.message
    given = REGISTRY.call("stage_prepare", ws_ctx, {
        "stage": "fit", "overrides": {"stride": "[0,10,1]"}})
    assert given.ok, given.summary
    assert parse_fminput(ws.resolve(given.files["fm_input"]))["stride"] == "[0,10,1]"
    # the mock's h5info counts 12 configurations; what is read is said with what it read
    stage = ws.stage("fm")
    (stage / "reference.h5").write_bytes(b"h5")
    registry = ToolRegistry()

    class _Nothing(BaseModel):
        pass

    @tool("collected_here", description="d", registry=registry)
    def collected_here(ctx, params: _Nothing) -> Observation:
        return Observation(ok=True, summary="a dataset", artifacts=[
            ArtifactRef.from_path(stage / "reference.h5", "fm_dataset", root=ws.root)])

    registry.call("collected_here", ws_ctx, {})
    fit = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit"})
    assert fit.ok, fit.summary
    assert fit.files["fm_input"].endswith("fminput.dat")
    written = parse_fminput(ws.resolve(fit.files["fm_input"]))
    assert (written["stride"], written["qm_total_charge"]) == ("[0,12,1]", "-1")
    assert "FM_FEW_SNAPSHOTS" in {f.id for f in fit.findings}
    sidecar = json.loads(ws.resolve(fit.files["fm_input"] + ".myrmidon.json").read_text())
    assert sidecar["stage"] == "fit"
    assert sidecar["origin"]["stride"] == "system:reference_dataset"


def _run_stage(ws_ctx, name, **call):
    """A stage's run through the one run tool, waited for and collected."""
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": name, **call})
    assert obs.ok, obs.summary
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 20})
    return obs, collected


def test_every_shape_of_stage_runs_through_one_tool(ws_ctx):
    """A classical run, a coupled one, a rerun over frames, a batch minimising frames and a fit
    each go through stage_run: its inputs and starting state come from the ledger, the gate
    holds them to the mandate, and the collection is found again as that stage's run."""
    from myrmidon.core.lineage import stage_run as collected_run

    held = coupled_study(ws_ctx, [
        {"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "cool", "kind": "minimize", "regime": "qmmm", "steps": 10, "temperature_k": 300,
         "qm_region": REGION},
        {"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
         "qm_region": REGION},
        {"name": "again", "kind": "single_point", "starts_from": "md"},
        {"name": "frames", "kind": "minimize", "starts_from": "md", "steps": 10,
         "scan": {"parameter": "frames", "values": [0]}},
        {"name": "fit", "kind": "parameter_fit", "qm_region": REGION}])
    ws = ws_ctx.workspace
    unprepared = REGISTRY.call("stage_run", ws_ctx, {"stage": "md"})
    assert not unprepared.ok and unprepared.error.code == "STAGE_NOT_PREPARED"
    assert not REGISTRY.call("stage_run", ws_ctx, {"stage": "nothing"}).ok

    # a classical run: the mandate holds it, and a measurement finds it as the stage's run
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"}).ok
    md, done = _run_stage(ws_ctx, "md")
    assert done.ok, done.summary
    assert md.command[1] == "mdrun"
    assert (collected_run(ws, "md")[2], "trajectory" in {a.role for a in done.artifacts}) == (
        1, True)
    event = next(e for e in ws.ledger.events() if e.tool == "stage_run" and e.ok)
    assert {i.role for i in event.inputs} >= {"inputs.tpr", "inputs.mdp"}
    assert event.params["layout"]["ntasks"] >= 1 and event.params["layout"]["why"]

    # a coupled run takes the restart of the stage it starts from without being told
    # a coupled stage after a classical one starts from what it left, and the QM region must
    # have been selected on those coordinates
    system = {"structure": next(f.path for f in held.system.files if f.kind == "structure")}
    apart = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "cool"})
    assert apart.error.code == "QM_REGION_ON_OTHER_COORDINATES", apart.summary
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "cool", **system}).ok
    cool, done = _run_stage(ws_ctx, "cool")
    assert done.ok, done.summary
    assert cool.command[0].endswith("cpmd.x")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "hot", **system}).ok
    hot, done = _run_stage(ws_ctx, "hot")
    assert done.ok, done.summary
    held = next(e for e in reversed(list(ws.ledger.events())) if e.tool == "stage_run" and e.ok)
    assert "inputs.restart" in {i.role for i in held.inputs}

    # a rerun of existing frames, and a batch minimising them: a job shape each
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "again"}).ok
    import MDAnalysis as mda

    left = next(a.path for a in collected_run(ws, "md")[0] if a.role == "structure")
    structure = str(ws.resolve(left))
    frames_file = ws.stage("frames_in") / "frames.trr"
    system = mda.Universe(structure)
    with mda.Writer(str(frames_file), n_atoms=system.atoms.n_atoms) as writer:
        writer.write(system.atoms)
    again, done = _run_stage(ws_ctx, "again", inputs={"trajectory": ws.relpath(frames_file)})
    assert "-rerun" in again.command
    assert collected_run(ws, "again") is not None, (done.summary, done.log_tail)
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames"}).ok
    frames = REGISTRY.call("stage_run", ws_ctx, {"stage": "frames"})
    assert frames.ok, frames.summary
    assert frames.command[1:3] == ["-m", "myrmidon.engines.gromacs.batch"]

    # a fit: nothing runs before its dataset is collected
    assert REGISTRY.call("stage_prepare", ws_ctx, {
        "stage": "fit", "overrides": {"stride": "[0,10,1]"}}).ok
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "fit"})
    assert not refused.ok and refused.error.code == "STAGE_NOT_PREPARED"


def test_a_stage_run_is_held_to_the_mandate_like_any_booking(ws_ctx):
    """stage_run names only a stage, and the gate still reads the files it runs on: an edited
    system file lapses the approval, a lock broken in its input refuses it."""
    held = coupled_study(ws_ctx, [
        {"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 100}])
    ws = ws_ctx.workspace
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"})
    assert prepared.ok, prepared.summary
    preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "preview": True})
    assert preview.ok, preview.summary
    assert "mandate" in " ".join(f.id.lower() for f in preview.findings)
    # a run input built from a structure outside the system is not this mandate's
    other = ws.stage("elsewhere") / "other.gro"
    other.write_text(ws.resolve(prepared.files["tpr"]).parent.joinpath("mdout.mdp").read_text())
    foreign = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "inputs": {
        "structure": ws.relpath(other)}})
    assert not foreign.ok and foreign.error.code == "MANDATE_SYSTEM", foreign.summary
    assert held.digest


def test_every_deliverable_is_measured_through_one_tool_on_either_regime(ws_ctx):
    """A property of a classical stage and of a coupled one is one call, named by deliverable:
    which extractor reads what is the harness's, and a property a stage's run cannot state is
    said, never routed elsewhere."""
    from myrmidon.core import mandate as mandates

    deliverable = [
        {"name": "T md", "property": "thermodynamics", "over": "md"},
        {"name": "drift md", "property": "energy_drift", "over": "md"},
        {"name": "dipole md", "property": "dipole", "over": "md"},
        {"name": "T hot", "property": "thermodynamics", "over": "hot"},
        {"name": "drift hot", "property": "energy_drift", "over": "hot"},
        {"name": "dipole prod", "property": "dipole", "over": "prod"},
    ]
    held = coupled_study(ws_ctx, [
        {"name": "md", "kind": "dynamics", "ensemble": "NVT", "temperature_k": 300,
         "steps": 100, "sampling_ps": 0.05},
        {"name": "hot", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
         "qm_region": REGION},
        {"name": "prod", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT", "steps": 10,
         "temperature_k": 300, "qm_region": REGION}], deliverables=deliverable)
    assert [d.tool for d in mandates.read_mandate(ws_ctx.workspace).deliverables] == [""] * 6
    assert held.deliverables
    # nothing has run: measured as approved or not at all
    early = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "T md"})
    assert not early.ok and "no run" in early.summary
    system = next(f.path for f in held.system.files if f.kind == "structure")
    for stage in ("md", "hot", "prod"):
        assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage, "structure": system}).ok
        assert _run_stage(ws_ctx, stage)[1].ok
    measured = {d["name"]: REGISTRY.call("observable_measure", ws_ctx, {"deliverable": d["name"]})
                for d in deliverable}
    # the mock's classical run writes no QM log: its dipole is refused for what it is
    assert {name for name, obs in measured.items() if not obs.ok} == {"dipole md"}, {
        name: obs.summary[:150] for name, obs in measured.items() if not obs.ok}
    assert "QM log" in measured["dipole md"].summary
    events = [e for e in ws_ctx.workspace.ledger.events()
              if e.tool == "observable_measure" and e.ok]
    assert {e.params["deliverable"] for e in events} == set(measured) - {"dipole md"}
    assert all(e.params["property"] for e in events)
    # a stage and a property, without a mandate's deliverable
    by_stage = REGISTRY.call("observable_measure", ws_ctx, {"stage": "prod", "property": "dipole"})
    assert by_stage.ok, by_stage.summary
    diagnosed = {stage: REGISTRY.call("run_diagnose", ws_ctx, {"stage": stage})
                 for stage in ("md", "hot")}
    assert diagnosed["md"].finished_normally is True, diagnosed["md"].summary
    assert diagnosed["hot"].finished_normally is True, diagnosed["hot"].summary


def test_a_coupled_stage_writes_both_engines_at_one_stride(ws_ctx):
    """A coupled stage that states no sampling takes its kind's stride from the method, and a
    stated one is its own; both engines' output keys read that one number."""
    from myrmidon.knowledge.stage import MethodStore, TemplateStore, compile_stage, methods_for

    templates = TemplateStore.builtin()
    mandate = Mandate.model_validate({"question": "q", "system": QMMM, "method": {"stages": [
        _qmmm_stage(name="cool", kind="minimize", ensemble=None),
        _qmmm_stage(name="stated", sampling_ps=0.0483776865),
        {"name": "single", "kind": "single_point", "regime": "qmmm",
         "qm_region": {"components": ["solute"], "charge": 0}},
        _qmmm_stage()]}})
    methods = methods_for(mandate, MethodStore.builtin())
    wanted = {"cool": 10, "stated": 200, "single": 1, "prod": 100}
    for stage in mandate.method.stages:
        view = stage.model_dump(mode="json")
        by_engine = {}
        for template in templates_for(view, templates):
            by_engine[template.engine] = compile_stage(
                mandate, stage, template, templates=templates, methods=methods).values
        # a coupled stage is told to its two engines, and to no classical rerun's input
        assert len(by_engine) == len(templates_for(view, templates)) == 2
        stride = wanted[stage.name]
        cpmd = by_engine["cpmd"]
        assert cpmd.get("&CPMD/FORCE_MATCHING", cpmd.get("&CPMD/TRAJECTORY SAMPLE")) == stride
        assert by_engine["gromacs"]["nstxout"] == stride
        assert by_engine["gromacs"]["nstenergy"] == stride


def test_a_snapshot_of_a_coupled_run_is_one_step_cut_from_both_engines(ws_ctx):
    """The frame nearest a target in the settled part, written as GEOMETRY for CPMD and .gro for
    GROMACS from a step both stored, and the run's own numbering of it respected."""
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile

    from myrmidon.core.lineage import stage_run as collected_run
    from myrmidon.engines.mimic.trajectory import frame_rows, trajectory_steps

    cpmd = Path(__file__).parents[1] / "fixtures" / "cpmd"
    coupled_study(ws_ctx, [{"name": "hot", "kind": "dynamics", "regime": "qmmm",
                             "ensemble": "NVE", "steps": 20, "qm_region": REGION}])
    ws = ws_ctx.workspace
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "hot"}).ok
    assert _run_stage(ws_ctx, "hot")[1].ok
    wrote = collected_run(ws, "hot")[0]
    roles = {a.role: ws.resolve(a.path) for a in wrote}
    roles["trajectory"] = next(ws.resolve(a.path) for a in wrote if a.path.endswith(".trr"))
    roles["qm_trajectory"].write_text((cpmd / "acetone_coupled.TRAJECTORY_4atoms").read_text())
    roles["energies"].write_text((cpmd / "acetone_coupled.ENERGIES").read_text())
    positions = np.arange(12.0).reshape(4, 3)
    with TRRFile(str(roles["trajectory"]), "w") as fh:
        for step in (0, 10):
            fh.write(positions + step, positions, positions, np.eye(3) * 3.0, step, 0.01 * step,
                     0.0, 4)
    atoms = "".join(f"    1ACT     C{i}{i:5d}   0.100   0.100   0.100\n" for i in range(1, 5))
    gro = ws.stage("input") / "four.gro"
    gro.write_text(f"four atoms\n    4\n{atoms}   3.00000   3.00000   3.00000\n")
    assert trajectory_steps(roles["qm_trajectory"]) == [1, 11]
    # steps 1 and 11 are at 0.111 and a higher temperature in the fixture: nearest 0 is step 1
    obs = REGISTRY.call("snapshot_select", ws_ctx, {
        "stage": "hot", "structure": ws.relpath(gro), "target_temperature_k": 0.0})
    assert obs.ok, obs.summary
    (frame,) = obs.frames
    assert frame["step"] == 1
    written = [[float(v) for v in line.split()]
               for line in ws.resolve(frame["geometry"]).read_text().splitlines()]
    rows = frame_rows(roles["qm_trajectory"], 1)
    assert np.allclose(written, rows, atol=1e-11) and len(written) == 4
    # the .gro is the GROMACS half's frame of that step: its coordinates, in Å from nm
    lines = ws.resolve(frame["structure"]).read_text().splitlines()
    assert float(lines[2][20:28]) == pytest.approx(positions[0, 0], abs=1e-3)
    assert {"geometry", "structure", "snapshot"} <= {a.role for a in obs.artifacts}
    # a stride the two do not share leaves nothing to cut
    with TRRFile(str(roles["trajectory"]), "w") as fh:
        fh.write(positions, positions, positions, np.eye(3) * 3.0, 7, 0.07, 0.0, 4)
    apart = REGISTRY.call("snapshot_select", ws_ctx, {
        "stage": "hot", "structure": ws.relpath(gro), "target_temperature_k": 0.0})
    assert not apart.ok
    # a stage with no RESTART line would never read it; and what is cut from a structure outside
    # the system descends from nothing the mandate approved
    run = REGISTRY.call("stage_run", ws_ctx, {"stage": "hot", "snapshot": frame["geometry"],
                                              "preview": True})
    assert {f.id for f in blocking(run)} >= {"STAGE_SNAPSHOT_UNREAD", "MANDATE_SYSTEM"}, run.summary
    # one that restarts is told to read it, in its own copy of the input
    from myrmidon.engines.mimic.collect import _reads_geometry
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd

    source = ws.stage("hot") / "restarting.inp"
    source.write_text("&CPMD\n RESTART COORDINATES VELOCITIES WAVEFUNCTION\n&END\n")
    run_dir = ws.stage("hot") / "01_hot"
    run_dir.mkdir(exist_ok=True)
    told = _reads_geometry(source, run_dir)
    assert parse_cpmd(told.read_text())["CPMD"][0].strip().endswith("GEOFILE")
    assert "GEOFILE" not in source.read_text()


def test_a_selection_that_leaves_the_spin_open_asks_the_researcher(ws_ctx):
    """What a QM selection leaves open is not the default's: a multiplicity its electrons do not
    decide waits on the researcher until a stage states it."""
    from tests.conftest import ACETONE as FILES
    from tests.conftest import QM_HAMILTONIAN

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (stage / name).write_text((FILES / name).read_text())
    shutil.copytree(FILES / "amber03.ff", stage / "amber03.ff")
    top, gro = ws.relpath(stage / "acetone_equilibrated.top"), ws.relpath(
        stage / "acetone_equilibrated.gro")
    assert REGISTRY.call("qm_region", ws_ctx, {
        "topology": top, "coords": gro, "selections": ["add-bound resname is ACT"],
        "padding_nm": 0.4}).ok
    call = {"question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": gro, "kind": "structure"},
                             {"path": top, "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}}}
    def stages(region):
        return [{"name": "run", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE",
                 "steps": 5, "qm_region": region}]

    unstated = REGISTRY.call("mandate_write", ws_ctx, {**call, "stages": stages(REGION)})
    assert unstated.status == "needs_input", unstated.summary
    stated = REGISTRY.call("mandate_write", ws_ctx, {
        **call, "stages": stages({**REGION, "multiplicity": 1})})
    assert stated.status == "ready", stated.summary
