"""stage_prepare and stage_run, one call each, on a planted system: what a stage compiles from
the mandate, what its run books, and what the gate refuses. grompp answers with the -pp it
wrote for the same stage (tests/fixtures/gromacs/README.md)."""

import json
from pathlib import Path

import pytest
from tests.conftest import (
    COMPLEX_LOCKS as LOCKS,
)
from tests.conftest import (
    COMPLEX_STAGES as STAGES,
)
from tests.conftest import (
    GROMACS_FIXTURES,
    REGION,
    compiles,
    coupled_study,
    planted_complex,
)
from tests.unit.findings_catalog import blocking

from myrmidon.core import mandate as mandates
from myrmidon.core.tool import REGISTRY
from myrmidon.tools.stage import StageRunParams

FIXTURES = Path(__file__).parents[2] / "fixtures"


def test_a_run_books_the_account_it_names():
    assert StageRunParams(stage="x", account="project_b").resources().account == "project_b"


def test_a_run_that_names_no_account_books_the_default_one():
    assert StageRunParams(stage="x").resources().account is None


#: the complex's structure as a run leaves it: moving
MOVING = "01_input/moving.gro"


@pytest.fixture
def complex_system(ws_ctx):
    """The protein and ligand in the study, at rest and moving."""
    system = planted_complex(ws_ctx)
    conf = ws_ctx.workspace.resolve(system["structure"])
    (conf.parent / "moving.gro").write_text("".join(
        line + ("  0.1000  0.1000  0.1000" if line.startswith("    ") and "." in line else "")
        + "\n" for line in conf.read_text().splitlines()))
    return system


def _approved(ws_ctx, system, stages=STAGES, locks=LOCKS):
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the complex and run 1 ns of production at 300 K",
        "ceiling_core_h": 500.0,
        "system_files": [{"path": system["structure"], "kind": "structure"},
                         {"path": system["topology"], "kind": "topology"}],
        "stages": stages, "decisions_yours": locks})
    assert written.ok and written.status == "ready", written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")


def _prepared(ws_ctx, system, switches: str, **call):
    """The stage prepared on the system, grompp answering with the -pp it wrote for the
    restraint ``switches`` that stage's mdp turns on."""
    compiles(ws_ctx.process, GROMACS_FIXTURES / f"grompp_pp_complex_{switches}.top")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {
        "structure": system["structure"], "topology": system["topology"], **call})
    assert prepared.ok, prepared.summary
    return prepared


# (the stage, what else the call says, the switches its mdp turns on, what its file holds,
# whether the call breaks what the researcher locked). A stage's file is compiled from the
# mandate; production continues a moving box under Parrinello-Rahman and from rest relaxes
# first; a temperature is written per group, under any spelling of its key.
RENDERS = [
    ("production", {"structure": MOVING}, "none",
     {"nsteps": 500000, "dt": 0.002, "pcoupl": "Parrinello-Rahman", "continuation": "yes"},
     False),
    ("production", {}, "none", {"pcoupl": "C-rescale", "gen-vel": "yes"}, False),
    ("production", {"overrides": {"nsteps": 125000}}, "none", {"nsteps": 125000}, True),
    ("nvt", {}, "posres_posres_lig", {"define": "-DPOSRES -DPOSRES_LIG", "nsteps": 50000},
     False),
    ("nvt", {"overrides": {"define": "-DPOSRES"}}, "posres", {"define": "-DPOSRES"}, True),
    ("npt", {"overrides": {"ref-t": 310}}, "posres_posres_lig", {"ref-t": "310 310"}, True),
    ("npt", {"overrides": {"ref_t": 310}}, "posres_posres_lig", {"ref-t": "310 310"}, True),
]


@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS)
def test_a_stage_compiles_its_values_from_the_mandate(ws_ctx, complex_system, stage, call,
                                                      switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    assert {key: prepared.values["mdp"].get(key) for key in holds} == holds


@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS)
def test_a_call_that_breaks_a_lock_on_its_stage_is_said(ws_ctx, complex_system, stage, call,
                                                        switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    assert ("MANDATE_LOCK_OVERRIDDEN" in {f.id for f in prepared.findings}) is breaks


# the rows compiled on the approved system (a structure outside it is refused anyway)
@pytest.mark.parametrize("stage,call,switches,holds,breaks", RENDERS[1:])
def test_a_run_input_that_breaks_a_lock_is_refused_at_submission(ws_ctx, complex_system, stage,
                                                                 call, switches, holds, breaks):
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, switches, stage=stage, **call)
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "preview": True})
    ids = [w.id for w in blocking(obs)]
    assert (ids == ["MANDATE_DECISION"], ids in ([], ["MANDATE_DECISION"])) == (breaks, True)


def test_a_stages_compile_is_recorded_as_that_stages(ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, "none", stage="production")
    event = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "inputset_apply"][-1]
    assert "stage:production" in event.knowledge_refs


# (what the stage restrains, the switches grompp's -pp was written under, the define its file
# holds, how many atoms its run input restrains, whether rows were generated for it). The
# switches the manifest verified hold exactly what is asked; atoms none holds get rows of
# their own, in a topology derived beside the stage; the compile's own preprocessing is held
# to the request, atom by atom.
RESTRAINED = [
    (["protein", "ligand"], "posres_posres_lig", "-DPOSRES -DPOSRES_LIG", 4, False),
    ([{"target": "ligand", "atoms": "all"}], "posres_lig", "-DPOSRES_LIG", 2, False),
    ([{"target": "protein", "atoms": "backbone"}], "generated_backbone", "-DMYRMIDON_POSRES",
     1, True),
    ([{"target": "protein", "atoms": "backbone", "k_kj_mol_nm2": 400}, "ligand"],
     "posres_lig_generated_backbone_k400", "-DPOSRES_LIG -DMYRMIDON_POSRES", 3, True),
]


def _restrained(ws_ctx, system, restraints, switches):
    targets = [r if isinstance(r, str) else r["target"] for r in restraints]
    _approved(ws_ctx, system, stages=[STAGES[0], {**STAGES[1], "restraints": restraints}],
              locks=[{"said": "held as asked", "locks": {"nvt.restraints": targets}}])
    return _prepared(ws_ctx, system, switches, stage="nvt")


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_stage_holds_exactly_the_atoms_its_restraints_ask(ws_ctx, complex_system, restraints,
                                                            switches, define, held, generated):
    prepared = _restrained(ws_ctx, complex_system, restraints, switches)
    record = json.loads(ws_ctx.workspace.resolve(prepared.files["tpr"] + ".myrmidon.json")
                        .read_text())
    assert (prepared.values["mdp"]["define"], record["layout"], record["restraints"],
            record["restrained_atoms"]) == (define, "verified", "exact", held)


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_topology_is_derived_for_restraints_no_switch_holds(ws_ctx, complex_system,
                                                              restraints, switches, define,
                                                              held, generated):
    prepared = _restrained(ws_ctx, complex_system, restraints, switches)
    assert ({"topology", "itp"} <= {a.role for a in prepared.artifacts}) is generated


@pytest.mark.parametrize("restraints,switches,define,held,generated", RESTRAINED)
def test_a_stage_restrained_as_asked_passes_the_gate(ws_ctx, complex_system, restraints,
                                                     switches, define, held, generated):
    _restrained(ws_ctx, complex_system, restraints, switches)
    preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert [w.id for w in blocking(preview)] == []


def test_a_stage_file_edited_by_hand_is_still_held_to_its_stage(ws_ctx, complex_system):
    import re

    _approved(ws_ctx, complex_system)
    path = _prepared(ws_ctx, complex_system, "none", stage="production").files["mdp"]
    short = re.sub(r"(?m)^nsteps\s*=.*$", "nsteps = 125000",
                   ws_ctx.workspace.resolve(path).read_text())
    assert REGISTRY.call("file_write", ws_ctx, {"path": path, "content": short}).ok
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "production", "preview": True})
    assert {w.id for w in blocking(obs)} == {"MANDATE_DECISION"}


# (the stage run, the switches its mdp turns on, the paces this machine measured, the ranks
# the call books, the walltime booked on one exclusive 48-core node). A minimisation books the
# template's walltime; dynamics its length at the measured pace scaled to the system, else at
# the plausible pace, with a margin, in the scheduler's 5-min steps.
PACE = {"engine": "gromacs", "atoms": 4, "cores": 48, "ns_per_day": 10.0}
SIZINGS = [
    ("em", "none", [], 5),
    ("nvt", "posres_posres_lig", [], 10),  # unmeasured: the plausible pace is a floor
    ("nvt", "posres_posres_lig", [PACE], 25),
    ("nvt", "posres_posres_lig", [{**PACE, "atoms": 8}], 15),  # measured on twice the atoms
]


@pytest.mark.parametrize("stage,switches,paces,minutes", SIZINGS)
def test_a_run_books_the_walltime_its_length_needs_at_the_measured_pace(
        ws_ctx, complex_system, stage, switches, paces, minutes):
    from myrmidon.execution.pace import record_pace
    from myrmidon.knowledge.stage import Pace

    compute = ws_ctx.config.compute
    compute.cores_per_node, compute.node_exclusive = 48, True
    for pace in paces:
        record_pace(ws_ctx.config.studies_root, Pace(**pace, where="measured"))
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, switches, stage=stage)
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": stage, "preview": True})
    assert (obs.ok, obs.walltime_min) == (True, minutes), obs.summary


def test_a_run_with_its_ranks_unset_fills_the_node(ws_ctx, complex_system):
    ws_ctx.config.compute.cores_per_node, ws_ctx.config.compute.node_exclusive = 48, True
    _approved(ws_ctx, complex_system)
    _prepared(ws_ctx, complex_system, "posres_posres_lig", stage="nvt")
    obs = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert event.params["cores"] == 48


#: a coupled study's stages: a minimisation, a check, a heating ramp and production
COUPLED = [
    {"name": "anneal", "kind": "minimize", "regime": "qmmm", "steps": 300,
     "temperature_k": 300, "qm_region": REGION},
    {"name": "nve_check", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE",
     "steps": 1000, "starts_from": "anneal", "qm_region": REGION},
    {"name": "heat", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT", "steps": 1500,
     "starts_from": "anneal", "temperature_k": {"to_k": 300, "start_k": 3.4},
     "qm_region": REGION},
    {"name": "production", "kind": "dynamics", "regime": "qmmm", "ensemble": "NVT",
     "steps": 5000, "temperature_k": 300, "qm_region": REGION}]


@pytest.mark.parametrize("stage", [s["name"] for s in COUPLED])
def test_a_coupled_stage_is_prepared_in_one_call_from_the_mandate_alone(ws_ctx, stage):
    """A complete run input and its compiled MM half; the charge and spin are the stage's."""
    from myrmidon.engines.mimic.cpmd_input import keyword_value, parse_cpmd

    coupled_study(ws_ctx, COUPLED)
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": stage})
    ws = ws_ctx.workspace
    sections = parse_cpmd(ws.resolve(obs.files["cpmd_input"]).read_text())
    sidecar = json.loads(ws.resolve(obs.files["cpmd_input"] + ".myrmidon.json").read_text())
    assert ({"cpmd_input", "mdp", "tpr"} <= set(obs.files),
            any(line.startswith("*C_MT") for line in sections["ATOMS"]),
            keyword_value(sections, "&MIMIC/BOX") is not None,
            keyword_value(sections, "&SYSTEM/CHARGE"),
            (sidecar["charge"], sidecar["multiplicity"], sidecar["stage"])) == (
        True, True, True, "0", (0, 1, stage))


def test_a_coupled_input_the_harness_wrote_is_no_edit_by_hand(ws_ctx):
    from myrmidon.engines.file_origin import edit_findings

    coupled_study(ws_ctx, COUPLED)
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"})
    assert edit_findings(ws_ctx, obs.files["cpmd_input"]) == []


def test_a_coupled_mandate_holds_the_selections_files_as_its_system(ws_ctx):
    held = coupled_study(ws_ctx, COUPLED)
    assert {f.kind for f in held.system.files} >= {"cpmd_input", "index", "qm_selection"}


#: a fit over a reference stage's dataset, for the anion the researcher locked
FIT = [{"name": "reference", "kind": "single_point", "regime": "qmmm", "qm_region": REGION},
       {"name": "fit", "kind": "parameter_fit", "qm_region": {**REGION, "charge": -1}}]


@pytest.fixture
def fitting(ws_ctx):
    coupled_study(ws_ctx, FIT,
                  decisions_yours=[{"said": "the anion", "locks": {"fit.qm_region.charge": -1}}])
    return ws_ctx


def test_a_fit_stage_with_no_dataset_waits_for_its_stride(fitting):
    assert REGISTRY.call("stage_prepare", fitting, {"stage": "fit"}).error.code \
        == "INPUTSET_REQUIRED_PARAM_MISSING"


def test_a_fit_stage_compiles_the_stride_it_is_given(fitting):
    from myrmidon.engines.mimic.fm import parse_fminput

    given = REGISTRY.call("stage_prepare", fitting, {
        "stage": "fit", "overrides": {"stride": "[0,10,1]"}})
    assert parse_fminput(fitting.workspace.resolve(given.files["fm_input"]))["stride"] \
        == "[0,10,1]"


@pytest.fixture
def collected(fitting, engine):
    """A dataset of three frames registered for the fit, as h5info counts it."""
    from pydantic import BaseModel

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observation import Observation
    from myrmidon.core.tool import ToolRegistry, tool

    ws = fitting.workspace
    stage = ws.stage("fm")
    (stage / "reference.h5").write_text("dataset\n")
    registry = ToolRegistry()

    class _Nothing(BaseModel):
        pass

    @tool("collected_here", description="d", registry=registry)
    def collected_here(ctx, params: _Nothing) -> Observation:
        return Observation(ok=True, summary="a dataset", artifacts=[
            ArtifactRef.from_path(stage / "reference.h5", "fm_dataset", root=ws.root)])

    registry.call("collected_here", fitting, {})
    engine.answer("mimicpy", "h5info",
                  stdout=(FIXTURES / "fm" / "h5info_three_frames.txt").read_text())
    return fitting


def test_a_fit_stage_compiles_over_every_frame_of_the_collected_dataset(collected):
    from myrmidon.engines.mimic.fm import parse_fminput

    fit = REGISTRY.call("stage_prepare", collected, {"stage": "fit"})
    written = parse_fminput(collected.workspace.resolve(fit.files["fm_input"]))
    assert (written["stride"], written["qm_total_charge"]) == ("[0,3,1]", "-1")


def test_a_fit_stage_says_where_its_stride_was_read(collected):
    fit = REGISTRY.call("stage_prepare", collected, {"stage": "fit"})
    sidecar = json.loads(collected.workspace.resolve(fit.files["fm_input"] + ".myrmidon.json")
                         .read_text())
    assert (sidecar["stage"], sidecar["origin"]["stride"]) == ("fit", "system:reference_dataset")


def test_a_fit_over_few_snapshots_is_said(collected):
    fit = REGISTRY.call("stage_prepare", collected, {"stage": "fit"})
    assert "FM_FEW_SNAPSHOTS" in {f.id for f in fit.findings}


@pytest.fixture
def md_prepared(ws_ctx):
    coupled_study(ws_ctx, [{"name": "md", "kind": "dynamics", "ensemble": "NVT",
                            "temperature_k": 300, "steps": 100}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "md"})
    assert prepared.ok, prepared.summary
    return prepared


def test_a_stage_run_states_the_mandate_it_is_held_to(ws_ctx, md_prepared):
    preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "preview": True})
    assert (preview.ok, "mandate" in " ".join(f.id.lower() for f in preview.findings)) == (
        True, True)


def test_a_run_on_a_structure_outside_the_system_is_refused(ws_ctx, md_prepared):
    other = ws_ctx.workspace.stage("elsewhere") / "other.gro"
    other.write_text((FIXTURES / "acetone" / "acetone_alone.gro").read_text())
    foreign = REGISTRY.call("stage_run", ws_ctx, {"stage": "md", "inputs": {
        "structure": ws_ctx.workspace.relpath(other)}})
    assert foreign.error.code == "MANDATE_SYSTEM"
