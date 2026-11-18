"""stage_prepare, one call, on a planted system: what a stage compiles from the mandate.
grompp answers with the -pp it wrote for the same stage (tests/fixtures/gromacs/README.md)."""

import json
from pathlib import Path

import pytest
from tests.conftest import COMPLEX_LOCKS as LOCKS
from tests.conftest import COMPLEX_STAGES as STAGES
from tests.conftest import GROMACS_FIXTURES, REGION, compiles, coupled_study, planted_complex

from myrmidon.core import mandate as mandates
from myrmidon.core.mandate import read_mandate
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.mimic.cpmd_input import get_keyword, parse_cpmd

FIXTURES = Path(__file__).parents[2] / "fixtures"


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


def _approved(ws_ctx, nvt_system, stages=STAGES, locks=LOCKS):
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the complex and run 1 ns of production at 300 K",
        "ceiling_core_h": 500.0,
        "system_files": [{"path": nvt_system["structure"], "kind": "structure"},
                         {"path": nvt_system["topology"], "kind": "topology"}],
        "stages": stages, "decisions_yours": locks})
    assert written.ok and written.status == "ready", written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")


def _prepared(ws_ctx, nvt_system, switches: str, **call):
    """The stage prepared on the nvt_system, grompp answering with the -pp it wrote for the
    restraint ``switches`` that stage's mdp turns on."""
    compiles(ws_ctx.process, GROMACS_FIXTURES / f"grompp_pp_complex_{switches}.top")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {
        "structure": nvt_system["structure"], "topology": nvt_system["topology"], **call})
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


def _restrained(ws_ctx, nvt_system, restraints, switches):
    targets = [r if isinstance(r, str) else r["target"] for r in restraints]
    _approved(ws_ctx, nvt_system, stages=[STAGES[0], {**STAGES[1], "restraints": restraints}],
              locks=[{"said": "held as asked", "locks": {"nvt.restraints": targets}}])
    return _prepared(ws_ctx, nvt_system, switches, stage="nvt")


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


def test_a_staged_run_input_is_rendered_from_its_stages_template(ws_ctx):
    """A coupled run input is compiled from its stage's template onto what the QM selection
    wrote: the decision for that stage reads it, and no other stage's."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import lineage

    coupled_study(ws_ctx, [{"name": "reference", "kind": "single_point", "regime": "qmmm",
                            "qm_region": REGION}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.summary
    ws = ws_ctx.workspace
    run_input = ArtifactRef.from_path(ws.resolve(prepared.files["cpmd_input"]), "cpmd_input",
                                      root=ws.root)
    assert lineage(ws).rendered_from(run_input.path, run_input.sha256).startswith(
        "cpmd.single_point@v")


def _spin_study(ws_ctx, charge, multiplicity, locks):
    """A coupled stage of acetone stating this charge and spin, under the researcher's locks."""
    from tests.conftest import coupled_study

    coupled_study(ws_ctx, [{"name": "run", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 50, "qm_region": {
                                "components": ["solute"], "charge": charge,
                                "multiplicity": multiplicity}}],
                  decisions_yours=[{"said": "the researcher's", "locks": locks}] if locks
                  else [])
    return REGISTRY.call("stage_prepare", ws_ctx, {"stage": "run"})


# (total charge, multiplicity, MULTIPLICITY written, LSD written, the researcher's lock).
# CPMD accepts MULTIPLICITY only in a spin-polarised run, so a closed shell omits it, and the
# confirmed value still travels in the sidecar the run gate reads. A charge the neutral
# acetone does not carry runs on a decision that locks the charge, in any of its forms.
SPIN = [(-1, 1, None, False, {"run.qm_region.charge": -1}),
        (-1, 1, None, False, {"*.qm_region.charge": -1}),
        (0, 2, "2", True, {})]


@pytest.mark.parametrize("charge,multiplicity,written,lsd,locks", SPIN)
def test_a_stage_writes_the_charge_and_the_spin_cpmd_will_accept(ws_ctx, charge, multiplicity,
                                                                 written, lsd, locks):
    import json

    obs = _spin_study(ws_ctx, charge, multiplicity, locks)
    assert obs.ok, obs.summary
    out = obs.files["cpmd_input"]
    sections = parse_cpmd((ws_ctx.workspace.root / out).read_text())
    meta = json.loads((ws_ctx.workspace.root / (out + ".myrmidon.json")).read_text())
    assert (get_keyword(sections["SYSTEM"], "CHARGE"),
            get_keyword(sections["SYSTEM"], "MULTIPLICITY"),
            any(line.strip() == "LSD" for line in sections["CPMD"]),
            (meta["charge"], meta["multiplicity"])) == (
        str(charge), written, lsd, (charge, multiplicity))


# the researcher's locks that leave a charge the region does not carry unsettled: none, or a
# lock on the region that states no charge
@pytest.mark.parametrize("locks", [{}, {"run.qm_region": {"multiplicity": 1}}])
def test_a_charge_the_region_does_not_carry_stops_the_stage_until_it_is_locked(ws_ctx, locks):
    assert _spin_study(ws_ctx, -1, 1, locks).error.code == "QM_CHARGE_DISAGREES"


def test_a_stated_multiplicity_the_regions_electrons_cannot_have_is_said(ws_ctx):
    prepared = _spin_study(ws_ctx, 0, 2, {})
    assert "QM_MULTIPLICITY_PARITY" in {f.id for f in prepared.findings}


def _qmmm(name, **over):
    from tests.conftest import REGION

    return {"name": name, "kind": "dynamics", "regime": "qmmm", "ensemble": "NVE", "steps": 10,
            "qm_region": REGION, **over}


#: the recorded prepqm answer (tests/fixtures/mimicpy/) for each selection a test makes
RECORDED = {("add resname is ACT",): "act", ("add-bound resname is ACT",): "act_bound",
            ("add resname is ACT", "add resid is 2"): "act_and_water",
            ("add id >= 1 and id <= 10",): "ids"}


def _select_on(ctx, coords, selection="add resname is ACT", **over):
    from tests.conftest import prepqm_answers

    selections = over.get("selections") or [selection]
    prepqm_answers(ctx.process, RECORDED.get(tuple(selections), "ids"))
    selected = REGISTRY.call("qm_region", ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": coords,
        "selections": [selection], "padding_nm": 0.4, **over})
    assert selected.ok, selected.summary
    return selected


def test_a_stage_reads_the_region_selected_for_it(ws_ctx):
    """Two selections a mandate holds, each read by the stage it was made for."""
    from myrmidon.analysis.tools_dataset import DatasetCollectParams
    from myrmidon.engines.inputs import system_file

    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("one"), _qmmm("two", starts_from="")])
    gro = "01_input/acetone_equilibrated.gro"
    assert not REGISTRY.call("qm_region", ws_ctx, {
        "topology": "01_input/acetone_equilibrated.top", "coords": gro, "padding_nm": 0.4,
        "components": ["cofactor"]}).ok  # no part of this system
    one = _select_on(ws_ctx, gro, stage="one", selections=[], components=["ligand", "ACT"])
    assert [e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region"][-1].params[
        "selections"] == ["add id >= 1 and id <= 10"]  # by its atoms, each once
    assert one.qm_atoms == 10
    two = _select_on(ws_ctx, gro, stage="two",
                     selections=["add resname is ACT", "add resid is 2"])
    picks = {name: {a.role: a.path for a in obs.artifacts}
             for name, obs in (("one", one), ("two", two))}
    call["system_files"] += [{"path": picks[n]["qm_selection"], "kind": "qm_selection"}
                             for n in picks]
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok, written.summary
    held = read_mandate(ws_ctx.workspace)
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    for name in picks:
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        assert system_file(ws_ctx, held, "cpmd_input", name) == picks[name]["cpmd_input"]
        collecting = DatasetCollectParams(stage=name).sized(ws_ctx)
        assert collecting.selection == picks[name]["qm_selection"]


def _study_before_selecting(ws_ctx, stages, **extra):
    """Acetone in water under an approved mandate that was written before any selection."""
    import shutil

    from tests.conftest import ACETONE, GROMACS_FIXTURES, QM_HAMILTONIAN, compiles

    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (stage / name).write_text((ACETONE / name).read_text())
    shutil.copytree(ACETONE / "amber03.ff", stage / "amber03.ff")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    return {"question": "q", "ceiling_core_h": 5000.0, "hamiltonian": QM_HAMILTONIAN,
            "system_files": [{"path": "01_input/acetone_equilibrated.gro", "kind": "structure"},
                             {"path": "01_input/acetone_equilibrated.top", "kind": "topology"}],
            "selections": {"solute": {"of": "ligand"}}, "stages": stages, **extra}, mandates


def test_the_harness_partitions_a_region_from_what_its_stage_states(ws_ctx):
    """No selection before the mandate: the region's unstated charge is its atoms' topology
    charge, proposed with that source, never a silent default; preparing the first coupled
    stage partitions the region from its components, as a qm_region call of its own, and a
    stage restarting it reads that partition."""
    from tests.conftest import prepqm_answers

    call, mandates = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]}),
        _qmmm("second", qm_region={"components": ["ligand"]})])  # the manifest's group
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok and written.status == "ready", written.summary
    held = mandates.read_mandate(ws_ctx.workspace)
    assert held.method.stage("first").qm_region.charge == 0
    assert {"first.qm_region.charge", "second.qm_region.charge"} <= {
        lock for p in held.decisions.proposed for lock in p.locks}
    mandates.record_approval(ws_ctx.workspace, held, approver="researcher", via="terminal")
    prepqm_answers(ws_ctx.process, "ids")
    for name in ("first", "second"):
        prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": name})
        assert prepared.ok, prepared.summary
        if name == "first":  # what the partition holds, for the agent to review
            assert (prepared.partition["qm_atoms"], prepared.partition["declared_charge"]) \
                == (10, 0)
    partitions = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region"]
    assert [p.params["selections"] for p in partitions] == [["add id >= 1 and id <= 10"]]


# (the stage's stated multiplicity, what preparing it says)
LEFT_OPEN = [(None, "QM_REGION_OPEN"), (2, None)]


@pytest.mark.parametrize("multiplicity,code", LEFT_OPEN)
def test_chemistry_a_later_selection_leaves_open_stops_the_stage_until_it_is_settled(
        ws_ctx, multiplicity, code):
    """Written before the selection the mandate could not ask; preparing the stage still does."""
    from tests.conftest import REGION

    region = {**REGION, **({"multiplicity": multiplicity} if multiplicity else {})}
    call, mandates = _study_before_selecting(ws_ctx, [_qmmm("first", qm_region=region)])
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok, written.summary
    mandates.record_approval(ws_ctx.workspace, mandates.read_mandate(ws_ctx.workspace),
                             approver="researcher", via="terminal")
    selected = _select_on(ws_ctx, "01_input/acetone_equilibrated.gro",
                          "add-bound resname is ACT")
    assert selected.derived_multiplicity is None
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    assert prepared.ok is (code is None), prepared.summary
    assert (prepared.error.code if prepared.error else None) == code


FM = Path(__file__).parents[2] / "fixtures" / "fm"


def _dataset_files(ws, stage="prep"):
    s = ws.stage(stage)
    for name in ("ref.h5", "traj.trr", "topol.top", "conf.gro", "sele.dat", "index.ndx"):
        (s / name).write_text(f"planted {name}\n")
    return {k: ws.relpath(s / v) for k, v in {
        "fmdata": "ref.h5", "trajectory": "traj.trr", "topology": "topol.top",
        "coords": "conf.gro", "selection": "sele.dat", "index": "index.ndx"}.items()}


@pytest.fixture
def fit_ready(ws_ctx):
    """A coupled study of one fit, the dataset a collection registered for it: three frames
    as h5info counted them, aligned with their trajectory as fmcheck found them."""
    coupled_study(ws_ctx, [{"name": "fit", "kind": "parameter_fit", "qm_region": REGION}])
    _collected(ws_ctx)
    return ws_ctx


def _collected(ws_ctx):
    engine = ws_ctx.process
    engine.answer("mimicpy", "h5info", stdout=(FM / "h5info_three_frames.txt").read_text())
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.txt").read_text())
    files = _dataset_files(ws_ctx.workspace)
    collected = REGISTRY.call("dataset_collect", ws_ctx, {
        "fmdata": files["fmdata"], "trajectory": files["trajectory"],
        "topology": files["topology"], "coords": files["coords"],
        "selection": files["selection"]})
    assert collected.ok, collected.summary


def test_a_fit_stage_renders_the_fits_input_and_its_classical_reruns(fit_ready):
    prepared = REGISTRY.call("stage_prepare", fit_ready, {"stage": "fit",
                                                          "overrides": {"stride": "[0,3,1]"}})
    assert set(prepared.files) == {"fm_input", "mdp"}



def test_preparation_records_the_derived_index_and_both_source_hashes(ws_ctx):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import latest_outputs

    held = coupled_study(ws_ctx, [{"name": "production", "kind": "dynamics",
                                   "regime": "qmmm", "ensemble": "NVE", "steps": 10,
                                   "qm_region": REGION}])
    ws = ws_ctx.workspace
    own = ws.stage("input") / "own.ndx"
    own.write_text("[ Custom ]\n1 2\n")
    region = ws.resolve(latest_outputs(ws, "qm_region")["index"])
    held.system.files = [f for f in held.system.files if f.kind != "index"]
    held.system.files.append(mandates.SystemFile(path=ws.relpath(own), kind="index"))
    mandates.write_mandate(ws, held)
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production"})
    assert prepared.ok, prepared.summary
    event = [ev for ev in ws.ledger.events() if ev.tool == "stage_prepare"][-1]
    made = next(a for a in event.outputs if a.role == "index")
    assert (made.sha256, {(a.path, a.sha256) for a in event.inputs if a.role == "index"}) == (
        sha256_file(ws.resolve(made.path)),
        {(ws.relpath(p), sha256_file(p)) for p in (own, region)})


def test_preparation_refuses_a_skewed_starting_structure(ws_ctx):
    coupled_study(ws_ctx, [{"name": "production", "kind": "dynamics", "regime": "qmmm",
                            "ensemble": "NVE", "steps": 10, "qm_region": REGION}])
    ws = ws_ctx.workspace
    held = read_mandate(ws)
    source = ws.resolve(next(f.path for f in held.system.files if f.kind == "structure"))
    structure = source.with_name("skewed.gro")
    structure.write_text("\n".join([*source.read_text().splitlines()[:-1],
                                    "3 3 3 0 0 0 0 1 1"]) + "\n")
    obs = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "production",
                                                "structure": ws.relpath(structure)})
    assert obs.error.code == "QMMM_BOX_NOT_RECTANGULAR"


def test_stage_preparation_records_the_mandate_identity_it_compiled(ws_ctx, complex_system):
    _approved(ws_ctx, complex_system)
    prepared = _prepared(ws_ctx, complex_system, 'none', stage='production')
    event = ws_ctx.workspace.ledger.get(prepared.provenance_id)
    assert event.result is not None
    assert event.result.stage == 'production'
    assert event.result.mandate_digest == mandates.compute_digest(
        ws_ctx.workspace, read_mandate(ws_ctx.workspace))


def test_a_coupled_stage_is_partitioned_by_the_tool_its_adapter_names(ws_ctx, monkeypatch):
    from types import SimpleNamespace

    from myrmidon.core.observation import Observation
    from myrmidon.engines.registry import EngineAdapter
    from myrmidon.execution import tools_stage as preparation

    stage = SimpleNamespace(name="run")
    mandate = object()
    expected = Observation(ok=True, summary="partitioned")
    requests, calls = [], []

    def prepare(ctx, held, at, structure, topology, resolve_components):
        requests.append((ctx, held, at, structure, topology))
        return {"stage": at.name, "input": structure}, []

    owner = EngineAdapter(name="another", partition_tool="other_partition",
                          prepare_partition=prepare)
    monkeypatch.setattr(preparation, "adapter_with", lambda capability: owner)
    def call(name, ctx, params):
        calls.append((name, ctx, params))
        return expected
    monkeypatch.setattr(REGISTRY, "call", call)
    assert preparation._partition(ws_ctx, mandate, stage, "coords", "top") == (expected, [])
    assert requests == [(ws_ctx, mandate, stage, "coords", "top")]
    assert calls == [("other_partition", ws_ctx, {"stage": "run", "input": "coords"})]


def test_a_stage_with_no_partitioning_engine_is_prepared_without_one(
        ws_ctx, complex_system, monkeypatch):
    from myrmidon.execution import tools_stage as preparation

    _approved(ws_ctx, complex_system)
    original = preparation.adapter_with
    monkeypatch.setattr(preparation, "adapter_with", lambda capability: (
        None if capability == "prepare_partition" else original(capability)))
    prepared = _prepared(ws_ctx, complex_system, "none", stage="production")
    assert prepared.ok
    assert not [event for event in ws_ctx.workspace.ledger.events() if event.tool == "qm_region"]


def test_stage_preparation_records_generated_partition_inputs(ws_ctx):
    from tests.conftest import prepqm_answers

    call, _ = _study_before_selecting(ws_ctx, [
        _qmmm("first", qm_region={"components": ["solute"]})])
    REGISTRY.call("mandate_write", ws_ctx, call)
    prepqm_answers(ws_ctx.process, "ids")
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "first"})
    partition = next(e for e in ws_ctx.workspace.ledger.events() if e.tool == "qm_region")
    table = next(i for i in partition.inputs if i.path.endswith("pp_info.dat"))
    event = ws_ctx.workspace.ledger.get(prepared.provenance_id)
    assert table.sha256 in {a.sha256 for a in event.outputs}


def test_unpartitioned_stage_waits_for_its_predecessors_coordinates(ws_ctx):
    call, _ = _study_before_selecting(ws_ctx, [
        {"name": "relax", "kind": "minimize", "steps": 100},
        _qmmm("coupled", qm_region={"components": ["solute"]})])
    written = REGISTRY.call("mandate_write", ws_ctx, call)
    assert written.ok
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "coupled"})
    assert not prepared.ok
    assert prepared.error.code == "STAGE_RUN_INPUT_LATER"
