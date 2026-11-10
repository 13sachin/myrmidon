"""A fit and its comparison arms through the stage tools, on a coupled study whose runs are
simulated and whose dataset is answered as a real one was (tests/fixtures/fm/README.md)."""

import json
from pathlib import Path

import pytest
from tests.conftest import REGION, coupled_study, wait_for

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import Failed

FM = Path(__file__).parents[1] / "fixtures" / "fm"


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


def test_a_stride_past_the_dataset_refuses_before_it_books(fit_ready):
    REGISTRY.call("stage_prepare", fit_ready, {"stage": "fit",
                                               "overrides": {"stride": "[0,50,1]"}})
    refused = REGISTRY.call("stage_run", fit_ready, {"stage": "fit"})
    assert refused.error.code == "FM_STRIDE_BEYOND_DATASET"


def test_a_fit_that_fails_is_reported_from_its_own_words(fit_ready):
    """A fit runs on what the study holds: the dataset a collection registered, the selection
    and the index the QM region wrote; one that stops says why."""
    REGISTRY.call("stage_prepare", fit_ready, {"stage": "fit",
                                               "overrides": {"stride": "[0,3,1]"}})
    fit_ready.backend.outcomes = lambda spec: Failed(FM / "fm_production_mdp.stderr")
    job = REGISTRY.call("stage_run", fit_ready, {"stage": "fit", "cores": 2})
    assert job.ok, job.summary
    res = wait_for(fit_ready, job.job_id)
    assert (res.state, res.ok, "is a MiMiC production mdp" in res.log_tail) == (
        "FAILED", False, True)

#: a coupled reference, a fit of it and its comparison: an arm on the fitted parameters, and
#: one on the system's
FIT_AND_ARMS = [
    {"name": "reference", "kind": "single_point", "regime": "qmmm", "qm_region": REGION},
    {"name": "fit", "kind": "parameter_fit", "qm_region": REGION, "fit_mode": "charges"},
    {"name": "eval_fitted", "kind": "single_point", "regime": "mm", "starts_from": "fit",
     "parameters_from": "fit"},
    {"name": "eval_start", "kind": "single_point", "regime": "mm", "starts_from": "fit"}]


@pytest.mark.parametrize("home", ["study", "project"])
def test_a_fit_and_its_arms_run_on_the_parameter_sets_the_mandate_names(ws_ctx, tmp_path,
                                                                        home):
    """The system's files in the study, or in the project directory it was made from: the fit
    runs on them, names its fitted file after the include it rewrote, and its collection
    assembles the candidate topology, which the lineage traces to the approved system. The arm
    the mandate puts on the fit's parameters waits for that candidate and then runs on it; the
    other runs on the system's topology; both start on the structure the fit reads."""
    import MDAnalysis as mda

    from myrmidon.core.lineage import lineage

    project = tmp_path / "project" if home == "project" else None
    if project is not None:
        project.mkdir()
    held = coupled_study(ws_ctx, FIT_AND_ARMS, project=project,
                         decisions_yours=[{"said": "fit the charges only",
                                           "locks": {"fit.fit_mode": "charges"}}])
    # the lock binds the fit, whose command reads it
    assert held.decisions.yours[0].locks == {"fit.fit_mode": "charges"}
    ws = ws_ctx.workspace
    _collected(ws_ctx)
    early = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "eval_fitted"})
    assert early.ok and "tpr" not in early.files, early.summary
    assert "STAGE_RUN_INPUT_LATER" in {f.id for f in early.findings}
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit"})
    assert prepared.ok, prepared.summary
    # the stage says what the fit moves: the charges, and a call asking otherwise is refused
    other = REGISTRY.call("stage_run", ws_ctx, {"stage": "fit", "cores": 2, "fit_mode": "both"})
    assert (other.ok, other.error.code) == (False, "STAGE_FIT_MODE")
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "fit", "cores": 2})
    assert job.ok, job.summary
    res = wait_for(ws_ctx, job.job_id)
    assert res.ok, res.summary
    roles = {Path(a.path).name: a for a in res.artifacts}
    assert roles["resp_acetone.itp"].role == "fitted_topology"
    candidate = roles["candidate.top"]
    assert candidate.role == "topology"
    system = {f.sha256 for f in held.system.files}
    traced = lineage(ws).fits(candidate.path, candidate.sha256, "topology", system)
    assert (traced.ok, traced.reached) == (True, True)

    structure = next(f.path for f in held.system.files if f.kind == "structure")
    topology = next(f.path for f in held.system.files if f.kind == "topology")
    atoms = mda.Universe(str(ws.resolve(structure))).atoms
    frames = ws.stage("frames") / "heldout.trr"
    with mda.Writer(str(frames), n_atoms=atoms.n_atoms) as writer:
        writer.write(atoms)
    for arm, runs_on in (("eval_fitted", candidate.path), ("eval_start", topology)):
        ready = REGISTRY.call("stage_prepare", ws_ctx, {"stage": arm})
        assert ready.ok and "tpr" in ready.files, ready.summary
        assert {i.path for i in ready.inputs if i.role == "topology"} == {runs_on}
        ran = REGISTRY.call("stage_run", ws_ctx, {
            "stage": arm, "cores": 2, "inputs": {"trajectory": ws.relpath(frames)}})
        assert ran.ok, ran.summary  # the gate holds it, and the fit's lock binds the fit alone
        submitted = next(e for e in reversed(list(ws.ledger.events()))
                         if e.tool == "stage_run" and e.ok)
        assert {i.path for i in submitted.inputs if i.role == "inputs.topology"} == {runs_on}


def _fit_reported(ws_ctx, prop, over):
    """A fit study with one deliverable, its fit run and its report written; the rerun on the
    fitted parameters prepared and never run."""
    coupled_study(ws_ctx, [{"name": "fit", "kind": "parameter_fit", "qm_region": REGION},
                           {"name": "rerun", "kind": "single_point", "regime": "mm",
                            "parameters_from": "fit"}],
                  deliverables=[{"name": "it", "property": prop, "over": over}])
    _collected(ws_ctx)
    coords = _dataset_files(ws_ctx.workspace)["coords"]
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "rerun", "structure": coords}).ok
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "fit",
                                                   "overrides": {"stride": "[0,3,1]"}}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "fit", "cores": 2,
                                              "fit_mode": "charges"})
    assert wait_for(ws_ctx, job.job_id).ok
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    return json.loads((ws_ctx.workspace.root / "report.json").read_text())


# a fit study's deliverables, one row per property kind it states: (property, the stage it is
# measured over, the parameter set that stage runs on, whether it can be measured here: the
# rerun never runs, the QM region is held)
FIT_DELIVERABLES = [("force_rmse", "rerun", "fit", False), ("qm_forces", "rerun", "fit", False),
                    ("boundary_bonds", "fit", "", True)]


@pytest.mark.parametrize("prop,over,parameters,measurable", FIT_DELIVERABLES)
def test_a_fit_studys_report_states_its_rounds_stages_and_deliverables(
        ws_ctx, prop, over, parameters, measurable):
    """Whatever its property, a deliverable is stated beside the fit's rounds and the stages,
    unmeasured until something measures it."""
    record = _fit_reported(ws_ctx, prop, over)
    it = record["deliverables"]["it"]
    assert ([r["stage"] for r in record["rounds"]],
            {row["stage"]: row["reached"] != "not run" for row in record["stages"]},
            it["property"], it["parameters_from"], it["measured"]) == (
        ["fit"], {"rerun": False, "fit": True}, prop, parameters, False)


@pytest.mark.parametrize("prop,over,parameters,measurable", FIT_DELIVERABLES)
def test_a_deliverable_is_reported_measured_once_it_can_be(ws_ctx, prop, over, parameters,
                                                          measurable):
    _fit_reported(ws_ctx, prop, over)
    measure = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "it"})
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    it = json.loads((ws_ctx.workspace.root / "report.json").read_text())["deliverables"]["it"]
    assert (measure.ok, it["measured"]) == (measurable, measurable)


def test_a_measured_deliverable_is_reported_from_its_event(ws_ctx):
    _fit_reported(ws_ctx, "boundary_bonds", "fit")
    measure = REGISTRY.call("observable_measure", ws_ctx, {"deliverable": "it"})
    assert REGISTRY.call("study_report", ws_ctx, {}).ok
    it = json.loads((ws_ctx.workspace.root / "report.json").read_text())["deliverables"]["it"]
    assert (it["event"], bool(it["quantities"])) == (measure.provenance_id, True)
