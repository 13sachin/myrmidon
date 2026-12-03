"""The approved stages walked by one call: each stage taken from where the study's position
says it stands, through its own calls, until a step needs judgment or the wait is used."""

import pytest
from tests.conftest import (
    GROMACS_FIXTURES,
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    wait_for,
)

from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import JobState, Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.validation import Finding
from myrmidon.execution.backend import JobStatus
from myrmidon.execution.jobs import JobStatusRequest, StageRunRequest, job_status_of, submit_stage
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
from myrmidon.execution.simulated import Completed, Failed, TimedOut
from myrmidon.orchestration import pipeline
from myrmidon.orchestration.pipeline import _stopping, run_through

#: a second classical stage that continues the first, and a deliverable over each
THEN = {"name": "longer", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
        "steps": 500, "starts_from": "nvt"}
MEASURED = {"T nvt": {"property": "temperature", "over": "nvt"},
            "T longer": {"property": "temperature", "over": "longer"}}
CRASHED = GROMACS_FIXTURES / "mdrun_settle_crash.log"


@pytest.fixture
def two_stages(ws_ctx):
    """The protein and ligand under an approved mandate of two NVT stages, a temperature
    to measure over each; nothing prepared."""
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE, THEN],
                   observables=MEASURED)
    return ws_ctx


def _walk(ctx, stage, through=None, **call):
    ws = ctx.workspace
    return run_through(ctx, StageRunRequest(stage=stage, through=through, **call),
                       read_protocol(ws), rules=researcher_locks(ws))


def _calls(ctx, *tools) -> list[tuple[str, str]]:
    """(tool, the stage or deliverable it names) of each recorded call of these tools."""
    return [(ev.tool, ev.params.get("stage") or ev.params.get("deliverable", ""))
            for ev in ctx.workspace.ledger.events() if ev.tool in tools and ev.kind == "call"]


def _running(monkeypatch, ctx):
    monkeypatch.setattr(ctx.backend, "poll",
                        lambda handle, spec: JobStatus(state=JobState.RUNNING))


def test_a_walk_prepares_runs_collects_and_measures_each_stage_in_order(two_stages):
    walked = _walk(two_stages, "nvt", "longer")
    assert (walked.ok, _calls(two_stages, "stage_prepare", "stage_run",
                              "observable_measure")) == (True, [
        ("stage_prepare", "nvt"), ("stage_run", "nvt"), ("observable_measure", "T nvt"),
        ("stage_prepare", "longer"), ("stage_run", "longer"),
        ("observable_measure", "T longer")])


def test_a_finding_that_holds_claims_is_reported_and_the_walk_goes_on(two_stages, monkeypatch):
    inspect = pipeline.inspect_run

    def inspected_cold(ctx, params):
        result = inspect(ctx, params)
        result.findings += [Finding(id="QM_SUBSYSTEM_UNTHERMALISED", message="cold QM",
                                    holds_claims=True)] * (params.stage == "nvt")
        return result

    monkeypatch.setattr(pipeline, "inspect_run", inspected_cold)
    walked = _walk(two_stages, "nvt", "longer")
    assert (walked.ok, len(walked.walked),
            [(f.id, f.severity, f.holds_claims) for f in walked.findings]) == (
        True, 2, [("QM_SUBSYSTEM_UNTHERMALISED", "info", True)])


def test_a_walk_returns_at_the_first_failed_run_and_starts_no_later_stage(two_stages):
    two_stages.backend.outcomes = lambda spec: Failed(CRASHED)
    walked = _walk(two_stages, "nvt", "longer")
    assert (walked.ok, walked.stopped_at, _calls(two_stages, "stage_run")) == (
        False, "nvt", [("stage_run", "nvt")])


def test_a_walk_stopped_at_the_walltime_names_the_continuation(two_stages):
    two_stages.backend.outcomes = lambda spec: TimedOut(0.5)
    walked = _walk(two_stages, "nvt", "longer")
    assert (walked.ok, walked.error.code, "continue_run=true" in walked.error.hint,
            _calls(two_stages, "stage_run")) == (
        False, "STAGE_RUN_WALLTIME_REACHED", True, [("stage_run", "nvt")])


def test_a_wait_past_the_call_limit_returns_the_job_to_poll(two_stages, monkeypatch):
    _running(monkeypatch, two_stages)
    walked = _walk(two_stages, "nvt", "longer", wait_seconds=1)
    assert (walked.ok, walked.running, bool(walked.job_id)) == (True, "nvt", True)


def _attached(ctx, monkeypatch):
    """A walk whose wait ended with its first stage's job still running."""
    with monkeypatch.context() as held:
        _running(held, ctx)
        _walk(ctx, "nvt", "longer", wait_seconds=1)


def _prepared_anew_in_flight(ctx, monkeypatch):
    """The first stage's job still running, and the stage prepared again beside it."""
    _running(monkeypatch, ctx)
    _walk(ctx, "nvt", wait_seconds=1)
    prepare_stage(ctx, StagePrepareRequest(stage="nvt"))


def _failed(ctx, monkeypatch):
    ctx.backend.outcomes = lambda spec: Failed(CRASHED)
    _walk(ctx, "nvt", "longer")


def _prepared_by_hand(ctx, monkeypatch):
    prepare_stage(ctx, StagePrepareRequest(stage="nvt"))


def _collected_outside(ctx, monkeypatch):
    """The first stage's job submitted by a walk, and collected by a job_status of its own."""
    with monkeypatch.context() as held:
        _running(held, ctx)
        job = _walk(ctx, "nvt", wait_seconds=1).job_id
    wait_for(ctx, job)


def _walked_once(ctx, monkeypatch):
    _walk(ctx, "nvt", "nvt")


# (what the study holds before the walk, how far it walks, the walk's code, the tool whose
# calls are counted, those calls). A walk made again attaches to a job in flight and submits
# nothing twice; a job of a stage prepared since is neither waited on nor submitted beside;
# a failed run is not run again; a stage prepared by hand is not prepared again; a run
# collected outside the walk is inspected by it once; a deliverable is measured once.
AGAIN = [
    (_attached, "longer", None, "stage_run", [("stage_run", "nvt"), ("stage_run", "longer")]),
    (_prepared_anew_in_flight, "longer", "STAGE_JOB_IN_FLIGHT", "stage_run",
     [("stage_run", "nvt")]),
    (_failed, "longer", "STAGE_RUN_FAILED", "stage_run", [("stage_run", "nvt")]),
    (_prepared_by_hand, "nvt", None, "stage_prepare", [("stage_prepare", "nvt")]),
    (_collected_outside, "nvt", None, "stage_inspect", [("stage_inspect", "nvt")]),
    (_walked_once, "nvt", None, "observable_measure", [("observable_measure", "T nvt")]),
]


@pytest.mark.parametrize("before, through, code, tool, calls", AGAIN,
                         ids=[row[0].__name__.strip("_") for row in AGAIN])
def test_a_walk_takes_each_stage_from_where_it_stands(two_stages, monkeypatch, before,
                                                      through, code, tool, calls):
    before(two_stages, monkeypatch)
    walked = _walk(two_stages, "nvt", through, wait_seconds=1 if code else None)
    assert (walked.error.code if walked.error else None, _calls(two_stages, tool)) == (
        code, calls)


def _timed_out(ctx, monkeypatch):
    with monkeypatch.context() as held:
        held.setattr(ctx.backend, "outcomes", lambda spec: TimedOut(0.5))
        _walk(ctx, "nvt", "nvt")


# (what the study holds first, what the call of one stage states beside its wait, the
# stage_run calls on the ledger as (stage, that parameter)): one stage waited on is
# submitted as its call states it, a run it already holds notwithstanding
STATED = [(None, {"walltime_min": 7}, [("nvt", 7)]),
          (_timed_out, {"continue_run": True}, [("nvt", False), ("nvt", True)])]


@pytest.mark.parametrize("before, states, runs", STATED, ids=["walltime", "continuation"])
def test_one_stage_waited_on_is_submitted_as_its_call_states(two_stages, monkeypatch, before,
                                                             states, runs):
    if before:
        before(two_stages, monkeypatch)
    _walk(two_stages, "nvt", wait_seconds=1, **states)
    (name,) = states
    assert [(ev.params["stage"], ev.params.get(name)) for ev in
            two_stages.workspace.ledger.events()
            if ev.tool == "stage_run" and ev.kind == "call"] == runs


# (a step's result, whether it is a judgment point): a failure; a finding that stops a
# call; one that is the researcher's; a fact
STEPS = [({"ok": False, "summary": "s"}, True),
         ({"ok": True, "summary": "s", "findings": [{"id": "X", "message": "m",
                                                      "severity": "block"}]}, True),
         ({"ok": True, "summary": "s", "findings": [{"id": "X", "message": "m",
                                                      "severity": "warn"}]}, True),
         ({"ok": True, "summary": "s", "findings": [{"id": "X", "message": "m",
                                                      "severity": "info"}]}, False)]


@pytest.mark.parametrize("result,stops", STEPS)
def test_a_walk_stops_at_a_step_that_needs_judgment(result, stops):
    assert _stopping(Observation.model_validate(result)) is stops


#: a minimisation, and the dynamics that starts from what it leaves
MINIMISED_FIRST = [{"name": "em", "kind": "energy_minimization", "steps": 200},
                   {**THEN, "name": "nvt", "starts_from": "em"}]
JOB = "the job the call before submitted"
STEP = {"prepare": lambda ctx, **p: prepare_stage(ctx, StagePrepareRequest(**p)),
        "submit": lambda ctx, **p: submit_stage(ctx, StageRunRequest(**p)),
        "status": lambda ctx, **p: job_status_of(ctx, JobStatusRequest(**p)),
        "walk": _walk}
WALK = ("walk", {"stage": "em", "through": "nvt"})
# (the calls made, the last one's code, the stages submitted): the walk stops after a
# minimisation that stopped short of its tolerance, whether it collected the run or a
# job_status did; the next stage, walked by itself, runs
UNCONVERGED = [
    ([WALK], "STAGE_COLLECTED_WITH_A_FINDING", ["em"]),
    ([WALK, ("walk", {"stage": "nvt", "through": "nvt"})], None, ["em", "nvt"]),
    ([("prepare", {"stage": "em"}), ("submit", {"stage": "em"}),
      ("status", {"job_id": JOB, "wait_seconds": 10}), WALK],
     "STAGE_COLLECTED_WITH_A_FINDING", ["em"]),
]


@pytest.mark.parametrize("calls, code, submitted", UNCONVERGED)
def test_a_walk_stops_after_a_minimisation_that_did_not_converge(ws_ctx, calls, code,
                                                                 submitted):
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], MINIMISED_FIRST)
    unconverged = Completed(log=GROMACS_FIXTURES / "mdrun_em_not_converged.log")
    ws_ctx.backend.outcomes = lambda spec: unconverged if "em" in spec.argv else Completed()
    made = None
    for step, params in calls:
        made = STEP[step](ws_ctx, **{k: made.job_id if v == JOB else v
                                     for k, v in params.items()})
    assert (made.error.code if made.error else None,
            [stage for _, stage in _calls(ws_ctx, "stage_run")]) == (code, submitted)
