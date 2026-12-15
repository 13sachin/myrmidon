"""The approved stages walked by one call: each stage taken from where the study's position
says it stands, through its own calls, until a step needs judgment or the wait is used."""

from pathlib import Path

import pytest
from tests.conftest import (
    GROMACS_FIXTURES,
    NVT_STAGE,
    approved_study,
    compiles,
    planted_complex,
    wait_for,
)

from myrmidon.config import PartitionCompute
from myrmidon.core.lineage import COLLECTS
from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import JobState, Observation
from myrmidon.core.simulation import read_protocol
from myrmidon.core.workspace import Workspace
from myrmidon.execution import receipt
from myrmidon.execution.backend import JobStatus
from myrmidon.execution.jobs import (
    JobStatusRequest,
    Spend,
    StageRunRequest,
    job_status_of,
    spent_under_mandates,
    submit_stage,
)
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
from myrmidon.execution.simulated import Completed, Failed, TimedOut
from myrmidon.orchestration import pipeline
from myrmidon.orchestration.continuation import RECOVERY_FILE, State
from myrmidon.orchestration.pipeline import _stopping, run_through

#: a second classical stage that continues the first, a deliverable over each, and one over
#: the first that a call of its own scripts
THEN = {"name": "longer", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
        "steps": 500, "starts_from": "nvt"}
MEASURED = {"T nvt": {"property": "temperature", "over": "nvt"},
            "T longer": {"property": "temperature", "over": "longer"},
            "scripted nvt": {"tool": "script_run", "over": "nvt"}}
CRASHED = GROMACS_FIXTURES / "mdrun_settle_crash.log"


@pytest.fixture
def two_stages(ws_ctx):
    """The protein and ligand under an approved mandate of two NVT stages, a temperature
    to measure over each and a scripted deliverable over the first; nothing prepared."""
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
                        lambda handle, spec, *, timeout=60: JobStatus(state=JobState.RUNNING))


@pytest.mark.parametrize(
    "detail,outcomes,fixes,status,continuations,reruns",
    [
        ("sacct: NODE_FAIL|1:0", [Failed(CRASHED)] * 2, 0,
         "needs_researcher", [False, False], 1),
        ("sacct: FAILED|1:0", [Failed(CRASHED)], 1,
         "needs_operator", [False], 0),
        (None, [TimedOut(0.5), TimedOut(0), TimedOut(0)], 1,
         "needs_operator", [False, True, True], 0),
    ],
    ids=["persisted-node-failure-and-limit", "unknown-cause", "consecutive-stalls"],
)
def test_recovery_uses_the_recorded_cause_progress_and_limits(
    ws_ctx, monkeypatch, detail, outcomes, fixes, status, continuations, reruns,
):
    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    mandate = approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE, THEN],
                             reruns=1, model_fixes=fixes)
    ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": "continued run input"})
    pending = iter(outcomes)
    ws_ctx.backend.outcomes = lambda spec: next(pending)
    poll = ws_ctx.backend.poll

    def poll_with_cause(handle, spec, **kwargs):
        observed = poll(handle, spec, **kwargs)
        if observed.state == JobState.FAILED:
            return observed.model_copy(update={"detail": detail})
        return observed

    monkeypatch.setattr(ws_ctx.backend, "poll", poll_with_cause)
    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt")).ok
    first = submit_stage(ws_ctx, StageRunRequest(stage="nvt"))
    assert first.ok and first.job_id
    assert wait_for(ws_ctx, first.job_id).state in (JobState.FAILED, JobState.TIMEOUT)
    if detail is not None:
        recorded = open_jobstore(ws_ctx.workspace).get(first.job_id)
        assert recorded.meta["backend_detail"] == detail

    if reruns:
        # Interrupt after retry admission, before its accounting reaches recovery.json.
        save = State.save

        def interrupted(account):
            if account.reruns:
                raise KeyboardInterrupt
            save(account)

        with monkeypatch.context() as patch:
            patch.setattr(State, "save", interrupted)
            with pytest.raises(KeyboardInterrupt):
                pipeline.advance(ws_ctx)
        assert not State(ws_ctx.workspace.state_dir / RECOVERY_FILE, mandate.digest).reruns

    root = ws_ctx.workspace.root
    for _ in range(10):
        ws_ctx.workspace = Workspace.open(root)
        result = pipeline.advance(ws_ctx, wait_seconds=0)
        if result.status != "running":
            break
        assert result.job_ids

    assert (result.status, result.stage, list(result.job_ids)) == (status, "nvt", [])
    assert result.blocker
    calls = [ev.params for ev in ws_ctx.workspace.ledger.events()
             if ev.tool == "stage_run" and ev.kind == "call"]
    assert [(p["stage"], p.get("continue_run", False)) for p in calls] == [
        ("nvt", flag) for flag in continuations]
    saved = State(ws_ctx.workspace.state_dir / RECOVERY_FILE, mandate.digest)
    assert sum(saved.reruns.values()) == reruns
    assert saved.fixes == 0


def test_a_continuation_whose_attempt_left_no_restart_goes_on_from_the_latest_one(
        ws_ctx, monkeypatch):
    from myrmidon.engines.gromacs import simulated

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE, THEN],
                   reruns=1, model_fixes=1)
    ws_ctx.process.answer("gromacs", "convert-tpr", writes={"-o": "continued run input"})
    pending = iter([TimedOut(0.5), TimedOut(0.5), Completed()])
    ws_ctx.backend.outcomes = lambda spec: next(pending, Completed())
    write, written = simulated._checkpoint, []

    def second_writes_none(path, *args):
        written.append(path)
        if len(written) != 2:  # the second attempt is stopped before it writes its restart
            write(path, *args)

    monkeypatch.setattr(simulated, "_checkpoint", second_writes_none)
    assert prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt")).ok
    first = submit_stage(ws_ctx, StageRunRequest(stage="nvt"))
    assert wait_for(ws_ctx, first.job_id).state == JobState.TIMEOUT
    for _ in range(6):
        result = pipeline.advance(ws_ctx, wait_seconds=0)
        if result.status != "running" or len(written) >= 3:
            break
    runs = [ev for ev in ws_ctx.workspace.ledger.events()
            if ev.tool == "stage_run" and ev.kind == "call" and ev.params["stage"] == "nvt"]
    assert len(runs) == 3
    store = open_jobstore(ws_ctx.workspace)
    third = next(j for j in store.list() if j.meta.get("event_id") == runs[2].event_id)
    restart = third.meta["recovery"]["restart_segment"]
    assert runs[2].params["inputs"]["checkpoint"] == restart["path"]
    assert "STAGE_CHECKPOINT_SOURCE" in {f.id for f in runs[2].findings}


def test_a_walk_prepares_runs_collects_and_measures_each_stage_in_order(two_stages):
    walked = _walk(two_stages, "nvt", "longer")
    assert (walked.ok, _calls(two_stages, "stage_prepare", "stage_run",
                              "observable_measure")) == (True, [
        ("stage_prepare", "nvt"), ("stage_run", "nvt"), ("observable_measure", "T nvt"),
        ("stage_prepare", "longer"), ("stage_run", "longer"),
        ("observable_measure", "T longer")])


def test_a_collected_scientific_warning_holds_the_next_stage_on_reopen(two_stages, monkeypatch):
    from myrmidon.core.validation import Theirs
    from myrmidon.execution import jobs

    ctx = two_stages
    collect = jobs.collected

    def warn(*args):
        outcome = collect(*args)
        if outcome.record:
            outcome.findings.append(Theirs(id="STAGE_COLLECTED_WITH_A_FINDING",
                                           message="the collected state needs a decision"))
        return outcome

    monkeypatch.setattr(jobs, "collected", warn)
    for _ in range(2):
        result = pipeline.advance(ctx, wait_seconds=5)
        assert (result.status, result.stage) == ("needs_researcher", "nvt")
        assert _calls(ctx, "stage_run") == [("stage_run", "nvt")]
        ctx.workspace = Workspace.open(ctx.workspace.root)


def test_a_walk_returns_at_the_first_failed_run_and_starts_no_later_stage(two_stages):
    two_stages.backend.outcomes = lambda spec: Failed(CRASHED)
    walked = _walk(two_stages, "nvt", "longer")
    assert (walked.ok, walked.stopped_at, _calls(two_stages, "stage_run")) == (
        False, "nvt", [("stage_run", "nvt")])


def test_a_scientific_successor_waits_for_verified_collection(two_stages, monkeypatch):
    ctx = two_stages
    submit = ctx.backend.submit
    poll = ctx.backend.poll
    elapsed = ctx.backend.elapsed_s
    submitted, billed = [], []
    ctx.backend.outcomes = lambda spec: Completed(elapsed_s=60)

    def queue(spec):
        submitted.append(Path(spec.cwd))
        return submit(spec)

    def complete_without_structure(handle, spec, **kwargs):
        observed = poll(handle, spec, **kwargs)
        structure = Path(spec.cwd) / "nvt.gro"
        if observed.state == JobState.COMPLETED and structure.is_file():
            structure.rename(structure.with_name("late.gro"))
        return observed

    def account(handle, spec):
        billed.append(handle)
        return elapsed(handle, spec)

    monkeypatch.setattr(ctx.backend, "submit", queue)
    monkeypatch.setattr(ctx.backend, "poll", complete_without_structure)
    monkeypatch.setattr(ctx.backend, "elapsed_s", account)
    stopped = _walk(ctx, "nvt", "longer")
    assert (stopped.ok, stopped.stopped_at, stopped.error.code) == (
        False, "nvt", "GMX_MDRUN_OUTPUTS_MISSING")
    predecessor, = open_jobstore(ctx.workspace).list()
    assert predecessor.state is JobState.COMPLETED
    assert not predecessor.meta.get("collected")
    pending = ctx.workspace.ledger.get(stopped.stopped_event)
    assert pending.kind == "observe" and not pending.ok
    digests = {predecessor.meta["mandate"]}
    compute = ctx.config.compute
    before = spent_under_mandates(ctx.workspace, digests, ctx.backend, compute)
    assert before.used > 0 and before.in_flight == 0

    ctx.workspace = Workspace.open(ctx.workspace.root)
    reopened = _walk(ctx, "nvt", "longer")
    assert (reopened.ok, reopened.stopped_at, reopened.error.code) == (
        False, "nvt", "GMX_MDRUN_OUTPUTS_MISSING")
    result = pipeline.advance(ctx)
    assert (result.status, result.stage, result.job_ids) == ("needs_researcher", "nvt", ())
    assert reopened.error.code in result.blocker and reopened.error.hint in result.blocker
    directory, = submitted
    assert spent_under_mandates(ctx.workspace, digests, ctx.backend, compute) == before

    (directory / "late.gro").rename(directory / "nvt.gro")
    assert _walk(ctx, "nvt", "longer").ok
    ctx.workspace = Workspace.open(ctx.workspace.root)
    assert _walk(ctx, "nvt", "longer").ok
    assert _calls(ctx, "stage_run") == [("stage_run", "nvt"), ("stage_run", "longer")]
    assert len(submitted) == 2
    assert billed.count(predecessor.handle) == 1
    collections = [ev for ev in ctx.workspace.ledger.events()
                   if f"{COLLECTS}{predecessor.meta['event_id']}" in ev.knowledge_refs]
    assert len(collections) == 1 and collections[0].ok


@pytest.mark.parametrize("empty, expired", [(False, False), (True, False), (False, True)],
                         ids=["absent", "empty", "wait-ended"])
def test_a_terminal_replacement_holds_the_walk_until_receipt_collection(
        two_stages, monkeypatch, empty, expired):
    from datetime import timedelta

    from myrmidon.execution import jobs
    from myrmidon.server.agent.workflow import wait_on

    ctx = two_stages
    running = pipeline.advance(ctx)
    job_id, = running.job_ids
    store = open_jobstore(ctx.workspace)
    store.set_meta(job_id, recovery_parent="prior-submission")
    job = store.get(job_id)
    node = Path(job.spec.receipt) / receipt.BEFORE
    saved = node.rename(node.with_suffix(".saved"))
    if empty:
        node.touch()

    def unexpected_wait(seconds):
        pytest.fail("the terminal job is still being polled")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline.time, "sleep", unexpected_wait)
        held = pipeline.advance(ctx, wait_seconds=float("inf"))
    assert (held.status, held.stage, held.job_ids) == ("needs_researcher", "nvt", ())
    ended = store.get(job_id)
    assert ended.state is JobState.COMPLETED and not ended.meta.get("collected")
    assert _calls(ctx, "stage_run") == [("stage_run", "nvt")]
    pending = next(ev for ev in reversed(list(ctx.workspace.ledger.events()))
                   if ev.tool == "job_status" and ev.params.get("job_id") == job_id)
    assert pending.kind == "observe" and pending.error.code == "RECEIPT_INPUT_UNAVAILABLE"
    assert all(field in held.blocker for field in (
        job_id, pending.error.code, pending.error.message, pending.error.hint))

    ctx.workspace = Workspace.open(ctx.workspace.root)
    assert pipeline.advance(ctx).blocker == held.blocker
    waiting = wait_on(ctx, [job_id])
    assert (waiting.reason, waiting.blocker) == ("collection_pending", held.blocker)
    if expired:  # the receipt never comes: the job is collected as it stands and handed on
        monkeypatch.setattr(jobs, "COLLECTION_WAIT", timedelta(0))
        ended = job_status_of(ctx, JobStatusRequest(job_id=job_id))
        assert (ended.ok, ended.kind, ended.collection_pending) == (False, "call", False)
        assert "COLLECTION_WAIT_ENDED" in {f.id for f in ended.findings}
        assert pipeline.advance(ctx).status in {"needs_operator", "needs_researcher"}
        assert _calls(ctx, "stage_run") == [("stage_run", "nvt")]
        return
    saved.replace(node)
    collected = job_status_of(ctx, JobStatusRequest(job_id=job_id))
    assert collected.ok and collected.kind == "call"
    assert store.get(job_id).meta["collection_event"] == collected.provenance_id
    assert pipeline.advance(ctx, wait_seconds=5).status == "complete"
    assert _calls(ctx, "stage_run") == [("stage_run", "nvt"), ("stage_run", "longer")]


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


def _prepared_before_parent(ctx, monkeypatch):
    partial = prepare_stage(ctx, StagePrepareRequest(stage="longer"))
    assert partial.ok and "STAGE_RUN_INPUT_LATER" in [f.id for f in partial.findings]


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
    (_prepared_before_parent, "longer", None, "stage_prepare", [
        ("stage_prepare", "longer"), ("stage_prepare", "nvt"), ("stage_prepare", "longer")]),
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
# (the calls made, the last one's code, the stages submitted): the walk goes on past a
# minimisation that stopped short of its tolerance, whether it collected the run or a
# job_status did
UNCONVERGED = [
    ([WALK], None, ["em", "nvt"]),
    ([("prepare", {"stage": "em"}), ("submit", {"stage": "em"}),
      ("status", {"job_id": JOB, "wait_seconds": 10}), WALK], None, ["em", "nvt"]),
]


@pytest.mark.parametrize("calls, code, submitted", UNCONVERGED)
def test_a_walk_goes_on_past_a_minimisation_that_did_not_converge(ws_ctx, calls, code,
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


def _frontier_study(ctx, *, design="grouped", following=True, ceiling=5000.0):
    from tests.conftest import sign

    from myrmidon.core.mandate import read_mandate
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    files = planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    group = ({"parallel_group": "diagnostics"}
             if design in {"grouped", "aliased-outputs", "internal-dependency"} else {})
    siblings = [{**THEN, "name": name, **group} for name in ("left", "right")]
    if design == "internal-dependency":
        siblings[1]["starts_from"] = "left"
    stages = [NVT_STAGE, *siblings]
    if following:
        stages.append({**THEN, "name": "after"})
    comparisons = {}
    if design == "matched":
        comparisons["response"] = {
            "hypothesis": "The diagnostics give the same temperature",
            "competing_explanation": "The diagnostics give different temperatures",
            "observable": "temperature",
            "arms": ["left", "right"],
            "matched_starts": [{"id": "common", "independence": "shared_start",
                                "stages": {"left": "left", "right": "right"}}],
        }
    protocol = write_study_protocol(ctx, ProtocolStatement.model_validate({
        "system_files": [{"path": files["structure"], "kind": "structure"},
                         {"path": files["topology"], "kind": "topology"}],
        "hamiltonian": {"mm": "amber"},
        "stages": stages,
        "workflow": {"kind": "qmmm", "design": {"kind": "comparison",
                                                 "comparisons": comparisons}}
        if comparisons else None,
        "observables": {f"temperature_{name}_common": {"property": "temperature", "over": name}
                        for name in ("left", "right")},
    }))
    assert protocol.ok, protocol.summary
    written = write_mandate(ctx, MandateStatement(question="Run the stages",
                                                 ceiling_core_h=ceiling))
    assert written.ok and written.status == "ready", written.summary
    sign(ctx)
    return read_mandate(ctx.workspace)


def _hold_scheduler(ctx, monkeypatch):
    """Release real simulated jobs in a test-controlled order and record scheduler events."""
    events = []
    elapsed = {}
    ended = set()
    submit, poll = ctx.backend.submit, ctx.backend.poll

    def stage(spec):
        return spec.argv[spec.argv.index("-deffnm") + 1]

    def submit_job(spec):
        handle = submit(spec)
        events.append(("submit", stage(spec)))
        return handle

    def poll_job(handle, spec, *, timeout=60):
        name = stage(spec)
        if name not in elapsed:
            return JobStatus(state=JobState.RUNNING)
        status = poll(handle, spec, timeout=timeout)
        if status.state == JobState.RUNNING:
            status = poll(handle, spec, timeout=timeout)
        if status.state.terminal and handle not in ended:
            ended.add(handle)
            events.append(("finish", name))
        return status

    monkeypatch.setattr(ctx.backend, "submit", submit_job)
    monkeypatch.setattr(ctx.backend, "poll", poll_job)
    ctx.backend.outcomes = lambda spec: Completed(elapsed_s=elapsed[stage(spec)])
    return events, elapsed


def _job_ids(ctx, *stages):
    labels = {f"stage:{name}" for name in stages}
    return {rec.job_id for rec in open_jobstore(ctx.workspace).list()
            if rec.label in labels}


def test_a_pass_that_submits_a_stage_is_in_the_status_view(ws_ctx, monkeypatch):
    _frontier_study(ws_ctx, design="grouped")
    _hold_scheduler(ws_ctx, monkeypatch)
    assert pipeline.advance(ws_ctx).status == "running"
    status = (ws_ctx.workspace.root / "STATUS.md").read_text()
    assert "nvt not started" not in status and "nvt" in status


@pytest.mark.parametrize("design", ["grouped", "matched", "shared-parent-only",
                                    "aliased-outputs", "internal-dependency"])
def test_frontier_waits_for_all_required_siblings(ws_ctx, monkeypatch, design):
    _frontier_study(ws_ctx, design=design)
    events, elapsed = _hold_scheduler(ws_ctx, monkeypatch)
    parallel = design in {"grouped", "matched"}
    if design == "aliased-outputs":
        left, right = (ws_ctx.workspace.stage(name) for name in ("left", "right"))
        right.rmdir()
        right.symlink_to(left, target_is_directory=True)
        assert left.resolve() == right.resolve()

    first = pipeline.advance(ws_ctx)
    if design == "internal-dependency":
        assert first.status == "needs_researcher"
        assert first.blocker
        assert not first.job_ids
        assert not events
        assert not _calls(ws_ctx, "stage_run")
        return
    assert first.status == "running"
    assert set(first.job_ids) == _job_ids(ws_ctx, "nvt")
    assert events == [("submit", "nvt")]

    elapsed["nvt"] = 0.0
    siblings = pipeline.advance(ws_ctx)
    submitted = [("submit", "nvt"), ("finish", "nvt"), ("submit", "left")]
    if parallel:
        submitted.append(("submit", "right"))
    assert events == submitted
    assert siblings.status == "running"
    assert set(siblings.job_ids) == _job_ids(ws_ctx, "left", "right")
    if design == "aliased-outputs":
        # A later tick must still withhold the other booking while the first is live.
        waiting = pipeline.advance(ws_ctx)
        assert waiting.status == "running"
        assert waiting.job_ids == siblings.job_ids
        assert events == submitted
        return

    early, late = ("right", "left") if parallel else ("left", "right")
    elapsed[early] = 0.0
    waiting = pipeline.advance(ws_ctx)
    before_join = [*submitted, ("finish", early)]
    if not parallel:
        before_join.append(("submit", "right"))
    assert events == before_join
    assert waiting.status == "running"
    assert set(waiting.job_ids) == _job_ids(ws_ctx, late)
    assert _calls(ws_ctx, "stage_inspect", "observable_measure") == [
        ("stage_inspect", "nvt"), ("stage_inspect", early),
        ("observable_measure", f"temperature_{early}_common")]

    elapsed[late] = 0.0
    joined = pipeline.advance(ws_ctx)
    assert events == [*before_join, ("finish", late), ("submit", "after")]
    assert joined.status == "running"
    assert set(joined.job_ids) == _job_ids(ws_ctx, "after")
    order = _calls(ws_ctx, "stage_run", "stage_inspect", "observable_measure")
    assert [row for row in order if row != ("stage_run", late)][-5:] == [
        ("stage_inspect", early), ("observable_measure", f"temperature_{early}_common"),
        ("stage_inspect", late), ("observable_measure", f"temperature_{late}_common"),
        ("stage_run", "after"),
    ]

    elapsed["after"] = 0.0
    finished = pipeline.advance(ws_ctx)
    assert finished.status == "complete"
    assert not finished.job_ids


@pytest.mark.parametrize("billed_seconds", [
    pytest.param(0.0, id="released"),
    pytest.param(300.0, id="spent"),
    pytest.param(None, id="late"),
])
def test_frontier_defers_only_while_budget_is_reserved(ws_ctx, monkeypatch, billed_seconds):
    compute = ws_ctx.config.compute
    compute.default_partition = "batch"
    compute.partitions["batch"] = PartitionCompute(
        cores_per_node=1, billed_per_node_h=12.0, max_walltime_min=5)
    ceiling = 1.1 if billed_seconds is None else 1.0
    mandate = _frontier_study(ws_ctx, following=False, ceiling=ceiling)
    events, elapsed = _hold_scheduler(ws_ctx, monkeypatch)
    elapsed_s = ws_ctx.backend.elapsed_s
    late_seconds = None

    def accounting(handle, spec):
        if "-deffnm" in spec.argv and billed_seconds is None:
            stage = spec.argv[spec.argv.index("-deffnm") + 1]
            if stage == "left":
                return late_seconds
        return elapsed_s(handle, spec)

    monkeypatch.setattr(ws_ctx.backend, "elapsed_s", accounting)

    def balance():
        return spent_under_mandates(ws_ctx.workspace, {mandate.digest}, ws_ctx.backend, compute)

    first = pipeline.advance(ws_ctx)
    assert first.status == "running"
    assert set(first.job_ids) == _job_ids(ws_ctx, "nvt")
    assert events == [("submit", "nvt")]

    elapsed["nvt"] = 0.0
    held = pipeline.advance(ws_ctx)
    expected = [("submit", "nvt"), ("finish", "nvt"), ("submit", "left")]
    assert held.status == "running"
    assert set(held.job_ids) == _job_ids(ws_ctx, "left")
    assert events == expected
    assert balance() == Spend(in_flight=1.0)

    still_held = pipeline.advance(ws_ctx)
    assert still_held.status == "running"
    assert still_held.job_ids == held.job_ids
    assert events == expected

    elapsed["left"] = 7.0 if billed_seconds is None else billed_seconds
    next_step = pipeline.advance(ws_ctx)
    expected.append(("finish", "left"))
    if billed_seconds != 0.0:
        assert next_step.status == "needs_researcher"
        assert next_step.stage == "right"
        assert not next_step.job_ids
        assert events == expected
        assert balance() == Spend(used=1.0)
    if billed_seconds is None:
        ws_ctx.workspace = Workspace.open(ws_ctx.workspace.root)
        left_id, = held.job_ids
        left = open_jobstore(ws_ctx.workspace).get(left_id)
        assert left.state is JobState.COMPLETED
        assert "core_h_billed" not in left.meta
        late_seconds = elapsed["left"]
        next_step = pipeline.advance(ws_ctx)
        assert open_jobstore(ws_ctx.workspace).get(left_id).meta["core_h_billed"] == 0.023
    if not billed_seconds:
        assert next_step.status == "running"
        assert set(next_step.job_ids) == _job_ids(ws_ctx, "right")
        assert events == [*expected, ("submit", "right")]
        assert balance() == Spend(used=0.023 if billed_seconds is None else 0.0, in_flight=1.0)


@pytest.mark.parametrize(("backend", "poll_seconds", "watch", "waits"), [
    ("slurm", None, None, [10, 30, 10, 30, 60, 60]),
    ("simulated", None, None, [1 / 6, 1 / 2, 1 / 6, 1 / 2, 1, 1]),
    ("slurm", 120, None, [20, 60, 20, 60, 120, 120]),
    ("slurm", None, {"next_check_s": None}, [10, 30, 10, 30, 60, 60]),
    ("slurm", None, {"next_check_s": 2}, [2] * 6),
])
def test_idle_live_work_is_polled_with_backoff_and_a_moved_job_at_once(
        ws_ctx, monkeypatch, backend, poll_seconds, watch, waits):
    live = iter([("a",)] * 3 + [("a", "b")] * 5 + [()])
    passes = iter([pipeline.Advance("running")] * 8 + [pipeline.Advance("complete")])
    slept = []
    monkeypatch.setattr(ws_ctx.backend, "name", backend)
    monkeypatch.setattr(pipeline, "live_jobs", lambda ws: next(live))

    def advance_once(ctx, digest, polls):
        polls["a"] = Observation(ok=True, summary="", watch=watch)
        return next(passes)

    monkeypatch.setattr(pipeline, "_advance_once", advance_once)
    monkeypatch.setattr(pipeline.time, "sleep", slept.append)
    result = pipeline.advance(ws_ctx, wait_seconds=float("inf"), poll_seconds=poll_seconds)
    assert (result.status, slept) == ("complete", pytest.approx(waits))


def test_advance_polls_both_siblings_before_returning_a_pending_watch(ws_ctx, monkeypatch):
    mandate = _frontier_study(ws_ctx, design="grouped")
    _, elapsed = _hold_scheduler(ws_ctx, monkeypatch)
    pipeline.advance(ws_ctx)
    elapsed["nvt"] = 0.0
    pipeline.advance(ws_ctx)
    left, = _job_ids(ws_ctx, "left")
    right, = _job_ids(ws_ctx, "right")
    event = {"event_id": "wake", "job_id": left, "digest": mandate.digest, "action": "wake",
             "terms": ["wake_no_step_share"], "evidence": {}}
    checks = []

    def status(ctx, request, *, active=False):
        job_id = request.job_id
        checks.append((job_id, request.wait_seconds, active))
        watch = {"pending": event if job_id == left and len(checks) > 2 else None,
                 "unavailable": {}, "next_check_s": None}
        return Observation(ok=True, summary="", job_id=job_id, state=JobState.RUNNING,
                           watch=watch)

    monkeypatch.setattr(pipeline, "job_status_of", status)
    result = pipeline.advance(ws_ctx, wait_seconds=5)

    assert checks == [(left, 0, True), (right, 0, True), (left, 0, True), (right, 0, True)]
    assert result.watch["pending"] == event


# (the candidate stage whose run crashes, each candidate's terminal status and its stages')
PLACEMENTS = [
    (None, {"a": ("completed", ["completed"] * 3), "b": ("completed", ["completed"] * 3)}),
    ("b_refine", {"a": ("completed", ["completed"] * 3),
                  "b": ("failed", ["failed", "missing", "missing"])}),
    ("a_release_2", {"a": ("failed", ["completed", "completed", "failed"]),
                     "b": ("completed", ["completed"] * 3)}),
]


@pytest.mark.parametrize("crashed,terminal", PLACEMENTS)
def test_every_candidate_reaches_a_terminal_status_before_the_reserved_map_opens(
        ws_ctx, crashed, terminal):
    from tests.conftest import sign

    from myrmidon.execution.study_context import workflow_context
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol
    from myrmidon.workflows.ligand_placement.scoring import (
        RigidRequest,
        pose_states,
        score_rigid,
    )

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    for half in ("half_1", "half_2"):
        (ws_ctx.workspace.root / f"{half}.mrc").write_bytes(b"a map")
    stages, candidates = [NVT_STAGE], {}
    for c in "ab":
        releases = [f"{c}_release_{n}" for n in (1, 2)]
        stages += [{**THEN, "name": f"{c}_refine", "starts_from": "nvt"},
                   *({**THEN, "name": r, "starts_from": f"{c}_refine",
                      "parallel_group": f"{c}_release"} for r in releases)]
        candidates[c] = {"refine": f"{c}_refine", "release": releases}
    assert write_study_protocol(ws_ctx, ProtocolStatement.model_validate({
        "system_files": [{"path": files["structure"], "kind": "structure"},
                         {"path": files["topology"], "kind": "topology"}],
        "hamiltonian": {"mm": "amber"}, "stages": stages,
        "workflow": {"kind": "ligand_placement", "design": {
            "candidates": candidates, "maps": "half_maps",
            "work_map": "half_1.mrc", "reserved_map": "half_2.mrc"}}})).ok
    assert write_mandate(ws_ctx, MandateStatement(question="Place the ligand",
                                                  ceiling_core_h=5000.0, model_fixes=0)).ok
    sign(ws_ctx)
    ws_ctx.backend.outcomes = lambda spec: (
        Failed(CRASHED) if spec.argv[spec.argv.index("-deffnm") + 1] == crashed
        else Completed(elapsed_s=0.0))

    seen = []
    for _ in range(12):
        result = pipeline.advance(ws_ctx)
        ws = ws_ctx.workspace
        design = read_protocol(ws).design_of("ligand_placement")
        held = design.terminal(pose_states(ws, design))
        rigid = score_rigid(ws_ctx, RigidRequest(assessment="0" * 64)).error.code
        seen.append((workflow_context(ws, read_protocol(ws))[0]["cryoem_pose"]["reserved_sealed"],
                     any(c["status"] == "running" for c in held.values()),
                     rigid == "RESERVED_MAP_SEALED"))
        if result.status != "running":
            break
    assert (result.status, {c: (h["status"], list(h["stages"].values()))
                            for c, h in held.items()}) == ("complete", terminal)
    # the reserved map stays sealed, to a script and to the rigid placements' scoring alike,
    # exactly while a candidate can still change
    assert all(sealed == running == rigid for sealed, running, rigid in seen)
    assert seen[-1] == (False, False, False)


# (the decisions recorded once both checks are collected, as (subject, choice), then whether
# the first check runs again; the choices listed at the second check for the first): the
# latest decision on a check's standing run, never one a later one replaced, one on another
# subject or one made before the check ran again
DECIDED = [
    ([], False, []),
    ([("check_a", "heat")], False, ["heat"]),
    ([("check_a", "anneal again"), ("check_a", "heat")], False, ["heat"]),
    ([("anneal_a", "heat")], False, []),
    ([("check_a", "heat")], True, []),
]


@pytest.mark.parametrize("decided,rerun,listed", DECIDED, ids=[
    "undecided", "decided", "replaced", "another-subject", "run-again-since"])
def test_a_check_lists_the_standing_decisions_of_the_other_checks_of_an_annealing(
        ws_ctx, decided, rerun, listed):
    from tests.conftest import planted_segments

    from myrmidon.core.evidence import DecisionRequest
    from myrmidon.core.simulation import SimulationSpec, write_protocol
    from myrmidon.core.studies import record_decision

    md = {"kind": "molecular_dynamics", "steps": 10}
    write_protocol(ws_ctx.workspace, SimulationSpec.model_validate({"stages": [
        stage for start in "ab" for stage in (
            {**md, "name": f"anneal_{start}", "annealing_factor": 0.9},
            {**md, "name": f"check_{start}", "ensemble": "NVE",
             "starts_from": f"anneal_{start}"})]}))
    for stage in ("anneal_a", "check_a", "anneal_b", "check_b"):
        planted_segments(ws_ctx, stage, [{"log": (f"{stage}/md.log", "ran\n")}])
    made = [record_decision(ws_ctx, DecisionRequest(
        category="protocol", subject=subject, choice=choice, by="model",
        basis="the drift per atom")).provenance_id for subject, choice in decided]
    if rerun:
        planted_segments(ws_ctx, "check_a", [{"log": ("check_a/2/md.log", "ran\n")}])
    found = pipeline.decided_checks(ws_ctx, "check_b")
    assert [(d["check"], d["annealing"], d["choice"], d["by"], d["basis"], d["event"],
             [row.name for row in d["rows"]]) for d in found] == [
        ("check_a", "anneal_a", choice, "model", "the drift per atom", made[-1],
         ["anneal_a", "check_a"]) for choice in listed]
    assert pipeline.decided_checks(ws_ctx, "check_a") == []


# (the candidates frozen: (revision, the design it was frozen under: the protocol's or
# another), whether a bundled file was edited since) -> how the walk stands before the
# validation arms: one candidate, of this design, its bundle as frozen, is the one approved
@pytest.mark.parametrize("frozen,edited,status", [
    ([("fit_001.r0", "own")], False, None),
    ([("fit_001.r0", "")], False, None),
    ([], False, "needs_researcher"),
    ([("fit_001.r0", "own"), ("fit_002.r0", "own")], False, "needs_researcher"),
    ([("fit_001.r0", "another")], False, "needs_researcher"),
    ([("fit_001.r0", "own")], True, "needs_researcher"),
])
def test_a_sealed_evaluation_waits_on_the_researcher_when_its_candidate_is_not_the_one_approved(
        ws_ctx, frozen, edited, status):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.fitting import (
        FinalComparison,
        ForceErrors,
        FrozenEvaluationSummary,
        digest,
    )
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec

    ws = ws_ctx.workspace
    spec = SimulationSpec.model_validate({
        "stages": [NVT_STAGE], "workflow": {"kind": "force_matching", "design": {
            "targets": ["LIG"], "net_charge": 0, "applicability": "one ligand, unbound",
            "endpoint": {"atoms": "target_heavy", "metric": "force_rmse",
                         "required_improvement": 0.1}, "stages": ["charges"]}}})
    designs = {"own": digest(spec.workflow.design.model_dump(mode="json")), "another": "0" * 64,
               "": ""}
    top = ws.root / "bundle" / "cand.top"
    top.parent.mkdir()
    top.write_text("; candidate\n")
    errors = ForceErrors(frames=1, force_rmse=1.0, relative_force_rmse=0.1)
    for fit, design in frozen:
        ws.ledger.append(ProvenanceEvent(
            tool="force_matching_evaluate", result=FrozenEvaluationSummary(
                dataset="d", final_sha256=["x"], design_digest=designs[design],
                selected_fit=fit, parent_topology_sha256="p", topology="bundle/cand.top",
                bundle="bundle", bundle_files={"cand.top": sha256_file(top)},
                bundle_manifest_sha256="m", final_frames=1,
                final=[FinalComparison(group="all", parent=errors, candidate=errors)])))
    if edited:
        top.write_text("; edited by hand\n")

    held = pipeline._sealed_evaluation(ws_ctx, spec)
    assert (held.status if held else None) == status
