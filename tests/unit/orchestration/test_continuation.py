"""tick: the unattended runner under a mandate. It collects what ended, reruns a failure as
the mandate allows, wakes the model to fix what still fails, and parks a question for the
researcher when nothing else moves."""
import pytest
from tests.conftest import failing_first, script_writer, sign, structure_mandate

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import SimulatedBackend


def _rerun(ctx, tool, params):
    """An identical rerun, made as the tool's call is."""
    return REGISTRY.call(tool, ctx, params)


def _refused(ctx, tool, params):
    """A rerun the backend refused for a cause of its own, not the researcher's."""
    from myrmidon.core.observation import failed

    return failed("BACKEND_SUBMIT_FAILED", "the scheduler refused the submission")


def _ticks_until(ws_ctx, wake, limit=60, rerun=_rerun):
    """Tick until the study is done, parked or blocked; the last report."""
    import time

    from myrmidon.orchestration.continuation import tick

    for _ in range(limit):
        report = tick(ws_ctx, wake=wake, rerun=rerun)
        if report.done or report.parked or report.blocked:
            return report
        time.sleep(0.2)
    raise AssertionError(f"no tick settled: {report.render()}")


def _recorded(ws):
    import json

    state = json.loads((ws.state_dir / "recovery.json").read_text())
    index = ws.state_dir / "wakes" / "index.jsonl"
    wakes = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() \
        else []
    return state, [w for w in wakes if w["event"] == "ended"]


def _unattended(ws_ctx, fails, reruns=1, fixes=0):
    """An approved mandate that reruns a failed job ``reruns`` times and wakes the model to fix
    one ``fixes`` times, and a script job of the researcher's that fails ``fails`` times
    before it completes: its submission."""
    ws = ws_ctx.workspace
    structure_mandate(ws_ctx, reruns=reruns, model_fixes=fixes,
                      observables={"the count": {}})
    sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "flaky.py").write_text("open('tries.txt', 'a').write('x')\n")
    ws_ctx.backend = SimulatedBackend(failing_first(fails), [script_writer(["tries.txt"])])
    poll = ws_ctx.backend.poll

    def observed(handle, spec, **kwargs):
        status = poll(handle, spec, **kwargs)
        if status.state == "FAILED":
            status.detail = "sacct: NODE_FAIL|1:0"
        return status

    ws_ctx.backend.poll = observed
    ws_ctx.person = "researcher"
    first = REGISTRY.call("script_run", ws_ctx, {
        "script": "analysis/flaky.py", "kind": "glue", "outputs": ["tries.txt"],
        "walltime_min": 30})
    assert first.ok and first.job_id, first.summary
    ws_ctx.person = None
    return first


def _woken(ws_ctx):
    """A wake that does what a model would: a fix wake fixes nothing, any other reports."""
    import json

    from myrmidon.orchestration.continuation import WakeResult

    def wake(prompt, directory, turns):
        started = json.loads((directory / "index.jsonl").read_text().splitlines()[-1])
        if not started["fix"]:  # a fix wake that fixes nothing leaves the study idle
            REGISTRY.call("study_report", ws_ctx, {})
        transcript = directory / f"{started['prompt_sha256'][:8]}.jsonl"
        transcript.write_text(prompt)
        return WakeResult(transcript, "completed")
    return wake


def _settled(ws_ctx, rerun=_rerun):
    """(the reruns made, the fix wakes, whether a question is parked) once ticks settle."""
    report = _ticks_until(ws_ctx, _woken(ws_ctx), rerun=rerun)
    state, wakes = _recorded(ws_ctx.workspace)
    return sum(state["reruns"].values()), sum(w["fix"] for w in wakes), bool(report.parked)


def test_a_mandate_with_nothing_submitted_is_done_without_a_rerun(ws_ctx):
    structure_mandate(ws_ctx, reruns=1, model_fixes=0, observables={"the count": {}})
    sign(ws_ctx)
    assert _settled(ws_ctx) == (0, 0, False)


# (failures before a success, the model fixes the mandate allows, how a rerun is made) -> the
# reruns made, the fix wakes, whether a question is parked. A failure is rerun once; what still
# fails, or whose rerun did not go through, wakes the model when the mandate allows a fix, and
# a wake that leaves nothing running and no report is a question.
TICKED = [(1, 0, _rerun, 1, 0, False), (5, 1, _rerun, 1, 1, True), (5, 0, _rerun, 1, 0, True),
          (5, 1, _refused, 0, 1, True)]


@pytest.mark.parametrize("fails,fixes,rerun,made,fix_wakes,parked", TICKED)
def test_a_tick_collects_reruns_and_wakes_the_agent_under_the_mandate(
        ws_ctx, fails, fixes, rerun, made, fix_wakes, parked):
    _unattended(ws_ctx, fails, fixes=fixes)
    assert _settled(ws_ctx, rerun) == (made, fix_wakes, parked)


def test_a_failure_the_agent_collected_is_handled_once(ws_ctx):
    """Collected by the agent, the failure is not rerun by a tick; the fix wake still comes."""
    first = _unattended(ws_ctx, 5, fixes=1)
    REGISTRY.call("job_status", ws_ctx, {"job_id": first.job_id, "wait_seconds": 30})
    assert _settled(ws_ctx) == (0, 1, True)


def test_every_failed_collection_is_recorded_as_handled(ws_ctx):
    _unattended(ws_ctx, 5, fixes=1)
    _settled(ws_ctx)
    failed = [e.event_id for e in ws_ctx.workspace.ledger.events()
              if e.tool == "job_status" and e.kind == "call" and not e.ok]
    assert sorted(_recorded(ws_ctx.workspace)[0]["handled"]) == sorted(failed)


def test_a_cancelled_job_is_left_as_it_is(ws_ctx):
    first = _unattended(ws_ctx, 5)
    ws_ctx.person = "researcher"
    assert REGISTRY.call("job_cancel", ws_ctx, {"job_id": first.job_id}).ok
    ws_ctx.person = None
    assert _settled(ws_ctx) == (0, 0, False)


@pytest.fixture
def parked(ws_ctx):
    """A study whose failure outlasted its rerun and its fix: a question waits."""
    _unattended(ws_ctx, 5, fixes=1)
    assert _settled(ws_ctx)[2]
    return ws_ctx


def test_continue_grants_one_more_wake(parked):
    from myrmidon.orchestration.continuation import Inbox

    inbox = Inbox(parked.workspace.root)
    before = len(_recorded(parked.workspace)[1])
    inbox.answer(inbox.open_questions()[-1].entry_id, "continue", by="researcher")
    _ticks_until(parked, _woken(parked))
    state, wakes = _recorded(parked.workspace)
    assert (state["granted"], len(wakes)) == (1, before + 1)


def test_stop_ends_the_mandates_unattended_run(parked):
    from myrmidon.orchestration.continuation import Inbox, tick

    inbox = Inbox(parked.workspace.root)
    inbox.answer(inbox.open_questions()[-1].entry_id, "stop", by="researcher")
    before = len(_recorded(parked.workspace)[1])
    report = tick(parked, wake=_woken(parked))
    state, wakes = _recorded(parked.workspace)
    assert (bool(report.blocked), state["stopped"], len(wakes)) == (True, True, before)


def test_a_revised_mandate_once_approved_starts_afresh(parked):
    """The old failures stay handled: the revision reruns nothing of them."""
    from myrmidon.orchestration.continuation import Inbox, tick

    inbox = Inbox(parked.workspace.root)
    inbox.answer(inbox.open_questions()[-1].entry_id, "stop", by="researcher")
    tick(parked, wake=_woken(parked))
    structure_mandate(parked, reruns=1, model_fixes=1, ceiling_core_h=20.0, revise=True,
             reason="a larger ceiling", observables={"the count": {}})
    sign(parked)
    revised = tick(parked, wake=_woken(parked))
    assert (revised.blocked, revised.reran, _recorded(parked.workspace)[0]["stopped"]) == (
        "", [], False)


def test_without_a_wake_model_the_researcher_is_told_once(ws_ctx):
    """A failure waiting on the agent, with no model to wake, is one notice, not one a
    tick."""
    from myrmidon.orchestration.continuation import Inbox, tick

    ws = ws_ctx.workspace
    structure_mandate(ws_ctx, reruns=0, model_fixes=2)
    sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "fail.py").write_text("raise RuntimeError('stops')\n")
    ws_ctx.backend = SimulatedBackend(failing_first(99), [script_writer(["none.txt"])])
    ws_ctx.person = "researcher"
    job = REGISTRY.call("script_run", ws_ctx, {"script": "analysis/fail.py", "kind": "glue",
                                               "outputs": ["none.txt"],
                                               "walltime_min": 30}).job_id
    REGISTRY.call("job_status", ws_ctx, {"job_id": job, "wait_seconds": 30})
    ws_ctx.person = None
    for _ in range(4):
        tick(ws_ctx)
    assert len(Inbox(ws.root).notices()) == 1


@pytest.mark.parametrize("ok", [False, True])
def test_a_collection_is_known_by_its_reference(ws_ctx, ok):
    from myrmidon.core.lineage import COLLECTS
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.continuation import _collections

    collected = ProvenanceEvent(tool="another_collector", ok=ok,
                                knowledge_refs=[COLLECTS + "ev-submission"])
    ws_ctx.workspace.ledger.append(collected)
    # A failed attempt with no submission lineage, and a poll, assert no collection.
    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="job_status", ok=False))
    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="job_status", kind="observe"))
    assert [event.event_id for event in _collections(ws_ctx.workspace)] == [collected.event_id]


def test_a_report_is_current_only_when_its_declared_output_follows_collection(ws_ctx, monkeypatch):
    from dataclasses import replace

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import COLLECTS
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.continuation import _reported

    ws = ws_ctx.workspace
    spec, fn, step = REGISTRY._tools["study_report"]
    monkeypatch.setitem(REGISTRY._tools, "other_report",
                        (replace(spec, name="other_report"), fn, step))
    ws.ledger.append(ProvenanceEvent(tool="study_report"))
    assert not _reported(ws)  # a successful call alone asserts no written report
    report = ws.root / "report.md"
    report.write_text("results")
    output = ArtifactRef.from_path(report, "report", ws.root)
    ws.ledger.append(ProvenanceEvent(tool="other_report", outputs=[output]))
    assert _reported(ws)
    ws.ledger.append(ProvenanceEvent(tool="another_collector", ok=False,
                                    knowledge_refs=[COLLECTS + "ev-submission"]))
    assert not _reported(ws)
