"""A study worked by a lead session between two independent reviews, with scripted models:
no network, no LLM, nothing booked."""

import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from tests.conftest import planted_segments, sign, structure_mandate
from tests.unit.orchestration.test_report import (
    PRIMARY,
    THREE_FIGURES,
    _claimed_study,
    _figure_replaced,
    _figures,
    _measured_again,
    _report_edited,
    _single_state_study,
    large_digest,
)
from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, HTTPError, scripted
from tests.unit.server.agent.test_transcript import Provider
from tests.unit.workflows.test_force_matching import (
    _calibration_figures,
    _calibration_study,
    recorded_calibration,
)

from myrmidon.config import RoleSettings
from myrmidon.core import mandate as mandates
from myrmidon.core.simulation import read_protocol, write_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import PROTOCOL_FILE
from myrmidon.errors import MyrmidonError
from myrmidon.orchestration import pipeline, prompts
from myrmidon.orchestration.conductor import (
    CRITIC_OPENING_CHARS,
    DRAFT_CHARS,
    POST_ANALYSIS_REFEREE_PROMPT,
    PRE_SPEND_CRITIC_PROMPT,
    QUESTION_HEAD,
    previous_session,
    review_section,
)
from myrmidon.orchestration.prompts import workflow_system_prompt
from myrmidon.orchestration.report import (
    RECORD_SECTIONS,
    report_for_request,
    review_snapshot,
)
from myrmidon.server.agent.transcript import Transcript, model_calls, tool_activity
from myrmidon.server.agent.workflow import LEAD_EPISODE, WorkflowRunner, run_critic
from myrmidon.workflows.force_matching.evidence import GUIDE as CALIBRATION_GUIDE
from myrmidon.workflows.qmmm.evidence import GUIDE

PROMPTS = {"pre_spend": PRE_SPEND_CRITIC_PROMPT, "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}
QUESTION = "Which atoms hold the ion in the resting state?"
#: the most characters a request of the lead's analysis takes on a long study's digest: the
#: digest in brief (``DIGEST_SUMMARY_CHARS``) with the record, the situation and the guides
SYNTHESIS_CHARS = 30_000
#: the bytes a PNG file opens with
PNG = prompts.IMAGE_SIGNATURES["image/png"]


def says(decision, *issues):
    """A critic's closing answer."""
    return FakeMessage(content=json.dumps({"decision": decision, "issues": list(issues)}))


def did(text="Done."):
    """The lead's closing answer of a phase."""
    return FakeMessage(content=text)


def _text(message: dict) -> str:
    """A request's text, whether or not images are shown with it."""
    content = message["content"]
    return content if isinstance(content, str) else content[0]["text"]


def _events(directory: Path, episode_id: str) -> list[dict]:
    return Transcript(directory, episode_id=episode_id).events()


def _proposed(ctx, **mandate_terms) -> str:
    """A study whose mandate is written and whose protocol states one state's design, its
    stages run and measured; the production's run."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    mandate, _ = structure_mandate(ctx, **mandate_terms)
    assert mandate.ok
    run = _single_state_study(ctx)
    ws = ctx.workspace
    spec = read_protocol(ws)
    write_protocol(ws, spec.model_copy(update={"observables": {
        name: stated for name, stated in spec.observables.items() if name != "never"}}))
    for stage in spec.stages:
        path = ws.root / f"{stage.name}.inspect.json"
        path.write_text("{}")
        ws.ledger.append(ProvenanceEvent(
            tool="stage_inspect", params={"stage": stage.name},
            outputs=[ArtifactRef.from_path(path, "inspection", ws.root)]))
    return run


def _approved(ctx):
    """The researcher's yes to the mandate, the study's measurements so far recorded as
    made under it."""
    ledger = ctx.workspace.ledger.path
    made = [json.loads(line) for line in ledger.read_text().splitlines()]
    sign(ctx)
    approval = ledger.read_text().splitlines()[-1]
    ledger.write_text("".join(
        json.dumps({**event, "mandate": json.loads(approval)["mandate"]}) + "\n"
        for event in made) + approval + "\n")


def _drafted(ctx, monkeypatch, approved=True, reported=True, signature=b"", run=""):
    """A single state's study as its lead leaves it for the referee: the mandate approved,
    the runs measured, the design's three figures saved and the report written. The
    figures' files hold their names, which a session shows as images where ``signature``
    is what its PNGs are to open with. The figures' paths, by kind."""
    run = run or _proposed(ctx)
    if approved:
        _approved(ctx)
    paths = _figures(ctx.workspace, run, THREE_FIGURES)
    if reported:
        written = REGISTRY.call("study_report", ctx, {"claims": [PRIMARY]})
        assert written.ok, written.summary
    monkeypatch.setitem(prompts.IMAGE_SIGNATURES, "image/png", signature)
    return paths


APPROVE = '{"decision": "approve", "issues": []}'
# (the critic's closing answer; the decision read from it; how many issues the verdict
# carries; why it states no verdict that stands). A decision object in a code fence, or with
# commentary after it, is read. An answer with no verdict that can be read has not approved,
# and says so in one issue: none stated, one cut off — whatever complete object it holds —
# one that is not of the schema, or two that disagree
VERDICTS = [
    (APPROVE, "approve", 0, ""),
    ('The QM region cuts the ring {see qm_region}.\n```json\n{"decision": "revise", '
     '"issues": ["C4 is outside the QM region", "no matched start"]}\n```', "revise", 2, ""),
    ('{"decision": "needs_researcher", "issues": ["no pKa evidence for LYS"]}',
     "needs_researcher", 1, ""),
    (f"```json\n{APPROVE}\n```\nThe figures {{all three}} were shown.", "approve", 0, ""),
    (f"{APPROVE}\n{APPROVE}", "approve", 0, ""),
    ("The setup looks sound to me.", "revise", 1, "no_verdict"),
    ('["approve"]', "revise", 1, "no_verdict"),
    (None, "revise", 1, "no_verdict"),
    ('{"decision": "approve", "issues": [', "revise", 1, "incomplete"),
    (f'{{"decision": "revise", "issues": ["as the lead said: {APPROVE}', "revise", 1,
     "incomplete"),
    (f'{APPROVE}\nOn reflection: {{"decision": "revise", "issues": ["no mat', "revise", 1,
     "incomplete"),
    ('{"decision": "accept"}', "revise", 1, "invalid"),
    ('{"decision": "approve", "issues": "none"}', "revise", 1, "invalid"),
    (f'{APPROVE}\n{{"decision": "approved"}}', "revise", 1, "invalid"),
    (f'{{"decision": "revise", "issues": ["no matched start"]}}\n{APPROVE}', "revise", 1,
     "contradictory"),
]


def test_a_review_asked_with_no_question_reads_the_mandates(ws_ctx, tmp_path):
    from myrmidon.core.mandate import read_mandate

    _proposed(ws_ctx)
    sent, answer = [], scripted(says("approve"))

    def critic(model, messages, tools, **kwargs):
        sent.append(_text(messages[1]))
        return answer(model, messages, tools, **kwargs)

    run_critic("fake", ws_ctx, checkpoint="pre_spend", completion_fn=critic,
               transcript_dir=tmp_path / "eps")
    assert sent[0].startswith(QUESTION_HEAD + read_mandate(ws_ctx.workspace).question)


@pytest.mark.parametrize("answer,decision,issues,unread", VERDICTS)
def test_a_critic_answer_is_read_as_its_verdict_or_as_a_request_to_revise(
        ws_ctx, tmp_path, answer, decision, issues, unread):
    verdict = run_critic("fake", ws_ctx, checkpoint="pre_spend", prompt=QUESTION,
                         completion_fn=scripted(FakeMessage(content=answer)),
                         transcript_dir=tmp_path / "eps")
    assert (verdict.checkpoint, verdict.decision, len(verdict.issues), verdict.unread) \
        == ("pre_spend", decision, issues, unread)


# (each review's decision in order; whether the study's mandate is approved; how the workflow ends;
# the lead's phases worked; the checkpoint of each review). One revision a checkpoint
BOUNDS = [
    (["approve", "approve"], True, "completed", 1, ["pre_spend", "post_analysis"]),
    (["revise", "approve", "approve"], True, "completed", 2,
     ["pre_spend", "pre_spend", "post_analysis"]),
    (["revise", "revise"], True, "needs_researcher", 2, ["pre_spend", "pre_spend"]),
    (["needs_researcher"], True, "needs_researcher", 1, ["pre_spend"]),
    (["approve"], False, "needs_researcher", 1, ["pre_spend"]),
    (["approve", "revise", "approve"], True, "completed", 2,
     ["pre_spend", "post_analysis", "post_analysis"]),
    (["approve", "revise", "revise"], True, "needs_researcher", 2,
     ["pre_spend", "post_analysis", "post_analysis"]),
    (["approve", "needs_researcher"], True, "needs_researcher", 1,
     ["pre_spend", "post_analysis"]),
]


@pytest.mark.parametrize("decisions,approved,status,phases,checkpoints", BOUNDS)
def test_a_review_gets_one_revision_and_what_it_still_refuses_goes_to_the_researcher(
        ws_ctx, tmp_path, monkeypatch, decisions, approved, status, phases, checkpoints):
    _drafted(ws_ctx, monkeypatch, approved)
    runner = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps", images=True,
        lead_completion_fn=scripted(*[did() for _ in range(phases)]),
        critic_completion_fn=scripted(*[says(d, "an issue") for d in decisions]))
    result = runner.run(QUESTION)
    assert (result.status, len(result.lead_episodes), result.awaits_approval) \
        == (status, phases, not approved)
    assert [(v.checkpoint, v.decision) for v in result.critic_verdicts] \
        == list(zip(checkpoints, decisions, strict=True))
    assert result.workspace == str(ws_ctx.workspace.root)


@pytest.mark.parametrize("checkpoint", ["pre_spend", "post_analysis"])
@pytest.mark.parametrize("decisions", [("revise", "revise"), ("needs_researcher",)])
def test_review_limit_survives_resume_on_unchanged_evidence(
        ws_ctx, tmp_path, monkeypatch, checkpoint, decisions):
    eps = tmp_path / "eps"
    if checkpoint == "pre_spend":
        _proposed(ws_ctx)
        verdicts = decisions
    else:
        _drafted(ws_ctx, monkeypatch)
        verdicts = ("approve", *decisions)
    runner = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=scripted(did(), did()),
        critic_completion_fn=scripted(*(says(d, "the evidence is insufficient")
                                         for d in verdicts)))
    first = runner.run(QUESTION)
    assert first.status == "needs_researcher"
    assert [v.decision for v in first.critic_verdicts if v.checkpoint == checkpoint] == [
        *decisions]
    original = review_snapshot(ws_ctx, checkpoint)["digest"]

    def unexpected(*args, **kwargs):
        pytest.fail("the unchanged evidence already exhausted this checkpoint")

    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=unexpected,
        critic_completion_fn=unexpected).run(QUESTION, resume=True)
    assert resumed.status == "needs_researcher"
    assert resumed.lead_episodes == resumed.critic_verdicts == []
    assert review_snapshot(ws_ctx, checkpoint)["digest"] == original
    # a reply answers a review of the report alone: a proposal's stop stands, with no
    # model call and nothing recorded
    if checkpoint == "pre_spend":
        recorded = len(list(ws_ctx.workspace.ledger.events()))
        with pytest.raises(MyrmidonError):
            WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=unexpected,
                           critic_completion_fn=unexpected).run(
                QUESTION, resume=True, reply="proceed as proposed")
        assert len(list(ws_ctx.workspace.ledger.events())) == recorded
        assert review_snapshot(ws_ctx, checkpoint)["digest"] == original


def test_an_interrupted_revision_is_finished_and_reviewed_when_the_workflow_runs_again(
        ws_ctx, tmp_path):
    """The lead's revision is interrupted after it changed the proposal. Run again, with no
    flag, the workflow carries the study on in a new session of the lead, which holds one
    request (the study's record and the revision): the lead finishes the revision the
    critic asked for, and the critic reviews the proposal as it now stands, within the one
    revision allowed; nothing is reviewed twice."""
    _proposed(ws_ctx)
    eps = tmp_path / "eps"
    opening, finished, histories = scripted(did()), scripted(did()), []

    def edit(model, messages, tools, **kwargs):
        if not any(e["kind"] == "review_revision" for e in Transcript(
                eps, episode_id="lead").events()):
            return opening(model, messages, tools, **kwargs)
        _restated(ws_ctx)
        raise KeyboardInterrupt

    def finish(model, messages, tools, **kwargs):
        histories.append(sum(m["role"] == "user" for m in messages))
        return finished(model, messages, tools, **kwargs)

    interrupted = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=edit,
                                 critic_completion_fn=scripted(says("revise", "sampling"))
                                 ).run(QUESTION)
    asked = [e.get("issues") for e in Transcript(eps, episode_id="lead").events()
             if e["kind"] == "review_revision"]
    carried = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=finish,
                             critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    again = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                           critic_completion_fn=scripted()).run(QUESTION)
    assert (interrupted.status, asked, histories) == ("stopped", [["sampling"]], [1])
    assert (carried.status, carried.awaits_approval, len(carried.lead_episodes),
            [(v.decision, v.digest) for v in carried.critic_verdicts]) == (
        "needs_researcher", True, 1, [("approve", review_snapshot(ws_ctx, "pre_spend")["digest"])])
    assert (again.status, again.awaits_approval, again.lead_episodes, again.critic_verdicts) == (
        "needs_researcher", True, [], [])


def test_a_setup_the_lead_endpoint_stalled_is_asked_again_when_the_workflow_runs_again(
        ws_ctx, tmp_path):
    """A lead whose endpoint fails on every retry leaves the setup undone: the workflow stops
    with the endpoint's status as its blocker, and the next run asks the setup again before
    any review."""
    _proposed(ws_ctx)
    eps = ws_ctx.workspace.state_dir / "sessions"

    def down(model, messages, tools, **kwargs):
        raise HTTPError(529, "overloaded")

    stalled = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=down,
                             critic_completion_fn=scripted()).run(QUESTION)
    again = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
                           critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert (stalled.status, [e.error_status for e in stalled.lead_episodes],
            stalled.blocker == stalled.lead_episodes[0].error, stalled.critic_verdicts) == (
        "stopped", [529], True, [])
    assert (again.status, again.awaits_approval, len(again.lead_episodes),
            [v.decision for v in again.critic_verdicts]) == (
        "needs_researcher", True, 1, ["approve"])


def test_a_critic_endpoint_that_fails_stops_the_workflow_until_it_runs_again(ws_ctx, tmp_path):
    """A critic whose endpoint fails on every retry makes no review: the workflow stops with
    the endpoint's status and records no refusal, so the next run asks the critic again."""
    _proposed(ws_ctx)
    eps = tmp_path / "eps"

    def down(model, messages, tools, **kwargs):
        raise HTTPError(503, "service unavailable")

    failed = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
                            critic_completion_fn=down).run(QUESTION)
    stops = [e for e in Transcript(eps, episode_id="lead").events() if e["kind"] == "review_stop"]
    later = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                           critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert (failed.status, [v.unread for v in failed.critic_verdicts], stops) == (
        "stopped", ["no_verdict", "no_verdict"], [])
    assert (later.status, later.awaits_approval, [v.decision for v in later.critic_verdicts]) == (
        "needs_researcher", True, ["approve"])


def test_a_critic_shares_no_history_with_the_lead_and_reaches_no_tool_that_changes_a_study(
        ws_ctx, tmp_path, monkeypatch):
    eps = tmp_path / "eps"
    _drafted(ws_ctx, monkeypatch)
    before = len(list(ws_ctx.workspace.ledger.events()))
    reach = FakeMessage(tool_calls=[
        FakeToolCall("protocol_write", {"stages": []}, "c1"),
        FakeToolCall("stage_run", {"stage": "nvt"}, "c2"),
        FakeToolCall("decision_record", {"category": "analysis"}, "c3")])
    runner = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=scripted(did("The proposal is ready."), did("The draft is ready.")),
        critic_completion_fn=scripted(reach, says("approve"), says("approve")))
    result = runner.run(QUESTION)
    assert result.status == "completed"
    first = _events(eps, result.critic_verdicts[0].episode_id)
    assert [(e["tool"], e.get("error")) for e in first if e["kind"] == "tool_call"] == [
        ("protocol_write", "unknown-tool"), ("stage_run", "unknown-tool"),
        ("decision_record", "unknown-tool")]
    # the study holds nothing new beyond the proposal's verdict the workflow records
    assert len([e for e in ws_ctx.workspace.ledger.events()
                if e.tool != "proposal_review"]) == before
    lead = model_calls(_events(eps, LEAD_EPISODE))[-1]["messages"]
    for verdict in result.critic_verdicts:
        opened = model_calls(_events(eps, verdict.episode_id))[0]["messages"]
        assert [m["role"] for m in opened] == ["system", "user"]
        assert opened[0]["content"] == PROMPTS[verdict.checkpoint]
        assert not [m for m in opened if m in lead]
        assert review_section(verdict.checkpoint) in _text(opened[1])
    # the pre-spend critic is given the proposal as the approval shows it in detail, within
    # the bound of its opening message
    ws = ws_ctx.workspace
    proposal = _text(model_calls(_events(eps, result.critic_verdicts[0].episode_id))[0][
        "messages"][1])
    shown = mandates.view(ws, mandates.read_mandate(ws), detail=True)["text"]
    assert shown.split("\nREVIEW ")[0] in proposal
    assert len(proposal) < CRITIC_OPENING_CHARS
    # the lead's transcript records the turns each review used and how its session ended
    assert [(e["checkpoint"], e["n_turns"], e["stop_reason"])
            for e in _events(eps, LEAD_EPISODE) if e["kind"] == "review_episode"] == [
        (v.checkpoint, v.n_turns, v.stop_reason.value) for v in result.critic_verdicts]
    assert [v.n_turns for v in result.critic_verdicts] == [2, 1]
    assert ws_ctx.config.tool_profile == "study"


# the lead's model calls, the critic's tokens and the operator's turns the settings ask for,
# the caller's own lead turns; the limits each role is held to: the settings only lower them
@pytest.mark.parametrize("asked,max_turns,held_to", [
    ((7, 300_000, 5), None, (7, 300_000, 5)),
    ((7, 300_000, 5), 3, (3, 300_000, 5)),
    ((70, 4_000_000, 50), None, (40, 400_000, 20))])
def test_each_role_is_held_to_its_own_settings(ws_ctx, tmp_path, monkeypatch, asked, max_turns,
                                               held_to):
    _drafted(ws_ctx, monkeypatch)
    lead_calls, critic_tokens, operator_turns = asked
    ws_ctx.config.roles = {
        "lead": RoleSettings(limits={"model_calls": lead_calls}, skills=["trajectory-analysis"]),
        "critic": RoleSettings(limits={"model_calls": 2, "session_tokens": critic_tokens}),
        "operator": RoleSettings(limits={"model_calls": operator_turns})}
    ws_ctx.config.session.max_episode_tokens = 400_000
    eps = tmp_path / "eps"
    runner = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, max_turns=max_turns, images=True,
        lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"), says("approve")))
    assert runner.run(QUESTION).status == "completed"
    calls, tokens, turns = held_to
    assert runner.operator_turns == turns
    held = [(e["role"], e["limits"]["model_calls"], e["limits"]["session_tokens"])
            for e in _events(eps, LEAD_EPISODE) if e["kind"] == "role_assignment"]
    assert held == [("lead", calls, 400_000), ("critic", 2, tokens), ("critic", 2, tokens)]
    opening, = model_calls(_events(eps, LEAD_EPISODE))[0]["tools"]
    assert opening["function"]["parameters"]["properties"]["skill"]["enum"] == [
        "trajectory-analysis"]


BOUND = {"claim": "the ligand stays bound", "status": "supported", "deliverables": ["rmsd"]}


# (what the ledger records as the parameters of the call that wrote the report, whether a
# request to correct the report carries that call): recorded parameters the tool does not
# take as they stand leave the request the report's text, and the request says so
@pytest.mark.parametrize("recorded, carried", [
    ({"claims": [BOUND]}, True),
    ({"claims": [{**BOUND, "status": "a status the tool does not take"}]}, False),
])
def test_a_request_carries_a_written_reports_call_where_its_record_reads(
        ws_ctx, recorded, carried):
    from myrmidon.core.provenance import new_event_id
    from myrmidon.orchestration.conductor import _CALL_UNREAD, standing_report

    _claimed_study(ws_ctx.workspace, 42.0, None)
    assert REGISTRY.call("study_report", ws_ctx, {"claims": [BOUND]}).ok
    ledger = ws_ctx.workspace.ledger
    wrote = next(e for e in reversed(list(ledger.events())) if e.tool == "study_report")
    ledger.append(wrote.model_copy(update={"event_id": new_event_id(), "params": recorded}))
    request = standing_report(ws_ctx, "report.md", written=True)
    text = _CALL_UNREAD.format(path="report.md") + standing_report(ws_ctx, "report.md")
    assert (request == text) is not carried


def test_referee_revision_collects_its_analysis_job_before_review(ws_ctx, tmp_path, monkeypatch):
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import SimulatedBackend
    from myrmidon.orchestration.report import StudyReportRequest

    _drafted(ws_ctx, monkeypatch)
    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    monkeypatch.setattr(pipeline, "_walk_stage", lambda *args, **kwargs: ("", None, None))

    def finish_script(spec, outcome):
        (spec.cwd / "checks.json").write_text('{"check": 1}')
        return 0

    ws_ctx.backend = SimulatedBackend(writers=[finish_script])
    analysis = FakeMessage(tool_calls=[FakeToolCall("script_run", {
        "code": "open('checks.json', 'w').write('{\"check\": 1}')",
        "kind": "analysis", "results": "checks.json", "walltime_min": 6,
    })])
    report = FakeMessage(tool_calls=[FakeToolCall("study_report", {"claims": [PRIMARY]})])
    answer_lead = scripted(did(), analysis, did(), report, did())
    submitted, opened = [], []

    def lead(model, messages, tools, **kwargs):
        if not submitted and store.list():
            (job,) = store.list(pending_only=True)
            submitted.append(job.job_id)
        if len(messages) == 2:
            opened.append(messages[1]["content"])
        return answer_lead(model, messages, tools, **kwargs)

    answer_critic = scripted(says("approve"), says("revise", "run the additional analysis"),
                             says("approve"))
    requests = []

    def critic(model, messages, tools, **kwargs):
        requests.append(model)
        if len(requests) == 3:
            (job_id,) = submitted
            job = store.get(job_id)
            if store.list(pending_only=True) or not job.meta.get("collected"):
                pytest.fail("the referee was called before the analysis job was collected")
            assert job.state.value == "COMPLETED"
            assert (job.spec.cwd / "checks.json").is_file()
            assert review_snapshot(ws_ctx, "post_analysis")["report"]["status"] == "current"
        return answer_critic(model, messages, tools, **kwargs)

    result = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps", images=True,
        lead_completion_fn=lead, critic_completion_fn=critic).run(QUESTION)
    assert result.status == "completed", result.blocker
    assert [v.decision for v in result.critic_verdicts] == ["approve", "revise", "approve"]
    assert len(submitted) == 1
    assert result.live_job_ids == []
    # the revision's request holds what the report call gave, as that call takes it
    revision = opened[1]
    given, _ = json.JSONDecoder().raw_decode(revision[revision.index('{"narrative"'):])
    assert StudyReportRequest(**given) == StudyReportRequest(claims=[PRIMARY])


def test_resume_routes_by_current_approval_and_evidence(
        ws_ctx, tmp_path, monkeypatch):
    eps = tmp_path / "eps"
    run = _proposed(ws_ctx)
    first = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(did("The proposal is ready.")),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    asked = model_calls(_events(eps, LEAD_EPISODE))

    def unexpected(*args, **kwargs):
        pytest.fail("the existing workspace evidence makes this model call unnecessary")

    waiting = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, lead_completion_fn=unexpected,
        critic_completion_fn=unexpected).run(QUESTION, resume=True)
    assert (waiting.status, waiting.awaits_approval) == ("needs_researcher", True)

    _drafted(ws_ctx, monkeypatch, run=run)
    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=unexpected,
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert (first.status, first.awaits_approval, resumed.status) \
        == ("needs_researcher", True, "completed")
    assert [v.checkpoint for v in resumed.critic_verdicts] == ["post_analysis"]
    assert resumed.critic_verdicts[0].digest != first.critic_verdicts[0].digest != ""
    assert model_calls(_events(eps, LEAD_EPISODE)) == asked
    figures = {figure["path"]: figure["sha256"]
               for figure in review_snapshot(ws_ctx, "post_analysis")["figures"]}
    assert len(figures) == len(THREE_FIGURES)
    assert {figure["path"]: figure["sha256"]
            for figure in resumed.execution_digest["figures"]} == figures

    idle = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=unexpected,
        critic_completion_fn=unexpected)
    completed = idle.run(QUESTION, resume=True)
    assert (completed.status, completed.report_status) == ("completed", "current")
    assert completed.lead_episodes == completed.critic_verdicts == []
    assert completed.execution_digest == resumed.execution_digest
    with pytest.raises(MyrmidonError):  # no review stopped the study: nothing to reply to
        idle.run(QUESTION, resume=True, reply="the report stands")

    # a reply given to a study that stops before its reviews are read is not recorded
    _mandate_revised(ws_ctx)
    recorded = len(list(ws_ctx.workspace.ledger.events()))
    blocked = idle.run(QUESTION, resume=True, reply="the report stands")
    assert (blocked.reply_recorded, len(list(ws_ctx.workspace.ledger.events()))) == (
        False, recorded)
    assert blocked.status == "needs_researcher"
    assert blocked.lead_episodes == blocked.critic_verdicts == []
    assert model_calls(_events(eps, LEAD_EPISODE)) == asked


@pytest.mark.parametrize("reviewed", [False, True])
def test_a_current_draft_cannot_bypass_an_unfinished_approved_stage(
        ws_ctx, tmp_path, monkeypatch, reviewed):
    from myrmidon.core.mandate import holding
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    eps = ws_ctx.workspace.state_dir / "sessions"
    ws = ws_ctx.workspace
    run = _proposed(ws_ctx)
    first = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert first.awaits_approval
    _drafted(ws_ctx, monkeypatch, run=run)
    if reviewed:
        passed = WorkflowRunner(
            "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=scripted(),
            critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
        assert passed.status == "completed"
    mandate_digest = holding(ws).digest
    event = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "sample"}, knowledge_refs=["stage:sample"],
        mandate=mandate_digest))
    job = open_jobstore(ws).add(
        ws_ctx.backend.name, "sim-sample", JobSpec(argv=["gmx", "mdrun"], cwd=ws.root),
        label="stage:sample", meta={"event_id": event, "mandate": mandate_digest})
    assert review_snapshot(ws_ctx, "post_analysis")["report"]["status"] == "current"

    calls = []

    def advance(ctx, *, wait_seconds, mandate_digest):
        calls.append(mandate_digest)
        return pipeline.Advance("needs_researcher", stage="sample",
                                blocker="reconcile the current sample job", job_ids=(job,))

    def unexpected(*args, **kwargs):
        pytest.fail("unfinished approved work comes before synthesis or the referee")

    monkeypatch.setattr(pipeline, "advance", advance)
    result = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=unexpected,
        critic_completion_fn=unexpected).run(QUESTION, resume=True)
    assert calls == [mandate_digest]
    assert (result.status, result.blocker, result.live_job_ids) == (
        "needs_researcher", "reconcile the current sample job", [job])


def test_frozen_evaluation_is_reused_on_resume(ws_ctx, tmp_path, monkeypatch):
    ws = ws_ctx.workspace
    eps = tmp_path / "eps"
    evaluation = recorded_calibration(ws_ctx, QUESTION)
    for stage in read_protocol(ws).stages:
        if stage.name != "parent_a":
            planted_segments(ws_ctx, stage.name, [
                {"trajectory": (f"{stage.name}/{stage.name}.trr", stage.name)}])
    _calibration_figures(ws, evaluation, ("shifts", "residuals", "retention"))
    monkeypatch.setitem(prompts.IMAGE_SIGNATURES, "image/png", b"")
    first = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=scripted(did("The calibration design is ready.")),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert (first.status, first.awaits_approval) == ("needs_researcher", True)
    _approved(ws_ctx)
    monkeypatch.setattr(pipeline, "_walk_stage", lambda *args, **kwargs: ("", None, None))

    def rescore(*args, **kwargs):
        pytest.fail("the sealed evaluation is already recorded")

    monkeypatch.setattr("myrmidon.workflows.force_matching.evaluation.evaluate_frozen", rescore)

    def evaluations():
        return [event.event_id for event in ws.ledger.events()
                if event.tool == "force_matching_evaluate"]

    def synthesize(model, messages, tools, **kwargs):
        written = REGISTRY.call("study_report", ws_ctx, {})
        if not written.ok:
            pytest.fail(written.summary)
        if evaluation not in json.dumps(messages):
            pytest.fail("the synthesis request omitted the recorded evaluation event")
        return scripted(did("The calibration was reported."))(model, messages, tools, **kwargs)

    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=synthesize,
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert resumed.status == "completed"
    assert evaluations() == [evaluation]
    snapshot = review_snapshot(ws_ctx, "post_analysis")
    assert snapshot["calibration"]["final_force_evaluation"]["evaluation"] == evaluation
    assert resumed.critic_verdicts[-1].digest == snapshot["digest"]

    def unexpected(*args, **kwargs):
        pytest.fail("the scored evaluation and approved report already stand")

    again = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=unexpected,
        critic_completion_fn=unexpected).run(QUESTION, resume=True)
    assert again.status == "completed"
    assert evaluations() == [evaluation]


def _restated(ctx):
    """The protocol written again with an additional deliverable of the same design."""
    spec = read_protocol(ctx.workspace)
    write_protocol(ctx.workspace, spec.model_copy(update={"observables": {
        **spec.observables, "additional_settling": spec.observables["settling"]}}))


def _design_dropped(ctx, paths=None):
    spec = read_protocol(ctx.workspace)
    write_protocol(ctx.workspace, spec.model_copy(update={"workflow": None}))


# The approved, unchanged proposal has a current draft and goes directly to the referee.
# A changed unsigned proposal needs a fresh review before the researcher can approve it.
RESUMED = [
    (None, "completed", True, ["post_analysis"], 0),
    (_restated, "needs_researcher", True, ["pre_spend"], 0),
    (_design_dropped, "needs_researcher", False, [], 1),
]


@pytest.mark.parametrize("change,status,guided,checkpoints,phases", RESUMED)
def test_a_resumed_workflow_carries_on_the_proposal_its_review_passed(
        ws_ctx, tmp_path, monkeypatch, change, status, guided, checkpoints, phases):
    eps = tmp_path / "eps"
    run = _proposed(ws_ctx)
    WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
                critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    if change is None:
        _drafted(ws_ctx, monkeypatch, run=run)
    else:
        change(ws_ctx)
    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"), says("approve"))
    ).run(QUESTION, resume=True)
    assert (resumed.status, resumed.guided, [v.checkpoint for v in resumed.critic_verdicts],
            len(resumed.lead_episodes)) == (status, guided, checkpoints, phases)


def _undesigned(ctx):
    _proposed(ctx)
    _design_dropped(ctx)


# (the study the lead leaves for the proposal's review; where the workflow points the lead to
# carry it on, the lead's phases, the checkpoint of each review). The design the protocol
# states routes the workflow: an active-site design to its topic, a calibration alone to the
# force-matching skill and study topic. A proposal that states neither is the lead's to
# complete, once, and no critic reads it
ROUTES = [
    (_proposed, GUIDE, 1, ["pre_spend"]),
    (_calibration_study, CALIBRATION_GUIDE, 1, ["pre_spend"]),
    (_undesigned, "", 2, []),
]


@pytest.mark.parametrize("study,guide,phases,checkpoints", ROUTES)
def test_an_workflow_is_carried_as_the_design_its_protocol_states_says(
        ws_ctx, tmp_path, study, guide, phases, checkpoints):
    study(ws_ctx)
    result = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps",
        lead_completion_fn=scripted(*[did() for _ in range(phases)]),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert (result.guide, result.guided, len(result.lead_episodes),
            [v.checkpoint for v in result.critic_verdicts]) == (
        guide, bool(guide), phases, checkpoints)


class Referee(Provider):
    """A critic behind the PydanticAI adapter that approves whatever it is shown and keeps
    the images each request carried; ``during`` is what happens to the study while it
    answers its second review, the referee's."""

    def __init__(self, during=None):
        super().__init__()
        self.during = during

    def _answer(self, messages, info):
        super()._answer(messages, info)
        if self.during is not None and len(self.images) == 2:
            self.during()
        return ModelResponse(parts=[TextPart(content=APPROVE)])


def _no_design(ctx, monkeypatch):
    """A drafted study whose protocol leaves its design out; the protocol that states it
    is kept beside the figures' paths."""
    paths = _drafted(ctx, monkeypatch, approved=False)
    stated = (ctx.workspace.root / PROTOCOL_FILE).read_text()
    _design_dropped(ctx)
    return {**paths, "protocol": stated}


def _design_stated(ctx, paths):
    (ctx.workspace.root / PROTOCOL_FILE).write_text(paths["protocol"])
    _approved(ctx)


def _lead(phases, then=None, at=2):
    """A lead that closes each of its ``phases``; ``then`` is what happens to the study as
    it works the ``at``-th."""
    answers, asked = scripted(*[did() for _ in range(phases)]), []

    def fn(model, messages, tools, **kw):
        asked.append(model)
        if then is not None and len(asked) == at:
            then()
        return answers(model, messages, tools, **kw)

    return fn


def _mandate_revised(ctx):
    """The mandate revised by the lead as it carries the study out: a revision no approval
    holds."""
    from myrmidon.core import mandate as mandates

    held = mandates.read_mandate(ctx.workspace)
    mandates.write_mandate(ctx.workspace, held.model_copy(update={
        "revision": held.revision + 1, "ceiling_core_h": held.ceiling_core_h + 1,
        "reason": "the lead's revision"}))


# Without a report, the second lead episode is synthesis. With a current report and a
# request to revise, the second is a referee revision. Either can change the mandate.
REVISED = [
    (False, ["approve"], ["pre_spend"]),
    (True, ["approve", "revise"], ["pre_spend", "post_analysis"]),
]


@pytest.mark.parametrize("reported,decisions,checkpoints", REVISED)
def test_workflow_returns_a_replacement_mandate_to_the_researcher(
        ws_ctx, tmp_path, monkeypatch, reported, decisions, checkpoints):
    from myrmidon.core.mandate import holding

    eps = tmp_path / "eps"
    _drafted(ws_ctx, monkeypatch, reported=reported)
    monkeypatch.setattr(pipeline, "_walk_stage", lambda *args, **kwargs: ("", None, None))
    first = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=_lead(2, lambda: _mandate_revised(ws_ctx)),
        critic_completion_fn=scripted(*[says(d, "an issue") for d in decisions])).run(QUESTION)
    held = holding(ws_ctx.workspace)
    _approved(ws_ctx)
    written = REGISTRY.call("study_report", ws_ctx, {"claims": [PRIMARY]})
    assert written.ok, written.summary
    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert (first.status, first.awaits_approval, len(first.lead_episodes),
            [v.checkpoint for v in first.critic_verdicts], held) == (
        "needs_researcher", True, 2, checkpoints, None)
    assert resumed.status == "needs_researcher" and resumed.blocker
    assert resumed.lead_episodes == resumed.critic_verdicts == []


def _unreported(ctx, monkeypatch):
    return _drafted(ctx, monkeypatch, reported=False)


def _not_images(ctx, monkeypatch):
    return _drafted(ctx, monkeypatch, signature=PNG)


def _then(change):
    """A drafted study to which ``change`` then happens (``test_report.REVIEWED``)."""
    def study(ctx, monkeypatch):
        paths = _drafted(ctx, monkeypatch)
        change(ctx, paths)
        return paths
    return study


# (the study its lead leaves; what happens to it as the lead works its second phase, and
# while the referee first reviews it; whether the critics' model reads images; how the workflow
# ends, whether the protocol stated a guided design when last read, how the report stood
# when a review last read it, the lead's phases, each review as (checkpoint, decision,
# superseded, visual inspection), and the figures the last review's request carried, by
# kind). Every critic approves. A workflow completes on a current report whose figures the
# referee was shown as the study holds them; a proposal with no design is the lead's to
# complete, once, before any critic is asked, and a design gone after analysis ends the
# workflow; a report that is absent, stale or changed once every deliverable is measured
# is drafted by the harness, its interpretation left the lead's, and one held is the lead's
# to write, once; a
# review the study changed under is no review; figures a referee could not be shown leave
# its approval to the researcher
PRE = ("pre_spend", "approve", False, "inspected")
POST = ("post_analysis", "approve", False, "inspected")
OVERTAKEN = ("post_analysis", "approve", True, "inspected")
BLIND = [("pre_spend", "approve", False, "unavailable"),
         ("post_analysis", "approve", False, "unavailable")]
STANDS = [
    ("current", _drafted, None, None, True,
     "completed", True, "current", 1, [PRE, POST], THREE_FIGURES),
    ("no_design", _no_design, None, None, True, "needs_researcher", False, "", 2, [], ()),
    ("design_stated_on_revision", _no_design, _design_stated, None, True,
     "completed", True, "current", 2, [PRE, POST], THREE_FIGURES),
    ("report_absent", _unreported, None, None, True,
     "needs_researcher", True, "draft", 3, [PRE, POST, POST], THREE_FIGURES),
    ("report_stale", _then(_measured_again), None, None, True,
     "needs_researcher", True, "draft", 3, [PRE, POST, POST], THREE_FIGURES),
    ("report_held", _then(_figure_replaced), None, None, True,
     "needs_researcher", True, "held", 3, [PRE, POST, POST], ("trace", "gap")),
    ("report_changed", _then(_report_edited), None, None, True,
     "needs_researcher", True, "draft", 3, [PRE, POST, POST], THREE_FIGURES),
    ("measured_under_review", _drafted, None, _measured_again, True,
     "needs_researcher", True, "stale", 1, [PRE, OVERTAKEN, POST], THREE_FIGURES),
    ("figure_replaced_under_review", _drafted, None, _figure_replaced, True,
     "needs_researcher", True, "held", 1, [PRE, OVERTAKEN, POST], ("trace", "gap")),
    ("design_dropped_under_review", _drafted, None, _design_dropped, True,
     "needs_researcher", False, "", 1, [PRE, OVERTAKEN], THREE_FIGURES),
    ("text_only_session", _drafted, None, None, False,
     "needs_researcher", True, "current", 1, BLIND, ()),
    ("figures_not_images", _not_images, None, None, True,
     "needs_researcher", True, "current", 1, BLIND, ()),
]


@pytest.mark.parametrize(
    "study,revised,during,images,status,guided,report,phases,reviews,seen",
    [row[1:] for row in STANDS], ids=[row[0] for row in STANDS])
def test_an_workflow_completes_on_a_current_report_of_its_design_whose_figures_were_seen(
        ws_ctx, tmp_path, monkeypatch, study, revised, during, images, status, guided,
        report, phases, reviews, seen):
    paths = study(ws_ctx, monkeypatch)
    monkeypatch.setattr(pipeline, "_walk_stage", lambda *args, **kwargs: ("", None, None))
    root = ws_ctx.workspace.root
    held = [((root / paths[kind]).read_bytes(), "image/png") for kind in seen]
    referee = Referee(during and (lambda: during(ws_ctx, paths)))
    result = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps", images=images,
        lead_completion_fn=_lead(phases, revised and (lambda: revised(ws_ctx, paths))),
        critic_completion_fn=referee.completion).run(QUESTION)
    assert (result.status, result.guided, result.report_status, len(result.lead_episodes),
            [(v.checkpoint, v.decision, v.superseded, v.visual_inspection)
             for v in result.critic_verdicts]) == (status, guided, report, phases, reviews)
    assert referee.images[-1:] == [held][:len(reviews)]
    # a referee's earlier verdict is of the study the last one read unless it was superseded
    assert [v.digest == result.critic_verdicts[-1].digest for v in result.critic_verdicts
            if v.checkpoint == "post_analysis"][:-1] == [not v[2] for v in reviews[1:-1]]


def test_workflow_carries_an_unfamiliar_workflow_through_review_and_resume(
        ws_ctx, tmp_path, monkeypatch):
    import hashlib

    from myrmidon.core import mandate as mandates
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration import conductor as workflow

    ws = ws_ctx.workspace
    eps = tmp_path / "sessions"
    guide = ['skill_lookup(topic="spectral-reference")']
    calls = []

    def receipt():
        return next((e.event_id for e in ws.ledger.events() if e.tool == "reference_integral"), "")

    def workflow_snapshot(ctx, checkpoint):
        current = review_snapshot(ctx, checkpoint)
        current.update(guided=True, guides=guide.copy())
        if checkpoint == "post_analysis":
            current["evidence"]["required_integral"] = receipt()
            current["digest"] = hashlib.sha256(json.dumps(
                current["evidence"], sort_keys=True).encode()).hexdigest()
            if not receipt() and current["report"]["status"] == "current":
                current["report"]["status"] = "held"
        return current

    def advance(ctx, *, wait_seconds, mandate_digest):
        assert mandates.holding(ctx.workspace).digest == mandate_digest
        if not receipt():
            calls.append(ws.ledger.append(ProvenanceEvent(tool="reference_integral")))
        return pipeline.Advance("complete")

    monkeypatch.setattr(workflow, "review_snapshot", workflow_snapshot)
    monkeypatch.setattr(pipeline, "advance", advance)
    monkeypatch.setattr(workflow, "execution_digest", lambda ctx, *ids: {"integral": receipt()})

    def setup(model, messages, tools, **kw):
        assert "skill_lookup" in messages[-1]["content"]
        structure_mandate(ws_ctx)
        return scripted(did())(model, messages, tools, **kw)

    def resume(lead, critic):
        return WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=lead,
                           critic_completion_fn=critic).run(QUESTION, resume=True)

    def unexpected(*args, **kwargs):
        pytest.fail("the recorded state requires no model call")

    proposed = WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=setup,
                           critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert proposed.awaits_approval and not calls
    assert resume(unexpected, unexpected).awaits_approval
    sign(ws_ctx)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    stopped = resume(interrupted, unexpected)
    assert stopped.status == "stopped" and len(calls) == 1
    guide[0] = 'skill_lookup(topic="revised-spectral-reference")'

    def synthesize(model, messages, tools, **kw):
        assert guide[0] in messages[-1]["content"] and calls[0] in messages[-1]["content"]
        written = REGISTRY.call("study_report", ws_ctx, {})
        assert written.ok, written.summary
        return scripted(did())(model, messages, tools, **kw)

    def referee(model, messages, tools, **kw):
        assert guide[0] in messages[-1]["content"] and calls[0] in messages[-1]["content"]
        return scripted(says("approve"))(model, messages, tools, **kw)

    finished = resume(synthesize, referee)
    assert finished.status == "completed" and finished.report_status == "current"
    assert resume(unexpected, unexpected).status == "completed" and calls == [receipt()]


def test_each_phase_and_each_wake_of_the_lead_starts_a_session_from_the_study_record(
        ws_ctx, tmp_path, monkeypatch):
    """Resumed onto a study whose stages are collected and whose report is not yet drafted,
    the lead's analysis starts a session of its own: the lead's instructions and one request
    headed by the study's record, with none of the setup's messages. The revision the referee
    asks for starts another, as does each request after the walk ran. The record states the
    decisions the ledger holds and the issues of the last review. A long study's digest is
    sent in brief, once per request, the revision's included. Each session is offered its
    phase's tools, the size of their schemas recorded: no stage or job tool after the runs,
    and a call to one is answered with the phase that offers it."""
    from myrmidon.core.evidence import DecisionRequest
    from myrmidon.core.studies import record_decision
    from myrmidon.orchestration.lab import handoff

    eps = tmp_path / "eps"
    run = _proposed(ws_ctx)
    WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
                   critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    _drafted(ws_ctx, monkeypatch, run=run, reported=False)
    decided = record_decision(ws_ctx, DecisionRequest(
        category="analysis", subject="window", choice="the second half of production",
        by="model", basis="the first half drifts")).provenance_id
    run_again = FakeMessage(tool_calls=[FakeToolCall("stage_run", {"stage": "sample"})])
    sent, offered, answer = [], [], scripted(run_again, *[did() for _ in range(8)])

    def lead(model, messages, tools, **kwargs):
        sent.append(messages)
        offered.append({tool["function"]["name"] for tool in tools})
        return answer(model, messages, tools, **kwargs)

    monkeypatch.setattr(pipeline, "advance", lambda *a, **k: pipeline.Advance("complete"))
    monkeypatch.setattr(WorkflowRunner, "_digest", lambda self: large_digest())
    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=lead,
        critic_completion_fn=scripted(says("revise", "the window is unstated"),
                                      says("approve"))).run(QUESTION, resume=True)
    events = Transcript(eps, episode_id="lead").events()
    sessions = [e["phase"] for e in events if e["kind"] == "session"]
    restarted = [e["replace"] for e in events if e["kind"] == "resumed" and "replace" in e]
    opened = [messages for messages in sent if len(messages) == 2]
    assert sessions[:2] == ["analysis", "report"], sessions
    assert restarted == [[{"role": "system", "content": workflow_system_prompt()}]] * len(
        sessions)
    assert len(opened) == len(sent) - 1 == len(sessions)
    sizes = [(e["n_tools"], e["schema_chars"]) for e in events if e["kind"] == "tools"]
    assert len(sizes) == 1 + len(sessions) and sizes[0] > sizes[1]
    assert [names & {"stage_prepare", "stage_run", "job_status", "job_cancel"}
            for names in offered] == [set()] * len(offered)
    refused = next(e for e in events if e["kind"] == "tool_call")
    told = json.loads(refused["result_text"])
    assert (refused["error"], told["ok"]) == ("phase-scope", False)
    assert told["summary"].startswith("stage_run is offered in the running phase")
    assert "setup, running, analysis, report" in told["summary"]
    analysis, revision = (opened[sessions.index(name)][1]["content"]
                          for name in ("analysis", "report"))
    assert analysis.startswith(handoff(ws_ctx)) and decided in analysis
    asked = next(e["issues"] for e in events if e["kind"] == "review_revision")
    assert "the window is unstated" in asked
    # the revision states the review's issues once: in its request, not in the record
    assert revision.startswith(handoff(ws_ctx)) and revision.count(asked[0]) == 1
    assert [m[1]["content"].count('"section_chars"') for m in opened] == [1] * len(opened)
    assert max(len(m[1]["content"]) for m in opened) < SYNTHESIS_CHARS + DRAFT_CHARS
    # the request to interpret the harness's draft shows the draft without the sections
    # that restate the record, each of which it names by its offset in the file
    draft = (ws_ctx.workspace.root / "report.md").read_text()
    shown, aside = report_for_request(draft, DRAFT_CHARS)
    assert shown in analysis and len(aside) == len(RECORD_SECTIONS)
    assert [f"{s['heading']}: offset {s['offset']}," in analysis for s in aside] == [
        True] * len(aside)
    # a session that completed leaves the next one of its phase no account of it
    assert previous_session(events, sessions[-1], tool_activity) == ""
    # the referee reads the same digest in brief, within the same bound
    refereed = [_text(model_calls(_events(eps, v.episode_id))[0]["messages"][1])
                for v in resumed.critic_verdicts]
    assert [(text.count('"section_chars"'), len(text) < SYNTHESIS_CHARS)
            for text in refereed] == [(1, True)] * 2


@pytest.mark.parametrize(("runs", "bound"), [
    ((3,), "once"), ((2, 1), "once"), ((1, 1, 1), "once"), ((3,), "billed")],
    ids=["in-one-run", "resumed-after-two", "resumed-after-each", "billed-in-one-run"])
def test_an_analysis_that_ends_on_its_allowance_is_asked_again_in_a_new_session_to_a_cap(
        ws_ctx, tmp_path, monkeypatch, runs, bound):
    """An analysis request that ends on what its episode allows is recorded as a wait and
    asked again in a new session from the study's record; the last of ``MAX_ALLOWANCE_STOPS``
    in a row stops the study for the researcher, the count carried over the resumes between
    them (``runs``: the requests of each run, each run but the last stopped at the study's
    ceiling), each resume starting a new session too. The episode ends so on its tokens
    counted once or on what its calls are billed (``bound``). No referee reads a report the lead did
    not write. The cap ends the count: what follows it is counted afresh."""
    from myrmidon.orchestration.conductor import MAX_ALLOWANCE_STOPS, allowance_stops
    from myrmidon.server.agent.loop import StopReason

    assert sum(runs) == MAX_ALLOWANCE_STOPS
    eps = ws_ctx.workspace.state_dir / "sessions"
    run = _proposed(ws_ctx)
    WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
                   critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    _drafted(ws_ctx, monkeypatch, run=run, reported=False)
    reads = [FakeMessage(tool_calls=[FakeToolCall("file_read", {"path": "report.md",
                                                                "offset": offset})])
             for offset in (0, 8000)]
    account = "Read the draft to its results; no claim is written yet."
    monkeypatch.setattr(pipeline, "advance", lambda *a, **k: pipeline.Advance("complete"))
    # an episode of three calls: the fake model's first adds 150 tokens, each later one its
    # answer's 50, so the third is the last 250 allow: two reads, then its account. Each
    # call is billed 150, so the third is also the last that 500 billed tokens allow
    if bound == "once":
        ws_ctx.config.roles = {"lead": RoleSettings(limits={"session_tokens": 250})}
    else:
        ws_ctx.config.session.max_episode_billed = 500
    allowance, left, sent = WorkflowRunner._allowance, {"asks": 0}, []
    monkeypatch.setattr(WorkflowRunner, "_allowance", lambda self: allowance(self) if left[
        "asks"] > 0 else (0, "the study's ceiling"))
    answer = scripted(*[*reads, FakeMessage(content=account)] * MAX_ALLOWANCE_STOPS)

    def lead(model, messages, tools, **kwargs):
        if len(messages) == 2:
            sent.append(messages)
            left["asks"] -= 1
        return answer(model, messages, tools, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("a referee read a report the lead did not write")

    results = []
    for n, asks in enumerate(runs):
        left["asks"] = asks + (n == len(runs) - 1)  # the last run stops at the cap alone
        results.append(WorkflowRunner(
            "fake", ws_ctx, transcript_dir=eps, critic_completion_fn=unexpected,
            lead_completion_fn=lead).run(QUESTION, resume=True))
    events = Transcript(eps, episode_id="lead").events()
    stopped = [StopReason.TOKEN_BUDGET.value] * MAX_ALLOWANCE_STOPS
    assert [(r.status, len(r.lead_episodes)) for r in results] == [
        ("needs_researcher", asks) for asks in runs]
    assert [r.blocker for r in results[:-1]] == ["the study's ceiling"] * (len(runs) - 1)
    assert results[-1].blocker.startswith(f"the lead's last {MAX_ALLOWANCE_STOPS} requests")
    assert [[m["role"] for m in messages] for messages in sent] == [
        ["system", "user"]] * MAX_ALLOWANCE_STOPS
    assert [e["phase"] for e in events if e["kind"] == "session"] == [
        "analysis"] * MAX_ALLOWANCE_STOPS
    waits = [n for n, e in enumerate(events) if e["kind"] == "allowance_wait"]
    assert [(events[n]["stop_reason"], events[n]["said"], events[n]["new_tokens"],
             events[n]["tokens"], events[n]["billed"]) for n in waits] == [
        (stop, account, 250, 450, 450) for stop in stopped]
    # each session after the first starts from what the one before it left: its account
    # and both its reads; the first, which follows none, states no such session
    left_by = [previous_session(events[:n + 1], "analysis", tool_activity) for n in waits]
    opened = [messages[1]["content"] for messages in sent]
    assert previous_session(events[:waits[0]], "analysis", tool_activity) == ""
    assert all(account in block and "offset=0" in block and "offset=8000" in block
               for block in left_by)
    assert [block.strip() in request for block, request in zip(left_by, opened[1:],
                                                                strict=False)] == [True] * 2
    assert left_by[0].strip() not in opened[0] and opened[0] != opened[1]
    assert [e["kind"] for e in events[-2:]] == ["allowance_cap", "phase"]
    # the session after the cap is handed the last account alone: no call of that session
    after_cap = previous_session(events, "analysis", tool_activity)
    assert account in after_cap and "file_read" not in after_cap
    assert (events[-1]["phase"], allowance_stops(events)) == ("needs_researcher", [])


# (what each refresh of the job says, why the wait ends): a job that ends,
# failed or killed at its walltime among them, ends the wait; five refreshes in a row that
# read no state (an unknown or missing state, a failed refresh) stop it, naming the job
@pytest.mark.parametrize(("refreshes", "reason"), [
    (["RUNNING", "FAILED"], "terminal"),
    (["QUEUED", "TIMEOUT"], "terminal"),
    (["UNKNOWN"] * 4 + ["RUNNING", "UNKNOWN", "COMPLETED"], "terminal"),
    (["UNKNOWN", None, "lost", "UNKNOWN", None], "refresh_failed"),
], ids=["failed", "timeout", "unread-four-then-read", "unread-five"])
def test_the_walk_waits_on_a_job_until_it_ends_or_its_state_goes_unread(
        ws_ctx, monkeypatch, refreshes, reason):
    from myrmidon.core.observation import Observation
    from myrmidon.orchestration.conductor import wait_on

    said = iter(refreshes)

    def refresh(ctx, request):
        state = next(said)
        return Observation(ok=state != "lost", summary="refreshed", job_id=request.job_id,
                           state=None if state == "lost" else state)

    monkeypatch.setattr(pipeline, "job_status_of", refresh)
    monkeypatch.setattr(pipeline, "poll_seconds_of", lambda ctx: 0.0)
    outcome = wait_on(ws_ctx, ["j7"])
    assert (outcome.reason, outcome.watch) == (reason, None)
    if reason == "refresh_failed":
        assert "j7" in outcome.blocker and "5 refreshes in a row" in outcome.blocker
    else:
        assert not outcome.blocker
    assert next(said, "drained") == "drained"


def test_a_positive_tool_wait_delivers_one_live_wake_before_the_job_ends(
        ws_ctx, tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.observation import RunProgress
    from myrmidon.execution import collect, jobs
    from myrmidon.execution.backend import JobSpec, JobState, JobStatus
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration import conductor as workflow
    from myrmidon.server.agent.loop import StopReason

    ws = ws_ctx.workspace
    eps = ws_ctx.workspace.state_dir / "sessions"
    _proposed(ws_ctx, watch={"wake_no_step_share": 0.1})
    mandate = read_mandate(ws)
    store = open_jobstore(ws)
    decision = {"action": "wait", "reason": "Allow more time for the first step.",
                "observations": []}
    replies = []
    job_id = ""
    pending = None

    def poll(handle, spec, *, timeout=None):
        assert (handle, spec.attempt_id) == ("synthetic", job_id)
        return JobStatus(state=JobState.RUNNING, execution_s=20, requested_limit_s=100,
                         effective_limit_s=100, observed_at=datetime.now(UTC).isoformat())

    def progress(record):
        return RunProgress(attempt_id=record.job_id, source="run.log", segment="segment",
                           observed_at=datetime.now(UTC).isoformat(), availability="measured",
                           initial_step=0, step=0, steps_completed=0), ""

    def start_wait(model, messages, tools, **kwargs):
        nonlocal job_id
        job_id, reserved = store.reserve(
            ws_ctx.backend.name, JobSpec(argv=["simulation"], cwd=ws.root), "stage:sample",
            {"kind": "synthetic", "mandate": mandate.digest, "core_h_estimate": 1.0},
            "sample", 10, {mandate.digest})
        assert reserved
        store.attach(job_id, "synthetic")
        passive = REGISTRY.call("job_status", ws_ctx, {"job_id": job_id, "wait_seconds": 0})
        assert (passive.ok, passive.state, passive.watch) == (True, JobState.RUNNING, None)
        assert jobs.watch_records(ws, job_id=job_id) == []
        call = FakeToolCall("job_status", {"job_id": job_id, "wait_seconds": 2})
        return scripted(FakeMessage(tool_calls=[call]))(model, messages, tools, **kwargs)

    def answer_wake(model, messages, tools, **kwargs):
        nonlocal pending
        pending = store.pending_watch(job_id)
        assert pending is not None
        (record,) = jobs.watch_records(ws, job_id=job_id)
        assert (record["state"], record["delivered_at"], record["decision"]) == (
            "pending", None, None)
        prompt = messages[-1]["content"]
        delivered = json.loads(prompt.split("\nWatch record\n", 1)[1])
        assert (delivered["event_id"], delivered["job_id"], delivered["stage"],
                delivered["job_state"], delivered["terms"]) == (
            pending["event_id"], job_id, "sample", "RUNNING", ["wake_no_step_share"])
        schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
        assert "job_id" in schemas["stage_inspect"]["properties"]
        assert "job_id" in schemas["job_status"]["properties"]
        replies.append(delivered["event_id"])
        if len(replies) == 1:
            call = FakeToolCall("job_cancel", {"job_id": job_id}, call_id="stop")
            return scripted(FakeMessage(tool_calls=[call]))(model, messages, tools, **kwargs)
        return scripted(did(json.dumps(decision)))(model, messages, tools, **kwargs)

    def unexpected(*args, **kwargs):
        pytest.fail("the saved watch decision requires no further model call")

    def run(lead, critic=unexpected, *, resume=True):
        return WorkflowRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=lead,
                              critic_completion_fn=critic).run(QUESTION, resume=resume)

    assert run(scripted(did()), scripted(says("approve")), resume=False).awaits_approval
    _approved(ws_ctx)
    transcript = Transcript(eps, episode_id=LEAD_EPISODE)
    for _ in range(workflow.MAX_ASKS):
        transcript.emit("phase", phase="decision", stage="sample", blocker="Inspect the stage.")

    monkeypatch.setattr(ws_ctx.backend, "poll", poll)
    monkeypatch.setitem(collect._PROGRESS, "synthetic", progress)
    advances = iter([pipeline.Advance("needs_lead", stage="settle", blocker="Inspect the run.")])
    lead = iter([start_wait, answer_wake])
    monkeypatch.setattr(pipeline, "advance", lambda *a, **k: next(advances))

    # Interrupt the stop after the tool call is durable but before it reaches dispatch.
    dispatch = REGISTRY.call

    def interrupt_cancel(name, ctx, args):
        if name == "job_cancel":
            assert jobs.WATCH_CANCEL_EVENT.get() == (job_id, pending["event_id"])
            raise KeyboardInterrupt
        return dispatch(name, ctx, args)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(REGISTRY, "call", interrupt_cancel)
        interrupted.setattr(workflow, "wait_on", unexpected)
        stopped = run(lambda *a, **k: next(lead)(*a, **k))
    assert stopped.lead_episodes[-1].stop_reason is StopReason.INTERRUPTED
    assert stopped.watch["event_id"] == pending["event_id"]
    assert store.pending_watch(job_id) == pending and store.cancellation(job_id) is None
    assert [e["tool_call_id"] for e in transcript.events()
            if e["kind"] == "tool_call" and e["tool"] == "job_cancel"] == ["stop"]
    advances = iter([pipeline.Advance("needs_lead", stage="sample", watch={"pending": pending})])

    # Lose the process after the decision reaches the transcript, before delivery is saved.
    def interrupted_ack(self, attempt, event_id, **kwargs):
        assert (attempt, event_id, kwargs["decision"]) == (job_id, pending["event_id"], decision)
        raise KeyboardInterrupt

    with monkeypatch.context() as interrupted:
        interrupted.setattr(type(store), "ack_watch", interrupted_ack)
        with pytest.raises(KeyboardInterrupt):
            run(answer_wake)

    event_id = pending["event_id"]
    assert store.pending_watch(job_id) == pending
    assert store.get(job_id).state is JobState.RUNNING
    assert store.cancellation(job_id) is None
    events = transcript.events()
    (status,) = [e["obs"] for e in events if e["kind"] == "tool_result"]
    assert (status["state"], status["watch"]["pending"]["event_id"]) == ("RUNNING", event_id)
    assert [(e["stage"], e["stop_reason"]) for e in events
            if e["kind"] == "decision_uncounted"] == [("settle", StopReason.WAITING.value)]
    ask_stages = [e["stage"] for e in events if e.get("phase") == "decision"]
    assert ask_stages == ["sample"] * workflow.MAX_ASKS + ["settle"]
    assert [(e["watch_event_id"], e["watch_decision"]) for e in events
            if "watch_decision" in e] == [(event_id, decision)]

    def resumed_advance():
        (record,) = jobs.watch_records(ws, job_id=job_id)
        assert (record["event_id"], record["state"], record["decision"]) == (
            event_id, "delivered", decision)
        assert record["delivered_at"] and store.pending_watch(job_id) is None
        # An independent stop arrives while a caller still holds the old wake.
        store.observe(job_id, JobState.CANCELLED, None)
        yield pipeline.Advance("needs_lead", stage="sample", watch={"pending": pending})
        yield pipeline.Advance("needs_researcher", blocker="Review the cancelled attempt.")

    advances = resumed_advance()
    resumed = run(unexpected)
    assert (resumed.blocker, resumed.watch) == ("Review the cancelled attempt.", None)
    (record,) = jobs.watch_records(ws, job_id=job_id)
    assert (record["event_id"], record["job_state"], record["decision"]) == (
        event_id, "CANCELLED", decision)
    assert store.pending_watch(job_id) is None
    assert store.cancellation(job_id) is None
    assert replies == [event_id, event_id]
    assert [e["stage"] for e in transcript.events() if e.get("phase") == "decision"] == ask_stages


# the length of a choice another check decided: one within the line, one that fills it
@pytest.mark.parametrize("choice_chars", [20, 400], ids=["short", "long"])
def test_a_decision_stated_from_another_check_names_its_event_whole(choice_chars):
    from myrmidon.orchestration.conductor import _decided_line
    from myrmidon.orchestration.lab import HANDOFF_LINE

    made = {"check": "check_a", "annealing": "anneal_a", "by": "model",
            "event": "prov_0123456789abcdef", "choice": "c" * choice_chars,
            "basis": "the drift per atom"}
    line = _decided_line(made)
    assert len(line) <= HANDOFF_LINE // 2
    assert f"({made['by']}, {made['event']})" in line


@pytest.mark.parametrize("reply, turns, outcome, reason, calls", [
    (did(), 2, "completed", "COMPLETED", 1),
    (did(), 1, "limit", "MAX_TURNS", 1),
    (RuntimeError("unavailable"), 2, "failed", "MODEL_ERROR", 1),
    (None, 2, "failed", "INTERRUPTED", 0),
])
def test_native_role_returns_the_answer_or_stop_and_its_cost(
        ws_ctx, tmp_path, reply, turns, outcome, reason, calls):
    from threading import Event

    from myrmidon.server.agent.loop import NativeRunner
    from myrmidon.server.agent.session import build_loop

    def complete(**kwargs):
        if isinstance(reply, Exception):
            raise reply
        return scripted(reply)(**kwargs)

    runner = NativeRunner(build_loop(ws_ctx, "fake", tool_profile="critic", max_turns=turns,
                                     transcript_dir=tmp_path, completion_fn=complete))
    from myrmidon.orchestration.conductor import assignment

    request = runner.prepare(assignment(
        ws_ctx, "critic", "pre_spend", PRE_SPEND_CRITIC_PROMPT, QUESTION,
        study_tokens=None, session_tokens=runner.loop.token_budget, model_calls=turns))
    cancel = Event()
    if reply is None:
        cancel.set()
    result = runner.run(request, cancel)
    trace = model_calls(Transcript(tmp_path, Path(result.transcript_ref).stem).events())
    assert (result.outcome, result.reason, result.usage["model_calls"]) == (outcome, reason, calls)
    assert len(trace) == calls
    assert result.final_text == getattr(reply, "content", None)
    assert result.usage["prompt_tokens"] == sum(
        call["response"]["usage"]["prompt_tokens"] for call in trace if "response" in call)


def test_resume_preserves_a_lead_transcript_without_role_records(ws_ctx, tmp_path):
    _proposed(ws_ctx)
    first = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert first.awaits_approval
    path = tmp_path / "lead.jsonl"
    original = "".join(line for line in path.read_text().splitlines(keepends=True)
                       if json.loads(line)["kind"] not in {
                           "role_assignment", "role_result", "approval_wait"})
    path.write_text(original)
    resumed = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path, lead_completion_fn=scripted(),
        critic_completion_fn=scripted()).run(QUESTION, resume=True)
    assert resumed.awaits_approval and not resumed.critic_verdicts
    assert path.read_text().startswith(original)


def test_final_turn_review(ws_ctx, tmp_path):
    _proposed(ws_ctx)
    read = FakeMessage(tool_calls=[FakeToolCall("doctor", {})])
    result = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(*[read] * 5, says("approve"))).run(QUESTION)
    assert result.awaits_approval
    verdict, = result.critic_verdicts
    assert (verdict.n_turns, verdict.decision) == (6, "approve")


def test_explicit_resume_after_failed_setup(ws_ctx, tmp_path):
    _proposed(ws_ctx)

    def down(**kwargs):
        raise ConnectionError

    runner = WorkflowRunner("fake", ws_ctx, transcript_dir=tmp_path, lead_completion_fn=down,
                            critic_completion_fn=scripted(says("approve")))
    assert runner.run(QUESTION).status == "stopped"
    result = runner.run(QUESTION, resume=True)
    assert result.awaits_approval and not result.lead_episodes
