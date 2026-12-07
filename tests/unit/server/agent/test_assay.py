"""A study worked by a lead session between two independent reviews, with scripted models:
no network, no LLM, nothing booked."""

import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from tests.conftest import sign, structure_mandate
from tests.unit.orchestration.test_report import (
    PRIMARY,
    THREE_FIGURES,
    _calibration_study,
    _figure_replaced,
    _figures,
    _measured_again,
    _report_edited,
    _single_state_study,
)
from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted
from tests.unit.server.agent.test_transcript import Provider

from myrmidon.core.simulation import read_protocol, write_protocol
from myrmidon.core.tool import REGISTRY
from myrmidon.core.workspace import PROTOCOL_FILE
from myrmidon.server.agent import pydantic_adapter
from myrmidon.server.agent.assay import (
    ACTIVE_SITE_GUIDE,
    CALIBRATION_GUIDE,
    LEAD_EPISODE,
    POST_ANALYSIS_REFEREE_PROMPT,
    PRE_SPEND_CRITIC_PROMPT,
    AssayRunner,
    run_critic,
)
from myrmidon.server.agent.transcript import Transcript, model_calls

PROMPTS = {"pre_spend": PRE_SPEND_CRITIC_PROMPT, "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}
QUESTION = "Which atoms hold the ion in the resting state?"
#: the bytes a PNG file opens with
PNG = pydantic_adapter.IMAGE_SIGNATURES["image/png"]


def says(decision, *issues):
    """A critic's closing answer."""
    return FakeMessage(content=json.dumps({"decision": decision, "issues": list(issues)}))


def did(text="Done."):
    """The lead's closing answer of a phase."""
    return FakeMessage(content=text)


def _events(directory: Path, episode_id: str) -> list[dict]:
    return Transcript(directory, episode_id=episode_id).events()


def _proposed(ctx) -> str:
    """A study whose mandate is written and whose protocol states one state's design, its
    stages run and measured; the production's run."""
    structure_mandate(ctx)
    return _single_state_study(ctx)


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
    monkeypatch.setitem(pydantic_adapter.IMAGE_SIGNATURES, "image/png", signature)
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


@pytest.mark.parametrize("answer,decision,issues,unread", VERDICTS)
def test_a_critic_answer_is_read_as_its_verdict_or_as_a_request_to_revise(
        ws_ctx, tmp_path, answer, decision, issues, unread):
    verdict = run_critic("fake", ws_ctx, checkpoint="pre_spend", prompt=QUESTION,
                         completion_fn=scripted(FakeMessage(content=answer)),
                         transcript_dir=tmp_path / "eps")
    assert (verdict.checkpoint, verdict.decision, len(verdict.issues), verdict.unread) \
        == ("pre_spend", decision, issues, unread)


# (each review's decision in order; whether the study's mandate is approved; how the assay ends;
# the lead's phases worked; the checkpoint of each review). One revision a checkpoint
BOUNDS = [
    (["approve", "approve"], True, "completed", 2, ["pre_spend", "post_analysis"]),
    (["revise", "approve", "approve"], True, "completed", 3,
     ["pre_spend", "pre_spend", "post_analysis"]),
    (["revise", "revise"], True, "needs_researcher", 2, ["pre_spend", "pre_spend"]),
    (["needs_researcher"], True, "needs_researcher", 1, ["pre_spend"]),
    (["approve"], False, "needs_researcher", 1, ["pre_spend"]),
    (["approve", "revise", "approve"], True, "completed", 3,
     ["pre_spend", "post_analysis", "post_analysis"]),
    (["approve", "revise", "revise"], True, "needs_researcher", 3,
     ["pre_spend", "post_analysis", "post_analysis"]),
    (["approve", "needs_researcher"], True, "needs_researcher", 2,
     ["pre_spend", "post_analysis"]),
]


@pytest.mark.parametrize("decisions,approved,status,phases,checkpoints", BOUNDS)
def test_a_review_gets_one_revision_and_what_it_still_refuses_goes_to_the_researcher(
        ws_ctx, tmp_path, monkeypatch, decisions, approved, status, phases, checkpoints):
    _drafted(ws_ctx, monkeypatch, approved)
    runner = AssayRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps", images=True,
        lead_completion_fn=scripted(*[did() for _ in range(phases)]),
        critic_completion_fn=scripted(*[says(d, "an issue") for d in decisions]))
    result = runner.run(QUESTION)
    assert (result.status, len(result.lead_episodes), result.awaits_approval) \
        == (status, phases, not approved)
    assert [(v.checkpoint, v.decision) for v in result.critic_verdicts] \
        == list(zip(checkpoints, decisions, strict=True))
    assert result.workspace == str(ws_ctx.workspace.root)


def test_a_critic_shares_no_history_with_the_lead_and_reaches_no_tool_that_changes_a_study(
        ws_ctx, tmp_path, monkeypatch):
    eps = tmp_path / "eps"
    _drafted(ws_ctx, monkeypatch)
    before = len(list(ws_ctx.workspace.ledger.events()))
    reach = FakeMessage(tool_calls=[
        FakeToolCall("protocol_write", {"stages": []}, "c1"),
        FakeToolCall("stage_run", {"stage": "nvt"}, "c2"),
        FakeToolCall("decision_record", {"category": "analysis"}, "c3")])
    runner = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=scripted(did("The proposal is ready."), did("The draft is ready.")),
        critic_completion_fn=scripted(reach, says("approve"), says("approve")))
    result = runner.run(QUESTION)
    assert result.status == "completed"
    first = _events(eps, result.critic_verdicts[0].episode_id)
    assert [(e["tool"], e.get("error")) for e in first if e["kind"] == "tool_call"] == [
        ("protocol_write", "unknown-tool"), ("stage_run", "unknown-tool"),
        ("decision_record", "unknown-tool")]
    assert len(list(ws_ctx.workspace.ledger.events())) == before
    lead = model_calls(_events(eps, LEAD_EPISODE))[-1]["messages"]
    for verdict in result.critic_verdicts:
        opened = model_calls(_events(eps, verdict.episode_id))[0]["messages"]
        assert [m["role"] for m in opened] == ["system", "user"]
        assert opened[0]["content"] == PROMPTS[verdict.checkpoint]
        assert not [m for m in opened if m in lead]
    assert ws_ctx.config.tool_profile == "study"


def test_a_resumed_assay_restores_the_lead_session_and_carries_on_from_approval(
        ws_ctx, tmp_path, monkeypatch):
    eps = tmp_path / "eps"
    run = _proposed(ws_ctx)
    first = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(did("The proposal is ready.")),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    asked = model_calls(_events(eps, LEAD_EPISODE))
    _drafted(ws_ctx, monkeypatch, run=run)
    resumed = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert (first.status, first.awaits_approval, resumed.status) \
        == ("needs_researcher", True, "completed")
    assert [v.checkpoint for v in resumed.critic_verdicts] == ["post_analysis"]
    assert resumed.critic_verdicts[0].digest != first.critic_verdicts[0].digest != ""
    again = model_calls(_events(eps, LEAD_EPISODE))[len(asked)]["messages"]
    assert again[:len(asked[-1]["messages"])] == asked[-1]["messages"]
    assert [m["role"] for m in again[len(asked[-1]["messages"]):]] == ["assistant", "user"]


def _restated(ctx):
    """The protocol written again with one deliverable fewer: another proposal of the same
    design."""
    spec = read_protocol(ctx.workspace)
    write_protocol(ctx.workspace, spec.model_copy(update={"observables": {
        name: stated for name, stated in spec.observables.items() if name != "never"}}))


def _design_dropped(ctx, paths=None):
    spec = read_protocol(ctx.workspace)
    write_protocol(ctx.workspace, spec.model_copy(update={"active_site": None}))


# (what becomes of the proposal between its review and the resumed assay; how that assay
# ends, whether it read a guided design, the checkpoint of each review it ran). The proposal
# is read again on resume: the one its review passed is carried on, another is reviewed
# first, and one that states no design is the researcher's, neither reviewed nor carried on
RESUMED = [
    ([], "completed", True, ["post_analysis"]),
    ([_restated], "completed", True, ["pre_spend", "post_analysis"]),
    ([_design_dropped], "needs_researcher", False, []),
]


@pytest.mark.parametrize("then,status,guided,checkpoints", RESUMED)
def test_a_resumed_assay_carries_on_the_proposal_its_review_passed(
        ws_ctx, tmp_path, monkeypatch, then, status, guided, checkpoints):
    eps = tmp_path / "eps"
    run = _proposed(ws_ctx)
    AssayRunner("fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
                critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    _drafted(ws_ctx, monkeypatch, run=run)
    for change in then:
        change(ws_ctx)
    resumed = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"), says("approve"))
    ).run(QUESTION, resume=True)
    assert (resumed.status, resumed.guided, [v.checkpoint for v in resumed.critic_verdicts],
            len(resumed.lead_episodes)) == (status, guided, checkpoints,
                                            len(checkpoints[-1:]))


def _undesigned(ctx):
    _proposed(ctx)
    _design_dropped(ctx)


# (the study the lead leaves for the proposal's review; where the assay points the lead to
# carry it on, the lead's phases, the checkpoint of each review). The design the protocol
# states routes the assay: an active-site design to its topic, a calibration alone to the
# force-matching skill; a proposal that states neither is the lead's to complete, once, and
# no critic reads it
ROUTES = [
    (_proposed, ACTIVE_SITE_GUIDE, 1, ["pre_spend"]),
    (_calibration_study, CALIBRATION_GUIDE, 1, ["pre_spend"]),
    (_undesigned, "", 2, []),
]


@pytest.mark.parametrize("study,guide,phases,checkpoints", ROUTES)
def test_an_assay_is_carried_as_the_design_its_protocol_states_says(
        ws_ctx, tmp_path, study, guide, phases, checkpoints):
    study(ws_ctx)
    result = AssayRunner(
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
    paths = _drafted(ctx, monkeypatch)
    stated = (ctx.workspace.root / PROTOCOL_FILE).read_text()
    _design_dropped(ctx)
    return {**paths, "protocol": stated}


def _design_stated(ctx, paths):
    (ctx.workspace.root / PROTOCOL_FILE).write_text(paths["protocol"])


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


# (the lead's phase in which it revises the mandate, each review's decision, the reviews the
# assay ran): a mandate the lead revised as it carried the study out, or as it revised its
# draft for the referee, holds no approval, so the assay is the researcher's and no referee's
# approval completes it; once they approve the revision, the resumed assay carries it on
REVISED = [
    (2, ["approve"], ["pre_spend"]),
    (3, ["approve", "revise", "approve"], ["pre_spend", "post_analysis", "post_analysis"]),
]


@pytest.mark.parametrize("phase,decisions,checkpoints", REVISED)
def test_a_mandate_the_lead_revised_is_the_researchers_and_carried_on_once_approved(
        ws_ctx, tmp_path, monkeypatch, phase, decisions, checkpoints):
    from myrmidon.core.mandate import holding

    eps = tmp_path / "eps"
    _drafted(ws_ctx, monkeypatch)
    first = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=_lead(phase, lambda: _mandate_revised(ws_ctx), at=phase),
        critic_completion_fn=scripted(*[says(d, "an issue") for d in decisions])).run(QUESTION)
    held = holding(ws_ctx.workspace)
    _approved(ws_ctx)
    resumed = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, images=True, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert (first.status, first.awaits_approval, len(first.lead_episodes),
            [v.checkpoint for v in first.critic_verdicts], held) == (
        "needs_researcher", True, phase, checkpoints, None)
    assert (resumed.status, [v.checkpoint for v in resumed.critic_verdicts]) == (
        "completed", ["post_analysis"])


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
# while the referee first reviews it; whether the critics' model reads images; how the assay
# ends, whether the protocol stated a guided design when last read, how the report stood
# when a review last read it, the lead's phases, each review as (checkpoint, decision,
# superseded, visual inspection), and the figures the last review's request carried, by
# kind). Every critic approves. An assay completes on a current report whose figures the
# referee was shown as the study holds them; a proposal with no design is the lead's to
# complete, once, before any critic is asked, and a design gone after analysis ends the
# assay; a report that is absent, stale, held or changed is the lead's to write, once; a
# review the study changed under is no review; figures a referee could not be shown leave
# its approval to the researcher
PRE = ("pre_spend", "approve", False, "inspected")
POST = ("post_analysis", "approve", False, "inspected")
OVERTAKEN = ("post_analysis", "approve", True, "inspected")
BLIND = [("pre_spend", "approve", False, "unavailable"),
         ("post_analysis", "approve", False, "unavailable")]
STANDS = [
    ("current", _drafted, None, None, True,
     "completed", True, "current", 2, [PRE, POST], THREE_FIGURES),
    ("no_design", _no_design, None, None, True, "needs_researcher", False, "", 2, [], ()),
    ("design_stated_on_revision", _no_design, _design_stated, None, True,
     "completed", True, "current", 3, [PRE, POST], THREE_FIGURES),
    ("report_absent", _unreported, None, None, True,
     "needs_researcher", True, "absent", 3, [PRE, POST, POST], THREE_FIGURES),
    ("report_stale", _then(_measured_again), None, None, True,
     "needs_researcher", True, "stale", 3, [PRE, POST, POST], THREE_FIGURES),
    ("report_held", _then(_figure_replaced), None, None, True,
     "needs_researcher", True, "held", 3, [PRE, POST, POST], ("trace", "gap")),
    ("report_changed", _then(_report_edited), None, None, True,
     "needs_researcher", True, "changed", 3, [PRE, POST, POST], THREE_FIGURES),
    ("measured_under_review", _drafted, None, _measured_again, True,
     "needs_researcher", True, "stale", 2, [PRE, OVERTAKEN, POST], THREE_FIGURES),
    ("figure_replaced_under_review", _drafted, None, _figure_replaced, True,
     "needs_researcher", True, "held", 2, [PRE, OVERTAKEN, POST], ("trace", "gap")),
    ("design_dropped_under_review", _drafted, None, _design_dropped, True,
     "needs_researcher", False, "", 2, [PRE, OVERTAKEN], THREE_FIGURES),
    ("text_only_session", _drafted, None, None, False,
     "needs_researcher", True, "current", 2, BLIND, ()),
    ("figures_not_images", _not_images, None, None, True,
     "needs_researcher", True, "current", 2, BLIND, ()),
]


@pytest.mark.parametrize(
    "study,revised,during,images,status,guided,report,phases,reviews,seen",
    [row[1:] for row in STANDS], ids=[row[0] for row in STANDS])
def test_an_assay_completes_on_a_current_report_of_its_design_whose_figures_were_seen(
        ws_ctx, tmp_path, monkeypatch, study, revised, during, images, status, guided,
        report, phases, reviews, seen):
    paths = study(ws_ctx, monkeypatch)
    root = ws_ctx.workspace.root
    held = [((root / paths[kind]).read_bytes(), "image/png") for kind in seen]
    referee = Referee(during and (lambda: during(ws_ctx, paths)))
    result = AssayRunner(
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
