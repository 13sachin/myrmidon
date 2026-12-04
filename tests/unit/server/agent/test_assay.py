"""A study worked by a lead session between two independent reviews, with scripted models:
no network, no LLM, nothing booked."""

import json
from pathlib import Path

import pytest
from tests.conftest import sign, structure_mandate
from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted

from myrmidon.server.agent.assay import (
    LEAD_EPISODE,
    POST_ANALYSIS_REFEREE_PROMPT,
    PRE_SPEND_CRITIC_PROMPT,
    AssayRunner,
    run_critic,
)
from myrmidon.server.agent.transcript import Transcript, model_calls

PROMPTS = {"pre_spend": PRE_SPEND_CRITIC_PROMPT, "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}
QUESTION = "Does protonating the lysine tighten the near-attack geometry?"


def says(decision, *issues):
    """A critic's closing answer."""
    return FakeMessage(content=json.dumps({"decision": decision, "issues": list(issues)}))


def did(text="Done."):
    """The lead's closing answer of a phase."""
    return FakeMessage(content=text)


def _events(directory: Path, episode_id: str) -> list[dict]:
    return Transcript(directory, episode_id=episode_id).events()


# (the critic's closing answer; the decision read from it; how many issues the verdict
# carries). An answer with no verdict that can be read has not approved, and says so in one
VERDICTS = [
    ('{"decision": "approve", "issues": []}', "approve", 0),
    ('The QM region cuts the ring {see qm_region}.\n```json\n{"decision": "revise", '
     '"issues": ["C4 is outside the QM region", "no matched start"]}\n```', "revise", 2),
    ('{"decision": "needs_researcher", "issues": ["no pKa evidence for LYS"]}',
     "needs_researcher", 1),
    ("The setup looks sound to me.", "revise", 1),
    ('{"decision": "approve", "issues": [', "revise", 1),
    ('{"decision": "accept"}', "revise", 1),
    ('["approve"]', "revise", 1),
    (None, "revise", 1),
]


@pytest.mark.parametrize("answer,decision,issues", VERDICTS)
def test_a_critic_answer_is_read_as_its_verdict_or_as_a_request_to_revise(
        ws_ctx, tmp_path, answer, decision, issues):
    verdict = run_critic("fake", ws_ctx, checkpoint="pre_spend", prompt=QUESTION,
                         completion_fn=scripted(FakeMessage(content=answer)),
                         transcript_dir=tmp_path / "eps")
    assert (verdict.checkpoint, verdict.decision, len(verdict.issues)) \
        == ("pre_spend", decision, issues)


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
        ws_ctx, tmp_path, decisions, approved, status, phases, checkpoints):
    structure_mandate(ws_ctx)
    held = [sign(ws_ctx)] if approved else []
    runner = AssayRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps",
        lead_completion_fn=scripted(*[did() for _ in range(phases)]),
        critic_completion_fn=scripted(*[says(d, "an issue") for d in decisions]))
    result = runner.run(QUESTION)
    assert (result.status, len(result.lead_episodes), result.awaits_approval) \
        == (status, phases, not held)
    assert [(v.checkpoint, v.decision) for v in result.critic_verdicts] \
        == list(zip(checkpoints, decisions, strict=True))
    assert result.workspace == str(ws_ctx.workspace.root)


def test_a_critic_shares_no_history_with_the_lead_and_reaches_no_tool_that_changes_a_study(
        ws_ctx, tmp_path):
    eps = tmp_path / "eps"
    structure_mandate(ws_ctx)
    sign(ws_ctx)
    before = len(list(ws_ctx.workspace.ledger.events()))
    reach = FakeMessage(tool_calls=[
        FakeToolCall("protocol_write", {"stages": []}, "c1"),
        FakeToolCall("stage_run", {"stage": "nvt"}, "c2"),
        FakeToolCall("decision_record", {"category": "analysis"}, "c3")])
    runner = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps,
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
        ws_ctx, tmp_path):
    eps = tmp_path / "eps"
    structure_mandate(ws_ctx)
    first = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(did("The proposal is ready.")),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    asked = model_calls(_events(eps, LEAD_EPISODE))
    sign(ws_ctx)
    resumed = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, lead_completion_fn=scripted(did()),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert (first.status, first.awaits_approval, resumed.status) \
        == ("needs_researcher", True, "completed")
    assert [v.checkpoint for v in resumed.critic_verdicts] == ["post_analysis"]
    again = model_calls(_events(eps, LEAD_EPISODE))[len(asked)]["messages"]
    assert again[:len(asked[-1]["messages"])] == asked[-1]["messages"]
    assert [m["role"] for m in again[len(asked[-1]["messages"]):]] == ["assistant", "user"]
