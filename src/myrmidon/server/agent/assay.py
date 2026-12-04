"""A study worked by one lead session between two independent reviews.

The lead is one stateful session on the study's tools. Before anything is booked, and again
before the report stands, a critic reads the study in a session of its own: a fresh history,
the read-only ``critic`` tool profile, one verdict. A critic that asks for a revision gets
one; what it still does not approve goes to the researcher.

Sessions only. Every rule of the study — what a comparison may change once runs exist, what
a claim may state, what may be booked — is the registry's, applied when the lead calls a
tool; what a review looks for is a skill topic the critic loads. Nothing here reads a
study's ledger, protocol or results, or decides its chemistry.

``myrmidon critic`` runs one checkpoint's review of a study (``run_critic``). ``myrmidon
assay`` runs a whole one on the native loop (``AssayRunner``): it ends once the proposal
passes its review, for the researcher to approve the mandate, and carries on when resumed.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.core.mandate import holding
from myrmidon.core.tool import REGISTRY, ToolContext, ToolRegistry
from myrmidon.errors import MyrmidonError
from myrmidon.server.agent.loop import Episode, StopReason
from myrmidon.server.agent.session import build_loop
from myrmidon.server.agent.transcript import Transcript, trace_history

Checkpoint = Literal["pre_spend", "post_analysis"]

#: the profile a critic's session is shown (tools/profiles.yaml)
CRITIC_PROFILE = "critic"
#: the lead's transcript within an assay's transcript directory: what a resumed assay reads
LEAD_EPISODE = "lead"
#: revisions a critic may ask of the lead at one checkpoint
MAX_REVISIONS = 1
#: the skill topic that holds what a review looks for, and its section for each checkpoint
REVIEW_TOPIC = "study-review"

_CRITIC = """\
You are the {role} of a simulation study: an independent, adversarial reviewer in a \
session of your own. {stands} Your tools read the study and change nothing, and you have \
seen none of the lead's reasoning: judge what is recorded. First \
skill_lookup(topic="{topic}") and review the study as its section "{section}" says.

Decide one of: approve (nothing blocks), revise (the lead can correct it from what the \
study holds), needs_researcher (it takes an input or a choice only the researcher can \
give). End your answer with one JSON object and nothing after it:
{{"decision": "approve" | "revise" | "needs_researcher", "issues": ["one checkable issue, \
naming the file, stage, atom or claim it is about", ...]}}"""

PRE_SPEND_CRITIC_PROMPT = _CRITIC.format(
    role="pre-spend critic", stands="Nothing has been booked.", topic=REVIEW_TOPIC,
    section="Before spend")
POST_ANALYSIS_REFEREE_PROMPT = _CRITIC.format(
    role="post-analysis referee", stands="The runs are done and a report is drafted.",
    topic=REVIEW_TOPIC, section="After analysis")

#: what a critic is asked where its caller states no question: the study records its own
RECORDED_QUESTION = ("The question the study is to answer is the one its mandate and "
                     "protocol record.")

_CRITIC_PROMPTS: dict[str, str] = {"pre_spend": PRE_SPEND_CRITIC_PROMPT,
                                   "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}

#: the skill topic that holds how the lead carries an assay
ASSAY_TOPIC = "active-site-assay"

_SETUP = f"""\
{{question}}

This is the setup phase of an assay; skill_lookup(topic="{ASSAY_TOPIC}") says how one is \
carried. Prepare the study up to its mandate proposal and book nothing, then say what you \
prepared: an independent critic reads the study before the researcher is asked to approve."""

_EXECUTE = f"""\
The proposal passed its review and the researcher approved the mandate. Carry the study \
on to a drafted report, as the {ASSAY_TOPIC} topic says: an independent referee reads the \
study before the report stands."""

_REVISE = """\
An independent review of the study has these issues:
{issues}

Correct them in the study, once, then say what you changed."""


class CriticVerdict(BaseModel):
    """What one critic session concluded at its checkpoint."""

    checkpoint: Checkpoint
    decision: Literal["approve", "revise", "needs_researcher"]
    issues: list[str] = Field(default_factory=list)
    episode_id: str = ""
    #: how the critic's session ended, what it used and where it is recorded
    stop_reason: StopReason = StopReason.COMPLETED
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    transcript_path: str | None = None


class AssayResult(BaseModel):
    """How an assay ended: ``completed`` (both reviews approved), ``needs_researcher`` (a
    review did not, or — ``awaits_approval`` — the proposal passed its review and the
    mandate is the researcher's to approve), ``stopped`` (the lead did not finish a
    phase)."""

    status: Literal["completed", "needs_researcher", "stopped"]
    lead_episodes: list[Episode] = Field(default_factory=list)
    critic_verdicts: list[CriticVerdict] = Field(default_factory=list)
    awaits_approval: bool = False
    workspace: str = ""


def _verdict(checkpoint: Checkpoint, episode: Episode) -> CriticVerdict:
    """The verdict a critic's answer ends with. An answer that states none readably counts
    as a request to revise: a review that cannot be read has not approved."""
    answer = episode.final_answer or ""
    session = episode.model_dump(include={"episode_id", "stop_reason", "error",
                                          "prompt_tokens", "completion_tokens",
                                          "transcript_path"})
    try:
        stated = json.loads(answer[answer.rindex("{"):answer.rindex("}") + 1])
        return CriticVerdict(checkpoint=checkpoint, **session,
                             decision=stated["decision"], issues=stated.get("issues", []))
    except (ValueError, KeyError, TypeError, AttributeError):
        return CriticVerdict(
            checkpoint=checkpoint, **session, decision="revise",
            issues=["the review ended without a verdict that could be read "
                    f"({episode.stop_reason.value}): {answer[-200:]}"])


def run_critic(model: str, ctx: ToolContext, *, checkpoint: Checkpoint,
               prompt: str = RECORDED_QUESTION, registry: ToolRegistry = REGISTRY,
               completion_fn=None, endpoint=None, transcript_dir: Path,
               max_turns: int = 6) -> CriticVerdict:
    """One review of the study ``ctx`` is in, by a session that shares nothing with the
    lead's: its own context on the ``critic`` profile, its own history, its own transcript
    (``episode_id`` of the verdict, in ``transcript_dir``), on ``endpoint`` where one is
    named. Its first turn is its own: no skill is chosen for a review."""
    own = dataclasses.replace(
        ctx, config=ctx.config.model_copy(update={"tool_profile": CRITIC_PROFILE}),
        unattended=True)
    loop = build_loop(own, model, endpoint=endpoint, registry=registry,
                      completion_fn=completion_fn, opening=None, max_turns=max_turns,
                      transcript_dir=transcript_dir)
    return _verdict(checkpoint, loop.run(prompt, system_prompt=_CRITIC_PROMPTS[checkpoint]))


def _saved_history(transcript: Transcript) -> list[dict]:
    """The lead's messages as its transcript holds them: every request's history, and the
    answer the last one got (an answer joins the trace only with the request after it)."""
    events = transcript.events()
    history = trace_history(events, check=False)
    last = next((e for e in reversed(events) if e.get("kind") == "model_call"), None)
    reply = (last or {}).get("response")
    if reply and not reply["tool_calls"]:
        history.append({"role": "assistant", "content": reply["content"]})
    return history


class AssayRunner:
    """One study taken from its question to its report: the lead prepares, a critic reviews
    the proposal, the researcher approves, the lead runs and measures, a referee reviews the
    draft. The approval is the researcher's own act, outside any session: an assay whose
    study holds no approved mandate ends there, and is resumed once it does."""

    def __init__(self, model: str, ctx: ToolContext, *, transcript_dir: Path,
                 lead_completion_fn=None, critic_completion_fn=None, max_turns: int = 40,
                 endpoint=None):
        self.model = model
        self.endpoint = endpoint
        self.ctx = ctx
        self.transcript_dir = Path(transcript_dir)
        self.lead_completion_fn = lead_completion_fn
        self.critic_completion_fn = critic_completion_fn
        self.max_turns = max_turns

    def run(self, question: str, *, resume: bool = False) -> AssayResult:
        """The assay from its start, or — ``resume`` — from the researcher's approval on,
        the lead's session restored from its transcript."""
        result = AssayResult(status="stopped")
        lead = build_loop(self.ctx, self.model, endpoint=self.endpoint,
                          completion_fn=self.lead_completion_fn,
                          max_turns=self.max_turns, transcript_dir=self.transcript_dir)
        transcript = Transcript(self.transcript_dir, episode_id=LEAD_EPISODE)
        if resume != transcript.path.exists():
            raise MyrmidonError(
                f"{transcript.path}: " + ("no lead session to resume" if resume else
                                          "a lead session is recorded here; resume it"))

        def ask(prompt: str) -> bool:
            episode = lead.ask(prompt)
            result.lead_episodes.append(episode)
            return (episode.stop_reason is StopReason.COMPLETED
                    and self.ctx.workspace is not None)

        if resume:
            lead.start(transcript=transcript, messages=_saved_history(transcript))
        else:
            lead.start(transcript=transcript)
            if not (ask(_SETUP.format(question=question))
                    and self._reviewed("pre_spend", question, ask, result)):
                return self._closed(result)
        if self.ctx.workspace is None:
            return self._closed(result)
        if holding(self.ctx.workspace) is None:  # the mandate as it stands is not approved
            result.status, result.awaits_approval = "needs_researcher", True
            return self._closed(result)
        if ask(_EXECUTE) and self._reviewed("post_analysis", question, ask, result):
            result.status = "completed"
        return self._closed(result)

    def _reviewed(self, checkpoint: Checkpoint, question: str, ask: Callable[[str], bool],
                  result: AssayResult) -> bool:
        """Whether the critic of this checkpoint approves the study, the lead given its one
        revision; a refusal that stands sets the result's status."""
        for revision in range(MAX_REVISIONS + 1):
            verdict = run_critic(
                self.model, self.ctx, checkpoint=checkpoint,
                prompt=f"The question the study is to answer:\n{question}",
                completion_fn=self.critic_completion_fn, endpoint=self.endpoint,
                transcript_dir=self.transcript_dir)
            result.critic_verdicts.append(verdict)
            if verdict.decision == "approve":
                return True
            if verdict.decision == "needs_researcher" or revision == MAX_REVISIONS:
                result.status = "needs_researcher"
                return False
            if not ask(_REVISE.format(issues="\n".join(f"- {i}" for i in verdict.issues))):
                return False
        return False

    def _closed(self, result: AssayResult) -> AssayResult:
        if self.ctx.workspace is not None:
            result.workspace = str(self.ctx.workspace.root)
        return result
