"""A study worked by one lead session between two independent reviews.

The lead is one stateful session on the study's tools. Before anything is booked, and again
before the report stands, a critic reads the study in a session of its own: a fresh history,
the read-only ``critic`` tool profile, one verdict. A critic that asks for a revision gets
one; what it still does not approve goes to the researcher.

Sessions only. Every rule of the study — what a comparison may change once runs exist, what
a claim may state, what may be booked — is the registry's, applied when the lead calls a
tool; nothing here reads a study's files or decides its chemistry.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.core.evidence import study_decisions
from myrmidon.core.tool import REGISTRY, ToolContext, ToolRegistry
from myrmidon.core.workspace import Workspace
from myrmidon.errors import MyrmidonError
from myrmidon.server.agent.loop import AgentLoop, Episode, StopReason
from myrmidon.server.agent.transcript import Transcript, trace_history

Checkpoint = Literal["pre_spend", "post_analysis"]

#: the profile a critic's session is shown (tools/profiles.yaml)
CRITIC_PROFILE = "critic"
#: the lead's transcript within an assay's transcript directory: what a resumed assay reads
LEAD_EPISODE = "lead"
#: revisions a critic may ask of the lead at one checkpoint
MAX_REVISIONS = 1
#: the subject a recorded decision to take a comparison's follow-up starts with
BRANCH_SUBJECT = "branch:"

_VERDICT = """\
You cannot change the study, and you have seen none of the lead's reasoning: judge what is \
recorded. Decide one of: approve (nothing blocks), revise (the lead can correct it from \
what the study holds), needs_researcher (it takes an input or a choice only the researcher \
can give). End your answer with one JSON object and nothing after it:
{"decision": "approve" | "revise" | "needs_researcher", "issues": ["one checkable issue, \
naming the file, stage, atom or claim it is about", ...]}"""

PRE_SPEND_CRITIC_PROMPT = f"""\
You are the pre-spend modeling critic of a simulation study: an independent, adversarial \
reviewer. No compute has been spent. Read the study as it is recorded — study_open, \
mandate_show, file_read on the protocol and the system's files — and look for what would \
make the planned compute answer a different question than the one asked:
- a protonation, tautomer, charge, spin or redox state the recorded evidence does not support;
- an atom role of the comparison that the built system does not bear out;
- a QM region whose boundary cuts the chemistry in question;
- arms that differ in more than the stated factor, or do not start from matched configurations;
- starts counted as independent that are not;
- output too sparse for the declared observable;
- a ceiling that leaves a mandatory stage or a declared follow-up unpaid.

{_VERDICT}"""

POST_ANALYSIS_REFEREE_PROMPT = f"""\
You are the post-analysis referee of a simulation study: an independent, adversarial \
reviewer. The runs are done and a report is drafted. Read the study as it is recorded — \
study_open, stage_inspect on each stage that ran, file_read on the protocol, the report \
and each figure's evidence file — and look for a claim that states more than the evidence:
- a comparison whose endpoint, arms or contrast differ from the one declared before the runs;
- more than one follow-up taken, or one taken without a recorded decision;
- an attempted start or a failed run left out of the count a claim rests on;
- a general claim resting on one start, on starts that are not independent, or on starts \
that disagree in direction;
- a number stated without its uncertainty, or a figure without the evidence it was drawn from;
- a competing explanation the evidence does not exclude and the claim does not name.

{_VERDICT}"""

_CRITIC_PROMPTS: dict[str, str] = {"pre_spend": PRE_SPEND_CRITIC_PROMPT,
                                   "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}

_SETUP = """\
{question}

Prepare only: build and check the system, state the protocol with the comparison it is to \
decide, and propose the mandate. Book nothing. When the proposal is ready, say what you \
prepared: an independent critic reads the study before the researcher is asked to approve."""

_EXECUTE = """\
The proposal passed its review. Run the stages the mandate covers, measure the declared \
observable on every arm and start, and keep every failed run on record. At most one of the \
comparison's declared follow-ups may be taken, its decision recorded before it is added. \
Then draft the report: an independent referee reads the study before it stands."""

_BRANCH_TAKEN = """

The study already records the follow-up decision "{subject}": {choice}. Carry that one on; \
take no other."""

_REVISE = """\
An independent review of the study asks for a revision before it goes on:
{issues}

Correct each in the study itself, then say what you changed. This is the only revision: \
what the review still does not approve goes to the researcher."""


class CriticVerdict(BaseModel):
    """What one critic session concluded at its checkpoint."""

    checkpoint: Checkpoint
    decision: Literal["approve", "revise", "needs_researcher"]
    issues: list[str] = Field(default_factory=list)
    episode_id: str = ""


class AssayResult(BaseModel):
    """How an assay ended: ``completed`` (both reviews approved), ``needs_researcher`` (a
    review did not), ``stopped`` (the lead did not finish a phase, or approval was
    withheld)."""

    status: Literal["completed", "needs_researcher", "stopped"]
    lead_episodes: list[Episode] = Field(default_factory=list)
    critic_verdicts: list[CriticVerdict] = Field(default_factory=list)
    branch_selected: str = ""
    workspace: str = ""


def _verdict(checkpoint: Checkpoint, episode: Episode) -> CriticVerdict:
    """The verdict a critic's answer ends with. An answer that states none readably counts
    as a request to revise: a review that cannot be read has not approved."""
    answer = episode.final_answer or ""
    try:
        stated = json.loads(answer[answer.rindex("{"):answer.rindex("}") + 1])
        return CriticVerdict(checkpoint=checkpoint, episode_id=episode.episode_id,
                             decision=stated["decision"], issues=stated.get("issues", []))
    except (ValueError, KeyError, TypeError, AttributeError):
        return CriticVerdict(
            checkpoint=checkpoint, episode_id=episode.episode_id, decision="revise",
            issues=["the review ended without a verdict that could be read "
                    f"({episode.stop_reason.value}): {answer[-200:]}"])


def run_critic(model: str, ctx: ToolContext, *, checkpoint: Checkpoint, prompt: str,
               registry: ToolRegistry = REGISTRY, completion_fn=None, transcript_dir: Path,
               max_turns: int = 6) -> CriticVerdict:
    """One review of the study ``ctx`` is in, by a session that shares nothing with the
    lead's: its own context on the ``critic`` profile, its own history, its own transcript
    (``episode_id`` of the verdict, in ``transcript_dir``)."""
    own = dataclasses.replace(
        ctx, config=ctx.config.model_copy(update={"tool_profile": CRITIC_PROFILE}),
        unattended=True)
    loop = AgentLoop(model, own, registry=registry, max_turns=max_turns,
                     transcript_dir=transcript_dir, completion_fn=completion_fn)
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
    draft. ``approve_fn`` stands for the researcher's approval where a caller has one to
    give; without it the mandate's own gate is what holds the lead's runs."""

    def __init__(self, model: str, ctx: ToolContext, *, transcript_dir: Path,
                 registry: ToolRegistry = REGISTRY, lead_completion_fn=None,
                 critic_completion_fn=None,
                 approve_fn: Callable[[Workspace], bool] | None = None,
                 max_turns: int = 40):
        self.model = model
        self.ctx = ctx
        self.transcript_dir = Path(transcript_dir)
        self.registry = registry
        self.lead_completion_fn = lead_completion_fn
        self.critic_completion_fn = critic_completion_fn
        self.approve_fn = approve_fn
        self.max_turns = max_turns

    def run(self, question: str, *, resume: bool = False) -> AssayResult:
        """The assay from its start, or — ``resume`` — from the researcher's approval on,
        the lead's session restored from its transcript."""
        result = AssayResult(status="stopped")
        lead = AgentLoop(self.model, self.ctx, registry=self.registry,
                         max_turns=self.max_turns, transcript_dir=self.transcript_dir,
                         completion_fn=self.lead_completion_fn)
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
        if self.ctx.workspace is None or (
                self.approve_fn is not None and not self.approve_fn(self.ctx.workspace)):
            return self._closed(result)
        taken = self._branch()
        prompt = _EXECUTE + (_BRANCH_TAKEN.format(subject=taken.subject, choice=taken.choice)
                             if taken else "")
        if ask(prompt) and self._reviewed("post_analysis", question, ask, result):
            result.status = "completed"
        return self._closed(result)

    def _reviewed(self, checkpoint: Checkpoint, question: str, ask: Callable[[str], bool],
                  result: AssayResult) -> bool:
        """Whether the critic of this checkpoint approves the study, the lead given its one
        revision; a refusal that stands sets the result's status."""
        for revision in range(MAX_REVISIONS + 1):
            verdict = run_critic(
                self.model, self.ctx, checkpoint=checkpoint, registry=self.registry,
                prompt=f"The question the study is to answer:\n{question}",
                completion_fn=self.critic_completion_fn, transcript_dir=self.transcript_dir)
            result.critic_verdicts.append(verdict)
            if verdict.decision == "approve":
                return True
            if verdict.decision == "needs_researcher" or revision == MAX_REVISIONS:
                result.status = "needs_researcher"
                return False
            if not ask(_REVISE.format(issues="\n".join(f"- {i}" for i in verdict.issues))):
                return False
        return False

    def _branch(self):
        """The study's latest recorded decision to take a follow-up, if it records one."""
        decided = [d for _, d in study_decisions(self.ctx.workspace.ledger.events(),
                                                 category="analysis", forms=False)
                   if d.subject.startswith(BRANCH_SUBJECT)]
        return decided[-1] if decided else None

    def _closed(self, result: AssayResult) -> AssayResult:
        if self.ctx.workspace is not None:
            result.workspace = str(self.ctx.workspace.root)
            taken = self._branch()
            result.branch_selected = taken.choice if taken else ""
        return result
