"""A study worked by one lead session between two independent reviews.

The lead is one stateful session on the study's tools. Before anything is booked, and again
before the report stands, a critic reads the study in a session of its own: a fresh history,
the read-only ``critic`` tool profile, one verdict. A critic that asks for a revision gets
one; what it still does not approve goes to the researcher.

Sessions only. Every rule of the study — what a comparison may change once runs exist, what
a claim may state, what may be booked — is the registry's, applied when the lead calls a
tool; what a review looks for is a skill topic the critic loads. Nothing here reads a
study's ledger, protocol or results, or decides its chemistry: what a review is a review of
is the study's own account (``orchestration/report.py::review_snapshot``), of which a
session compares the digest, reads whether a design is stated and how the report stands,
and shows the critic the figures that stand.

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
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.errors import MyrmidonError
from myrmidon.orchestration.report import review_snapshot
from myrmidon.server.agent.loop import Episode, StopReason
from myrmidon.server.agent.pydantic_adapter import read_attachment
from myrmidon.server.agent.session import build_loop
from myrmidon.server.agent.transcript import Transcript, image_part, trace_history

Checkpoint = Literal["pre_spend", "post_analysis"]

#: the profile a critic's session is shown (tools/profiles.yaml)
CRITIC_PROFILE = "critic"
#: the lead's transcript within an assay's transcript directory: what a resumed assay reads
LEAD_EPISODE = "lead"
#: revisions a critic may ask of the lead at one checkpoint
MAX_REVISIONS = 1
#: the skill topic that holds what a review looks for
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

#: where the lead reads how an assay is carried, by the guided design its protocol states:
#: an active-site design's topic, a force-field calibration's skill
ACTIVE_SITE_GUIDE = 'skill_lookup(topic="active-site-assay")'
CALIBRATION_GUIDE = 'skill_lookup(skill="force-matching")'

_SETUP = f"""\
{{question}}

This is the setup phase of an assay. The question selects its guided design, and the design \
where to read how the assay is carried: {ACTIVE_SITE_GUIDE} for a process at a structure's \
site, {CALIBRATION_GUIDE} for a force-field calibration against QM/MM reference forces. \
Prepare the study up to its mandate proposal and book nothing, then say what you \
prepared: an independent critic reads the study before the researcher is asked to approve."""

_EXECUTE = """\
The proposal passed its review and the researcher approved the mandate. Carry the study \
on to a drafted report, as {guide} says: an independent referee reads the study before the \
report stands."""

_REVISE = """\
An independent review of the study has these issues:
{issues}

Correct them in the study, once, then say what you changed."""

#: what the lead is told where its proposal states no design a critic could review
_NO_DESIGN = ("the protocol states no guided design (active_site, or force_matching for a "
              "calibration): state the design the question selects with protocol_write "
              "before the proposal is reviewed")
#: what the lead is told where a referee read a study whose report does not stand
_NO_REPORT = ("the study holds no current report (its report is {status}{findings}): write "
              "it with study_report once the last measurement is made and the last figure "
              "saved")
#: the event by which the lead's transcript keeps each review that stood: its checkpoint,
#: the digest of the study as reviewed and the critic's episode
REVIEW_EVENT = "review"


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
    #: why the answer states no verdict that stands, "" where it states one: it holds no
    #: decision (``no_verdict``), one cut off or outside any complete object
    #: (``incomplete``), one that is not of the schema (``invalid``), or several that
    #: disagree (``contradictory``)
    unread: Literal["", "no_verdict", "incomplete", "invalid", "contradictory"] = ""
    #: the digest of the study as it was reviewed (``review_snapshot``)
    digest: str = ""
    #: an assay found the study another revision once the review ended: the verdict is of
    #: a study that is gone
    superseded: bool = False
    #: ``inspected`` where the critic's request carried every figure that stands as an
    #: image; else no pixel was seen, whatever the critic read as text
    visual_inspection: Literal["inspected", "unavailable"] = "unavailable"


class AssayResult(BaseModel):
    """How an assay ended: ``completed`` (both reviews approved the study as it stands,
    its report current and its figures seen), ``needs_researcher`` (a review did not, the
    protocol states no guided design, the figures could not be shown, or —
    ``awaits_approval`` — the proposal passed its review and the mandate is the
    researcher's to approve), ``stopped`` (the lead did not finish a phase)."""

    status: Literal["completed", "needs_researcher", "stopped"]
    lead_episodes: list[Episode] = Field(default_factory=list)
    critic_verdicts: list[CriticVerdict] = Field(default_factory=list)
    awaits_approval: bool = False
    workspace: str = ""
    #: whether the protocol stated a guided design when the assay last read it
    #: (``review_snapshot``): a study that states none is neither approved nor completed
    guided: bool = False
    #: how the report stood when the assay last read it (``review_snapshot``), "" where it
    #: read none
    report_status: str = ""
    #: where the lead was pointed to carry the study on, by the design the protocol stated
    #: when the assay last read it (``assay_guide``), "" where it states none
    guide: str = ""


def _verdict(checkpoint: Checkpoint, episode: Episode) -> CriticVerdict:
    """The verdict a critic's answer states: its decision objects, each complete and of
    the schema, all of one decision; a code fence around one and commentary after it are
    allowed. An answer that states none, one cut off, one that is not of the schema or two
    that disagree counts as a request to revise, with why in ``unread``: a review that
    cannot be read has not approved."""
    answer = episode.final_answer or ""
    session = episode.model_dump(include={"episode_id", "stop_reason", "error",
                                          "prompt_tokens", "completion_tokens",
                                          "transcript_path"})
    # each object the answer holds, and the text from a brace that opens none of them to
    # the next that does: where a decision that was cut off, or never closed, lies
    decoder, stated, fragments, broken, at = json.JSONDecoder(), [], [], None, 0
    while (start := answer.find("{", at)) != -1:
        try:
            found, at = decoder.raw_decode(answer, start)
        except ValueError:
            broken, at = start if broken is None else broken, start + 1
            continue
        if broken is not None:
            fragments.append(answer[broken:start])
            broken = None
        if isinstance(found, dict) and "decision" in found:
            stated.append(found)
    if broken is not None:
        fragments.append(answer[broken:])
    verdicts, unread = [], ""
    for found in stated:
        try:
            verdicts.append(CriticVerdict(checkpoint=checkpoint, **session,
                                          decision=found["decision"],
                                          issues=found.get("issues", [])))
        except ValueError:
            unread = "invalid"
    if any('"decision"' in fragment for fragment in fragments):
        unread = "incomplete"
    elif not unread and len({v.decision for v in verdicts}) != 1:
        unread = "contradictory" if verdicts else "no_verdict"
    if not unread:
        return verdicts[-1]
    return CriticVerdict(
        checkpoint=checkpoint, **session, decision="revise", unread=unread,
        issues=[f"the review ended without a verdict that could be read ({unread}, "
                f"{episode.stop_reason.value}): {answer[-200:]}"])


def assay_guide(snapshot: dict) -> str:
    """Where the lead reads how the assay of a study as ``snapshot`` states it
    (``review_snapshot``) is carried: the active-site topic where its protocol states an
    active-site design, else the force-matching skill where it states a calibration, else
    ""."""
    if snapshot["design"] is not None:
        return ACTIVE_SITE_GUIDE
    return CALIBRATION_GUIDE if snapshot["calibration"] is not None else ""


def run_critic(model: str, ctx: ToolContext, *, checkpoint: Checkpoint,
               prompt: str = RECORDED_QUESTION, completion_fn=None, endpoint=None,
               transcript_dir: Path, max_turns: int = 6, snapshot: dict | None = None,
               images: bool | None = None) -> CriticVerdict:
    """One review of the study ``ctx`` is in, by a session that shares nothing with the
    lead's: its own context on the ``critic`` profile, its own history, its own transcript
    (``episode_id`` of the verdict, in ``transcript_dir``), on ``endpoint`` where one is
    named. Its first turn is its own: no skill is chosen for a review.

    The review is of the study as ``snapshot`` states it (``review_snapshot``, read here
    where none is given), and its verdict carries that ``digest``. Where the critic's model
    reads images (``images``; unset, what the endpoint states) its request shows each
    figure of the snapshot the session may attach; ``visual_inspection`` is ``inspected``
    only where that is every one of them."""
    snapshot = snapshot or review_snapshot(ctx, checkpoint)
    own = dataclasses.replace(
        ctx, config=ctx.config.model_copy(update={"tool_profile": CRITIC_PROFILE}),
        unattended=True)
    loop = build_loop(own, model, endpoint=endpoint,
                      completion_fn=completion_fn, opening=None, max_turns=max_turns,
                      transcript_dir=transcript_dir,
                      **({} if images is None else {"images": images}))
    shown = []
    for figure in snapshot["figures"] if loop.images else ():
        part = image_part(figure["path"], figure["type"], figure["sha256"])
        try:
            read_attachment(own, part)
        except Refused:  # a figure this session cannot show is one the critic has not seen
            continue
        shown.append(part)
    if shown:
        prompt += ("\n\nShown with this message, in this order, the figures "
                   + ", ".join(part["path"] for part in shown))
    verdict = _verdict(checkpoint, loop.run(prompt, system_prompt=_CRITIC_PROMPTS[checkpoint],
                                            attachments=shown))
    verdict.digest = snapshot["digest"]
    if shown and len(shown) == len(snapshot["figures"]):
        verdict.visual_inspection = "inspected"
    return verdict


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
    study holds no approved mandate ends there, and is resumed once it does.

    Each review is of one revision of the study (``review_snapshot``): a verdict stands
    only while the study is that revision, the proposal's review is kept in the lead's
    transcript and read again on resume, the protocol states a guided design at each of
    them, and the assay completes only on a report that is current for the study as it
    stands, its figures shown to the referee."""

    def __init__(self, model: str, ctx: ToolContext, *, transcript_dir: Path,
                 lead_completion_fn=None, critic_completion_fn=None, max_turns: int = 40,
                 endpoint=None, images: bool | None = None):
        self.model = model
        self.endpoint = endpoint
        self.ctx = ctx
        self.transcript_dir = Path(transcript_dir)
        self.lead_completion_fn = lead_completion_fn
        self.critic_completion_fn = critic_completion_fn
        self.max_turns = max_turns
        # whether a critic's model reads images; unset, what the endpoint states
        self.images = images

    def run(self, question: str, *, resume: bool = False) -> AssayResult:
        """The assay from its start, or — ``resume`` — from the researcher's approval on,
        the lead's session restored from its transcript. A resumed assay whose proposal is
        not the one its review passed, and that has not begun to carry it out, has it
        reviewed again first; one whose protocol states no design is the researcher's."""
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

        def reviewed(checkpoint: Checkpoint) -> bool:
            return self._reviewed(checkpoint, question, ask, result, transcript)

        if resume:
            events = transcript.events()
            lead.start(transcript=transcript, messages=_saved_history(transcript))
            if self.ctx.workspace is None:
                return self._closed(result)
            passed = next((e for e in reversed(events) if e.get("kind") == REVIEW_EVENT
                           and e["checkpoint"] == "pre_spend"), {})
            told = {_EXECUTE.format(guide=g) for g in (ACTIVE_SITE_GUIDE, CALIBRATION_GUIDE)}
            carried = any(e.get("kind") == "user" and e.get("content") in told
                          for e in events)
            proposal = review_snapshot(self.ctx, "pre_spend")
            result.guided, result.guide = proposal["guided"], assay_guide(proposal)
            if not proposal["guided"]:
                result.status = "needs_researcher"
                return self._closed(result)
            if (not carried and passed.get("digest") != proposal["digest"]
                    and not reviewed("pre_spend")):
                return self._closed(result)
        else:
            lead.start(transcript=transcript)
            if not (ask(_SETUP.format(question=question)) and reviewed("pre_spend")):
                return self._closed(result)
        if self.ctx.workspace is None:
            return self._closed(result)

        def unapproved() -> bool:
            """Whether the mandate as it stands, the lead's revision of it included, holds no
            approval: the study then waits on the researcher's."""
            if holding(self.ctx.workspace) is not None:
                return False
            result.status, result.awaits_approval = "needs_researcher", True
            return True

        if unapproved() or not ask(_EXECUTE.format(guide=result.guide)) or unapproved():
            return self._closed(result)
        if reviewed("post_analysis") and not unapproved():
            result.status = "completed"
        return self._closed(result)

    def _reviewed(self, checkpoint: Checkpoint, question: str, ask: Callable[[str], bool],
                  result: AssayResult, transcript: Transcript) -> bool:
        """Whether the critic of this checkpoint approves the study as it stands, the lead
        given its one revision; a refusal that stands sets the result's status.

        The study is read before each review and again once it ends. A proposal that
        states no guided design is the lead's to complete before a critic is asked, and a
        study that states none after analysis is the researcher's: leaving the design out
        lifts nothing the design owes. A verdict that cannot be read, or of a study that
        changed under the review, is no review: the study is reviewed again in the
        revision's place. After analysis an approval stands only on a report that is
        current, which is else the lead's to write, and on figures the referee was shown,
        which are else the researcher's to look at."""
        for revision in range(MAX_REVISIONS + 1):
            snapshot = review_snapshot(self.ctx, checkpoint)
            result.guided, result.guide = snapshot["guided"], assay_guide(snapshot)
            if not snapshot["guided"]:
                if checkpoint != "pre_spend":
                    break
                issues = [_NO_DESIGN]
            else:
                verdict = run_critic(
                    self.model, self.ctx, checkpoint=checkpoint,
                    prompt=f"The question the study is to answer:\n{question}",
                    completion_fn=self.critic_completion_fn, endpoint=self.endpoint,
                    transcript_dir=self.transcript_dir, snapshot=snapshot,
                    images=self.images)
                result.critic_verdicts.append(verdict)
                verdict.superseded = (
                    review_snapshot(self.ctx, checkpoint)["digest"] != verdict.digest)
                if verdict.superseded or verdict.unread:
                    continue
                issues, report, drafted = verdict.issues, snapshot["report"], True
                if checkpoint == "post_analysis":
                    result.report_status = report["status"]
                    drafted = report["status"] == "current"
                if not drafted:
                    issues = [*issues, _NO_REPORT.format(
                        status=report["status"],
                        findings="".join(f", {code}" for code in report["findings"]))]
                if verdict.decision == "approve" and drafted:
                    if (checkpoint == "post_analysis" and snapshot["figures"]
                            and verdict.visual_inspection != "inspected"):
                        break
                    transcript.emit(REVIEW_EVENT, checkpoint=checkpoint,
                                    digest=verdict.digest, episode_id=verdict.episode_id)
                    return True
                if verdict.decision == "needs_researcher":
                    break
            if revision == MAX_REVISIONS:
                break
            if not ask(_REVISE.format(issues="\n".join(f"- {i}" for i in issues))):
                return False
        result.status = "needs_researcher"
        return False

    def _closed(self, result: AssayResult) -> AssayResult:
        if self.ctx.workspace is not None:
            result.workspace = str(self.ctx.workspace.root)
        return result
