"""A study worked by a lead between two independent reviews.

The lead works in sessions on the study's tools, one for each phase of the workflow and one
for each request after the walk ran, each opened with the study's record and offered the
phase's tools. Before anything is booked, and again
before the report stands, a critic reads the study in a session of its own: a fresh history,
the read-only ``critic`` tool profile, one verdict. A critic that asks for a revision gets
one; what it still does not approve goes to the researcher.

Sessions only. Every rule of the study — what a design may change once runs exist, what
a claim may state, what may be booked — is the registry's, applied when the lead calls a
tool; what a review looks for is a skill topic the critic loads. Nothing here reads a
study's ledger, protocol or results, or decides its chemistry: what a review is a review of
is the study's own account (``orchestration/report.py::review_snapshot``), of which a
session compares the digest, reads whether a design is stated and how the report stands,
and shows the critic the figures that stand.

``myrmidon critic`` runs one checkpoint's review of a study (``run_critic``). ``myrmidon
workflow`` runs a whole one on the native loop (``WorkflowRunner``): it ends once the proposal
passes its review, for the researcher to approve the mandate, and carries on when resumed.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from myrmidon.console.session import Limit, opening
from myrmidon.core import mandate as mandates
from myrmidon.core.observation import JobState
from myrmidon.core.simulation import CriteriaSet, read_protocol
from myrmidon.core.study_spec import read_spec, scientific_digest
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.workspace import PROTOCOL_FILE
from myrmidon.errors import MyrmidonError
from myrmidon.execution import jobs
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.knowledge.docs import topics
from myrmidon.orchestration import pipeline
from myrmidon.orchestration.continuation import OPERATOR_TURN_LIMIT
from myrmidon.orchestration.lab import (
    HANDOFF_LINE,
    handoff,
    one_line,
    situation,
    stage_end_text,
)
from myrmidon.orchestration.report import (
    CLAIM_REFERENCES,
    criteria_lines,
    criterion_value,
    digest_summary,
    draft_report,
    execution_digest,
    report_for_request,
    report_sections,
    review_digests,
    review_snapshot,
    standing_request,
)
from myrmidon.orchestration.spec import pinned_spec, spec_view
from myrmidon.server.agent.loop import OPERATOR_TOKEN_LIMIT, AgentLoop, Episode, StopReason
from myrmidon.server.agent.prompts import workflow_system_prompt
from myrmidon.server.agent.pydantic_adapter import read_attachment
from myrmidon.server.agent.session import RoleModel, build_loop
from myrmidon.server.agent.transcript import Transcript, image_part, restored_history

Checkpoint = Literal["pre_spend", "post_analysis"]

#: the profile a critic's session is shown (tools/profiles.yaml)
CRITIC_PROFILE = "critic"
#: the lead's transcript within a workflow's transcript directory: what a resumed workflow reads
LEAD_EPISODE = "lead"
#: revisions a critic may ask of the lead at one checkpoint
MAX_REVISIONS = 1
#: times the lead is asked at one check the walk stops at for its decision
#: (``pipeline._undecided``) before the next stops the study for the researcher; a turn that
#: ended on what it was allowed, or to wait on a running job, is not one of them
MAX_ASKS = 3
#: the most of the lead's closing words at a check a blocker carries
SAID_CHARS = 400
#: what answers a request at a check: a call that runs a stage or writes the protocol, a
#: new measurement of the study, or a decision on the check (``pipeline._undecided``)
ACTS = ("stage_run", "protocol_write")
#: the skill topic that holds what a review looks for
REVIEW_TOPIC = "study-review"
#: the section of the review topic each checkpoint's critic is given
_REVIEW_SECTIONS = {"pre_spend": "Before spend", "post_analysis": "After analysis"}
#: refreshes of a job the walk waits on that may fail, or leave its state unknown, in a row
#: before the study waits for the researcher with the job named
MAX_REFRESH_FAILURES = 5


@dataclass(frozen=True)
class WaitOutcome:
    reason: Literal["terminal", "collection_pending", "refresh_failed", "running_watch"]
    blocker: str = ""
    watch: dict | None = None


def wait_on(ctx: ToolContext, job_ids, *, mandate_digest: str | None = None) -> WaitOutcome:
    """Wait in passes over live jobs, surfacing watch events and collection or poll failures."""
    failures = dict.fromkeys(job_ids, 0)
    store = pipeline.existing_jobstore(ctx.workspace)
    idle = 0
    while failures:
        watched = set(pipeline.watch_jobs(ctx, digest=mandate_digest))
        observations = {}
        lost = ""
        missing = ""
        jobs = tuple(failures)
        for job_id in jobs:
            request = pipeline.JobStatusRequest(job_id=job_id)
            if store is not None and (mandate_digest is None or job_id in watched):
                status = pipeline.job_status_of(ctx, request, active=True)
            else:
                status = pipeline.job_status_of(ctx, request)
            # A terminal failure can still have a confirmed scheduler state.
            if status.state in set(JobState) and JobState(status.state).terminal:
                missing = missing or pipeline.collection_blocker(status)
                del failures[job_id]
                continue
            observations[job_id] = status
            record = store.get(job_id) if store and status.ok else None
            unread = (not status.ok or status.state not in (JobState.QUEUED, JobState.RUNNING)
                      or (record and record.meta.get("refresh_status") == "failed"))
            failures[job_id] = failures[job_id] + 1 if unread else 0
            if failures[job_id] >= MAX_REFRESH_FAILURES and not lost:
                lost = (f"the walk waited on job {job_id}, and {failures[job_id]} refreshes "
                        f"in a row did not read its state: {status.summary}")
        if missing:
            return WaitOutcome("collection_pending", blocker=missing)
        if lost:
            return WaitOutcome("refresh_failed", blocker=lost)
        for status in observations.values():
            if pending := pipeline.pending_watch(status):
                return WaitOutcome("running_watch", watch=pending)
        if failures:
            idle = idle + 1 if len(failures) == len(jobs) else 0
            cadence = pipeline.poll_seconds_of(ctx) * pipeline.BACKOFF[
                min(max(idle - 1, 0), len(pipeline.BACKOFF) - 1)]
            time.sleep(pipeline.poll_delay(cadence, observations.values()))
    return WaitOutcome("terminal")


def acted(stage: str, events) -> bool:
    """Whether the events ``events`` of a lead's turn at the check ``stage`` answer it: a
    call that runs a stage or writes the protocol (``ACTS``), a decision on the check, or a
    new measurement recorded (an event that states what it measured: a measuring call, or a
    script that records values), which the next request at the check builds on. Reading or
    inspecting what is recorded is none of these."""
    return any(ev.ok and getattr(ev.result, "result_type", None) != "live_evidence" and (
        ev.kind == "call" and (ev.tool in ACTS or ev.tool == "decision_record"
                               and ev.params.get("subject") == stage)
        or bool(ev.measured)) for ev in events)


_CRITIC = """\
You are the {role} of a simulation study: an independent, adversarial reviewer in a \
session of your own. {stands} Your tools read the study and change nothing, and you have \
seen none of the lead's reasoning: judge what is recorded. The request carries the \
section "{section}" of the review guidance (the topic {topic}): review the study as it says.

Decide one of: approve (nothing blocks), revise (the lead can correct it from what the \
study holds), needs_researcher (it takes an input or a choice only the researcher can \
give). End your answer with one JSON object and nothing after it:
{{"decision": "approve" | "revise" | "needs_researcher", "issues": ["one checkable issue, \
naming the file, stage, atom or claim it is about", ...]}}"""

PRE_SPEND_CRITIC_PROMPT = _CRITIC.format(
    role="pre-spend critic", stands="Nothing has been booked.", topic=REVIEW_TOPIC,
    section=_REVIEW_SECTIONS["pre_spend"])
POST_ANALYSIS_REFEREE_PROMPT = _CRITIC.format(
    role="post-analysis referee", stands="The runs are done and a report is drafted.",
    topic=REVIEW_TOPIC, section=_REVIEW_SECTIONS["post_analysis"])

#: what heads the question a critic is asked
QUESTION_HEAD = "The question the study is to answer:\n"
#: what a critic is asked where neither its caller nor a mandate states a question
RECORDED_QUESTION = ("The question the study is to answer is the one its mandate and "
                     "protocol record.")
#: the most characters of a critic's opening message that the proposal is shown in detail
#: within; a longer one shows the proposal as the researcher's screen does
CRITIC_OPENING_CHARS = 30_000

_CRITIC_PROMPTS: dict[str, str] = {"pre_spend": PRE_SPEND_CRITIC_PROMPT,
                                   "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}

_SETUP = """{question}

Prepare the study up to its mandate proposal and book nothing. Use skill_lookup to discover
the applicable workflow and read its guidance. An independent critic reviews the proposal
before the researcher approves it."""

_SYNTHESIZE = """Use the recorded execution digest and the applicable guides below. {first}
If a declared follow-up is needed, record its trigger evidence and protocol and end this turn
so approved work can run.
{guide}
{brief}{digest}{report}"""
#: what heads the execution digest in brief wherever a request carries it
_DIGEST_IN_BRIEF = """The execution digest in brief; study_ledger(what="digest", \
section=NAME) returns one section
whole, its size in characters given under section_chars:
"""
#: the first instruction of a synthesis whose deliverables are not all measured yet
_OUTSTANDING = """Complete the outstanding scripted measurements and figures, preserve
sampling limits and draft the report."""
#: the most characters of a report's text a request holds; a longer one is sent as its first
#: page and the offset of each section (``report_for_request``)
DRAFT_CHARS = 60_000
#: what heads a report's text in a request: the part shown, its other sections listed
#: after it
_REPORT_HEAD = """

The report as it stands ({path}, {chars} characters), {head} characters of it:
"""
#: what heads a report the lead wrote, in a request to correct it or to review it
_REPORT_WRITTEN = """

The report as it stands ({path}, {chars} characters): the claims and narrative of the \
study_report call that wrote it, as that call takes them:
"""
#: what a request states of a report whose recorded call does not read as the tool's
#: parameters: the report's text follows in place of that call's claims and narrative
_CALL_UNREAD = """

The study_report call that wrote {path} is recorded with parameters the tool does not take \
as they stand; the report's own text is given in place of that call's claims and narrative.\
"""
_SECTIONS = ("\n\nIts sections{rest}; file_read path={path} offset=N reads on from a "
             "section's heading:\n")


def _draft_instruction(path: str) -> str:
    """Describe the draft using the same installed citations as the report tool."""
    results = "".join(f" and {r.draft_result}" for r in CLAIM_REFERENCES if r.draft_result)
    details = "".join(f", {r.draft_detail}" for r in CLAIM_REFERENCES if r.draft_detail)
    return f"""The harness wrote the report from the ledger ({path}): every stage and its
length, each measurement{results}, the annealing and NVE check figures, what the researcher
accepted of the proposal's critique{details}, and the design's figures drawn from
the measured series. Its interpretation is empty: it holds no claim (with its status, evidence,
scope and caveats, the study's limits) and no prose interpreting the measurements. study_report
writes both into the report."""


def standing_report(ctx: ToolContext, path: str, *, written: bool = False) -> str:
    """The report at ``path`` as a request carries it; "" for no report. ``written``: the
    request is of a report the lead wrote, and carries the claims and narrative its report
    call gave (``standing_request``) within ``DRAFT_CHARS``, then each section's heading,
    offset and size. Any other report, and one no report call states, is the part of its
    text ``report_for_request`` shows, then the sections not shown whole; so is one whose
    recorded call does not validate as the tool's parameters, which the request states."""
    file = ctx.workspace.root / path if path else None
    if file is None or not file.is_file():
        return ""
    text = file.read_text(errors="replace")

    def listed(sections: list[dict], rest: str = "") -> str:
        return _SECTIONS.format(path=path, rest=rest) + "\n".join(
            f"{s['heading']}: offset {s['offset']}, {s['chars']} characters" for s in sections)

    unread = ""
    try:
        given = standing_request(ctx.workspace, path) if written else None
    except ValidationError:
        given, unread = None, _CALL_UNREAD.format(path=path)
    stated = json.dumps(given, ensure_ascii=False) if given else ""
    if stated and len(stated) <= DRAFT_CHARS:
        return (_REPORT_WRITTEN.format(path=path, chars=len(text)) + stated
                + listed(report_sections(text)))
    shown, sections = report_for_request(text, DRAFT_CHARS)
    return (unread + _REPORT_HEAD.format(path=path, chars=len(text), head=len(shown)) + shown
            + (listed(sections, " not shown whole") if sections else ""))


#: what the lead is told at a check the walk stops at for its decision; what the check is
#: and what it reads come with the walk's own account of it (``blocker``)
_DECISION = """The walk stops at stage {stage} for a decision: {blocker}. Read the \
measurements the decision rests on and what the study's workflow skill says of this check \
(skill_lookup). Then decide once: decision_record with subject={stage} and its basis lets \
the walk go on; work the skill states for this check instead, such as a stage run again or \
a protocol change, is run before the walk asks at the check again. A new measurement you \
record (observable_measure, or a script that records values) is kept for the next request \
at the check; reading or inspecting what is already recorded is not one. To leave the \
decision to the researcher, end your turn without deciding, recording a measurement or \
acting, and say why: the study then waits for the researcher. This is request {n} of \
{limit} at this check; the next after it waits for the researcher. While a job of the study \
is running (one you started, or one job_status shows running), end your turn naming it: \
the walk waits until every running job of the study has ended and asks you again, and that \
turn is not counted among the requests.
End your turn after acting: the approved work goes on from it."""
#: what each request to the lead is for, said in the situation block that heads it, with
#: what it is not to redo
PURPOSES = {
    "setup": "build the study up to its mandate proposal; book nothing and run no stage",
    "decision": "decide at the one check below within the approved mandate; the harness has "
                "built, priced, run and collected everything else: do not rebuild, re-run or "
                "re-measure it",
    "outstanding": "make the scripted measurements and figures still outstanding; every "
                   "stage is collected and every protocol deliverable measured by the "
                   "harness: do not run or measure them again",
    "drafted": "write the interpretation into the drafted report (claims, evidence, limits); "
               "the recorded numbers are final: do not re-derive them",
    "revise": "correct what the review's issues name, once; change nothing else",
}
_RUNNING_WATCH = """A running simulation reached a watch term.
{summary}

The watch record below holds what was measured; live measurements are provisional. The
job-bound read calls it lists read the current attempt. job_cancel for this job requests a
stop. Any other reply is recorded with the watch event as the reason the job keeps running,
and the walk carries on.

Watch record
{record}"""
#: how a lead's episode ends when it has spent what it was allowed
BUDGET_STOPS = (StopReason.TOKEN_BUDGET, StopReason.MAX_TURNS, StopReason.WALL_CLOCK)
#: requests to the lead in a row that may end on what their episode allows, each recorded
#: as a wait and followed by a new session, before the study waits for the researcher
MAX_ALLOWANCE_STOPS = 3
#: the event by which the lead's transcript records a request that ended on its allowance
ALLOWANCE_EVENT = "allowance_wait"
#: the event by which the lead's transcript records that ``MAX_ALLOWANCE_STOPS`` requests in
#: a row ended on their allowance and the study waits for the researcher; the requests after
#: it are counted afresh
ALLOWANCE_CAP_EVENT = "allowance_cap"


def allowance_stops(events: list[dict]) -> list[dict]:
    """The ``ALLOWANCE_EVENT`` records of the lead's latest requests in a row that each ended
    on what its episode allows, oldest first, read from its transcript so that a resume
    carries the count on: the run ends at a request that ended otherwise, and at the cap the
    study last stopped on (``ALLOWANCE_CAP_EVENT``)."""
    budget = {stop.value for stop in BUDGET_STOPS}
    spent: list[dict] = []
    for e in reversed(events):
        kind = e.get("kind")
        if kind == ALLOWANCE_CAP_EVENT or (
                kind == "episode_end" and e.get("stop_reason") not in budget):
            break
        if kind == ALLOWANCE_EVENT:
            spent.insert(0, e)
    return spent

_REVISE = """\
An independent review of the study has these issues:
{issues}

Correct them in the study, once, then say what you changed."""
#: what a revision and the review after it are told the researcher replied to the review
#: that stopped the study, in the researcher's words
_REPLIED = """

The researcher replied to the review that stopped the study: "{reply}\""""

#: what the lead is told where its proposal states no design a critic could review
_NO_DESIGN = "the protocol states no guided design: discover its guidance and record the design"
#: what the lead is told where a referee read a study whose report does not stand
_NO_REPORT = ("the study holds no current report (its report is {status}{findings}): write "
              "it with study_report once the last measurement is made and the last figure "
              "saved")
#: the event by which the lead's transcript keeps each review that stood: its checkpoint,
#: the digest of the study as reviewed and the critic's episode
REVIEW_EVENT = "review"
#: the event by which the lead's transcript marks the start of a new session of the lead in
#: one phase of the workflow: the setup up to the proposal, the requests of the walk while it
#: runs the approved stages (``running``), the analysis that writes the report, and the
#: revision of the report a referee asks for (``report``). What the session holds before it
#: is the handoff alone
SESSION_EVENT = "session"


def last_review(events: list[dict]) -> list[str]:
    """The issues of the latest review the lead's transcript records, each with its
    checkpoint: those a revision was asked for, those an approval stated, or why the review
    stopped the study; none where it states none."""
    marker = next((e for e in reversed(events) if e.get("kind") in (
        "review_revision", "review_stop", REVIEW_EVENT)), {})
    said = marker.get("issues") or ([marker["reason"]] if marker.get("reason") else [])
    return [f"{marker['checkpoint']}: {issue}" for issue in said]


class CriticVerdict(BaseModel):
    """What one critic session concluded at its checkpoint."""

    checkpoint: Checkpoint
    decision: Literal["approve", "revise", "needs_researcher"]
    issues: list[str] = Field(default_factory=list)
    episode_id: str = ""
    #: how the critic's session ended, what it used and where it is recorded
    stop_reason: StopReason = StopReason.COMPLETED
    error: str | None = None
    n_turns: int = 0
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
    #: a workflow found the study another revision once the review ended: the verdict is of
    #: a study that is gone
    superseded: bool = False
    #: ``inspected`` where the critic's request carried every figure that stands as an
    #: image; else no pixel was seen, whatever the critic read as text
    visual_inspection: Literal["inspected", "unavailable"] = "unavailable"


class WorkflowResult(BaseModel):
    """How a workflow ended: ``completed`` (both reviews approved the study as it stands,
    its report current and its figures seen), ``needs_researcher`` (a review did not, the
    protocol states no guided design, the figures could not be shown, or —
    ``awaits_approval`` — the proposal passed its review and the mandate is the
    researcher's to approve), ``stopped`` (the lead did not finish a phase)."""

    status: Literal["completed", "needs_researcher", "stopped"]
    watch: dict | None = None
    lead_episodes: list[Episode] = Field(default_factory=list)
    #: the events the lead's transcript held before this run: what follows them is the run's
    lead_events_before: int = 0
    critic_verdicts: list[CriticVerdict] = Field(default_factory=list)
    operator_episodes: list[Episode] = Field(default_factory=list)
    blocker: str = ""
    live_job_ids: list[str] = Field(default_factory=list)
    execution_digest: dict = Field(default_factory=dict)
    awaits_approval: bool = False
    workspace: str = ""
    #: whether the protocol stated a guided design when the workflow last read it
    #: (``review_snapshot``): a study that states none is neither approved nor completed
    guided: bool = False
    #: how the report stood when the workflow last read it (``review_snapshot``), "" where it
    #: read none
    report_status: str = ""
    #: where the lead was pointed to carry the study on, by the design the protocol stated
    #: when the workflow last read it (``workflow_guide``), "" where it states none
    guide: str = ""
    #: whether the researcher's reply to the review of the report was recorded: a workflow
    #: that stops before it reads that review (``blocker``) records none
    reply_recorded: bool = False


def _verdict(checkpoint: Checkpoint, episode: Episode) -> CriticVerdict:
    """The verdict a critic's answer states: its decision objects, each complete and of
    the schema, all of one decision; a code fence around one and commentary after it are
    allowed. An answer that states none, one cut off, one that is not of the schema or two
    that disagree counts as a request to revise, with why in ``unread``: a review that
    cannot be read has not approved."""
    answer = episode.final_answer or ""
    session = episode.model_dump(include={"episode_id", "stop_reason", "error", "n_turns",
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


def tokens_used(directory: Path) -> int:
    """The model tokens every session recorded in ``directory`` spent, as its transcripts
    state them: the lead's across every resume, each review, each diagnosis."""
    return sum(_model_tokens(Transcript(path.parent, episode_id=path.stem))
               for path in Path(directory).glob("*.jsonl"))


def _workflow_limit(ctx, directory):
    return Limit(ctx.config.session.max_tokens, tokens_used(directory))


def limits(loop: AgentLoop, episode: Episode | None, started: float | None = None):
    """The recorded balance across roles, bounded by the current request's spend."""
    budget = _workflow_limit(loop.ctx, loop.transcript_dir)
    counters = dict(loop.limits(episode, started, workflow=budget))
    if loop.tool_profile not in ("operator", "critic"):
        stops = len(allowance_stops(loop.transcript.events())) if loop.transcript else None
        counters["consecutive_stops"] = Limit(MAX_ALLOWANCE_STOPS, stops)
    return MappingProxyType(counters)


def _model_tokens(transcript: Transcript) -> int:
    total = 0
    for event in transcript.events():
        if event.get("kind") == "model_call":
            reply = event.get("response") or event.get("held_response") or {}
            usage = reply.get("usage") or {}
            total += (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0)
    return total


def _tokens_once(transcript: Transcript) -> int:
    """The tokens of every episode ``transcript`` records, each counted once
    (``Episode.new_tokens``): the measure an episode's allowance is held to. A usage
    record that states no such count is taken at its summed prompts and completions."""
    total = latest = 0
    for event in transcript.events():
        if event.get("kind") == "usage":
            latest = event.get("new_tokens",
                               event["prompt_tokens"] + event["completion_tokens"])
        elif event.get("kind") == "episode_end":
            total, latest = total + latest, 0
    return total + latest


def workflow_guide(snapshot: dict) -> str:
    """The guides applicable to the recorded study, in orchestration order."""
    return "\n".join(snapshot["guides"])


def _decided_line(made: dict) -> str:
    """One decision at another check (a row of ``pipeline.decided_checks``) in as many
    characters as a session's record gives one decision: who decided and the decision's
    event whole, then its choice and basis, cut where they run longer."""
    return one_line(f"At {made['check']} of annealing {made['annealing']} ({made['by']}, "
                    f"{made['event']}): {made['choice']}, basis: {made['basis']}",
                    HANDOFF_LINE // 2)


def check_values(ctx: ToolContext, stage: str) -> str:
    """What the latest inspection of the annealing and of its check ``stage`` states of each
    run's end, one line each, as the lead reads them at the check (``pipeline.check_rows``,
    the board's rows), then what the study decided at its other checks of an annealing with
    the same values of each (``pipeline.decided_checks``), each decision with its basis
    held to the characters a session's record gives one decision; "" for a stage that
    checks no annealing."""
    def recorded(rows) -> str:
        return "".join(f"\nRecorded of {row.name} ({row.reached}): "
                       f"{stage_end_text(row) or 'no run of it stands'}" for row in rows)

    rows = pipeline.stage_rows(ctx)  # the board, read once for the check and the others
    others = "".join(
        "\n" + _decided_line(made) + recorded(made["rows"])
        for made in pipeline.decided_checks(ctx, stage, rows))
    return recorded(pipeline.check_rows(ctx, stage, rows)) + (
        "\nRecorded at the other checks of an annealing in this study:" + others
        if others else "")


def stage_criteria(ctx: ToolContext, stage: str) -> str:
    """The criteria of the study's set that govern a claim over ``stage``, one line each,
    as the lead reads them at a check of that stage; "" where none does."""
    spec = read_protocol(ctx.workspace)
    governing = (spec.criteria.governing(spec.stage(stage))
                 if spec is not None and spec.criteria is not None else {})
    return "".join(f"\nApproved criterion of a claim over {stage}: {name} = "
                   f"{criterion_value(c.value)} ({' '.join(c.means.split())})"
                   for name, c in governing.items())


def review_section(checkpoint: Checkpoint) -> str:
    """The section of the review topic a critic at ``checkpoint`` reviews by, as the
    topic's file states it."""
    text = topics()[REVIEW_TOPIC].read_text()
    start = text.index(f"## {_REVIEW_SECTIONS[checkpoint]}\n")
    end = text.find("\n## ", start)
    return text[start:end if end != -1 else None].strip()


def _proposal(ctx: ToolContext, room: int) -> str:
    """The study's proposal for a critic's opening message: the mandate as the approval
    shows it in detail (the spec's choices with their reasons, guardrails, protocol, each
    comparison's planned design, decisions);
    where that takes more than ``room`` characters, as the researcher's screen shows it,
    with the call that reads it whole. "" for a study with no mandate."""
    ws = ctx.workspace
    mandate = mandates.read_mandate(ws) if ws is not None else None
    if mandate is None:
        return ""
    text = spec_view(ctx, detail=True) + mandates.view(ws, mandate, detail=True)["text"]
    head = ("The proposal as the approval shows it (mandate_show adds each stage's compiled "
            "input and price):")
    if len(text) > room:
        text = mandates.view(ws, mandate)["text"]
        head = "The proposal in brief (mandate_show returns it in detail):"
    return f"\n\n{head}\n{text}"


def run_critic(model: str, ctx: ToolContext, *, checkpoint: Checkpoint,
               prompt: str = "", completion_fn=None, endpoint=None,
               transcript_dir: Path, max_turns: int = 6, snapshot: dict | None = None,
               images: bool | None = None, token_budget: int | None = None,
               digest: dict | None = None, spend_limit: int | None = None,
               replied: str = "") -> CriticVerdict:
    """One review of the study ``ctx`` is in, by a session that shares nothing with the
    lead's: its own context on the ``critic`` profile, its own history, its own transcript
    (``episode_id`` of the verdict, in ``transcript_dir``), on ``endpoint`` where one is
    named. Its first turn is its own: no skill is chosen for a review. Its request states
    the question (``prompt``; unset, the mandate's), the section of the review topic it
    reviews by and, before spend, the proposal (``_proposal``); after analysis, each
    comparison as planned, the execution digest in brief (``digest``, read here where
    none is given), each section of which ``study_ledger`` returns whole, and the report
    it reviews (``standing_report``: the claims and narrative its report call gave, and
    its sections by offset).

    The review is of the study as ``snapshot`` states it (``review_snapshot``, read here
    where none is given), and its verdict carries that ``digest``. Where the critic's model
    reads images (``images``; unset, what the endpoint states) its request shows each
    figure of the snapshot the session may attach; ``visual_inspection`` is ``inspected``
    only where that is every one of them. ``replied``: what the researcher replied to the
    review before this one, stated after the question."""
    snapshot = snapshot or review_snapshot(ctx, checkpoint)
    loop = build_loop(ctx, model, endpoint=endpoint, tool_profile=CRITIC_PROFILE,
                      completion_fn=completion_fn, opening=None, max_turns=max_turns,
                      transcript_dir=transcript_dir,
                      **({} if images is None else {"images": images}),
                      **({} if token_budget is None else {"token_budget": token_budget}),
                      spend_limit=spend_limit)
    if not prompt:
        mandate = mandates.read_mandate(ctx.workspace) if ctx.workspace is not None else None
        prompt = (QUESTION_HEAD + mandate.question if mandate is not None and mandate.question
                  else RECORDED_QUESTION)
    prompt += replied + "\nApplicable guidance:\n" + workflow_guide(snapshot)
    if checkpoint == "pre_spend" and snapshot.get("criteria"):
        prompt += "\n" + "\n".join(criteria_lines(CriteriaSet.model_validate(
            snapshot["criteria"])))
    prompt += "\n\n" + review_section(checkpoint)
    if checkpoint == "pre_spend":
        if record := snapshot.get("workflow_record"):
            prompt += "\n\nWorkflow record\n" + json.dumps(record, separators=(",", ":"))
        prompt += _proposal(ctx, CRITIC_OPENING_CHARS - len(prompt))
    if checkpoint == "post_analysis":
        spec = read_protocol(ctx.workspace)
        planned = ["- " + row["summary"] for row in mandates.design_summary(spec)[1]]
        if planned:
            prompt += "\n\nDesign as planned before the runs:\n" + "\n".join(planned)
        prompt += "\n\n" + _DIGEST_IN_BRIEF + json.dumps(digest_summary(
            digest if digest is not None else execution_digest(ctx)), default=str)
        prompt += standing_report(ctx, snapshot["report"]["path"], written=True)
    shown = []
    for figure in snapshot["figures"] if loop.images else ():
        part = image_part(figure["path"], figure["type"], figure["sha256"])
        try:
            read_attachment(loop.ctx, part)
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


#: the most tool calls of the lead's previous request at a check that the next one states,
#: the latest kept; and the most characters of how each one ended
LAST_CALLS, CALL_CHARS = 12, 160
#: of a session that ended on its allowance, as the next session of its phase states it:
#: the most tool calls, the latest kept; the most characters of one call's arguments; and
#: the most of the lead's closing account
SESSION_CALLS, ARGS_CHARS, ACCOUNT_CHARS = 40, 120, 4000
_AT_CHECK = "Your previous request at this check (its session is not part of this one):"
_IN_PHASE = ("Your previous session in this phase (it ended at the model calls or tokens a "
             "session allows; its messages are not part of this one):")


def _last_request(said: str, calls: list[dict], ended: dict[tuple, dict], *,
                  heading: str = _AT_CHECK, listed: int = LAST_CALLS,
                  detailed: bool = False) -> str:
    """The lead's previous request as the next request states it: what the lead said
    closing it (``said``), and each of its tool ``calls`` by name with how it ended
    (``ended``, the call's result or its refusal, by its turn and call id), the latest
    ``listed``. ``detailed``: each call with its arguments in brief and, for a script, the
    files it wrote."""
    if not said and not calls:
        return ""
    lines = []
    for call in calls[-listed:]:
        end = ended.get((call.get("turn"), call.get("tool_call_id")))
        obs = (end or {}).get("obs") or {}
        if end is None:
            outcome = "no result recorded"
        elif "ok" in end:
            summary = (obs.get("summary") or "").strip()
            outcome = ("ok" if end["ok"] else "failed") + (f": {summary}" if summary else "")
        else:
            try:
                outcome = "refused: " + json.loads(end["result_text"]).get("summary", "")
            except (ValueError, AttributeError):
                outcome = "refused"
        args = wrote = ""
        if detailed:
            given = call.get("args") if isinstance(call.get("args"), dict) else {}
            args = "(" + ", ".join(f"{k}={' '.join(str(v).split())}"
                                   for k, v in given.items())[:ARGS_CHARS] + ")"
            files = [a["path"] for a in obs.get("artifacts", [])
                     if a.get("role") in ("output", "figure", "data")]
            wrote = f"; wrote {', '.join(files)}" if files else ""
        lines.append(f"- {call.get('tool')}{args}: "
                     f"{' '.join(outcome.split())[:CALL_CHARS]}{wrote}")
    left = len(calls) - len(lines)
    return "\n".join([
        "", "", heading,
        f"- you said: {said or 'nothing'}",
        f"- tool calls: {len(calls)}" + (f", the first {left} not listed" if left else ""),
        *lines])


def _calls_of(events: list[dict]) -> tuple[list[dict], dict[tuple, dict]]:
    """(the tool calls among ``events``, how each ended by its turn and call id: its result,
    or the call itself where it was refused before it ran)."""
    calls, ended = [], {}
    for e in events:
        if e.get("kind") == "tool_call":
            calls.append(e)
            if e.get("result_text"):  # refused before it ran
                ended[e.get("turn"), e.get("tool_call_id")] = e
        elif e.get("kind") == "tool_result":
            ended[e.get("turn"), e.get("tool_call_id")] = e
    return calls, ended


def previous_session(events: list[dict], phase: str) -> str:
    """What the lead's latest session left where it ended on its allowance in ``phase``
    (``ALLOWANCE_EVENT`` the last record of a session), for the head of the next request
    of that phase: its closing account and each call it made since the session began; its
    account alone where the study stopped at the cap after it (``ALLOWANCE_CAP_EVENT``):
    the study may have changed since those calls. "" where the latest session ended
    otherwise or in another phase."""
    ends = (ALLOWANCE_EVENT, SESSION_EVENT, "episode_end")
    end = next((i for i in range(len(events) - 1, -1, -1) if events[i].get("kind") in ends),
               None)
    if end is None or events[end].get("kind") != ALLOWANCE_EVENT \
            or events[end].get("phase") != phase:
        return ""
    start = next((i for i in range(end, -1, -1)
                  if events[i].get("kind") == SESSION_EVENT), 0)
    said = (events[end].get("said") or "")[:ACCOUNT_CHARS]
    if any(e.get("kind") == ALLOWANCE_CAP_EVENT for e in events[end:]):
        return "\n".join(["", "", _IN_PHASE, f"- you said: {said}"]) if said else ""
    return _last_request(said, *_calls_of(events[start:end]), heading=_IN_PHASE,
                         listed=SESSION_CALLS, detailed=True)


def _saved_history(transcript: Transcript) -> list[dict]:
    """The lead's messages as its transcript holds them: every request's history, and the
    answer the last one got (an answer joins the trace only with the request after it)."""
    return restored_history(transcript.events())


class WorkflowRunner:
    """One study taken from its question to its report: the lead prepares, a critic reviews
    the proposal, the researcher approves, the lead runs and measures, a referee reviews the
    draft. The approval is the researcher's own act, outside any session: a workflow whose
    study holds no approved mandate ends there, and is resumed once it does.

    Each review is of one revision of the study (``review_snapshot``): a verdict stands
    only while the study is that revision, the proposal's review is kept in the lead's
    transcript and read again on resume, the protocol states a guided design at each of
    them, and the workflow completes only on a report that is current for the study as it
    stands, its figures shown to the referee."""

    def __init__(self, model: str, ctx: ToolContext, *, transcript_dir: Path,
                 lead_completion_fn=None, critic_completion_fn=None, max_turns: int = 40,
                 endpoint=None, images: bool | None = None, critic_model=None, critic_endpoint=None,
                 operator_model=None, operator_endpoint=None, operator_completion_fn=None,
                 spec: Path | None = None):
        self.lead = RoleModel(model, endpoint)
        self.critic = self.lead.override(critic_model, critic_endpoint)
        self.operator = self.lead.override(operator_model, operator_endpoint)
        self.operator_completion_fn = operator_completion_fn
        # the study's tools read the digest as the workflow does (``_operator_events``)
        ctx.operator_events = self._operator_events
        self.ctx = ctx
        self.transcript_dir = Path(transcript_dir)
        self.lead_completion_fn = lead_completion_fn
        self.critic_completion_fn = critic_completion_fn
        self.max_turns = max_turns
        # whether a critic's model reads images; unset, what the endpoint states
        self.images = images
        # the study spec the study is built from, in the lead's place; its review's issues
        # are the researcher's to answer in the spec
        self.spec = Path(spec) if spec else None

    def _allowance(self) -> tuple[int, str]:
        """(the tokens the study may still spend, what to say once none is left): the
        session's ``max_tokens`` less what every role's recorded sessions have spent."""
        budget = _workflow_limit(self.ctx, self.transcript_dir)
        return budget.left, (
            f"the study's token ceiling is reached ({budget.used} of {budget.limit} model tokens, "
            "all roles and resumes): raise [session] max_tokens in the project config, then "
            "`myrmidon workflow --resume` carries the study on from where it stopped")

    def _episode_budget(self) -> int:
        """The tokens one episode may take, each counted once; what its calls are billed
        is held to the session's ``max_episode_billed`` for the lead, and for every role to
        what the study may still spend (``_allowance``)."""
        return self.ctx.config.session.max_episode_tokens

    def run(self, question: str, *, resume: bool = False, reply: str = "") -> WorkflowResult:
        """The workflow from its start, or — ``resume`` — from the researcher's approval on,
        the lead's session restored from its transcript. ``reply``: the researcher's answer
        to the review of the report that stopped the study as it stands (``_replied``),
        refused where no such review stands; it answers no review of a proposal and
        approves nothing, and a workflow that stops before it reads the reviews records
        none (``WorkflowResult.reply_recorded``). A workflow run again on a study
        whose lead session is recorded carries that session on, each phase done left done: a
        spec it was built from is built again only where its revision changed. A resumed
        workflow whose proposal is not the one its review passed, and that has not begun to
        carry it out, has it reviewed again first; one whose protocol states no design is the
        researcher's."""
        result = WorkflowResult(status="stopped")
        lead = build_loop(self.ctx, self.lead.model, endpoint=self.lead.endpoint,
                          completion_fn=self.lead_completion_fn,
                          max_turns=self.max_turns, transcript_dir=self.transcript_dir)
        transcript = Transcript(self.transcript_dir, episode_id=LEAD_EPISODE)
        recorded = transcript.path.exists()
        if resume and not recorded:
            raise MyrmidonError(f"{transcript.path}: no lead session to resume")
        # a setup the endpoint stalled is asked again; a spec that decides otherwise than the
        # pinned one is built again, resumed or not
        if recorded and (not resume or self.spec is not None):
            done = StopReason.COMPLETED.value
            resume = self._spec_built() if self.spec is not None else any(
                e.get("kind") == "episode_end" and e.get("stop_reason") == done
                for e in transcript.events())

        events = transcript.events() if recorded else []
        result.lead_events_before = len(events)
        # the phase of the session the lead is in: the latest recorded, else the setup's,
        # which a transcript of one session throughout carries; ``wake``: the next request
        # starts a new session, as the first after a resume always does (the walk ran since
        # the session's last request)
        session = {"phase": next((e["phase"] for e in reversed(events)
                                  if e.get("kind") == SESSION_EVENT), "setup"),
                   "wake": recorded}
        lead.phase = session["phase"]
        lead.start(workflow_system_prompt(), transcript=transcript,
                   messages=_saved_history(transcript) if recorded else None)

        def capped() -> bool:
            """Whether the lead's last ``MAX_ALLOWANCE_STOPS`` requests each ended on what
            its episode allows, in this run and in those before it (``allowance_stops``):
            the study then waits for the researcher, told how each ended."""
            spent = allowance_stops(transcript.events())
            if len(spent) < MAX_ALLOWANCE_STOPS:
                return False
            transcript.emit(ALLOWANCE_CAP_EVENT, stops=len(spent))
            blocked(f"the lead's last {len(spent)} requests each ended on what its episode "
                    "allows, each in a new session: " + "; ".join(
                        f"{e['stop_reason'].lower()} after {e['n_turns']} turns and "
                        + (f"{e['new_tokens']} tokens counted once, " if "new_tokens" in e
                           else "") + f"{e['tokens']} tokens summed over its calls"
                        for e in spent)
                    + f" (an episode allows {lead.max_turns} turns, "
                    f"{self.ctx.config.session.max_episode_tokens} tokens counted once and "
                    f"{self.ctx.config.session.max_episode_billed} summed over its calls: "
                    "[session] max_episode_tokens, max_episode_billed)")
            return True

        def ask(prompt: str, *, phase: str, watch_event: dict | None = None,
                wake: bool = False, revision: bool = False, check: bool = False) -> bool:
            """One request to the lead in ``phase``. A request of another phase than the
            session's, one that wakes the lead after the walk ran, the first after a resume,
            and one after a request that ended on what its episode allows (recorded as
            ``ALLOWANCE_EVENT`` with the lead's closing account) start a new session: the
            lead's instructions, then the handoff read from the study's record, then what
            the session before it left where that one ended on its allowance in this phase
            (``previous_session``), then the request; the transcript keeps the earlier
            messages, which the new session does not carry. The handoff states the last
            review's issues unless the request is the ``revision`` that states them; a
            request at a ``check`` states its own previous request."""
            left, reached = self._allowance()
            if not left:
                blocked(reached)
                return False
            if capped():
                return False
            prefix = ""
            if wake or session["wake"] or phase != session["phase"]:
                lead.phase = phase  # the phase's tools (tools/profiles.yaml, lead_<phase>)
                lead.start(transcript=transcript, messages=[
                    {"role": "system", "content": workflow_system_prompt()}])
                recorded = transcript.events()
                transcript.emit(SESSION_EVENT, phase=phase)
                session["phase"] = phase
                previous = "" if check else previous_session(recorded, phase).lstrip("\n")
                prefix = (handoff(self.ctx, None if revision else last_review(recorded))
                          + (previous + "\n\n" if previous else ""))
            session["wake"] = False
            lead.token_budget, lead.spend_limit = self._episode_budget(), left
            lead.billed_budget = self.ctx.config.session.max_episode_billed
            if len(lead.messages) == 1:
                budget = opening(lead.limits(None), self.ctx.config.session.max_tokens,
                                 MAX_ALLOWANCE_STOPS)
                prompt = prefix + budget + "\n\n" + prompt
            episode = lead.ask(prompt, watch_event=watch_event) if watch_event else lead.ask(prompt)
            result.lead_episodes.append(episode)
            if episode.stop_reason is StopReason.MODEL_ERROR:
                result.blocker = episode.error or ""
            if episode.stop_reason is StopReason.TOKEN_CEILING:
                blocked(self._allowance()[1])
                return False
            if episode.stop_reason in BUDGET_STOPS:
                # what was done stays in the study: the next request starts a new session
                transcript.emit(ALLOWANCE_EVENT, phase=phase,
                                stop_reason=episode.stop_reason.value, n_turns=episode.n_turns,
                                tokens=episode.prompt_tokens + episode.completion_tokens,
                                billed=episode.prompt_tokens + episode.completion_tokens,
                                new_tokens=episode.new_tokens,
                                said=(episode.final_answer or "").strip())
                session["wake"] = True
            return (episode.stop_reason is StopReason.COMPLETED
                    and self.ctx.workspace is not None)

        def phase(name, **details):
            transcript.emit("phase", phase=name, **details)

        def snapshot(checkpoint):
            snap = review_snapshot(self.ctx, checkpoint)
            result.guided, result.guide = snap["guided"], workflow_guide(snap)
            result.live_job_ids = snap["live_job_ids"]
            return snap

        def passed(checkpoint, snap):
            return any(e.get("kind") == REVIEW_EVENT and e["checkpoint"] == checkpoint
                       and e["digest"] == snap["digest"] for e in events)

        def digest():
            result.execution_digest = self._digest()
            return json.dumps(digest_summary(result.execution_digest), default=str)

        def blocked(reason):
            result.status, result.blocker = "needs_researcher", reason
            digest()
            phase("needs_researcher", blocker=reason, live_job_ids=result.live_job_ids)
            return self._closed(result)

        if not resume and self.spec is not None:
            from myrmidon.orchestration.spec import build_spec

            ws = self.ctx.workspace
            if ws is not None and (ws.root / PROTOCOL_FILE).is_file() and pinned_spec(ws) is None:
                raise MyrmidonError(f"{ws.root.name} holds a protocol no spec wrote; build the "
                                    "spec in a study of its own (--study)")
            phase("setup", spec=str(self.spec))
            built = build_spec(self.ctx, read_spec(self.spec), self.spec.read_text())
            if not built.ok:
                return blocked("; ".join(built.problems))
        elif not resume:
            phase("setup")
            if not ask(situation(self.ctx, PURPOSES["setup"]) + _SETUP.format(question=question),
                       phase="setup"):
                return self._closed(result)
        if self.ctx.workspace is None:
            return self._closed(result)
        post = snapshot("post_analysis")
        proposal = snapshot("pre_spend")
        original = next((e["mandate_digest"] for e in events if e.get("kind") == "phase"
                         and e.get("phase") in ("execute", "synthesis", "referee")
                         and e.get("mandate_digest")), proposal["execution_approval"])
        began = proposal["execution_begun"] or bool(original)
        if began and (not proposal["approval"] or original and original != proposal["approval"]):
            result.awaits_approval = not bool(proposal["approval"])
            return blocked(proposal["approval_blocker"] or "execution began under another mandate")
        if resume:
            # The transcript can hold a decision made just before the process exited.
            # Restore its history even if the attempt has since ended.
            saved = {e["watch_event_id"]: e for e in events
                     if e.get("watch_decision") or e.get("watch_intent")}
            if saved:
                for record in jobs.watch_records(self.ctx.workspace):
                    entry = saved.get(record["event_id"])
                    if record["decision"] or not entry:
                        continue
                    if entry["kind"] == "tool_call":
                        # Older transcripts also label the intent as a decision. A
                        # matching automatic stop cannot prove the lead's retry ran.
                        outcome = record["cancellation"] or {}
                        if not any(request["actor"] != "watch"
                                   for request in outcome.get("attempts", [])):
                            continue
                    open_jobstore(self.ctx.workspace).ack_watch(
                        record["job_id"], record["event_id"],
                        decision=entry.get("watch_decision") or entry["watch_intent"])
        revising = set()  # the checkpoints whose revision was interrupted, carried on below
        stops = {}  # the review of each checkpoint that stopped the study as it stands
        for current in (proposal, post):
            marker = next((e for e in reversed(events)
                           if e.get("checkpoint") == current["checkpoint"]
                           and e["kind"] in ("review_revision", "revision_complete",
                                             "review_stop", REVIEW_EVENT)), {})
            if marker.get("kind") == "review_revision":
                revising.add(current["checkpoint"])
            if (marker.get("kind") == "review_stop" and marker["digest"] == current["digest"]
                    and not (current is proposal and self._waived(proposal))):
                stops[current["checkpoint"]] = marker
        if reply and list(stops) != ["post_analysis"]:
            raise MyrmidonError("a reply answers the review of the report that stopped the "
                                "study as it stands, and no such review stands")
        if reply:  # the stop's one revision, carried on below as an interrupted one is
            self._replied(transcript, stops.pop("post_analysis"), reply)
            result.reply_recorded = True
            revising.add("post_analysis")
        for marker in stops.values():
            return blocked(marker["reason"])
        if (post["approval"] and post["report"]["status"] == "current"
                and not post["work_outstanding"] and passed("post_analysis", post)):
            result.status, result.report_status = "completed", "current"
            return self._closed(result)
        if resume and not proposal["guided"] and began:
            return blocked(_NO_DESIGN)
        carried = resume and began and proposal["guided"] and "pre_spend" not in revising and any(
            e.get("checkpoint") == "pre_spend" and e.get("kind") == REVIEW_EVENT for e in events)
        if (not passed("pre_spend", proposal) and not carried and not self._waived(proposal)
                and not self._reviewed("pre_spend", question, lambda issues: ask(
                    situation(self.ctx, PURPOSES["revise"]) + result.guide + "\n" + issues,
                    phase="setup", revision=True), result, transcript)):
            return self._closed(result)
        proposal = snapshot("pre_spend")
        if not proposal["approval"]:
            result.status, result.awaits_approval = "needs_researcher", True
            result.blocker = proposal["approval_blocker"]
            return self._closed(result)

        def asked_at(stage: str) -> list[dict]:
            """The requests the lead has had at one check, in this run and in any before it:
            each but those whose turn ended on what it was allowed or to wait on a job
            (``decision_uncounted``)."""
            given = []
            for e in transcript.events():
                if e.get("stage") != stage:
                    continue
                if e.get("kind") == "phase" and e.get("phase") == "decision":
                    given.append(e)
                elif e.get("kind") == "decision_uncounted" and given:
                    given.pop()
            return given

        def said_at(stage: str) -> list[str]:
            """What the lead said, closing each of its turns at one check, oldest first."""
            return [f"the lead: {e['said']}" for e in transcript.events()
                    if e.get("kind") == "decision_said" and e.get("stage") == stage
                    and e.get("said")]

        def last_request(stage: str) -> str:
            """The lead's previous request at one check, for the end of the next, which a
            new session starts: what it said closing its turn (``said_at``), and each tool it
            called with how the call ended; "" before the first."""
            events = transcript.events()
            start = next((i for i in range(len(events) - 1, -1, -1)
                          if events[i].get("kind") == "phase"
                          and events[i].get("phase") == "decision"
                          and events[i].get("stage") == stage), None)
            if start is None:
                return ""
            closed = next((i for i in range(start + 1, len(events))
                           if events[i].get("kind") == "decision_said"
                           and events[i].get("stage") == stage), len(events))
            said = events[closed].get("said") or "" if closed < len(events) else ""
            return _last_request(said, *_calls_of(events[start + 1:closed]))

        def running_watch(watch: dict) -> bool:
            """Deliver a persisted event or leave it available for the next resume."""
            job_id, event_id = watch["job_id"], watch["event_id"]
            ws = self.ctx.workspace
            store = pipeline.existing_jobstore(ws)
            pending = store.pending_watch(job_id) if store else None
            if (not pending or pending["event_id"] != event_id
                    or not mandates.approved_watch(ws, booking_digest=pending["digest"])):
                return True
            record = next((r for r in jobs.watch_records(ws, job_id=job_id)
                           if r["event_id"] == event_id and r["state"] == "pending"), None)
            if record is None:
                return True
            result.watch = record
            phase("running_watch", job_id=job_id, event_id=event_id, stage=record["stage"])
            before = len(transcript.events())
            prompt = (situation(self.ctx, "decide whether to keep waiting on this simulation")
                      + _RUNNING_WATCH.format(summary=record["summary"], record=json.dumps(record)))
            episodes = len(result.lead_episodes)
            ask(prompt, phase="running", watch_event=record, wake=True)
            added = transcript.events()[before:]
            decision = next((entry["watch_decision"] for entry in added
                             if entry.get("watch_event_id") == event_id
                             and entry.get("watch_decision")), None)
            current = store.pending_watch(job_id)
            if decision is None and current and current["event_id"] == event_id:
                stop = (result.lead_episodes[-1].stop_reason
                        if len(result.lead_episodes) > episodes else None)
                if stop in (None, StopReason.MODEL_ERROR, StopReason.INTERRUPTED):
                    return False  # the event stays pending for the next resume
                decision = {"action": "wait", "observations": [
                    entry["observation_id"] for entry in added
                    if entry.get("watch_event_id") == event_id and entry.get("observation_id")],
                    "reason": f"The lead's episode ended ({stop.value}) without a reply."}
            if decision is not None:
                open_jobstore(ws).ack_watch(job_id, event_id, decision=decision)
            result.watch = None
            return True

        def execute():
            session["wake"] = True
            lead.mandate_digest = proposal["approval"]
            phase("execute", mandate_digest=proposal["approval"])
            while True:
                work = pipeline.advance(self.ctx, wait_seconds=math.inf,
                                        mandate_digest=proposal["approval"])
                result.live_job_ids = list(work.job_ids)
                if work.watch:
                    pending = work.watch.get("pending", work.watch)
                    if pending and not running_watch(pending):
                        return False
                    if pending:
                        continue
                if work.status == "complete":
                    return True
                if work.status == "running":
                    time.sleep(pipeline.poll_seconds_of(self.ctx))  # another tick holds it
                    continue
                if work.status == "needs_lead":
                    if not self._allowance()[0]:  # the lead's turn waits for the ceiling
                        blocked(self._allowance()[1])
                        return False
                    if capped():
                        return False
                    given = asked_at(work.stage)
                    if len(given) >= MAX_ASKS:  # the lead has had its turns at this check
                        blocked("; ".join(dict.fromkeys(
                            [*(e["blocker"] for e in given if e.get("blocker")), work.blocker,
                             *said_at(work.stage)[-1:]])))
                        return False
                    previous = last_request(work.stage)  # read before this request's mark
                    phase("decision", stage=work.stage, blocker=work.blocker)
                    prompt = (situation(self.ctx, PURPOSES["decision"])
                              + _DECISION.format(stage=work.stage, blocker=work.blocker,
                                                 n=len(given) + 1, limit=MAX_ASKS)
                              + check_values(self.ctx, work.stage)
                              + stage_criteria(self.ctx, work.stage) + previous)
                    lead.stop_on_wait = True  # the walk waits on a job, not the lead's turns
                    before = len(list(self.ctx.workspace.ledger.events()))
                    episodes = len(result.lead_episodes)
                    asked = ask(prompt, phase="running", wake=True, check=True)
                    lead.stop_on_wait = False
                    stop = (result.lead_episodes[-1].stop_reason
                            if len(result.lead_episodes) > episodes else None)
                    if stop is StopReason.JOB_STOPPED:
                        transcript.emit("decision_uncounted", stage=work.stage,
                                        stop_reason=stop.value)
                        continue
                    if stop is None and result.status == "needs_researcher":
                        return False  # stopped before the request: the ceiling, or the cap
                    if not asked and stop not in (*BUDGET_STOPS, StopReason.WAITING):
                        blocked(result.blocker or work.blocker)
                        return False
                    said = (result.lead_episodes[-1].final_answer or "").strip()[:SAID_CHARS]
                    transcript.emit("decision_said", stage=work.stage, said=said)
                    moved = acted(work.stage, list(self.ctx.workspace.ledger.events())[before:])
                    # a job of the study still running, whatever started it: the walk waits
                    # until each has ended before it asks again
                    live = list(pipeline.live_jobs(self.ctx.workspace))
                    waits = stop is StopReason.WAITING or bool(live) and not moved
                    if stop in BUDGET_STOPS or waits:
                        transcript.emit("decision_uncounted", stage=work.stage,
                                        stop_reason=(stop or StopReason.WAITING).value)
                    if waits or live:
                        episode = result.lead_episodes[-1]
                        held = [episode.waiting_on] if stop is StopReason.WAITING else []
                        pending = episode.watch if held else None
                        settled = (WaitOutcome("running_watch", watch=pending) if pending else
                                   wait_on(self.ctx, [*held, *live],
                                           mandate_digest=proposal["approval"]))
                        while settled.reason == "running_watch":
                            if not running_watch(settled.watch):
                                return False
                            settled = wait_on(self.ctx, [*held, *live],
                                              mandate_digest=proposal["approval"])
                        if settled.blocker:
                            blocked(settled.blocker)
                            return False
                    if waits or stop in BUDGET_STOPS:  # asked again, a new session after a wait
                        continue
                    if not moved:
                        blocked(f"the lead neither decided, measured nor acted successfully at "
                                f"{work.stage}; the researcher decides: "
                                f"{said or 'it stated no reason'}")
                        return False
                    continue
                if work.status != "needs_operator":
                    blocked(work.blocker)
                    return False
                left, reached = self._allowance()
                if not left:
                    blocked(reached)
                    return False
                approval = proposal["approval"]
                incident = pipeline.reserve_operator(self.ctx, work, approval)
                if not incident:
                    blocked(work.blocker)
                    return False
                from uuid import uuid4

                submission = incident["submission"]
                recovery = incident["recovery"]
                turns_left = OPERATOR_TURN_LIMIT - recovery["operator_turns_used"]
                history = transcript.events()
                previous = {entry["episode_id"] for entry in history
                            if entry.get("phase") == "operator"
                            and entry.get("submission") == submission
                            and entry.get("mandate_digest") == approval}
                finished = next((entry for entry in reversed(history)
                                 if entry.get("phase") == "operator_finished"
                                 and entry["episode_id"] in previous), None)
                if finished and finished["stop_reason"] in (*BUDGET_STOPS, StopReason.COMPLETED):
                    blocked(f"The operator ended its diagnosis of {work.stage} "
                            f"({finished['stop_reason']}). Review the stopped attempt.")
                    return False
                used = sum(_tokens_once(Transcript(self.transcript_dir, episode_id=key))
                           for key in previous)
                token_budget = min(left, min(self.ctx.config.session.max_episode_tokens,
                                             OPERATOR_TOKEN_LIMIT) - used)
                if turns_left <= 0 or token_budget <= 0:
                    limit = "turn" if turns_left <= 0 else "token"
                    blocked(f"The operator's {limit} allowance for {work.stage} is exhausted.")
                    return False
                watch_recovery = recovery["requires_authorized_preparation"]
                stage_arg = json.dumps(work.stage)
                run_call = f"stage_run(stage={stage_arg})"
                if watch_recovery:
                    prepare_call = f"stage_prepare(stage={stage_arg}, recovery=true)"
                    if recovery["prepared"]:
                        action = ("The stage is prepared again for this replacement. "
                                  f"Submit it with {run_call}.")
                    else:
                        action = (f"Regenerate the approved inputs with {prepare_call}. "
                                  f"After it succeeds, submit with {run_call}.")
                    action += (" Use exactly these arguments. If recovery requires a change "
                               "to the approved science, explain it for researcher approval.")
                else:
                    action = (f"If the recorded inputs support retrying, call {run_call}. "
                              "Explain any change that requires researcher approval.")
                loop = build_loop(self.ctx, self.operator.model, endpoint=self.operator.endpoint,
                                  completion_fn=self.operator_completion_fn,
                                  tool_profile="operator", token_budget=token_budget,
                                  spend_limit=left,
                                  max_turns=turns_left, assigned_stage=work.stage,
                                  assigned_submission=submission, mandate_digest=approval,
                                  transcript_dir=self.transcript_dir)
                diagnostic = Transcript(self.transcript_dir, episode_id=f"operator-{uuid4().hex}")
                loop.start(transcript=diagnostic)
                phase("operator", stage=work.stage, episode_id=diagnostic.episode_id,
                      submission=submission, mandate_digest=approval)
                episode = loop.ask(f"Diagnose the stopped stage {work.stage}.\n{work.blocker}\n"
                                   f"Use the incident evidence below. {action}\n"
                                   + json.dumps(incident))
                result.operator_episodes.append(episode)
                phase("operator_finished", stage=work.stage, submission=submission,
                      episode_id=diagnostic.episode_id, n_turns=episode.n_turns,
                      prompt_tokens=episode.prompt_tokens,
                      completion_tokens=episode.completion_tokens,
                      stop_reason=episode.stop_reason.value)
                if not any(e["kind"] == "operator_action" for e in diagnostic.events()):
                    detail = episode.error or episode.final_answer or episode.stop_reason.value
                    blocked(f"{work.blocker}. Operator stopped at {work.stage} ({detail}).")
                    return False

        def drafted() -> str:
            """The report's facts written by the harness where every deliverable is measured
            and no report stands for the study as it is (none, or one the evidence moved
            past or whose files changed): a report the lead wrote is never replaced. Its
            path; the standing draft's where one stands; "" where there is none."""
            report = snapshot("post_analysis")
            if report["work_outstanding"]:
                return ""
            if report["report"]["status"] == "draft":
                return report["report"]["path"]
            if report["report"]["status"] not in ("absent", "stale", "changed"):
                return ""
            try:
                written = draft_report(self.ctx)
            except (Refused, MyrmidonError) as refused:
                phase("report_drafted", path="", error=str(refused))
                return ""
            phase("report_drafted", path=written.path or "", ok=written.ok)
            return (written.path or "") if written.ok else ""

        def synthesis(lead_in: str = "", *, revision: bool = False) -> str:
            """A synthesis request: the study's situation and what it is for (a revision's,
            whose issues ``lead_in`` states), then the guides, the digest in brief and the
            report as it stands (``standing_report``: the harness's draft, or the one a
            revision corrects, by what its report call gave); its
            first instruction is the draft's where the harness drafted the report, else the
            measurements outstanding."""
            path = drafted()
            purpose = "revise" if revision else "drafted" if path else "outstanding"
            report = standing_report(
                self.ctx, path or (snapshot("post_analysis")["report"]["path"]
                                   if revision else ""), written=revision)
            return (situation(self.ctx, PURPOSES[purpose])
                    + lead_in + _SYNTHESIZE.format(
                        first=_draft_instruction(path) if path else _OUTSTANDING,
                        guide=result.guide, brief=_DIGEST_IN_BRIEF,
                        digest=digest(), report=report))

        def until_answered(request: Callable[[], str], part: str, revision: bool = False
                           ) -> bool:
            """Whether the lead completed ``request`` in ``part``: one that ends on what its
            episode allows is asked again in a new session (``ask`` stops the study at
            ``MAX_ALLOWANCE_STOPS`` in a row, or at its ceiling); the report stays the
            lead's to write."""
            while not ask(request(), phase=part, revision=revision):
                stopped = result.lead_episodes[-1].stop_reason if result.lead_episodes else None
                if (stopped not in BUDGET_STOPS or result.status != "stopped"
                        or self.ctx.workspace is None):
                    return False
            return True

        def synthesize(prompt, part="analysis"):
            before = snapshot("pre_spend")
            if before["approval"] != proposal["approval"]:
                result.awaits_approval = True
                blocked(before["approval_blocker"] or "the approved mandate changed")
                return False
            phase("synthesis", mandate_digest=before["approval"], guides=before["guides"])
            revises = part == "report"
            if not until_answered(lambda: synthesis(
                    prompt + "\n" + spec_view(self.ctx, detail=True), revision=revises),
                    part, revision=revises and bool(prompt)):
                return False
            after = snapshot("pre_spend")
            if after["approval"] != proposal["approval"]:
                result.awaits_approval = True
                blocked(after["approval_blocker"] or "the approved mandate changed")
                return False
            changed = after["digest"] != before["digest"]
            if changed or after["work_outstanding"]:
                if not execute():
                    return False
                needs_draft = (after["live_job_ids"]
                               and snapshot("post_analysis")["report"]["status"] != "current")
                if changed or needs_draft:
                    if not until_answered(synthesis, part):
                        return False
                    if snapshot("post_analysis")["work_outstanding"]:
                        return execute()
            return True

        post = snapshot("post_analysis")
        if (post["work_outstanding"] or post["report"]["status"] != "current") and not execute():
            return self._closed(result)
        if ("post_analysis" not in revising
                and snapshot("post_analysis")["report"]["status"] != "current"
                and not synthesize("")):
            return self._closed(result)
        phase("referee", mandate_digest=proposal["approval"])
        if self._reviewed("post_analysis", question,
                          lambda issues: synthesize(issues, part="report"), result, transcript):
            current = snapshot("post_analysis")
            if current["approval"] != proposal["approval"]:
                return blocked("the reviewed mandate changed")
            if (current["digest"] != result.critic_verdicts[-1].digest
                    or current["live_job_ids"] or current["report"]["status"] != "current"):
                return blocked("the reviewed evidence changed")
            result.status = "completed"
        return self._closed(result)

    def _reviewed(self, checkpoint: Checkpoint, question: str, revise: Callable[[str], bool],
                  result: WorkflowResult, transcript: Transcript) -> bool:
        """Whether the critic of this checkpoint approves the study as it stands, the lead
        given its one revision (``revise``, a request to the lead that states the review's
        issues once); a refusal that stands sets the result's status.

        The study is read before each review and again once it ends. A proposal that
        states no guided design is the lead's to complete before a critic is asked, and a
        study that states none after analysis is the researcher's: leaving the design out
        lifts nothing the design owes. A verdict that cannot be read, or of a study that
        changed under the review, is no review: the study is reviewed again in the
        revision's place. After analysis an approval stands only on a report that is
        current, which is else the lead's to write, and on figures the referee was shown,
        which are else the researcher's to look at."""
        markers = ("review_revision", "revision_complete", "review_retry", "review_stop",
                   REVIEW_EVENT)
        previous = next((e for e in reversed(transcript.events()) if e["kind"] in markers
                         and e.get("checkpoint") == checkpoint), {})
        snapshot = review_snapshot(self.ctx, checkpoint)
        same = previous.get("digest") == snapshot["digest"]
        start = int(same and previous.get("kind") in ("revision_complete", "review_retry"))
        issues = []
        # what the researcher replied to the review this revision answers, if they did
        replied = (_REPLIED.format(reply=previous["said"])
                   if previous.get("kind") == "review_revision" and previous.get("said") else "")
        if previous.get("kind") == "review_revision":  # the lead's revision, interrupted
            issue_list = "\n".join(f"- {issue}" for issue in previous.get("issues", []))
            if not revise(_REVISE.format(issues=issue_list) + replied):
                return False
            transcript.emit("revision_complete", checkpoint=checkpoint,
                            digest=review_snapshot(self.ctx, checkpoint)["digest"])
            start = MAX_REVISIONS
        for revision in range(start, MAX_REVISIONS + 1):
            snapshot = review_snapshot(self.ctx, checkpoint)
            result.guided, result.guide = snapshot["guided"], workflow_guide(snapshot)
            if not snapshot["guided"]:
                if checkpoint != "pre_spend":
                    break
                issues = [_NO_DESIGN]
            else:
                if not self._allowance()[0]:
                    result.status, result.blocker = "needs_researcher", self._allowance()[1]
                    return False
                verdict = run_critic(
                    self.critic.model, self.ctx, checkpoint=checkpoint,
                    token_budget=self._episode_budget(), spend_limit=self._allowance()[0],
                    prompt=QUESTION_HEAD + question if question else "", replied=replied,
                    digest=self._digest() if checkpoint == "post_analysis" else None,
                    completion_fn=self.critic_completion_fn, endpoint=self.critic.endpoint,
                    transcript_dir=self.transcript_dir, snapshot=snapshot,
                    images=self.images)
                result.critic_verdicts.append(verdict)
                transcript.emit("review_episode", checkpoint=checkpoint,
                                episode_id=verdict.episode_id, n_turns=verdict.n_turns,
                                stop_reason=verdict.stop_reason.value)
                verdict.superseded = (
                    review_snapshot(self.ctx, checkpoint)["digest"] != verdict.digest)
                if verdict.superseded or verdict.unread:
                    if revision < MAX_REVISIONS:
                        transcript.emit("review_retry", checkpoint=checkpoint,
                                        digest=review_snapshot(self.ctx, checkpoint)["digest"])
                    continue
                if checkpoint == "pre_spend":  # what the approval reads of this proposal
                    mandates.record_review(self.ctx.workspace, decision=verdict.decision,
                                           issues=verdict.issues, digest=verdict.digest)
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
                                    digest=verdict.digest, episode_id=verdict.episode_id,
                                    **({"issues": verdict.issues} if verdict.issues else {}))
                    return True
                if verdict.decision == "needs_researcher":
                    break
            if revision == MAX_REVISIONS or checkpoint == "pre_spend" and self.spec is not None:
                break
            transcript.emit("review_revision", checkpoint=checkpoint, digest=snapshot["digest"],
                            issues=issues)
            issue_list = "\n".join(f"- {issue}" for issue in issues)
            if not revise(_REVISE.format(issues=issue_list)):
                return False
            transcript.emit("revision_complete", checkpoint=checkpoint,
                            digest=review_snapshot(self.ctx, checkpoint)["digest"])
        failed = result.critic_verdicts[-1] if result.critic_verdicts else None
        if failed is not None and failed.stop_reason is StopReason.MODEL_ERROR:
            # the critic's endpoint failed: no review was made, and a run again asks it
            result.status, result.blocker = "stopped", failed.error or ""
            return False
        result.status = "needs_researcher"
        result.blocker = "; ".join(issues) or "the review needs researcher action"
        transcript.emit("review_stop", checkpoint=checkpoint, digest=snapshot["digest"],
                        reason=result.blocker)
        return False

    def _replied(self, transcript: Transcript, stop: dict, reply: str) -> None:
        """The researcher's reply to the review of the report that stopped the study
        (``stop``): recorded on the ledger as their decision, in their words, and in the
        lead's transcript as the one revision that review is owed, which states the
        review's reason and the reply. The words are given no meaning here: the lead reads
        them in its revision and the referee in the review after it."""
        from myrmidon.core.evidence import DecisionRequest
        from myrmidon.core.studies import record_decision

        recorded = record_decision(self.ctx, DecisionRequest(
            category="analysis", subject="review of the report",
            choice="replied to the review that stopped the study", by="researcher", said=reply,
            basis="The review of the report stopped the study and the researcher answered it."))
        transcript.emit("review_revision", checkpoint="post_analysis",
                        digest=review_snapshot(self.ctx, "post_analysis")["digest"],
                        issues=[stop["reason"]], said=reply, decision=recorded.provenance_id)

    def _waived(self, proposal: dict) -> bool:
        """Whether the researcher accepted the findings of a review of the proposal as it
        stands, to proceed past them: any such review, not only the latest."""
        ws = self.ctx.workspace
        mandate = mandates.read_mandate(ws) if ws is not None else None
        return mandate is not None and mandates.review_accepted(
            ws, mandate, *review_digests(proposal))

    def _spec_built(self) -> bool:
        """Whether the study's mandate pins a revision of this spec that decides what it
        decides: one that differs in its prose alone is not built again."""
        held = pinned_spec(self.ctx.workspace) if self.ctx.workspace is not None else None
        return held is not None and (
            scientific_digest(held[1]) == scientific_digest(read_spec(self.spec)))

    def _operator_events(self) -> list[str]:
        """The provenance ids of what the workflow's operator sessions did."""
        return [e["provenance_id"] for path in sorted(self.transcript_dir.glob("operator-*.jsonl"))
                for e in Transcript(self.transcript_dir, episode_id=path.stem).events()
                if e.get("provenance_id")]

    def _digest(self):
        return execution_digest(self.ctx, self._operator_events())

    def _closed(self, result: WorkflowResult) -> WorkflowResult:
        if self.ctx.workspace is not None:
            result.workspace = str(self.ctx.workspace.root)
            if result.status == "completed":
                result.execution_digest = self._digest()
        return result
