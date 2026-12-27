"""Conduct one study from setup through independent proposal and report reviews.

The lead journal holds workflow checkpoints. The study, job store and approval
determine which of those checkpoints still stand when work resumes.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Event, Timer
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from myrmidon.config import DEFAULT_HARNESS
from myrmidon.core import mandate as mandates
from myrmidon.core.observation import JobState
from myrmidon.core.simulation import CriteriaSet, read_protocol
from myrmidon.core.studies import record_decision
from myrmidon.core.study_spec import read_spec, scientific_digest, workflow, workflow_entries
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.workspace import INBOX_FILENAME, PROTOCOL_FILE
from myrmidon.errors import MyrmidonError
from myrmidon.execution import jobs
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.knowledge.docs import topics
from myrmidon.orchestration import pipeline, roles
from myrmidon.orchestration.continuation import (
    OPERATOR_TURN_LIMIT,
    claim_operator_turn,
    release_unused_operator,
)
from myrmidon.orchestration.lab import (
    HANDOFF_LINE,
    RECORDED_RESUME,
    AttentionItem,
    _resume_command,
    handoff,
    one_line,
    situation,
    stage_end_text,
    study_attention,
)
from myrmidon.orchestration.mandate import MandateStatement, open_questions, write_mandate
from myrmidon.orchestration.prompts import (
    read_attachment,
    role_instructions,
)
from myrmidon.orchestration.protocol import write_study_protocol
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
from myrmidon.orchestration.roles import (
    BUDGET_STOPS,
    OPERATOR_TOKEN_LIMIT,
    Attachment,
    Journal,
    Limits,
    Role,
    RoleRequest,
    RoleResult,
    Runner,
    StopReason,
    watch_reply,
)
from myrmidon.orchestration.spec import pinned_spec, spec_view

Checkpoint = Literal["pre_spend", "post_analysis"]

#: revisions a critic may ask of the lead at one checkpoint
MAX_REVISIONS = 1
#: the most of a refusal's reason a gap states
GAP_REASON_CHARS = 400
#: the model calls one session of the lead and one review may make unless the role's
#: settings state them
LEAD_MODEL_CALLS, CRITIC_MODEL_CALLS = 40, 6
#: times the lead is asked at one check the walk stops at for its decision
#: (``pipeline._undecided``) before the next stops the study for the researcher; a turn that
#: ended on what it was allowed, or to wait on a running job, is not one of them
MAX_ASKS = 3
#: the most of the lead's closing words at a check a blocker carries
SAID_CHARS = 400
#: what answers a request at a check: a call that runs a stage or writes the protocol, a
#: new measurement of the study, or a decision on the check (``pipeline._undecided``)
ACTS = (jobs.submit_stage.step.name, write_study_protocol.step.name)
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
        ev.kind == "call" and (ev.tool in ACTS or ev.tool == record_decision.step.name
                               and ev.params.get("subject") == stage)
        or bool(ev.measured)) for ev in events)


_CRITIC = """\
You are the {role} of a simulation study: an independent, adversarial reviewer in a \
session of your own. {stands} Your tools read the study and change nothing, and you have \
seen none of the lead's reasoning: judge what is recorded. The request carries the \
section "{section}" of the review guidance (the topic {topic}) whole: review the study as it \
says, and do not look it up again.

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

Prepare the study up to its mandate proposal and book nothing:

1. Choose the guided design below that answers the question. Where it names a guide, read it.
{designs}
2. Get the system's files: those supplied, or the ones you build. A topology finds the files
   it includes and its force field by itself.
3. protocol_write with system_files (each {{"path", "kind": "structure" or "topology"}}),
   hamiltonian ({{"mm": <method id>}} for a classical system), stages (each with a short
   `name` you give it), observables and workflow={{"kind": <the design's>, "design": {{its
   fields}}}}. A design refers to a stage by that `name`.
4. mandate_write with the question and a ceiling in core-hours, until it returns ready.
5. End the turn with the stages and their cost.

Where a choice only the researcher can make decides what is built, state it in `questions` of
mandate_write, before the protocol if need be, and end the turn: the study waits for the answer.

An independent critic reviews the proposal before the researcher approves it."""


def _designs() -> str:
    """The guided designs a protocol may state, one line each: the kind, and its guide or
    else the fields of its design."""
    rows = []
    for kind in workflow_entries():
        held = workflow(kind)
        if held.design is None:
            continue
        schema = held.design.json_schema()
        says = "; ".join((held.guide or "").splitlines()) or (
            " ".join(schema.get("description", "").split())
            + " It has no guide; its design fields: " + ", ".join(schema.get("properties", {})))
        rows.append(f"   - {kind}: {says}")
    return "\n".join(rows) or "   - none is installed"


def _setup(question: str) -> str:
    return _SETUP.format(question=question, designs=_designs())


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
    report_file = ctx.workspace.root / path if path else None
    if report_file is None or not report_file.is_file():
        return ""
    text = report_file.read_text(errors="replace")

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
        if (kind == ALLOWANCE_CAP_EVENT
                or kind == "episode_end" and e.get("stop_reason") not in budget
                or kind == "role_result" and e["role"] == "lead"
                and e["result"]["outcome"] != "limit"):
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

#: what a request of the setup states once the researcher answered the lead's question
_ANSWERED = """

The researcher answered what the study waited on (the mandate's reason holds it):
{answers}"""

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
    protocol states no guided design, the lead's setup asks a question the researcher has
    not answered, the figures could not be shown, or —
    ``awaits_approval`` — the proposal passed its review and the mandate is the
    researcher's to approve), ``stopped`` (the lead did not finish a phase)."""

    status: Literal["completed", "needs_researcher", "stopped"]
    watch: dict | None = None
    #: the events the lead's transcript held before this run: what follows them is the run's
    lead_events_before: int = 0
    critic_verdicts: list[CriticVerdict] = Field(default_factory=list)
    blocker: str = ""
    live_job_ids: list[str] = Field(default_factory=list)
    execution_digest: dict = Field(default_factory=dict)
    awaits_approval: bool = False
    attention: list[AttentionItem] = Field(default_factory=list)
    status_error: str = ""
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


def _terminal(result: WorkflowResult, reply: RoleResult) -> bool:
    """Apply a terminal outcome before continuing from any committed tools."""
    if reply.outcome == "completed":
        return False
    result.status = "stopped" if reply.outcome == "failed" else "needs_researcher"
    result.blocker = reply.error or reply.reason
    return True


def _verdict(checkpoint: Checkpoint, result: RoleResult) -> CriticVerdict:
    """The verdict a critic's answer states: its decision objects, each complete and of
    the schema, all of one decision; a code fence around one and commentary after it are
    allowed. An answer that states none, one cut off, one that is not of the schema or two
    that disagree counts as a request to revise, with why in ``unread``: a review that
    cannot be read has not approved."""
    answer = (result.final_text or "") if result.outcome == "completed" else ""
    session = dict(episode_id=Path(result.transcript_ref).stem, stop_reason=result.stop,
                   error=result.error, transcript_path=result.transcript_ref,
                   n_turns=result.turns, prompt_tokens=result.usage["prompt_tokens"],
                   completion_tokens=result.usage["completion_tokens"])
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
                f"{result.reason}): {answer[-200:]}"])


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


def assignment(ctx: ToolContext, role: Role, phase: str, instructions: str, task: str, *,
               study_tokens: int | None, session_tokens: int, model_calls: int,
               round: int = 0, attachments: tuple[Attachment, ...] = (), handoff: str = "",
               billed_tokens: int | None = None, stop_on_wait: bool = False,
               watch_event: dict | None = None, mandate_digest: str | None = None,
               stage: str | None = None, submission: str | None = None,
               review_digest: str = "") -> RoleRequest:
    """Describe the work before the host supplies the route and tool presentation."""
    return RoleRequest(
        instructions=instructions, task=handoff + task, role=role, phase=phase,
        checkpoint="pre_spend" if phase in ("setup", "pre_spend") else "post_analysis",
        round=round, review_digest=review_digest, model_route=role, attachments=attachments,
        study=ctx.workspace.root if ctx.workspace else None, assignment_id=uuid4().hex,
        assigned_job=watch_event["job_id"] if watch_event else None,
        assigned_recovery=submission, assigned_stage=stage, unattended=True,
        tools=(), result_limits={}, channel=None, handoff=handoff, billed_tokens=billed_tokens,
        stop_on_wait=stop_on_wait, watch_event=watch_event, mandate_digest=mandate_digest,
        limits=Limits(study_tokens, session_tokens, ctx.config.session.max_uncached_tokens,
                      model_calls, None, time.time() + (
                          roles.OPERATOR_SECONDS if role == "operator" else roles.ROLE_SECONDS)))


def review_request(ctx: ToolContext, snapshot: dict, *, prompt: str, images: bool,
                   study_tokens: int | None, session_tokens: int,
                   model_calls: int = CRITIC_MODEL_CALLS, digest: dict | None = None,
                   replied: str = "", round: int = 0) -> RoleRequest:
    """Give the reviewer the evidence for exactly one revision of the study."""
    checkpoint = snapshot["checkpoint"]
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
    for figure in snapshot["figures"] if images else ():
        part = dict(path=figure["path"], media_type=figure["type"], sha256=figure["sha256"])
        try:
            shown.append(Attachment(**part, content=read_attachment(ctx, part)))
        except Refused:
            continue
    if shown:
        prompt += ("\n\nShown with this message, in this order, the figures "
                   + ", ".join(part.path for part in shown))
    prompt += (f"\n\nThis review has {model_calls} model calls, the answer with your decision "
               "among them: read what decides it, then answer.")
    return assignment(ctx, "critic", checkpoint, _CRITIC_PROMPTS[checkpoint], prompt,
                      round=round, review_digest=snapshot["digest"], attachments=tuple(shown),
                      mandate_digest=snapshot["evidence"]["mandate_digest"] or None,
                      model_calls=model_calls, study_tokens=study_tokens,
                      session_tokens=session_tokens)


def review_verdict(snapshot: dict, result: RoleResult, shown: int) -> CriticVerdict:
    verdict = _verdict(snapshot["checkpoint"], result)
    verdict.digest = snapshot["digest"]
    if shown and shown == len(snapshot["figures"]):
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


def _last_request(said: str, calls: list[dict], *,
                  heading: str = _AT_CHECK, listed: int = LAST_CALLS,
                  detailed: bool = False) -> str:
    """Bound the previous account and tool activity for the next handoff."""
    if not said and not calls:
        return ""
    lines = []
    for call in calls[-listed:]:
        outcome = call["outcome"]
        args = wrote = ""
        if detailed:
            given = call.get("args") if isinstance(call.get("args"), dict) else {}
            args = "(" + ", ".join(f"{k}={' '.join(str(v).split())}"
                                   for k, v in given.items())[:ARGS_CHARS] + ")"
            files = call["files"]
            wrote = f"; wrote {', '.join(files)}" if files else ""
        lines.append(f"- {call.get('tool')}{args}: "
                     f"{' '.join(outcome.split())[:CALL_CHARS]}{wrote}")
    left = len(calls) - len(lines)
    return "\n".join([
        "", "", heading,
        f"- you said: {said or 'nothing'}",
        f"- tool calls: {len(calls)}" + (f", the first {left} not listed" if left else ""),
        *lines])


def previous_session(events: list[dict], phase: str, activity: Callable) -> str:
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
    return _last_request(said, activity(events[start:end]), heading=_IN_PHASE,
                         listed=SESSION_CALLS, detailed=True)


def _journal(ws) -> Journal:
    return Journal(ws.state_dir / "transcripts" / "lead.jsonl")


def read_role_results(ws) -> list[RoleResult]:
    """Settled assignments in study order, including earlier runs."""
    return [RoleResult(**e["result"]) for e in _journal(ws).events() if e["kind"] == "role_result"]


def _workflow_events(ws) -> list[dict]:
    """The study's workflow journal, read without making its directory."""
    path = ws.state_dir / "transcripts" / "lead.jsonl"
    return _journal(ws).events() if path.is_file() else []


def study_agents(ws) -> list[dict]:
    """The agent that fills each role of the study, read from its workflow journal: an id
    that stays the role's through every session and resume, the sessions (one per
    assignment) and the tokens they used as their provider counted them. ``held_tokens``
    are those reserved for calls no count came back for, which the study's ceiling bears."""
    events = _workflow_events(ws)
    settled, held, agents, sessions = {}, {}, {}, {}
    for event in events:
        if event["kind"] in ("relay_reservation", "relay_settlement"):
            key, call = event["assignment_id"], event["call"]
            measured = event.get("measured", False)
            settled.setdefault(key, {})[call] = event["usage"] if measured else {}
            held.setdefault(key, {})[call] = {} if measured else event["usage"]
        elif event["kind"] == "role_assignment":
            key, role = event["assignment_id"], event["role"]
            row = {"id": key, "phase": event["phase"], "model": event["model_route"],
                   "harness": event.get("runner", {}).get("name", DEFAULT_HARNESS),
                   "started": event["ts"], "ended": None}
            # the first session's id names the agent: the journal only grows
            agent = agents.setdefault(role, {
                "id": f"{role}-{key.removeprefix('operator-')[:8]}", "role": role,
                "sessions": []})
            agent["sessions"].append(row)
            sessions[key] = row
        elif event["kind"] == "role_result" and event["assignment_id"] in sessions:
            key, result = event["assignment_id"], event["result"]
            sessions[key]["ended"] = result["reason"] or result["outcome"]
            if key not in settled:  # a runner whose calls no relay metered
                settled[key] = {0: result["usage"]}
                held[key] = {0: {"prompt_tokens": event.get("reserved_tokens", 0)}}
    counts = ("prompt_tokens", "completion_tokens")
    for agent in agents.values():
        for row in agent["sessions"]:
            used, kept = (table.get(row["id"], {}).values() for table in (settled, held))
            row |= {key: sum(u.get(key, 0) for u in used) for key in counts}
            row["held_tokens"] = sum(u.get(key, 0) for u in kept for key in counts)
        latest = agent["sessions"][-1]
        agent |= {"model": latest["model"], "harness": latest["harness"], **{
            key: sum(row[key] for row in agent["sessions"]) for key in (*counts, "held_tokens")}}
    return list(agents.values())


def study_gaps(ws) -> list[dict]:
    """What the study's agents asked for and could not have, one row per role, tool and
    code: the reason last given, the names of the arguments, the turns it happened in and
    the last ledger event, which holds the call as made, where one was written."""
    roles_of, rows, turns = {}, {}, {}
    for event in _workflow_events(ws):
        if event["kind"] == "role_assignment":
            roles_of[event["assignment_id"]] = event["role"]
        if event["kind"] != "assignment_tool" or "gap" not in event:
            continue
        gap, refusal = event["gap"], event["refusal"]
        key = (roles_of.get(event["assignment_id"], ""), event["name"], refusal["code"])
        # the count grows until the study advances, then starts again
        turns.setdefault(key, {})[event["assignment_id"], gap["since"]] = gap["count"]
        rows[key] = {"role": key[0], "attempted": key[1], "kind": gap["kind"], "code": key[2],
                     "reason": refusal["message"][:GAP_REASON_CHARS],
                     "arguments": refusal["argument_names"],
                     "count": sum(turns[key].values()), "event": event["provenance_id"]}
    return list(rows.values())


def conduct(ctx: ToolContext, question: str, *, runner: Runner, resume: bool = False,
            reply: str = "", spec: Path | None = None,
            max_turns: int | None = None) -> WorkflowResult:
    """Conduct an open study with one injected runner for all roles."""
    def bind(request):
        return runner, request

    return Conductor(ctx, journal=_journal(ctx.workspace), bind=bind, max_turns=max_turns,
                     spec=spec).run(question, resume=resume, reply=reply)


def reconcile(request: RoleRequest, reply: RoleResult) -> RoleResult:
    """Reconcile the reported totals even when the runner reports another stop."""
    usage = reply.usage
    if any(n < 0 for n in usage.values()):
        return replace(reply, outcome="failed", reason="invalid_usage", final_text=None,
                       usage={k: max(0, n) for k, n in usage.items()})
    limits = request.limits
    tokens = reply.tokens
    output = usage["completion_tokens"]
    uncached = output + max(0, usage["prompt_tokens"] - usage.get("cached_tokens", 0))
    if limits.study_tokens is not None and tokens >= limits.study_tokens:
        reason = "study_tokens"
    elif limits.deadline is not None and time.time() >= limits.deadline:
        reason = "deadline"
    elif reply.calls > limits.model_calls:
        reason = "model_calls"
    elif limits.output_tokens is not None and output > limits.output_tokens:
        reason = "output_tokens"
    elif limits.uncached_tokens is not None and uncached > limits.uncached_tokens:
        reason = "uncached_tokens"
    elif usage.get("new_tokens", tokens) > limits.session_tokens:
        reason = "session_tokens"
    elif request.billed_tokens is not None and tokens > request.billed_tokens:
        reason = "billed_tokens"
    else:
        return reply
    return replace(reply, outcome="limit", reason=reason)


def _tokens_once(transcript: Journal) -> int:
    """The tokens of every episode ``transcript`` records, each counted once
    (``Episode.new_tokens``): the measure an episode's allowance is held to. A usage
    record that states no such count is taken at its summed prompts and completions."""
    total = latest = 0
    for event in transcript.events():
        if event.get("kind") == "usage":
            latest = event.get("new_tokens",
                               event["prompt_tokens"] + event["completion_tokens"])
        elif event.get("kind") == "episode_end":
            total, latest = total + max(0, latest), 0
    return total + max(0, latest)


def _relay_usage(events: list[dict]) -> dict[str, Counter]:
    """The last charge per attempt is its settlement or its outstanding hold."""
    calls = {}
    for event in events:
        if event["kind"] in {"relay_reservation", "relay_settlement"}:
            calls[event["assignment_id"], event["call"]] = event["usage"]
    totals = {}
    for (key, _), usage in calls.items():
        totals.setdefault(key, Counter()).update(usage)
    return totals


def _interrupted_usage(events: list[dict]) -> dict[str, int]:
    """Recover completed native attempts even if the final usage event was lost."""
    counts = dict(prompt_tokens=0, completion_tokens=0, cached_tokens=0, model_calls=0)
    for event in events:
        if event["kind"] == "model_call":
            counts["model_calls"] += 1
            reply = event.get("response") or event.get("held_response") or {}
            usage = reply.get("usage") or {}
            for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                counts[key] += usage.get(key) or 0
            counts.pop("new_tokens", None)
        elif event["kind"] == "usage" and "new_tokens" in event:
            counts["new_tokens"] = event["new_tokens"]
    return counts


def tokens_used(directory: Path) -> int:
    """Count each transcript once, including legacy and interrupted model calls."""
    measured, reported = Counter(), Counter()
    results = []
    for path in directory.glob("*.jsonl"):
        events = Journal(path).events()
        for key, usage in _relay_usage(events).items():
            measured[key] += usage["prompt_tokens"] + usage["completion_tokens"]
        for event in events:
            if event["kind"] == "model_call" and "assignment_id" not in event:
                reply = event.get("response") or event.get("held_response") or {}
                usage = reply.get("usage") or {}
                measured[path.name] += sum(max(0, usage.get(k) or 0)
                                           for k in ("prompt_tokens", "completion_tokens"))
            elif event["kind"] == "role_result":
                results.append(event)
    for event in results:
        if event["assignment_id"] not in measured:
            result = RoleResult(**event["result"])
            reported[Path(result.transcript_ref).name] += (
                result.tokens + event.get("reserved_tokens", 0))
    return (measured | reported).total()


def _operator_task(incident: dict) -> str:
    recovery = incident["recovery"]
    watch_recovery = recovery["requires_authorized_preparation"]
    stage_arg = json.dumps(incident["stage"])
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
    return (f"Diagnose the stopped stage {incident['stage']}.\n{incident['blocker']}\n"
            f"Use the incident evidence below. {action}\n" + json.dumps(incident))


def _matches_transcript(ref: str, issued: str | None, assignment_id: str) -> bool:
    """The host allocates a transcript or the assignment id keys the records."""
    if issued is not None:
        return ref == issued
    if ref == assignment_id:
        return True
    path = Path(ref)
    return path.stem == assignment_id and path.is_file() and path.resolve().stem == assignment_id


class _Cancellation(Event):
    def clear(self) -> None:
        """Cancellation is permanent for the assignment that owns this signal."""


class Conductor:
    """Sequence assignments and validate their effects against the study."""

    def __init__(self, ctx: ToolContext, *, journal: Journal,
                 bind: Callable[[RoleRequest], tuple[Runner, RoleRequest]],
                 max_turns: int | None = None, images: bool = True, spec: Path | None = None,
                 start_lead: Callable | None = None):
        self.ctx = ctx
        self.journal = journal
        # A caller may choose another transcript for the conversation. Spending
        # always belongs to the study, across runners and transcript locations.
        study = _journal(ctx.workspace) if ctx.workspace else journal
        self.charges = journal if journal.path == study.path else study
        self.bind = bind
        # the model calls of one lead session: the caller's, else the role's settings'
        self.max_turns = (self._role_limit("lead", "model_calls", LEAD_MODEL_CALLS)
                          if max_turns is None else max_turns)
        # one diagnosis, whatever the sessions it takes
        self.operator_turns = self._role_limit("operator", "model_calls", OPERATOR_TURN_LIMIT)
        self.images = images
        self.spec = spec
        self.start_lead = start_lead
        ctx.operator_events = self._operator_events
        self._active: Event | None = None

    def cancel(self) -> None:
        """Signal the current assignment from an operator stop or host shutdown."""
        active = self._active
        if active is not None:
            active.set()

    def _remaining(self, request: RoleRequest) -> RoleRequest:
        """Carry a failed attempt's unused allowance to its next runner only."""
        events = self.journal.events()
        last = next((e for e in reversed(events) if e["kind"] == "role_assignment"), None)
        if not last or any(last[k] != getattr(request, k) for k in (
                "role", "phase", "round", "review_digest", "assigned_job", "assigned_recovery")):
            return request
        record = next((e for e in reversed(events) if e["kind"] == "role_result"
                       and e["assignment_id"] == last["assignment_id"]), None)
        if not record or record["result"]["outcome"] != "failed":
            return request
        result = RoleResult(**record["result"])
        previous, current = Limits(**last["limits"]), request.limits
        held = record.get("reserved_tokens", 0)
        billed = result.tokens + held
        new = result.usage.get("new_tokens", result.tokens) + held
        uncached = billed - result.usage.get("cached_tokens", 0)

        def left(now, before, spent):
            if before is None:
                return now
            balance = max(0, before - spent)
            return min(now, balance) if now is not None else balance

        limits = replace(current,
                         model_calls=left(current.model_calls, previous.model_calls, result.calls),
                         session_tokens=left(current.session_tokens, previous.session_tokens, new),
                         uncached_tokens=left(current.uncached_tokens, previous.uncached_tokens,
                                              uncached),
                         output_tokens=left(current.output_tokens, previous.output_tokens,
                                            result.usage["completion_tokens"] + held),
                         deadline=left(current.deadline, previous.deadline, 0))
        return replace(request, limits=limits, continued=True,
                       billed_tokens=left(request.billed_tokens, last["billed_tokens"], billed))

    def _run_role(self, runner: Runner, request: RoleRequest, cancel: Event) -> RoleResult:
        deadline = request.limits.deadline
        alarm = Timer(max(0, deadline - time.time()), cancel.set) if deadline is not None else None
        if alarm:
            alarm.start()
        try:
            balances = {**asdict(request.limits), "billed_tokens": request.billed_tokens}
            if deadline is not None:
                balances["deadline"] -= time.time()
            for name, balance in balances.items():
                if balance is not None and balance <= 0:
                    return RoleResult("limit", name, None,
                                      dict(prompt_tokens=0, completion_tokens=0, model_calls=0),
                                      request.transcript_ref or request.assignment_id)
            if cancel.is_set():
                return RoleResult("failed", "INTERRUPTED", None,
                                  dict(prompt_tokens=0, completion_tokens=0, model_calls=0),
                                  request.transcript_ref or request.assignment_id)
            reply = runner.run(request, cancel)
            result = reconcile(request, RoleResult(**vars(reply)))
            if cancel.is_set() and result.outcome not in ("failed", "limit"):
                return replace(result, outcome="failed", reason="INTERRUPTED", final_text=None)
            if result.reason == "deadline":
                return replace(result, final_text=None)
            return result
        finally:
            cancel.set()
            if alarm:
                alarm.cancel()
                alarm.join()

    def _assign(self, request: RoleRequest, snapshot: dict | None = None, *,
                recovery: pipeline.Advance | None = None) -> RoleResult:
        self._active = cancel = _Cancellation()
        try:
            ws = self.ctx.workspace
            if not request.mandate_digest and not snapshot and ws:
                mandate = mandates.read_mandate(ws)
                request = replace(request, mandate_digest=mandate.digest if mandate else None)
            # Only the lead has a separate billed cap. Other roles draw on the study balance.
            if request.billed_tokens is None:
                request = replace(request, billed_tokens=request.limits.study_tokens)
            self.charges.listener = self.journal.listener
            ceiling = min(self.ctx.config.session.max_tokens,
                          self._spent() + request.limits.study_tokens)
            request = replace(self._remaining(request), journal=self.charges, study_ceiling=ceiling)
            runner, request = self.bind(request)
            return self._dispatch(runner, request, cancel, recovery)
        finally:
            cancel.set()
            self._active = None

    def _dispatch(self, runner: Runner, request: RoleRequest, cancel: Event,
                  recovery: pipeline.Advance | None) -> RoleResult:
        ws = self.ctx.workspace
        binding = request.binding
        self.journal.emit(
            "role_assignment", **binding, transcript_ref=request.transcript_ref,
            model_route=request.model_route, limits=asdict(request.limits),
            **({"runner": request.runner_info} if request.runner_info else {}),
            runtime_dir=str(request.runtime_dir),
            billed_tokens=request.billed_tokens, assigned_job=request.assigned_job,
            watch_event_id=request.watch_event["event_id"] if request.watch_event else None,
            assigned_recovery=request.assigned_recovery, stage=request.assigned_stage,
            watched_jobs=(pipeline.watch_jobs(self.ctx, digest=request.mandate_digest)
                          if request.stop_on_wait else ()),
            ledger_size=len(list(ws.ledger.events())) if ws else 0,
            spent_before=request.study_ceiling - request.limits.study_tokens,
            attachments=[a.sha256 for a in request.attachments])
        incident = (pipeline.reserve_operator(self.ctx, recovery, request.mandate_digest,
                                              assignment_id=request.assignment_id)
                    if recovery is not None else None)
        if recovery is not None and not incident:
            result = RoleResult("waiting_for_person", recovery.blocker, None,
                                dict(prompt_tokens=0, completion_tokens=0),
                                request.transcript_ref or request.assignment_id)
        else:
            if incident:
                request = replace(request, task=_operator_task(incident))
            with roles.tool_session(self.ctx, request, cancel) as request:
                result = self._run_role(runner, request, cancel)
            if not request.channel.settled:
                result = replace(result, outcome="failed", reason="tool_unsettled", final_text=None)
            if result.stop == StopReason.JOB_STOPPED and not self._job_stopped(request, result):
                result = replace(result, outcome="failed", reason="unverified_job_stop",
                                 final_text=None)
        if (result.binding is not None and result.binding != binding
                or not _matches_transcript(result.transcript_ref, request.transcript_ref,
                                           request.assignment_id)):
            result = replace(result, outcome="failed", reason="assignment_mismatch",
                             final_text=None, waiting_on=None, watch=None,
                             transcript_ref=request.transcript_ref or request.assignment_id)
        result = replace(result, binding=binding)
        ids = request.channel.provenance_ids if request.channel is not None else []
        self.journal.emit("role_result", assignment_id=request.assignment_id,
                          role=request.role, result=asdict(result), provenance_ids=ids,
                          **({"runner": request.runner_info} if request.runner_info else {}))
        return result

    def _job_stopped(self, request: RoleRequest, result: RoleResult) -> bool:
        """Only a confirmed stop during this request releases a decision turn."""
        store = pipeline.existing_jobstore(self.ctx.workspace)
        if not store:
            return False
        held = set()
        for event in reversed(self.journal.events()):
            if event["kind"] == "role_assignment":
                if result.waiting_on in event["watched_jobs"]:
                    held.add(result.waiting_on)
                break
            held.update(event.get("held_jobs", []))
        for job in store.list():
            if job.job_id not in held or job.meta.get("mandate") != request.mandate_digest:
                continue
            if pipeline.job_stopped(store, job.job_id):
                return True
        return False

    def _lead_limit(self, phase: str, response: RoleResult) -> None:
        self.journal.emit(ALLOWANCE_EVENT, phase=phase, stop_reason=response.stop,
                          n_turns=response.turns, tokens=response.tokens, billed=response.tokens,
                          new_tokens=response.usage.get("new_tokens", response.tokens),
                          said=(response.final_text or "").strip())

    def _finish_operator(self, key, stage, submission, digest, turns_left, response):
        claim_operator_turn(self.ctx.workspace, digest, submission,
                            through=self.operator_turns - turns_left + response.calls)
        self.journal.emit("phase", phase="operator_finished", stage=stage, submission=submission,
                          episode_id=key, n_turns=response.turns,
                          prompt_tokens=response.usage["prompt_tokens"],
                          completion_tokens=response.usage["completion_tokens"],
                          stop_reason=response.stop)

    def _recover(self, events: list[dict]) -> RoleResult | None:
        """Close the last assignment before choosing work from the current study."""
        # Validate each settlement before any checkpoint can reuse it. Only a
        # direct return from run() may omit the binding.
        pending = settled = None
        for event in events:
            if event["kind"] == "role_assignment":
                pending, settled = event, None
                binding = {key: event[key] for key in roles.BINDING_FIELDS}
            elif event["kind"] == "role_result":
                response = RoleResult(**event["result"])
                if (not pending or settled or event["assignment_id"] != pending["assignment_id"]
                        or event["role"] != pending["role"] or response.binding != binding
                        or not _matches_transcript(response.transcript_ref,
                                                   pending.get("transcript_ref"),
                                                   pending["assignment_id"])):
                    return replace(response, outcome="failed", reason="assignment_mismatch",
                                   error=None, final_text=None, waiting_on=None, watch=None)
                settled = event
        if not pending:
            return
        key = pending["assignment_id"]
        if settled:
            if response.reason == "tool_unsettled":
                return response
            tail = events[events.index(settled) + 1:]
            if (pending["role"] == "lead" and response.outcome == "limit"
                    and response.stop in BUDGET_STOPS
                    and not any(e["kind"] == ALLOWANCE_EVENT for e in tail)):
                self._lead_limit(pending["phase"], response)
            if pending["role"] == "operator" and not any(
                    e.get("phase") == "operator_finished" and e["episode_id"] == key
                    for e in events):
                self._finish_operator(key, pending["stage"], pending["assigned_recovery"],
                                      pending["mandate_digest"], pending["limits"]["model_calls"],
                                      response)
                return response
            return
        # A killed supervisor cannot run its exit stack. Remove only this
        # assignment's disposable files, even if the next runner has changed.
        if directory := pending.get("runtime_dir"):
            root = Path(directory)
            if root.name == f"myrmidon-{key}" and root.exists():
                shutil.rmtree(root)
        ws = self.ctx.workspace
        changes = list(ws.ledger.events())[pending["ledger_size"]:] if ws else []
        store = pipeline.existing_jobstore(ws) if ws else None
        replaced = [j.job_id for j in store.list() if pending["assigned_recovery"]
                    and j.meta.get("recovery_parent") == pending["assigned_recovery"]
                    and j.meta.get("mandate") == pending["mandate_digest"]] if store else []
        # Calls in a native transcript are already charged. Where committed actions are
        # the only evidence of a session, retain its reservation until usage is known.
        reserved = 0
        unmetered = self._spent() == pending.get("spent_before", 0)
        if unmetered and not changes and not replaced and pending["role"] == "operator":
            release_unused_operator(ws, pending["mandate_digest"],
                                    pending["assigned_recovery"], key)
        if unmetered and (changes or replaced):
            limits = pending["limits"]
            local = pending["billed_tokens"] if pending["role"] == "lead" else None
            reserved = min(limits["study_tokens"], local or limits["session_tokens"])
        ref = pending.get("transcript_ref")
        tail = events[events.index(pending) + 1:]
        usage = _relay_usage(self.charges.events()).get(key)
        if usage is None:
            if ref and Path(ref) != self.journal.path:
                tail = Journal(Path(ref)).events()
            usage = _interrupted_usage(tail)
        interrupted = RoleResult("failed", "INTERRUPTED", None, dict(usage), ref or key,
                                 binding=binding)
        self.journal.emit("role_result", assignment_id=key, role=pending["role"],
                          result=asdict(interrupted), reserved_tokens=reserved, jobs=replaced,
                          provenance_ids=[e.event_id for e in changes],
                          **({"runner": pending["runner"]} if "runner" in pending else {}))

    def _activity(self, events: list[dict]) -> list[dict]:
        ids = {ref for e in events if e["kind"] == "role_result" and e["role"] == "lead"
               for ref in e["provenance_ids"]}
        return [dict(tool=e.tool, args=e.params, outcome="ok" if e.ok else "failed",
                     files=[a.path for a in e.outputs if a.role in ("output", "figure", "data")])
                for e in self.ctx.workspace.ledger.events() if e.event_id in ids]

    def _spent(self) -> int:
        return tokens_used(self.charges.path.parent)

    def _operator_tokens(self, previous: set[str]) -> int:
        events = self.journal.events()
        charged = _relay_usage(self.charges.events())
        reported = {}
        for e in events:
            if e["kind"] == "role_result" and e["assignment_id"] in previous:
                result = RoleResult(**e["result"])
                reported[e["assignment_id"]] = (result.usage.get("new_tokens", result.tokens)
                                                + e.get("reserved_tokens", 0))
        return sum(charged[key]["new_tokens"] if key in charged else max(
            reported.get(key, 0), _tokens_once(Journal(self.journal.path.parent / f"{key}.jsonl")))
            for key in previous)

    def _allowance(self) -> tuple[int, str]:
        """(the tokens the study may still spend, what to say once none is left): the
        session's ``max_tokens`` less what every role's recorded sessions have spent."""
        limit = self.ctx.config.session.max_tokens
        used = self._spent()
        reason = (f"the study's token ceiling is reached ({used} of {limit} model tokens, "
                  "all roles and resumes): raise [session] max_tokens in the project config")
        command = _resume_command(self.ctx.workspace, self.ctx.backend)
        return max(0, limit - used), reason + (f", then `{command}`" if command else "")

    def _role_limit(self, role: Role, name: str, default: int) -> int:
        """A limit of one session as the role's settings state it, else ``default``. The
        settings can only lower it: a project's file never raises what the machine allows."""
        held = self.ctx.config.roles.get(role)
        return min(default, (held and getattr(held.limits, name)) or default)

    def _episode_budget(self, role: Role) -> int:
        """The tokens one episode of a role may take, each counted once: its settings'
        ``session_tokens``, else ``max_episode_tokens``. What its calls are billed
        is held to the session's ``max_episode_billed`` for the lead, and for every role to
        what the study may still spend (``_allowance``)."""
        return self._role_limit(role, "session_tokens",
                                self.ctx.config.session.max_episode_tokens)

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
        transcript = self.journal
        recorded = transcript.path.exists()
        if resume and not recorded:
            raise MyrmidonError(f"{transcript.path}: no lead session to resume")
        events = transcript.events()
        result.lead_events_before = len(events)
        recovered = self._recover(events)
        if recovered and _terminal(result, recovered):
            return self._closed(result)
        events = transcript.events()
        setup = next((e for e in reversed(events) if e["kind"] == "role_assignment"
                      and e["phase"] == "setup" and e["round"] == 0), None)
        if recorded and self.spec is not None:
            resume = self._spec_built()
        elif setup:
            record = next(e for e in events if e["kind"] == "role_result"
                          and e["assignment_id"] == setup["assignment_id"])
            if record["result"]["reason"] == "INTERRUPTED" or "reserved_tokens" in record:
                setup_ids = {ref for e in events if e["kind"] == "role_result"
                             and e["result"]["binding"]["phase"] == "setup"
                             for ref in e["provenance_ids"]}
                committed = {e.tool for e in self.ctx.workspace.ledger.events()
                             if e.ok and e.event_id in setup_ids}
                resume = {write_study_protocol.step.name, write_mandate.step.name} <= committed
            elif record["result"]["outcome"] == "failed" and resume:
                ws = self.ctx.workspace
                resume = (ws.root / PROTOCOL_FILE).is_file() and bool(mandates.read_mandate(ws))
            else:
                resume = resume or record["result"]["outcome"] == "completed"
        elif recorded and not resume:
            # Older studies recorded the lead's completed episodes without assignment ids.
            resume = any(e["kind"] == "episode_end" and e["stop_reason"] == StopReason.COMPLETED
                         for e in events)
        # the phase of the session the lead is in: the latest recorded, else the setup's,
        # which a transcript of one session throughout carries; ``wake``: the next request
        # starts a new session, as the first after a resume always does (the walk ran since
        # the session's last request)
        session = {"phase": next((e["phase"] for e in reversed(events)
                                  if e.get("kind") == SESSION_EVENT), "setup"),
                   "wake": recorded}
        instructions = role_instructions("lead")
        if self.start_lead:
            self.start_lead(instructions, fresh=False)
        execution_approval = None

        def capped() -> bool:
            """Whether the lead's last ``MAX_ALLOWANCE_STOPS`` requests each ended on what
            its episode allows, in this run and in those before it (``allowance_stops``):
            the study then waits for the researcher, told how each ended."""
            spent = allowance_stops(transcript.events())
            if len(spent) < MAX_ALLOWANCE_STOPS:
                return False
            reason = (f"the lead's last {len(spent)} requests each ended on what its episode "
                      "allows, each in a new session: " + "; ".join(
                          f"{e['stop_reason'].lower()} after {e['n_turns']} turns and "
                          + (f"{e['new_tokens']} tokens counted once, " if "new_tokens" in e
                             else "") + f"{e['tokens']} tokens summed over its calls"
                          for e in spent)
                      + f" (an episode allows {self.max_turns} turns, "
                      f"{self._episode_budget('lead')} tokens counted once and "
                      f"{self.ctx.config.session.max_episode_billed} summed over its calls: "
                      "[session] max_episode_tokens, max_episode_billed, or "
                      "[roles.lead.limits])")
            transcript.emit(ALLOWANCE_CAP_EVENT, stops=len(spent), blocker=reason)
            blocked(reason)
            return True

        def ask(prompt: str, *, phase: str, watch_event: dict | None = None,
                wake: bool = False, revision: bool = False, check: bool = False
                ) -> RoleResult | None:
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
            nonlocal instructions
            left, reached = self._allowance()
            if not left:
                blocked(reached, ceiling=True)
                return None
            if capped():
                return None
            position = ""
            if wake or session["wake"] or phase != session["phase"]:
                instructions = role_instructions("lead")
                if self.start_lead:
                    self.start_lead(instructions, fresh=True)
                recorded = transcript.events()
                transcript.emit(SESSION_EVENT, phase=phase)
                session["phase"] = phase
                previous = "" if check else previous_session(
                    recorded, phase, self._activity).lstrip("\n")
                position = (handoff(self.ctx, None if revision else last_review(recorded))
                            + (previous + "\n\n" if previous else ""))
            session["wake"] = False
            request = assignment(
                self.ctx, "lead", phase, instructions, prompt, model_calls=self.max_turns,
                round=int(revision), handoff=position,
                study_tokens=left, session_tokens=self._episode_budget("lead"),
                billed_tokens=self.ctx.config.session.max_episode_billed,
                watch_event=watch_event, stop_on_wait=check, mandate_digest=execution_approval)
            reply = self._assign(request)
            if reply.outcome != "limit" and _terminal(result, reply):
                if reply.outcome == "waiting_for_person":
                    blocked(reply.reason)
                return None
            if reply.stop == StopReason.TOKEN_CEILING:
                blocked(self._allowance()[1], ceiling=True)
            elif reply.outcome == "limit":
                # Committed work stays in the study. The next request starts a new session.
                self._lead_limit(phase, reply)
                session["wake"] = True
            return reply

        def answered(reply: RoleResult | None) -> bool:
            return (reply is not None and reply.outcome == "completed"
                    and reply.stop == StopReason.COMPLETED and self.ctx.workspace is not None)

        def asks(said: str = "") -> bool:
            """Whether the study waits on a question of the lead's to the researcher: one its
            drafted mandate states, or, where its session left no protocol and no mandate
            that states one, its closing words ``said``, which the draft then states. The
            stop is recorded as the phase ``question``; the question and its answer are the
            mandate's (``open_questions``)."""
            ws = self.ctx.workspace
            words = " ".join(said.split())[:ACCOUNT_CHARS]
            waiting = open_questions(mandates.read_mandate(ws))
            if not waiting and words and not (ws.root / PROTOCOL_FILE).is_file():
                held = mandates.read_mandate(ws)
                if question or held:
                    write_mandate(self.ctx, MandateStatement(
                        question=question or held.question, questions=[words], revise=True))
                    waiting = open_questions(mandates.read_mandate(ws))
            if waiting:
                result.status, result.blocker = "needs_researcher", " ".join(waiting)
                phase("question", questions=waiting)
            return bool(waiting)

        def answers() -> str:
            """The researcher's answers to the questions the setup stopped on, "" before any."""
            held = mandates.read_mandate(self.ctx.workspace)
            stopped = any(e.get("phase") == "question" for e in events)
            return (_ANSWERED.format(answers=held.reason) if stopped and held and held.reason
                    else "")

        def until_answered(request: Callable[[], str], part: str, revision: bool = False
                           ) -> bool:
            """Whether the lead completed ``request`` in ``part``: one that ends on what its
            episode allows is asked again in a new session (``ask`` stops the study at
            ``MAX_ALLOWANCE_STOPS`` in a row, or at its ceiling); the proposal and the report
            stay the lead's to write. A proposal's session that could make no call is what an
            interrupted one left: a new session would restore the calls that one spent."""
            while True:
                response = ask(request(), phase=part, revision=revision)
                if answered(response):
                    return part != "setup" or not asks(response.final_text or "")
                if (response is None or response.outcome != "limit" or result.status != "stopped"
                        or self.ctx.workspace is None
                        or part == "setup" and not response.calls):
                    return False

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

        def blocked(reason, *, ceiling=False):
            result.status, result.blocker = "needs_researcher", reason
            digest()
            if ceiling:
                reason = reason.partition(", then `")[0] + RECORDED_RESUME
            phase("needs_researcher", blocker=reason, live_job_ids=result.live_job_ids)
            return self._closed(result)

        last = next((e for e in reversed(events)
                     if e["kind"] in ("phase", ALLOWANCE_CAP_EVENT)), {})
        if last.get("kind") == ALLOWANCE_CAP_EVENT and last.get("blocker"):
            return blocked(last["blocker"])
        if last.get("phase") == "question":
            if reply:
                raise MyrmidonError("a reply answers a review; the study waits on a question "
                                    "of its setup, answered in its mandate")
            if asks():
                return self._closed(result)
            question = question or mandates.read_mandate(self.ctx.workspace).question
            # the setup the question stopped goes on with its answer
            resume = mandates.holding(self.ctx.workspace) is not None
        elif (self.spec is None and setup and events[-1] is record
              and record["result"]["outcome"] == "completed"
              and asks(record["result"]["final_text"] or "")):
            return self._closed(result)  # the process ended before the stop was recorded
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
            if not until_answered(lambda: situation(self.ctx, PURPOSES["setup"])
                                  + _setup(question) + answers(), "setup"):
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
                                             "reply_pending", "review_stop", REVIEW_EVENT)), {})
            if marker.get("kind") == "reply_pending":
                if reply and reply != marker["said"]:
                    raise MyrmidonError("a different reply is already pending")
                self._replied(transcript, marker)
                result.reply_recorded = True
                reply = ""
                revising.add(current["checkpoint"])
            if marker.get("kind") == "review_revision":
                revising.add(current["checkpoint"])
            if (marker.get("kind") == "review_stop" and marker["digest"] == current["digest"]
                    and not (current is proposal and self._waived(proposal))):
                stops[current["checkpoint"]] = marker
        if reply and list(stops) != ["post_analysis"]:
            raise MyrmidonError("a reply answers the review of the report that stopped the "
                                "study as it stands, and no such review stands")
        if reply:  # the stop's one revision, carried on below as an interrupted one is
            pending = dict(checkpoint="post_analysis", said=reply,
                           reason=stops.pop("post_analysis")["reason"],
                           ledger_size=len(list(self.ctx.workspace.ledger.events())))
            transcript.emit("reply_pending", **pending)
            self._replied(transcript, pending)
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
                and not self._reviewed("pre_spend", question, lambda issues: until_answered(
                    lambda: situation(self.ctx, PURPOSES["revise"])
                    + (result.guide if result.guided else _setup(question)) + answers()
                    + "\n" + issues,
                    "setup", revision=True), result, transcript)):
            return self._closed(result)
        proposal = snapshot("pre_spend")
        if not proposal["approval"]:
            result.status, result.awaits_approval = "needs_researcher", True
            result.blocker = proposal["approval_blocker"]
            transcript.emit("approval_wait", review_digest=proposal["digest"],
                            mandate_digest=proposal["evidence"]["mandate_digest"])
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
            return _last_request(said, self._activity(events[start + 1:closed]))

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
            response = ask(prompt, phase="running", watch_event=record, wake=True)
            added = transcript.events()[before:]
            decision = next((entry["watch_decision"] for entry in added
                             if entry.get("watch_event_id") == event_id
                             and entry.get("watch_decision")), None)
            if decision is None and response and response.outcome == "completed":
                decision = watch_reply(response.final_text or "", [
                    e["observation_id"] for e in added if e.get("observation_id")])
            current = store.pending_watch(job_id)
            if decision is None and current and current["event_id"] == event_id:
                stop = response.stop if response else None
                if stop in (None, StopReason.MODEL_ERROR, StopReason.INTERRUPTED):
                    return False  # the event stays pending for the next resume
                decision = {"action": "wait", "observations": [
                    entry["observation_id"] for entry in added
                    if entry.get("watch_event_id") == event_id and entry.get("observation_id")],
                    "reason": f"The lead's episode ended ({stop}) without a reply."}
            if decision is not None:
                open_jobstore(ws).ack_watch(job_id, event_id, decision=decision)
            result.watch = None
            return True

        def execute():
            nonlocal execution_approval
            session["wake"] = True
            execution_approval = proposal["approval"]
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
                        blocked(self._allowance()[1], ceiling=True)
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
                    before = len(list(self.ctx.workspace.ledger.events()))
                    response = ask(prompt, phase="running", wake=True, check=True)
                    if response is None:
                        return False  # stopped before the request: the ceiling, or the cap
                    stop = response.stop
                    if stop == StopReason.TOKEN_CEILING:
                        return False
                    if stop == StopReason.JOB_STOPPED:
                        transcript.emit("decision_uncounted", stage=work.stage, stop_reason=stop)
                        continue
                    if not answered(response) and stop not in (*BUDGET_STOPS, StopReason.WAITING):
                        blocked(result.blocker or work.blocker)
                        return False
                    said = (response.final_text or "").strip()[:SAID_CHARS]
                    transcript.emit("decision_said", stage=work.stage, said=said)
                    moved = acted(work.stage, list(self.ctx.workspace.ledger.events())[before:])
                    # a job of the study still running, whatever started it: the walk waits
                    # until each has ended before it asks again
                    live = list(pipeline.live_jobs(self.ctx.workspace))
                    waits = stop == StopReason.WAITING or bool(live) and not moved
                    if stop in BUDGET_STOPS or waits:
                        transcript.emit("decision_uncounted", stage=work.stage,
                                        stop_reason=stop)
                    if waits or live:
                        held = [response.waiting_on] if stop == StopReason.WAITING else []
                        pending = response.watch if held else None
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
                    blocked(reached, ceiling=True)
                    return False
                approval = proposal["approval"]
                submission = work.submission
                turns_left = self.operator_turns - (work.operator_turns or 0)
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
                used = self._operator_tokens(previous)
                token_budget = min(left, min(self._episode_budget("operator"),
                                             OPERATOR_TOKEN_LIMIT) - used)
                if turns_left <= 0 or token_budget <= 0:
                    limit = "turn" if turns_left <= 0 else "token"
                    blocked(f"The operator's {limit} allowance for {work.stage} is exhausted.")
                    return False
                request = assignment(
                    self.ctx, "operator", "running", role_instructions("operator"), "",
                    session_tokens=token_budget, study_tokens=left, model_calls=turns_left,
                    stage=work.stage, submission=submission, mandate_digest=approval)
                request = replace(request, assignment_id=f"operator-{request.assignment_id}")
                phase("operator", stage=work.stage, episode_id=request.assignment_id,
                      submission=submission, mandate_digest=approval)
                response = self._assign(request, recovery=work)
                self._finish_operator(request.assignment_id, work.stage, submission, approval,
                                      turns_left, response)
                if _terminal(result, response):
                    if result.status == "needs_researcher":
                        blocked(result.blocker)
                    return False
                if not any(j.meta.get("recovery_parent") == submission
                           and j.meta.get("mandate") == approval and not j.meta.get("rejected")
                           for j in open_jobstore(self.ctx.workspace).list()):
                    detail = response.error or response.final_text or response.reason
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
                  result: WorkflowResult, transcript: Journal) -> bool:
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
        history = transcript.events()
        boundary = next((i for i in reversed(range(len(history)))
                         if history[i]["kind"] in markers
                         and history[i].get("checkpoint") == checkpoint), -1)
        previous = history[boundary] if boundary >= 0 else {}
        # A result can reach disk just before the transition that consumes it.
        tail = history[boundary + 1:]
        pending = next((e for e in reversed(tail) if e["kind"] == "role_assignment"
                        and e["checkpoint"] == checkpoint), {})
        settled = next((RoleResult(**e["result"]) for e in tail
                        if e["kind"] == "role_result"
                        and e["assignment_id"] == pending.get("assignment_id")), None)
        snapshot = review_snapshot(self.ctx, checkpoint)
        start = int(previous.get("kind") in ("revision_complete", "review_retry"))
        if settled and settled.outcome == "completed" and pending["role"] == "critic":
            # A settled review of superseded evidence still consumed its round.
            start = pending["round"] + int(pending["review_digest"] != snapshot["digest"])
        issues = []
        # what the researcher replied to the review this revision answers, if they did
        replied = (_REPLIED.format(reply=previous["said"])
                   if previous.get("said") else "")
        if previous.get("kind") == "review_revision":  # the lead's revision, interrupted
            issue_list = "\n".join(f"- {issue}" for issue in previous.get("issues", []))
            finished = (settled and settled.outcome == "completed" and pending["role"] == "lead"
                        and pending["round"] == MAX_REVISIONS)
            if not finished and not revise(_REVISE.format(issues=issue_list) + replied):
                return False
            transcript.emit("revision_complete", checkpoint=checkpoint,
                            digest=review_snapshot(self.ctx, checkpoint)["digest"],
                            said=previous.get("said", ""))
            start = MAX_REVISIONS
        for revision in range(start, MAX_REVISIONS + 1):
            snapshot = review_snapshot(self.ctx, checkpoint)
            result.guided, result.guide = snapshot["guided"], workflow_guide(snapshot)
            if not snapshot["guided"]:
                if checkpoint != "pre_spend":
                    break
                issues = [_NO_DESIGN]
            else:
                recovered = (settled and settled.outcome == "completed"
                             and pending["role"] == "critic" and pending["round"] == revision
                             and pending["review_digest"] == snapshot["digest"])
                if recovered:
                    verdict = review_verdict(snapshot, settled, len(pending["attachments"]))
                else:
                    left, reached = self._allowance()
                    if not left:
                        result.status, result.blocker = "needs_researcher", reached
                        return False
                    request = review_request(
                        self.ctx, snapshot, images=self.images, round=revision,
                        session_tokens=self._episode_budget("critic"), study_tokens=left,
                        model_calls=self._role_limit("critic", "model_calls",
                                                     CRITIC_MODEL_CALLS),
                        prompt=QUESTION_HEAD + question if question else "", replied=replied,
                        digest=self._digest() if checkpoint == "post_analysis" else None)
                    response = self._assign(request, snapshot)
                    # An endpoint error still gets the native unread-verdict retry.
                    if response.reason != StopReason.MODEL_ERROR and _terminal(result, response):
                        return False
                    verdict = review_verdict(snapshot, response, len(request.attachments))
                result.critic_verdicts.append(verdict)
                if not recovered or not any(e["kind"] == "review_episode" for e in tail):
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
                logged = (list(self.ctx.workspace.ledger.events())[pending["ledger_size"]:]
                          if recovered and checkpoint == "pre_spend" else [])
                if checkpoint == "pre_spend" and not any(
                        e.tool == mandates.REVIEW_EVENT and e.params.get("digest") == verdict.digest
                        for e in logged):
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

    def _replied(self, transcript: Journal, pending: dict) -> None:
        """The researcher's reply to the review of the report that stopped the study
        is recorded on the ledger as their decision, in their words, and in the
        lead's transcript as the one revision that review is owed, which states the
        review's reason and the reply. The words are given no meaning here: the lead reads
        them in its revision and the referee in the review after it."""
        from myrmidon.core.evidence import DecisionRequest, study_decisions

        reply = pending["said"]
        request = DecisionRequest(
            category="analysis", subject="review of the report",
            choice="replied to the review that stopped the study", by="researcher", said=reply,
            basis="The review of the report stopped the study and the researcher answered it.")
        later = list(self.ctx.workspace.ledger.events())[pending["ledger_size"]:]
        decision = next((key for key, d in study_decisions(later)
                         if d.by == request.by and d.said == reply and d.choice == request.choice
                         and d.subject == request.subject and d.category == request.category), None)
        if not decision:
            decision = record_decision(self.ctx, request).provenance_id
        transcript.emit("review_revision", checkpoint="post_analysis",
                        digest=review_snapshot(self.ctx, "post_analysis")["digest"],
                        issues=[pending["reason"]], said=reply, decision=decision)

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
        return [event for e in self.journal.events() if e["kind"] == "role_result"
                and e["role"] == "operator" for event in e.get("provenance_ids", [])]

    def _digest(self):
        return execution_digest(self.ctx, self._operator_events())

    def _closed(self, result: WorkflowResult) -> WorkflowResult:
        if self.ctx.workspace is not None:
            result.workspace = str(self.ctx.workspace.root)
            if result.status == "completed":
                result.execution_digest = self._digest()
            # A verdict or a limit can end the workflow after its last tool call.
            from myrmidon.engines.facts import engine_environment
            from myrmidon.orchestration.study import write_status

            try:
                result.attention = study_attention(self.ctx.workspace, journal=self.journal.path,
                                                   ctx=self.ctx)
                for item in result.attention:
                    if (result.blocker and item.kind == "sealed" and not item.limits_evidence
                            and item.source != INBOX_FILENAME):
                        result.blocker = item.subject
                environment = engine_environment(self.ctx.engines)
                write_status(self.ctx.workspace, compute=self.ctx.config.compute,
                             attention=result.attention, environment=environment.value,
                             environment_findings=environment.findings("engine environment"))
            except Exception as exc:
                result.status_error = str(exc)
        return result
