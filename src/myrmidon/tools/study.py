"""The study tools: create and open a study and say where it stands, list the lab's
studies and what waits on a person, record a scientific decision, write the study's report,
and report on the harness itself. Each tool is its schema and one call into the step that
does the work (orchestration/study.py, orchestration/lab.py, orchestration/report.py,
core/studies.py)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from myrmidon.core.evidence import DecisionRequest
from myrmidon.core.observation import Observation
from myrmidon.core.studies import record_decision
from myrmidon.core.tool import ToolContext, tool
from myrmidon.orchestration.lab import (
    LabRequest,
    LedgerQueryRequest,
    StudyStatusRequest,
    list_attention,
    list_studies,
    query_ledger,
    show_study,
)
from myrmidon.orchestration.report import ClaimVerdict, StudyReportRequest, write_study_report
from myrmidon.orchestration.study import (
    DoctorRequest,
    SessionSummaryRequest,
    StudyCreateRequest,
    StudyOpenRequest,
    check_doctor,
    create_study,
    open_study,
    summarize_session,
)


class WorkspaceCreateParams(StudyCreateRequest):
    description: str = Field(
        description="the question this study answers, in the user's own words — not a "
        "label. It is what `report` and a later session are shown, and a study whose "
        "question is recorded can be told apart from one that merely has files in it")


@tool(
    create_study,
    session_opener=True,
    description="Start a study for one question: its directory and ledger, made active."
    " Not needed when one is active (study_open with no path shows it). A relative "
    "path resolves in the study, then in the project directory: the researcher's files are "
    "read in place (project_files lists them): nothing needs copying.",
    tags={"workspace"},
)
def study_create(ctx: ToolContext, params: WorkspaceCreateParams) -> Observation:
    return create_study(ctx, params)


class WorkspaceOpenParams(StudyOpenRequest):
    pass


@tool(
    open_study,
    session_opener=True,
    description="Open an existing study and make it active — or, with no path, report "
    "the active one: its question, stages, artifact and event counts, pending jobs.",
    tags={"workspace"},
)
def study_open(ctx: ToolContext, params: WorkspaceOpenParams) -> Observation:
    obs = open_study(ctx, params)
    if obs.error is not None and obs.error.code == "STUDY_NOT_OPENED":
        obs.error.hint = "study_list names every study of this project by its path"
        obs.next_call = [{"study_list": {}}]
    return obs


# --- the lab: every study, what waits on a person, one study's board --------------------


class StudyListParams(LabRequest):
    pass


@tool(
    list_studies,
    description="Every study of this project under the studies root, those waiting on the "
    "researcher first: its path, question, state, live jobs, stages collected, deliverables "
    "measured and owed, and what it waits on. Read from the records, jobs as last recorded; "
    "no study need be open, and none is opened.",
    tags={"workspace"},
)
def study_list(ctx: ToolContext, params: StudyListParams) -> Observation:
    return list_studies(ctx, params)


@tool(
    list_attention,
    description="What waits on the researcher across this project's studies: a mandate to "
    "approve or an inbox question; each with its record and the "
    "command the person answers it with. An empty list is an answer.",
    tags={"workspace"},
)
def study_attention(ctx: ToolContext, params: StudyListParams) -> Observation:
    return list_attention(ctx, params)


class StudyStatusParams(StudyStatusRequest):
    pass


@tool(
    show_study,
    description="One study's board: what ran, what was measured with its unit, window and "
    "source, what remains open, who acts next; the stages, deliverables, report standing "
    "and spend. A path reads that study without making it active.",
    tags={"workspace"},
)
def study_status(ctx: ToolContext, params: StudyStatusParams) -> Observation:
    return show_study(ctx, params)


class StudyLedgerParams(LedgerQueryRequest):
    pass


@tool(
    query_ledger,
    description="What the ledger records, bounded, one kind at a time: findings (open or "
    "resolved, stage, message), review (the pre-run review's points and what the researcher "
    "accepted, and why), runs (job state, simulated or real data, core-hours), decisions, "
    "digest (one section of the execution digest whole).",
    tags={"workspace"},
)
def study_ledger(ctx: ToolContext, params: StudyLedgerParams) -> Observation:
    return query_ledger(ctx, params)


# --- a decision: why, on the ledger where a wake, a mandate and the report read it -----


class DecisionRecordParams(DecisionRequest):
    by: Literal["researcher", "model", "default"] = Field(
        default="model", description="researcher (with their words in said), model, or "
        "default (a named default taken as it stands)")


@tool(
    record_decision,
    description="Record a scientific decision of the study, or a cause ruled out, on its "
    "ledger: its category, subject and choice, who made it and the basis it rests on. A "
    "wake, the mandate's approval and the report read it back.",
    tags={"decision"},
)
def decision_record(ctx: ToolContext, params: DecisionRecordParams) -> Observation:
    from myrmidon.knowledge.methods import knowledge_resolver

    return record_decision(ctx, params, knowledge_exists=knowledge_resolver(ctx.protocols))


# --- the report: the product of a study -----------------------------------------------


class StudyReportParams(StudyReportRequest):
    narrative: dict[str, str] = Field(
        default_factory=dict,
        description="your prose for each section, keyed results (what the deliverables' "
        "numbers mean physically), stages (what the stage checks say), question, answer, "
        "figures, methods, decisions, deviations, record — placed after what the harness "
        "writes there (prose under another name is a section of its own after them). A "
        "value of your own that no section states is not in the study.",
    )
    claims: list[ClaimVerdict] = Field(
        default_factory=list,
        description="your statement of each conclusion the study question asks for and "
        "its status, citing the protocol deliverables or recorded measurements it rests "
        "on. 'supported' or 'refuted' needs every cited deliverable measured over the "
        "run that stands and over a stage that left no unaccepted finding. The report "
        "states each claim's measurements beside the approved criteria that govern it "
        "(skill_lookup(topic=\"study-review\") on reading one against the other).",
    )


@tool(
    write_study_report,
    description="Write the study's report from its trace, with its data as report.json: "
                "question, results (each deliverable, or with no mandate each measurement), "
                "stages and their checks, system and methods, decisions, deviations, record. "
                "The harness writes every value; you add prose per section.",
    tags={"report"},
)
def study_report(ctx: ToolContext, params: StudyReportParams) -> Observation:
    obs = write_study_report(ctx, params)
    if obs.ok:  # how the model reads what was written
        report, data = obs.path, obs.data_path
        obs.summary += f"; file_read path={report} reads it, path={data} its data"
        obs.next_call = [{"file_read": {"path": report}}, {"file_read": {"path": data}}]
    return obs


class SessionSummaryParams(SessionSummaryRequest):
    pass


@tool(
    summarize_session,
    description="What went through the harness in a time window: tool calls and failures, "
                "refusals, jobs with core-hours booked and consumed, artifacts, scripts run. "
                "Counted from the ledger and job store; work outside the tools is absent.",
    tags={"workspace", "diagnostics"},
)
def session_summary(ctx: ToolContext, params: SessionSummaryParams) -> Observation:
    return summarize_session(ctx, params)


class EmptyParams(DoctorRequest):
    pass


@tool(
    check_doctor,
    description="Report what simulation engines myrmidon finds on this machine, their "
    "versions, executable and data locations, what is unavailable and how to fix it, "
    "and the active execution backend.",
    tags={"diagnostics"},
)
def doctor(ctx: ToolContext, params: EmptyParams) -> Observation:
    obs = check_doctor(ctx, params)
    if obs.ok and obs.workspace_strays:
        obs.summary += "; study_list names the studies themselves"
    return obs
