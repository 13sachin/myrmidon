"""The study tools: create and open a study and say where it stands, record a scientific
decision, write the study's report, and report on the harness itself.

Study tools: create a study, open one, and say where it stands.

The study's decisions and its report: why each choice was made, and the product of a study.

Tools that report on the harness itself: the session summary and the engines this
machine has.
"""

from __future__ import annotations

from datetime import UTC
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.evidence import Basis, DecisionCategory, StudyDecision, unresolved
from myrmidon.core.observation import Observation, failed
from myrmidon.core.studies import (
    SCRATCH_DIRNAME,
    active_workspace,
    free_name,
    mark_active,
    other_project,
    project_dir,
    project_studies,
    resolve_study_path,
    studies_dir,
    study_dir,
    study_lines,
    workspace_strays,
)
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import META_FILENAME, Workspace
from myrmidon.engines.facts import engine_environment
from myrmidon.errors import WorkspaceError
from myrmidon.execution.collect import pending_lines
from myrmidon.execution.jobs import existing_jobstore
from myrmidon.orchestration.ledger_view import LedgerView


def _stage_names(ws) -> list[str]:
    """The stage directories, with the ones that hold nothing marked.

    A call the gate refused and a job that crashed both leave a numbered directory
    behind, and a later session cannot tell those from a stage that produced the file
    it is looking for. They are not removed: their paths are in the ledger, and `report`
    reads them.
    """
    out = []
    for name in ws.stages():
        empty = not any((ws.root / name).iterdir())
        out.append(f"{name} (empty)" if empty else name)
    return out


def _since(events: list) -> str:
    """", last call 3 days ago" — how long this workspace has been quiet, or "" when the
    ledger says nothing useful."""
    from datetime import datetime

    if not events:
        return ""
    last = getattr(events[-1], "timestamp", None)
    if isinstance(last, str):  # a ledger read back from JSON
        try:
            last = datetime.fromisoformat(last)
        except ValueError:
            return ""
    if not isinstance(last, datetime):
        return ""
    if last.tzinfo is None:
        last = last.replace(tzinfo=UTC)
    seconds = (datetime.now(UTC) - last).total_seconds()
    if seconds < 90:
        return ", last call just now"
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            n = int(seconds // size)
            return f", last call {n} {unit}{'s' if n > 1 else ''} ago"
    return ""


def _ws_observation(ctx: ToolContext, summary: str) -> Observation:
    ws = ctx.workspace
    events = list(ws.ledger.events())
    # what this study was asking. A session that comes back to a directory of files has
    # to reconstruct the question from them; the study recorded it at the start.
    try:
        question = str(ws.meta.get("description", "")).strip()
    except (OSError, ValueError):
        question = ""
    if question and not summary.startswith("Study created"):
        summary += '\n  question: "' + question + '"'
    pending: list[str] = []
    jobs: list[str] = []
    ended: list[str] = []
    store = existing_jobstore(ws)
    if store is not None:
        jobs = pending_lines(ctx)  # polls the backend, so the states below are current
        records = store.list()
        pending = [r.job_id for r in records if not r.state.terminal]
        ended = [r.job_id for r in records
                 if r.state.terminal and not r.meta.get("collected")]
        done = len(records) - len(pending) - len(ended)
    if ended:
        summary += f" — {len(ended)} job(s) ended and are not collected yet"
    elif pending:
        summary += f" — {len(pending)} job(s) still running"
    elif store is not None and done:
        # A study whose jobs have all finished and been collected is not the thing to
        # continue by default; the pointer outlives the work, so the summary says so.
        summary += (f" — nothing running, {done} job(s) done and collected"
                    f"{_since(events)}. Continue here, or study_create a new study?")
    n_artifacts = len({a.sha256 for ev in events for a in ev.outputs})
    environment = engine_environment(ctx.engines)
    return Observation(
        ok=True,
        summary=summary,
        workspace=str(ws.root),
        engine_environment=environment.value,
        findings=environment.findings("engine environment"),
        stages=_stage_names(ws),
        n_artifacts=n_artifacts,
        n_events=len(events),
        jobs=jobs,
    )


class WorkspaceCreateParams(BaseModel):
    name: str = Field(description="short study name (becomes the directory name)")
    description: str = Field(
        description="the question this study answers, in the user's own words — not a "
        "label. It is what `report` and a later session are shown, and a study whose "
        "question is recorded can be told apart from one that merely has files in it")


@tool(
    "study_create",
    counts_as_work=False,
    session_opener=True,
    description="Start a study for one question: its directory and ledger, made active."
    " Not needed when one is active (study_open with no path shows it). A relative "
    "path resolves in the study, then in the project directory: the researcher's files are "
    "read in place (project_files lists them): nothing needs copying.",
    tags={"workspace"},
    needs_workspace=False,
)
def study_create(ctx: ToolContext, params: WorkspaceCreateParams) -> Observation:
    root = study_dir(ctx, params.name)
    if (root / META_FILENAME).is_file():
        return _name_is_taken(ctx, root, params.name)
    previous = ctx.workspace
    ws = Workspace.create(root, params.name, params.description, origin=project_dir())
    ctx.workspace = ws
    mark_active(ctx, ws)
    obs = _ws_observation(ctx, f"Study created and active: {ws.root}" + _left_behind(previous))
    obs.project_files = project_files(ctx)
    if obs.project_files:
        obs.summary += ("\n  the project's files, read in place by these paths (nothing needs "
                        "copying):\n  " + "\n  ".join(f"{f['path']} ({f['kind']})"
                                                         for f in obs.project_files))
    return obs


#: how many of the project's files a new study lists
PROJECT_FILES_SHOWN = 40


def project_files(ctx: ToolContext) -> list[dict]:
    """The project directory's files a session may read, two levels deep, each
    ``{path, kind}``: the relative path that reaches it from the study and the kind a tool
    reads it as (``file`` when no engine reads it by its suffix)."""
    from myrmidon.core.access import SessionPolicy, authorize
    from myrmidon.engines.registry import kind_of_input
    from myrmidon.errors import MyrmidonError

    ws = ctx.workspace
    if not ws.origin:
        return []
    project, policy = Path(ws.origin), SessionPolicy.of(ctx)
    out: list[dict] = []
    for path in sorted([*project.glob("*"), *project.glob("*/*")]):
        if len(out) >= PROJECT_FILES_SHOWN:
            break
        if not path.is_file() or path.resolve().is_relative_to(ws.root.parent):
            continue
        try:
            authorize(policy, path, "read")
        except MyrmidonError:
            continue
        out.append({"path": str(path.relative_to(project)),
                    "kind": kind_of_input(path) or "file"})
    return out


def _left_behind(previous: Workspace | None) -> str:
    """What the study that was active holds, said when a new one replaces it. A study
    created while the one holding the inputs is active makes every later relative path
    resolve in the empty new one, so the caller is told where the files stayed."""
    if previous is None:
        return ""
    held = []
    for entry in sorted(previous.root.iterdir()):
        if entry.is_dir() and not entry.name.startswith("."):
            files = sorted(f.name for f in entry.iterdir() if not f.name.startswith("."))
            if files:
                more = f", +{len(files) - 4} more" if len(files) > 4 else ""
                held.append(f"{entry.name}/ ({', '.join(files[:4])}{more})")
    if not held:
        return ""
    return (f". The previously active study {previous.root} is unchanged and holds "
            f"{'; '.join(held)} — none of it is in this new study, and relative paths now "
            f"resolve here. To work on those files, study_open {previous.root}")


def _name_is_taken(ctx: ToolContext, root: Path, name: str) -> Observation:
    """The answer when the study name is already a directory under studies_root.

    For another project's study a bare path is an invitation: a model told to "pass a
    path" and handed one with its own task's name on it opens it and makes it this
    project's active study. So the free name comes first, and whose study it is comes
    before where it is.
    """
    try:
        origin = Workspace.open(root).origin
    except WorkspaceError:
        origin = ""
    free = free_name(studies_dir(ctx), name)
    theirs = other_project(origin)
    if theirs:
        whose = (f"It belongs to another project ({theirs}), not this one; open it only "
                 f"if you meant that project's study ({root}).")
    elif origin:
        whose = (f"It is this project's own earlier study ({root}) — study_open that "
                 f"path to continue it.")
    else:
        whose = (f"Nothing records which project made it ({root}), so it may be another "
                 f"project's; open it only if you recognise it.")
    return failed("STUDY_NAME_TAKEN", f"the name '{name}' is taken under {studies_dir(ctx)}",
                  f"name='{free}' for a new study here",
                  summary=f"the name '{name}' is taken under {studies_dir(ctx)}. For a new "
                  f"study here, study_create name='{free}'. {whose}")


class WorkspaceOpenParams(BaseModel):
    path: str = Field(default="", description="an existing study: its path, or its name "
                      "under the studies root; empty: re-read the active one (its stages, "
                      "artifact and event counts, pending jobs)")


@tool(
    "study_open",
    counts_as_work=False,
    session_opener=True,
    description="Open an existing study and make it active — or, with no path, report "
    "the active one: its question, stages, artifact and event counts, pending jobs.",
    tags={"workspace"},
    needs_workspace=False,
)
def study_open(ctx: ToolContext, params: WorkspaceOpenParams) -> Observation:
    if not params.path:
        if ctx.workspace is None:
            # A server process starts with no workspace — the MCP server builds its
            # context before anyone has said which study this is — but the workspace the
            # last session worked in is named on disk. Without this, the second session
            # of every study would begin by being told there is nothing.
            active, note = active_workspace(studies_dir(ctx), Path.cwd())
            if active is None:
                obs = _no_study(ctx)
                if note:
                    obs.summary = f"{note}. {obs.summary}"
                return obs
            ctx.workspace = active
            return _positioned(_with_studies(ctx, _ws_observation(
                ctx, f"Active study: {ctx.workspace.root}{_whose(ctx.workspace)}")))
        return _positioned(_with_studies(ctx, _ws_observation(ctx, "Study status")))
    ws = Workspace.open(resolve_study_path(studies_dir(ctx), params.path))
    ctx.workspace = ws
    mark_active(ctx, ws)
    return _positioned(_ws_observation(ctx, f"Study active: {ws.root}{_whose(ws)}"))


def _positioned(obs: Observation) -> Observation:
    """The observation asking for the study's whole position: opening a study is the one
    call that reads where it stands; every other result states what it changed."""
    obs.include_position = True
    return obs


def _with_studies(ctx: ToolContext, obs: Observation) -> Observation:
    """The observation with what this project's other studies asked and wrote, each output by
    the ``<study>/<path>`` this study reads it by."""
    ws = ctx.workspace
    studies = project_studies(ws.root.parent, ws.origin, exclude=ws.root.name)
    obs.studies = studies
    lines = study_lines(studies)
    if lines:
        obs.summary += ("\n  this project's other studies, each output named as this study "
                        "reads it:\n  " + "\n  ".join(lines))
    return obs


def _no_study(ctx: ToolContext) -> Observation:
    """No study is open: what this project already has, and that a new one reads the
    project's files. A bare "no active study: pass a path" leaves a model believing the
    researcher's files live in some workspace only the researcher can name; it stops, or
    guesses paths."""
    project = project_dir()
    earlier = project_studies(studies_dir(ctx), str(project))
    summary = (f"No study is open. A new one reads this project's files: a relative path "
               f"resolves in the study, then in the project directory {project}, then as "
               "<study>/<path> in this project's other studies. study_create starts one for "
               "this question.")
    if earlier:
        summary += (" This project's earlier studies, under " + str(studies_dir(ctx))
                    + " (study_open with a name continues one):\n  "
                    + "\n  ".join(study_lines(earlier)))
    # a look at where the session is, never a failure
    environment = engine_environment(ctx.engines)
    return Observation(ok=True, kind="observe", summary=summary, studies=earlier,
                       engine_environment=environment.value,
                       findings=environment.findings("engine environment"))


def _whose(ws: Workspace) -> str:
    """" (created from ..., which is not this project)" — or "" when it is this
    project's, or carries no origin. Opening a study by path says where it came from, so
    a session cannot work in another project's study without being told."""
    theirs = other_project(ws.origin)
    return f" (created from {theirs}, which is not this project)" if theirs else ""


# --- a decision: why, on the ledger where a wake, a mandate and the report read it -----


class DecisionRecordParams(BaseModel):
    category: DecisionCategory = Field(
        description="modeling (the chemical and structural model, the QM/MM partition), "
        "method (force field, charge model, QM functional, cutoff, coupling, timestep), "
        "protocol (stages, ensembles, lengths, restraints), analysis (discard window, "
        "alignment, atom subset, comparisons), diagnosis (a failure's cause, or one ruled out)")
    subject: str = Field(description="what it is about: a residue, a molecule, a parameter, "
                         "a stage, a window")
    choice: str = Field(description="what was chosen, or ruled out; numbers stay in the "
                        "ledger")
    by: Literal["researcher", "model", "default"] = Field(
        default="model", description="researcher (with their words in said), model, or "
        "default (a named default taken as it stands)")
    said: str = Field(default="", description="the researcher's words, verbatim")
    basis: Basis

    @model_validator(mode="after")
    def _a_decision(self) -> DecisionRecordParams:
        StudyDecision.model_validate(self.model_dump())  # its rules: a researcher's words
        return self


@tool(
    "decision_record",
    description="Record a scientific decision of the study, or a cause ruled out, on its "
    "ledger: its category, subject and choice, who made it and the basis it rests on. A "
    "wake, the mandate's approval and the report read it back.",
    tags={"decision"},
)
def decision_record(ctx: ToolContext, params: DecisionRecordParams) -> Observation:
    from myrmidon.knowledge.methods import knowledge_resolver

    precheck(ctx, unresolved(params.basis, ctx.workspace,
                             knowledge_exists=knowledge_resolver(ctx.protocols)))
    decision = StudyDecision.model_validate(params.model_dump())
    return Observation(ok=True, summary=f"{decision.category} decision on "
                       f"{decision.subject} recorded", result=decision)


# --- the report: the product of a study -----------------------------------------------


class StudyReportParams(BaseModel):
    narrative: dict[str, str] = Field(
        default_factory=dict,
        description="your prose for each section, keyed results (what the deliverables' "
        "numbers mean physically), stages (what the stage checks say), methods, decisions, "
        "deviations, question, record — placed after what the harness writes there (prose "
        "under another name is a section of its own after them). A value of your own that "
        "no section states is not in the study.",
    )
    output: str = Field(default="report.md",
                        description="a file name in the study's directory")
    max_rows: int = Field(default=40, ge=1, description="table rows per section of a fit's tables")


def study_report_gate(ctx: ToolContext, params: StudyReportParams):
    from pathlib import PurePosixPath

    checked = ["inside_the_study"]
    if PurePosixPath(params.output).name != params.output or not params.output.endswith(".md"):
        return [Precondition(
            id="REPORT_OUTPUT_NOT_IN_STUDY",
            message=f"{params.output!r}: the report is a .md file in the study's own directory",
            suggestion="give a file name such as report.md")], checked
    return [], checked


@tool(
    "study_report",
    description="Write the study's report from its trace, with its data as report.json: "
                "question, results (each deliverable, or with no mandate each measurement), "
                "stages and their checks, system and methods, decisions, deviations, record, "
                "a fit's tables. The harness writes every value; you add prose per section.",
    tags={"report"},
    contract=Contract(produces=(Produces("report"),)),
)
def study_report(ctx: ToolContext, params: StudyReportParams) -> Observation:
    precheck(ctx, study_report_gate(ctx, params)[0])
    import json

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import read_mandate
    from myrmidon.orchestration.report import (
        ledger_report,
        mandate_report,
        narrative_sections,
        render_sections,
    )

    mandate = read_mandate(ctx.workspace)
    path = ctx.workspace.root / params.output
    sidecar = path.with_suffix(".json")
    sections, values, record = (mandate_report(ctx, mandate, sidecar.name)
                                if mandate is not None else ledger_report(ctx, sidecar.name))
    text = render_sections(sections, params.narrative)
    fit = _fit_tables(ctx, params)
    path.write_text(text + fit["text"])
    sidecar.write_text(json.dumps(
        {"rounds": [], **fit["data"], **record, "values": [v.model_dump() for v in values]},
        indent=1, sort_keys=True, default=str) + "\n")
    own = list(narrative_sections(params.narrative)[1])
    report, data = ctx.workspace.relpath(path), ctx.workspace.relpath(sidecar)
    return Observation(
        ok=True,
        summary=f"report written to {report}, its data to {data}: {len(values)} parsed "
        f"value(s); file_read path={report} reads it, path={data} its data"
        + (f"; your section(s) {', '.join(own)} follow the report's" if own else "")
        + fit["said"],
        next_call=[{"file_read": {"path": report}}, {"file_read": {"path": data}}],
        path=report,
        artifacts=[ArtifactRef.from_path(path, "report", ctx.workspace.root),
                   ArtifactRef.from_path(sidecar, "report", ctx.workspace.root)],
        values=values,
        rounds=fit["rounds"],
        quiet={"values"},  # every value is in the report written
    )


def _fit_tables(ctx: ToolContext, params: StudyReportParams) -> dict:
    """A study with a fit's collection reports it too: per round the dataset, settings, outcome,
    charge and bonded-term changes, candidate topology and validation, every number re-parsed
    from the files the ledger names, its data for report.json beside them."""
    from myrmidon.orchestration.fit_report import (
        build_fit_report,
        find_rounds,
        fmt_num,
        render_fit_report,
    )

    ws = ctx.workspace
    if not find_rounds(LedgerView.read(ws)):
        return {"text": "", "said": "", "data": {}, "rounds": []}
    data = build_fit_report(ws, compute=ctx.config.compute, backend=ctx.backend)
    digest, bits = [], []
    for r in data["rounds"]:
        terms = sum(len(p.get("unphysical", [])) for p in r["parameters"])
        digest.append({"stage": r["stage"], "clean": r["clean"],
                       "n_snapshots": r["fit"].get("n_snapshots"),
                       "validation_sdf": r["fit"].get("validation_sdf"),
                       "n_unphysical": terms})
        said = (f"{r['stage']}: {r['fit'].get('n_snapshots')} snapshots, SDF "
                f"{fmt_num(r['fit'].get('validation_sdf'))}")
        bits.append(said + (f", {terms} UNPHYSICAL terms" if terms else ""))
    return {"text": "\n\n" + render_fit_report(data, max_rows=params.max_rows),
            "said": f"; {len(digest)} fit round(s) ({'; '.join(bits)})", "rounds": digest,
            "data": data}


class EmptyParams(BaseModel):
    pass


class SessionSummaryParams(BaseModel):
    since: str = Field(
        default="session",
        description="'session' (since the workspace was last opened), 'all', a duration "
        "('6h', '90m', '2d'), or an ISO-8601 timestamp",
    )


@tool(
    "session_summary",
    navigation=True,
    description="What went through the harness in a time window: tool calls and failures, "
                "refusals, jobs with core-hours booked and consumed, artifacts, scripts run. "
                "Counted from the ledger and job store; work outside the tools is absent.",
    tags={"workspace", "diagnostics"},
)
def session_summary(ctx: ToolContext, params: SessionSummaryParams) -> Observation:
    from myrmidon.orchestration.summary import summarize

    return summarize(
        ctx.workspace, params.since, backend=ctx.backend, compute=ctx.config.compute,
    )


@tool(
    "doctor",
    navigation=True,
    description="Report what simulation engines myrmidon finds on this machine, their "
    "versions, executable and data locations, what is unavailable and how to fix it, "
    "and the active execution backend.",
    tags={"diagnostics"},
    needs_workspace=False,
)
def doctor(ctx: ToolContext, params: EmptyParams) -> Observation:
    from myrmidon.engines.facts import engine_environment

    environment = engine_environment(ctx.engines)
    engines = {}
    missing = {}
    for name, info in ctx.engines.items():
        if info.available:
            engines[name] = info.version
        else:
            missing[name] = info.hint
    backend = ctx.backend.name if ctx.backend is not None else "none"
    strays = workspace_strays(studies_dir(ctx))
    from myrmidon.client_entries import find_client_entries

    env_status = dict(ctx.env_script or {})
    clients = find_client_entries()
    env_note = ""
    if env_status.get("state") in ("missing", "failed"):
        env_note = (f"; env_script {env_status.get('path')} {env_status['state'].upper()}"
                    + (f" ({env_status.get('error')})" if env_status.get("error") else ""))
    broken = [c for c in clients if not c["command_found"]]
    client_note = (
        f"; {len(clients)} agent client entr{'y' if len(clients) == 1 else 'ies'}"
        + (f", {len(broken)} pointing at a missing command" if broken else "")
        if clients else "; no agent client wired at user scope (a project is wired when "
        "`myrmidon` starts there)"
    )
    return Observation(
        ok=True,
        summary=f"{len(engines)} engine(s) available ({', '.join(engines) or 'none'}), "
        f"backend: {backend}{env_note}{client_note}"
        + (
            f"; {len(strays)} stray entr{'y' if len(strays) == 1 else 'ies'} under "
            f"studies_root (not workspaces, not {SCRATCH_DIRNAME}/): {strays}"
            if strays else ""
        ),
        engines=engines,
        engine_environment=environment.value,
        findings=environment.findings("engine environment"),
        missing=missing,
        backend=backend,
        workspace_strays=strays,
        env_script=env_status,
        clients=clients,
    )
