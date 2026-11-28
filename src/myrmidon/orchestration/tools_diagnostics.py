"""Tools that report on the harness itself: the session summary and the engines this
machine has."""

from __future__ import annotations

from pydantic import BaseModel, Field

from myrmidon.core.observation import Observation
from myrmidon.core.studies import SCRATCH_DIRNAME, studies_dir, workspace_strays
from myrmidon.core.tool import ToolContext, tool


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
