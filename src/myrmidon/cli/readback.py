"""Reading back what went through the harness: summary, report, the live feed, the status
line, the tool list, and one tool call.

The live feed (``myrmidon watch``) is the ledger, every tool call and gate refusal the
registry records, plus the state of the jobs and, while one is running, the engine's own
step counter: nothing in it comes from a model's output stream. Three questions a waiting
person has earn a line, and nothing else: is it alive and what is it doing, what did it
decide and why, and is anything waiting on me."""

from __future__ import annotations

import typer

from myrmidon.cli._app import PANEL_READ, app, resolve_workspace, tool_context, workspace_path


@app.command(hidden=True)
def summary(
    workspace: str = typer.Argument("", help="workspace path (default: the active one)"),
    since: str = typer.Option("session", help="'session', 'all', '6h', '2d', or ISO time"),
    no_usage: bool = typer.Option(False, help="skip backend accounting queries (faster)"),
) -> None:
    """What went through the harness: tools, gates, jobs, core-hours, artifacts."""
    from myrmidon.orchestration.study import render, summarize
    from myrmidon.server.mcp_server import build_context

    ws = resolve_workspace(workspace)
    if ws is None:
        typer.echo("no active study (open one through the tools, or pass a path)")
        raise typer.Exit(1)
    ctx = build_context()
    report = summarize(
        ws, since, backend=ctx.backend, compute=ctx.config.compute, poll_usage=not no_usage,
    )
    typer.echo(render(report))


@app.command(rich_help_panel=PANEL_READ)
def report(
    workspace: str = typer.Argument("", help="workspace path (default: the active one)"),
    no_usage: bool = typer.Option(True, "--no-usage/--usage",
                                  help="use recorded charges or query backend accounting"),
) -> None:
    """Study report from the ledger alone: steps, findings, artifacts, jobs, core-h."""
    from myrmidon.config import MyrmidonConfig
    from myrmidon.orchestration.report import render_report

    ws = resolve_workspace(workspace)
    if ws is None:
        typer.echo("no active study (open one through the tools, or pass a path)")
        raise typer.Exit(1)
    config = MyrmidonConfig.load()
    backend = None
    if not no_usage:
        from myrmidon.server.mcp_server import build_context

        backend = build_context(config).backend
    typer.echo(render_report(ws, compute=config.compute, backend=backend))


@app.command(hidden=True)
def watch(
    workspace: str = typer.Argument("", help="workspace path (default: the active one)"),
    poll_s: float = typer.Option(2.0, help="seconds between looks at the ledger"),
    once: bool = typer.Option(False, "--once", help="print what has happened and exit"),
) -> None:
    """Follow what is happening, one line at a time: tool calls, job states, the
    engine's own step counter, and every decision with the evidence behind it.

    This is a view, not the run. Ctrl-C leaves whatever is running alone, and starting
    it again picks the feed back up — everything it shows is read from the ledger, so
    it works from any terminal, on any machine, at any time after the fact.
    """
    ws = resolve_workspace(workspace)
    if ws is None:
        typer.echo("no active study (open one through the tools, or pass a path)")
        raise typer.Exit(1)
    for line in _watch_header(ws):
        typer.echo(line)
    try:
        for line in follow(ws, poll_s=poll_s, once=once):
            typer.echo(line)
    except KeyboardInterrupt:
        typer.echo("")
        typer.echo("stopped watching — the run continues. "
                   "`myrmidon study open` for where it stands.")


@app.command(hidden=True)
def statusline(
    workspace: str = typer.Argument("", help="workspace path (default: the active one)"),
) -> None:
    """One line for a terminal status bar: active workspace, live jobs, core-hours.

    Always one line and exit 0: a status bar shows every line it is given, and a failing
    command sends Claude Code's to its fallback on every redraw. A workspace that cannot be
    opened is named here; `myrmidon summary` says why.
    """
    from myrmidon.core.workspace import Workspace
    from myrmidon.errors import WorkspaceError
    from myrmidon.orchestration.study import statusline as _statusline

    path = workspace_path(workspace)
    if path is None:
        typer.echo("myrmidon: no active study")
        return
    try:
        ws = Workspace.open(path)
    except WorkspaceError:
        typer.echo(f"myrmidon: {path.name} cannot be opened (`myrmidon summary` says why)")
        return
    typer.echo(_statusline(ws))


def _tool_lines(ctx) -> list[str]:
    from myrmidon.core.tool import REGISTRY, books

    lines = []
    for spec in sorted(REGISTRY.available(ctx.engines), key=lambda s: s.name):
        gate = " [books]" if books(spec) else ""
        lines.append(f"{spec.name}{gate}: {spec.description.splitlines()[0]}")
    return lines


@app.command(hidden=True)
def tools() -> None:
    """List every tool the registry would expose on this machine."""
    from myrmidon.server.mcp_server import build_context

    for line in _tool_lines(build_context()):
        typer.echo(line)


#: `call` takes the tool's parameters as bare key=value words, so click must not try to
#: read them, and --help belongs to the tool rather than to the command
CALL_CONTEXT = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "help_option_names": [],
}


@app.command(context_settings=CALL_CONTEXT, hidden=True)
def call(
    typer_ctx: typer.Context,
    tool: str = typer.Argument("", help="tool name; with no tool, every tool is listed"),
    workspace: str = typer.Option("", "--study",
                                 help="study path (default: the "
                                  "active one)"),
    as_json: bool = typer.Option(False, "--json", help="print the whole observation as "
                                 "JSON — the same shape an agent is given"),
    params_file: str = typer.Option("", "--from", help="a YAML or JSON file holding the "
                                    "tool's parameters; "
                                    "key=value on the command line overrides it"),
) -> None:
    """Call any registered tool: `myrmidon call gmx_solvate structure=... topology=...`.

    The parameters are the tool's own, validated by the registry exactly as an agent's
    call is, and the call lands in the workspace's ledger the same way. `myrmidon call
    TOOL --help` prints the parameters. Lists take a repeated key or commas; dicts take
    JSON; `--from FILE` takes them all from a file. The exit code follows the observation:
    0 ok, 1 failed or refused, 2 a mistake in the command line itself.
    """
    import getpass
    import json as _json

    from myrmidon.cli.cli_call import UsageError, parse_assignments, render_observation, tool_help
    from myrmidon.cli.loop import inside_agent
    from myrmidon.core.tool import REGISTRY
    from myrmidon.errors import UnknownToolError
    from myrmidon.server.mcp_server import build_context
    from myrmidon.tools import register_all

    register_all()  # the tool list is the registry's; --help must not need the engines
    args = [arg for arg in typer_ctx.args if arg not in ("--help", "-h")]
    wants_help = len(args) != len(typer_ctx.args)
    if tool in ("--help", "-h"):
        # `call` reads --help as the tool's; the bare habit `myrmidon call --help` must
        # not land on "unknown tool '--help'", an error that reads like a typo in a name
        tool, wants_help = "", True

    if not tool:
        typer.echo(call.__doc__.splitlines()[0])
        typer.echo("")
        for line in _tool_lines(build_context()):
            typer.echo(line)
        typer.echo("")
        typer.echo("myrmidon call TOOL --help   — the parameters of one tool")
        raise typer.Exit(0)

    name = tool
    try:
        spec = REGISTRY.get(name)
    except UnknownToolError:
        import difflib

        near = difflib.get_close_matches(tool, [s.name for s in REGISTRY.specs()], n=3)
        typer.echo(f"unknown tool '{tool}'")
        if near:
            typer.echo("  did you mean: " + ", ".join(near))
        typer.echo("  myrmidon call   — every tool on this machine")
        raise typer.Exit(2) from None
    if wants_help:
        typer.echo(tool_help(spec))
        raise typer.Exit(0)

    try:
        params = {}
        if params_file:
            from pathlib import Path

            import yaml

            try:
                loaded = yaml.safe_load(Path(params_file).read_text())
            except (OSError, yaml.YAMLError) as exc:
                raise UsageError(f"cannot read {params_file}: {exc}") from None
            if not isinstance(loaded, dict):
                raise UsageError(f"{params_file} does not hold a mapping of parameters")
            stray = sorted(set(loaded) - set(spec.params_model.model_fields))
            if stray:
                raise UsageError(f"{spec.name} takes no {', '.join(stray)}; "
                                 f"`myrmidon call {spec.name} --help` lists its parameters")
            params = dict(loaded)
        params.update(parse_assignments(args, spec.params_model, spec.name))
    except UsageError as exc:
        typer.echo(f"error: {exc}")
        raise typer.Exit(2) from None

    ctx = tool_context(workspace)
    if not inside_agent():  # a person at a terminal: their call accepts what it raises
        ctx.person = getpass.getuser()
    from myrmidon.server.delivery import explain_refusal

    obs = explain_refusal(REGISTRY.call(spec.name, ctx, params), ctx)
    history = []
    if spec.name in {"job_status", "job_cancel"} and ctx.workspace is not None:
        from myrmidon.execution.jobs import watch_records

        if job_id := obs.job_id or params.get("job_id"):
            history = watch_records(ctx.workspace, job_id=job_id)
    if as_json:
        data = obs.model_dump(mode="json", exclude_none=True)
        if history:
            data["watch_events"] = history
        typer.echo(_json.dumps(data, indent=1))
    else:
        typer.echo(render_observation(obs))
        for row in history:
            typer.echo(_json.dumps(row, ensure_ascii=False))
    raise typer.Exit(0 if obs.ok else 1)


def _clock(when=None) -> str:
    from datetime import datetime

    return (when or datetime.now()).strftime("%H:%M:%S")


def _jobs(store) -> list:
    return store.list() if store is not None else []


def _watch_header(ws) -> list[str]:
    """What the run is, before the feed starts. Printed once."""
    from myrmidon.execution.jobs import existing_jobstore

    lines = [f"myrmidon · {ws.meta.get('name', ws.root.name)} · {ws.root}"]
    jobs = _jobs(existing_jobstore(ws))
    booked = round(sum(r.meta.get("core_h_estimate") or 0.0 for r in jobs), 3)
    if jobs:
        lines.append(f"{len(jobs)} job(s) · {booked} core-h booked")
    lines.append("following the ledger — ctrl-c leaves the run alone")
    lines.append("─" * 74)
    return lines


def _event_line(ev) -> str:
    from myrmidon.core.mandate import APPROVE_EVENT

    when = _clock(ev.timestamp.astimezone() if ev.timestamp else None)
    if ev.kind == "gate_refused":
        return f"{when}  refused   {ev.tool:<18} — a finding needs a decision"
    if ev.tool == APPROVE_EVENT:
        return f"{when}  approval  the mandate {ev.mandate[:12]}"
    if ev.kind == "observe":
        return ""  # a look is not a step; the job lines already say what is happening
    # a ledger event carries what a call consumed and produced, not the observation's
    # sentence — so the line says what changed on disk, which is the durable part
    made = ", ".join(f"{a.role}" for a in ev.outputs[:3])
    where = ev.outputs[0].path if ev.outputs else ""
    mark = "call" if ev.ok else "failed"
    tail = f"{'→ ' + where if where else ''}"
    if made and len(ev.outputs) > 1:
        tail += f" (+{len(ev.outputs) - 1} more: {made})"
    return f"{when}  {mark:<9} {ev.tool:<18} {tail}".rstrip()


def follow(ws, poll_s: float = 2.0, once: bool = False):
    """The feed, forever, or once (what a script or a test wants): only what is new at each
    look. The ledger is append-only, so following it is remembering how many events have
    been seen; that count is all the state there is, which is why the view can be started,
    killed and started again from any terminal."""
    import json
    import time

    from myrmidon.execution.backend import JobState
    from myrmidon.execution.collect import run_progress
    from myrmidon.execution.jobs import existing_jobstore, watch_records

    live = (JobState.QUEUED, JobState.RUNNING)  # a finished job is reported once
    store, seen, states, progressed, first = None, 0, {}, {}, True
    watches = {}
    while True:
        # opened once it exists: JobStore.__init__ runs its schema script, which takes a
        # write lock, and a view polling every two seconds must not fight the tools for it
        store = store or existing_jobstore(ws)
        events = list(ws.ledger.events())
        yield from (line for ev in events[seen:] if (line := _event_line(ev)))
        seen = len(events)
        for row in watch_records(ws):
            event_id = row["event_id"]
            if watches.get(event_id) != row:
                watches[event_id] = row
                yield f"{_clock()}  watch     {json.dumps(row, ensure_ascii=False)}"
        for record in _jobs(store):
            if states.get(record.job_id) != record.state.value:
                states[record.job_id] = record.state.value
                if not first or record.state in live:
                    yield (f"{_clock()}  job       {record.job_id:<18} {record.state.value}"
                           f" [{record.backend}]"
                           + (f"  {record.label}" if record.label else ""))
            if record.state in live:
                # the engine's own counter: without it a twenty-minute segment is a frozen
                # screen, indistinguishable from a hang
                _, progress = run_progress(record)
                if progress and progressed.get(record.job_id) != progress:
                    progressed[record.job_id] = progress
                    yield f"{_clock()}  progress  {record.job_id:<18} {progress}"
        first = False
        if once:
            return
        time.sleep(poll_s)
