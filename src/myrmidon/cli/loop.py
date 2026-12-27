"""A study from a terminal: a person's approval of its mandate, a tick, the inbox and its
answers, and where the study stands."""

from __future__ import annotations

import typer

from myrmidon.cli._app import (
    CONFIG_HELP,
    ENDPOINT_HELP,
    PANEL_WORK,
    agent_endpoint,
    app,
    config_file,
    loop_context,
    resolve_workspace,
)
from myrmidon.cli.agent import agent_model


def inside_agent() -> str:
    """The client whose shell this process runs in, by the variable it sets, or ""."""
    import os

    from myrmidon.client_registry import REGISTRY as CLIENTS

    for desc in CLIENTS.values():
        if desc.nested_env and os.environ.get(desc.nested_env):
            return desc.display
    return ""


def _origin() -> str:
    """Where the yes was given, as the record keeps it: the controlling terminal and the
    processes above this one. Not a boundary — attribution, for the record a study is
    judged by."""
    import os
    import sys
    from pathlib import Path

    try:
        tty = os.ttyname(sys.stdin.fileno())
    except (OSError, ValueError):
        tty = "none"
    chain, pid = [], os.getppid()
    for _ in range(5):
        try:
            comm = Path(f"/proc/{pid}/comm").read_text().strip()
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        chain.append(comm)
        pid = int(stat.rsplit(")", 1)[1].split()[1])
        if pid <= 1:
            break
    return f"tty={tty} parents={','.join(chain) or 'unknown'}"


def _approve_mandate(ctx, *, digest: str, show: bool, as_json: bool, yes: bool, via: str,
                     approver: str, detail: bool = False, accept_review: str = "") -> None:
    """The mandate on disk, shown; a person's yes, bound to the digest they read; the
    approval recorded in the ledger in their name."""
    import getpass
    import json

    import myrmidon
    from myrmidon.core import mandate as mandates
    from myrmidon.execution.jobs import spent_under_mandates

    ws = ctx.workspace
    mandate = mandates.read_mandate(ws)
    who = approver or getpass.getuser()
    review = mandates.proposal_review(ws, mandate) if mandate is not None else None
    if digest and not show and mandate is not None \
            and not mandate.digest.startswith(digest.lower()):
        typer.echo(f"✗ that digest is not this mandate's: the mandate on disk is "
                   f"{mandate.digest[:12]}. Read it again (`myrmidon approve --show`).")
        raise typer.Exit(1)
    if accept_review and not show:  # the researcher proceeds past the review's findings
        latest = None if review is None else (review["later"] or [review])[-1]
        if latest is None or latest["decision"] == "approve":
            typer.echo("✗ no review of this mandate asks for changes: nothing to accept")
            raise typer.Exit(1)
        if review["later"] or review["accepted"] is None:  # the latest stands unaccepted
            if not yes and not typer.confirm(
                    "Proceed past the review's findings: "
                    + "; ".join(latest["findings"] or ["no finding stated"]) + "?",
                    default=False):
                typer.echo("not accepted; nothing recorded")
                raise typer.Exit(1)
            mandates.accept_review(ws, latest, reason=accept_review, approver=who)
    spent = spent_under_mandates(ws, mandates.approved_digests(ws), ctx.backend,
                                 ctx.config.compute)
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.protocol import compiled

    comp = compiled(ctx, read_protocol(ws), mandate.locks) if mandate is not None else None
    view = mandates.view(ws, mandate, comp, spent, detail=detail,
                         concise=not (detail or as_json))
    if show:
        from myrmidon.orchestration.mandate import _protected_preview

        if message := _protected_preview(ctx, mandate):
            typer.echo(json.dumps({"preview": message, "text": message}) if as_json else message)
            raise typer.Exit(1 if view["blocked"] else 0)
    if mandate is not None:
        from myrmidon.orchestration.spec import spec_view

        view["text"] = spec_view(ctx) + view["text"]
    if mandate is None:
        typer.echo(f"✗ {view['blocked']}")
        raise typer.Exit(1)
    if show:
        view["text"] = view["preview"] + "\n\n" + view["text"]
        typer.echo(json.dumps(view, indent=2) if as_json else view["text"])
        raise typer.Exit(1 if view["blocked"] else 0)
    if view["blocked"]:
        typer.echo(f"✗ the mandate cannot be approved: {view['blocked']}")
        raise typer.Exit(1)
    if not yes:
        typer.echo(view["text"])
        typer.echo("")
        if not typer.confirm(f"Approve mandate revision {mandate.revision}, at most "
                             f"{mandate.ceiling_core_h:g} core-h?", default=False):
            typer.echo("not approved; nothing recorded")
            raise typer.Exit(1)
    event = next((a.event_id for a in mandates.approvals(ws) if a.digest == mandate.digest),
                 "") or mandates.record_approval(ws, mandate, approver=who, via=via,
                                                 origin=_origin(),
                                                 myrmidon_version=myrmidon.__version__)
    summary = (f"mandate revision {mandate.revision} approved: its stages may book at most "
               f"{mandate.ceiling_core_h:g} core-h")
    if as_json:
        typer.echo(json.dumps({"ok": True, "event": event, "approver": who, "via": via,
                               "digest": mandate.digest, "summary": summary}))
        return
    typer.echo(f"{event}: approved by {who} — {summary} (digest {mandate.digest[:12]}). The "
               "session carries the study on under it; `myrmidon status` shows where it stands")


@app.command("approve", rich_help_panel=PANEL_WORK)
def approve(
    study: str = typer.Option("", "--study", help="the study (default: the active one)"),
    approver: str = typer.Option("", "--approver", help="who is approving (default: your "
                                 "user name)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
    show: bool = typer.Option(False, "--show", help="print the mandate as the researcher "
                              "approves it — the question, the ceiling, the pinned system, "
                              "their locks, the protocol's stages and their prices, the "
                              "decisions recorded, the revision — and stop"),
    detail: bool = typer.Option(False, "--detail", help="with the mandate, what the engines "
                                "are told per stage, what each lock holds, the measuring "
                                "calls, the recovery terms and the full digest"),
    as_json: bool = typer.Option(False, "--json", help="machine-readable: with --show the "
                                 "mandate view, after a --yes the approval event"),
    digest: str = typer.Option("", "--digest", help="approve only while the mandate on disk "
                               "still has this digest (the one you read)"),
    yes: bool = typer.Option(False, "--yes", help="approve without asking: the path a "
                             "client's approval dialog takes after the person said yes"),
    via: str = typer.Option("terminal", "--via", help="how the yes reached myrmidon: "
                            "terminal | hermes-plugin | pi-extension | claude-hook"),
    mock: bool = typer.Option(False, "--mock", help="the study's booked runs are simulated"),
    accept_review: str = typer.Option("", "--accept-review", help="proceed past the findings "
                                      "of the proposal's review, for this reason: recorded "
                                      "with them, and the report lists them as accepted"),
) -> None:
    """Approve this study's mandate, as the person responsible for it.

    The mandate is shown as you sign it — the question, your ceiling against the protocol's
    estimate, the system's files pinned by their bytes, your locks on the protocol in your
    words, beside the protocol as it stands and the decisions the study records — and one
    yes records the approval in your name, bound to its digest: edit the mandate or a system
    file and it stops holding; a protocol changed within your locks keeps it.
    Refused from inside an agent's shell: approving is a person's act, at a terminal (in a
    Pi session, the approval dialog does this).
    """
    if not show and via == "terminal" and (client := inside_agent()):
        typer.echo(f"refused: this shell is inside {client}. Approving is a person's act at "
                   "a terminal — in the session, the approval dialog; outside it, another "
                   "terminal")
        raise typer.Exit(2)
    from contextlib import nullcontext

    from myrmidon.orchestration.lab import _looking

    with _looking() if show else nullcontext():
        _approve_mandate(loop_context(study, config, mock), digest=digest, show=show,
                         as_json=as_json, yes=yes, via=via, approver=approver, detail=detail,
                         accept_review=accept_review)


@app.command("allowance", rich_help_panel=PANEL_WORK)
def allowance(
    core_h: float = typer.Option(..., "--core-h", help="Project ceiling in billed core-hours."),
    max_job_core_h: float = typer.Option(..., "--max-job-core-h",
                                         help="Largest single booking in billed core-hours."),
    reruns: int | None = typer.Option(None, "--reruns", min=0),
    deadline_h: float | None = typer.Option(None, "--deadline-h", min=0,
                                           help="Recovery deadline in hours from approval."),
    watch: str | None = typer.Option(None, "--watch", help="Watch terms as JSON, {} for off."),
) -> None:
    """Approve a standing allowance for jobs outside a study mandate in this project."""
    import getpass
    import json
    import math
    import os

    import myrmidon
    from myrmidon.cli._app import studies_root_path
    from myrmidon.core.mandate import Allowance, Recovery, WatchTerms, watch_view
    from myrmidon.core.studies import project_dir

    if inside_agent() or not os.isatty(0):
        typer.echo("refused: approve the project allowance at a terminal outside the agent")
        raise typer.Exit(2)
    if deadline_h is not None and not math.isfinite(deadline_h):
        raise typer.BadParameter("give a finite recovery deadline in hours")
    try:
        recovery = Recovery(deadline_h=deadline_h)
        if reruns is not None:
            recovery.reruns = reruns
        if watch is not None:
            recovery.watch = WatchTerms.model_validate_json(watch)
        grant = Allowance(project=project_dir(), studies_root=studies_root_path().resolve(),
                          ceiling_core_h=core_h, max_job_core_h=max_job_core_h, recovery=recovery)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from None
    typer.echo(f"Project {grant.project} · studies under {grant.studies_root}\n"
               f"Ceiling {core_h:g} core-h including past allowance spend, "
               f"at most {max_job_core_h:g} core-h per job.\n"
               f"Recovery: {recovery.reruns} reruns, {recovery.model_fixes} model fixes, "
               f"deadline {str(deadline_h) + ' h' if deadline_h else 'none'}.\n"
               f"Watch: {json.dumps(watch_view(grant))}\nDigest {grant.digest}")
    if not typer.confirm("Approve this project allowance until changed?", default=False):
        raise typer.Exit(1)
    event = grant.approve(approver=getpass.getuser(), origin=_origin(),
                          myrmidon_version=myrmidon.__version__)
    typer.echo(f"{event}: approved project allowance {grant.digest[:12]}")


def _agent_wake(ctx, model: str, endpoint: str):
    """The wake of a study under a mandate: the agent itself, on the native loop, with the
    same tools, gate and ledger as a session; None without a model, so a tick that needs
    the agent tells the researcher instead."""
    if not model and not endpoint:
        return None
    from myrmidon.orchestration.continuation import WakeResult
    from myrmidon.server.agent.session import build_loop

    chosen = agent_endpoint(endpoint)
    name = agent_model(model, chosen, remember=False)

    def wake(prompt, directory, turns):
        # the prompt names the study and what happened: no skill is chosen first
        loop = build_loop(ctx, name, endpoint=chosen, max_turns=turns,
                          transcript_dir=directory, opening=None)
        episode = loop.run(prompt)
        return WakeResult(loop.transcript.path, str(episode.stop_reason),
                          episode.final_answer or "")

    return wake


@app.command("tick", hidden=True)
def tick_cmd(
    study: str = typer.Option("", "--study", help="the study (default: the active one)"),
    follow: float = typer.Option(0, "--follow", help="seconds between ticks until the study "
                                 "is done or waits on a person; 0 runs one tick and exits. "
                                 "Crash-only: kill it at any instant and start it again"),
    model: str = typer.Option("", "--model", "-m", help="the wake model: the agent woken to "
                              "carry the study on under its mandate"),
    endpoint: str = typer.Option("", "--endpoint", "-e", help=ENDPOINT_HELP),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
    mock: bool = typer.Option(False, "--mock", help="simulate every booked run"),
    cron_line: bool = typer.Option(False, "--cron-line", help="print a cron entry that "
                                   "ticks this study every ten minutes, and exit"),
) -> None:
    """Advance the study by one pass under its approved mandate: collect what ended, rerun
    a failure as the mandate's recovery allows, otherwise wake the agent named by --model
    to carry the study on, and park what needs a person (orchestration/continuation.py).

    Between ticks only the engines move: there is no resident process, and a tick killed
    at any instant is reconciled by the next one rather than repeated. Exit code: 0 when
    something was done or nothing is pending, 1 when no approved mandate holds, 3 when the
    study is locked by another tick.
    """
    import json
    import time

    from myrmidon.core import mandate as mandates
    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.jobs import watch_records
    from myrmidon.orchestration import pipeline
    from myrmidon.orchestration.continuation import tick

    ctx = loop_context(study, config, mock)
    if cron_line:
        flags = (f" --study {ctx.workspace.root}" + (f" --config {config}" if config else "")
                 + (f" --endpoint {endpoint}" if endpoint else "")
                 + (f" --model {model}" if model else "") + (" --mock" if mock else ""))
        typer.echo(f"*/10 * * * * myrmidon tick{flags} >> "
                   f"{ctx.workspace.state_dir}/tick.log 2>&1")
        return
    wake = _agent_wake(ctx, model, endpoint)
    held = mandates.spend_approval(ctx.workspace)
    watches = {}
    while True:
        report = tick(ctx, wake=wake, rerun=lambda c, tool, params: REGISTRY.call(
            tool, c, params))
        typer.echo(report.render())
        if report.blocked:
            raise typer.Exit(3 if "another tick" in report.blocked else 1)
        observations = {}
        for job_id in pipeline.watch_jobs(ctx, digest=held.digest) if held else ():
            observations[job_id] = pipeline.job_status_of(
                ctx, pipeline.JobStatusRequest(job_id=job_id), active=True)
        for row in watch_records(ctx.workspace):
            event_id = row["event_id"]
            if watches.get(event_id) != row:
                watches[event_id] = row
                typer.echo(json.dumps(row, ensure_ascii=False))
        if any(pipeline.pending_watch(status) for status in observations.values()):
            return
        if not follow or report.done or (report.parked and not report.running):
            return
        interval = min(follow, pipeline.poll_seconds_of(ctx)) if observations else follow
        time.sleep(pipeline.poll_delay(interval, observations.values()))


@app.command("inbox", hidden=True)
def inbox_cmd(
    study: str = typer.Option("", "--study", help="the study (default: the active one)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
    all_entries: bool = typer.Option(False, "--all", help="answered questions and notices too"),
) -> None:
    """What waits on a person: each parked question with its evidence and its options.
    Answer one with `myrmidon answer ID OPTION`."""
    from myrmidon.orchestration.continuation import Inbox

    ws = resolve_workspace(study, config_file(config))
    if ws is None:
        typer.echo("no study: give --study PATH, or open one (`myrmidon study open PATH`)")
        raise typer.Exit(2)
    inbox = Inbox(ws.root)
    entries = inbox.all() if all_entries else inbox.open_questions()
    if not entries:
        typer.echo("nothing waits on you" if not all_entries else "the inbox is empty")
        return
    for e in entries:
        if e.answers:
            typer.echo(f"{e.ts}  answer to {e.answers}: {e.option} by {e.by}")
            continue
        typer.echo(f"{e.entry_id}  {e.kind}  {e.subject}  ({e.ts})")
        typer.echo(f"  {e.question}")
        for line in e.evidence:
            if line:
                typer.echo(f"    - {line}")
        for o in e.options:
            typer.echo(f"    {o.id:<10} {o.text}")
        if e.cites:
            typer.echo("    cites " + ", ".join(c for c in e.cites if c))


@app.command("answer", rich_help_panel=PANEL_WORK)
def answer_cmd(
    entry_id: str = typer.Argument(..., help="the inbox question (in-…)"),
    option: str = typer.Argument(..., help="one of its option ids"),
    study: str = typer.Option("", "--study", help="the study (default: the active one)"),
    by: str = typer.Option("", "--by", help="who answers (default: your user name)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
) -> None:
    """Answer a parked question by its option id. The next tick carries it out."""
    import getpass

    from myrmidon.orchestration.continuation import Inbox

    ws = resolve_workspace(study, config_file(config))
    if ws is None:
        typer.echo("no study: give --study PATH, or open one (`myrmidon study open PATH`)")
        raise typer.Exit(2)
    inbox = Inbox(ws.root)
    question = inbox.get(entry_id)
    if question is None:
        typer.echo(f"no question {entry_id} in {ws.root}; `myrmidon inbox` lists them")
        raise typer.Exit(2)
    who = by or getpass.getuser()
    try:
        inbox.answer(entry_id, option, by=who)
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(2) from None
    chosen = next(o for o in question.options if o.id == option)
    typer.echo(f"{entry_id}: {option} — {chosen.text}. The next tick carries it out.")


@app.command("status", rich_help_panel=PANEL_WORK)
def status_cmd(
    study: str = typer.Option("", "--study", help="the study (default: the active one)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
    as_json: bool = typer.Option(False, "--json", help="the study board as JSON"),
    refresh: bool = typer.Option(False, "--refresh", help="ask the backend about this "
                                 "study's jobs not yet collected before reading"),
) -> None:
    """The study board: what ran, what was measured, what remains open and who acts next,
    then the stages, the evidence, the report's standing and the spend; of a workflow, each
    role's agent with its sessions and tokens, and the gaps: what an agent asked for and
    could not have.

    Read from the study's own records with no model; jobs as last recorded unless
    --refresh asks the backend, for this study's jobs only. Ctrl-C never stops a cluster
    job. Deeper: `myrmidon watch`, `myrmidon report`, `myrmidon plan show`."""
    import json

    from myrmidon.cli._app import studies_root_path
    from myrmidon.errors import ConfigError
    from myrmidon.orchestration.conductor import study_agents, study_gaps
    from myrmidon.orchestration.lab import render_board, study_board

    try:
        ctx = loop_context(study, config, mock=False)
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None
    if refresh:
        from myrmidon.execution.collect import pending_lines

        for line in pending_lines(ctx):
            typer.echo(f"refreshed: {line}", err=as_json)
    board = study_board(ctx, studies_root_path(ctx.config))
    agents, gaps = study_agents(ctx.workspace), study_gaps(ctx.workspace)
    if as_json:
        typer.echo(json.dumps({**board.model_dump(mode="json"), "agents": agents, "gaps": gaps},
                              ensure_ascii=False, indent=2))
    else:
        typer.echo("\n".join([render_board(board), *_agent_lines(agents, gaps)]))


def _agent_lines(agents: list[dict], gaps: list[dict]) -> list[str]:
    lines = ["", "AGENTS"] if agents else []
    for a in agents:
        held = f" · {a['held_tokens']:,} held" if a["held_tokens"] else ""
        lines.append(f"  {a['id']:<18} {a['model']} in {a['harness']} · {len(a['sessions'])} "
                     f"session(s) · {a['prompt_tokens']:,} tokens in, "
                     f"{a['completion_tokens']:,} out{held}")
    if gaps:
        lines += ["", "GAPS (asked for and not had)"]
    for g in gaps:
        lines.append(f"  {g['role']} · {g['attempted']}({', '.join(g['arguments'])}) · "
                     f"{g['kind'].replace('_', ' ')} ×{g['count']}: {' '.join(g['reason'].split())}"
                     + (f"  [{g['event']}]" if g["event"] else ""))
    return lines
