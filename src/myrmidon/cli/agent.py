"""The agent commands: an agent client started wired to the harness, one question run
unattended, one study reviewed by an independent critic or worked between two such reviews,
and the model endpoints."""

from __future__ import annotations

from pathlib import Path

import typer

import myrmidon
from myrmidon.cli._app import (
    CLIENT_HELP,
    CONFIG_HELP,
    ENDPOINT_HELP,
    LAUNCHABLE,
    MODEL_HELP,
    TIMEOUT_HELP,
    agent_context,
    agent_endpoint,
    app,
    config_file,
    loop_context,
)
from myrmidon.client_registry import REGISTRY
from myrmidon.server.endpoints import DIRECT_PROVIDER


def launch_client(prompt: str = "", model: str = "", continue_: bool = False,
                  resume: str = "", client: str = "", headless: bool = False) -> None:
    """Bare `myrmidon`, `myrmidon "QUESTION"` and `myrmidon client`: the configured agent
    client, in this directory, wired to this harness."""
    from myrmidon.server.launch import LaunchError, launch

    if client and client not in REGISTRY:
        typer.echo(f"error: unknown client {client!r}; one of {', '.join(REGISTRY)} "
                   f"(started by myrmidon: {', '.join(LAUNCHABLE)}).")
        raise typer.Exit(2)
    try:
        launch(model=model, continue_=continue_, resume=resume, prompt=prompt, client=client,
               headless=headless)
    except LaunchError as exc:
        typer.echo(f"error: {exc}")
        raise typer.Exit(2) from None


_QUESTION_ARG = typer.Argument(..., help="the question, in your own words")


@app.command("ask", hidden=True)
def ask(
    question: list[str] = _QUESTION_ARG,
    client: str = typer.Option("", "--client", help=CLIENT_HELP),
    model: str = typer.Option("", "--model", help="model for the client to use"),
) -> None:
    """Start your agent here with the question typed — what `myrmidon "QUESTION"` does."""
    launch_client(prompt=" ".join(question), model=model, client=client)


@app.command("client", hidden=True)
def client_command(
    prompt: str = typer.Argument("", help="what you want done; asked in the session "
                                 "when you leave it out"),
    model: str = typer.Option("", "--model", help="model for the client to use"),
    continue_: bool = typer.Option(False, "--continue", "-c",
                                   help="continue this directory's last conversation"),
    resume: str = typer.Option("", "--resume", help="resume a conversation by id"),
    client: str = typer.Option("", "--client", help=CLIENT_HELP),
    headless: bool = typer.Option(False, "--headless", help="Run once and exit (Claude, Codex)"),
) -> None:
    """Start an agent client wired to this harness.

    The directory is made a myrmidon project first if it is not one already (the same
    thing `myrmidon init-project` does), so the client finds the server, the guidance,
    the status line, the session-start hook and the skills where it looks for them.
    """
    launch_client(prompt=prompt, model=model, continue_=continue_, resume=resume,
                  client=client, headless=headless)


@app.command("version", hidden=True)
def version_command() -> None:
    """Print the myrmidon version."""
    typer.echo(myrmidon.__version__)


@app.command("run", hidden=True)
def agent_run(
    prompt: str,
    model: str = typer.Option("", "--model", "-m", help=MODEL_HELP),
    endpoint: str = typer.Option("", "--endpoint", "-e", help=ENDPOINT_HELP),
    max_turns: int = typer.Option(40),
    call_timeout: float = typer.Option(0, "--call-timeout", help=TIMEOUT_HELP,
                                      show_default=False),
    study: str = typer.Option("", "--study", help="study to work in (default: active)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
    mock: bool = typer.Option(False, "--mock", help="prepare with this machine's engines and "
                              "simulate every booked run: nothing is booked"),
) -> None:
    """One question, unattended (for scripts).

    The agent works until it answers or stops; a finding that needs a human is refused,
    and the run reports it instead of accepting it.

    Exit code: 0 answered, with every number traced to a tool's output; 1 no such answer
    (out of turns, tokens or time, a reply cut off, or numbers that could not be traced);
    3 the model or its endpoint failed. 2 is a usage error, as for every command.

    Every call goes through the same registry a person types at, so the gates and the
    ledger apply unchanged — and `myrmidon watch` shows what it is doing.
    """
    from myrmidon.server.agent.session import build_loop, run_transcripts

    chosen = agent_endpoint(endpoint)
    model = agent_model(model, chosen)
    ctx = agent_context(study, config=config_file(config))
    if mock:
        from myrmidon.execution.simulated import simulated_runs

        ctx = simulated_runs(ctx)
    loop = build_loop(ctx, model, endpoint=chosen,
                      call_timeout_s=call_timeout or None, max_turns=max_turns,
                      transcript_dir=run_transcripts(ctx))
    episode = loop.run(prompt)
    typer.echo(f"episode {episode.episode_id}: {episode.stop_reason}")
    typer.echo(f"transcript: {loop.transcript.path}")
    if episode.error:
        typer.echo(episode.error)
    typer.echo(f"turns={episode.n_turns} tool_calls={episode.n_tool_calls} "
               f"tokens={episode.prompt_tokens}+{episode.completion_tokens}")
    typer.echo("")
    typer.echo(episode.final_answer or "(no final answer)")
    raise typer.Exit(run_exit_code(episode))


def run_exit_code(episode) -> int:
    """What `myrmidon run` exits with, so a script can tell an answer from a run that
    stopped short, and both from a model that could not be reached."""
    from myrmidon.server.agent.loop import StopReason

    if episode.stop_reason == StopReason.MODEL_ERROR:
        return 3
    return 0 if episode.stop_reason == StopReason.COMPLETED else 1


#: what `myrmidon critic` exits with for each decision of the review
CRITIC_EXIT_CODES = {"approve": 0, "revise": 1, "needs_researcher": 4}


@app.command("critic", hidden=True)
def agent_critic(
    checkpoint: str = typer.Option(..., "--checkpoint", help="pre_spend: before anything is "
                                   "booked; post_analysis: once a report is drafted"),
    model: str = typer.Option("", "--model", "-m", help=MODEL_HELP),
    endpoint: str = typer.Option("", "--endpoint", "-e", help=ENDPOINT_HELP),
    max_turns: int = typer.Option(20),
    study: str = typer.Option("", "--study", help="study to review (default: active)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
) -> None:
    """One independent review of a study, unattended (for scripts).

    A fresh session reads the study with tools that change nothing and ends on a verdict,
    printed as one JSON object: the decision, the issues, how the session ended, the
    tokens it used and its transcript.

    Exit code: 0 approve; 1 revise (a review that ended without a readable verdict asks
    for a revision too); 4 the researcher's input is needed; 3 the model or its endpoint
    failed. 2 is a usage error, as for every command.
    """
    from typing import get_args

    from myrmidon.orchestration.conductor import Checkpoint
    from myrmidon.server.agent.loop import StopReason
    from myrmidon.server.agent.session import run_transcripts
    from myrmidon.server.agent.workflow import run_critic

    if checkpoint not in get_args(Checkpoint):
        typer.echo(f"error: --checkpoint is one of {', '.join(get_args(Checkpoint))}")
        raise typer.Exit(2)
    chosen = agent_endpoint(endpoint)
    # a review's model is its own choice: `run` keeps the one it used last
    model = agent_model(model, chosen, remember=False)
    ctx = loop_context(study, config, mock=False)
    verdict = run_critic(model, ctx, checkpoint=checkpoint, endpoint=chosen,
                         max_turns=max_turns, transcript_dir=run_transcripts(ctx))
    typer.echo(verdict.model_dump_json())
    raise typer.Exit(3 if verdict.stop_reason == StopReason.MODEL_ERROR
                     else CRITIC_EXIT_CODES[verdict.decision])


#: what `myrmidon workflow` exits with for each way a workflow ends
WORKFLOW_EXIT_CODES = {"completed": 0, "stopped": 1, "needs_researcher": 4}


def _transcript_usage(directory, workflow, result):
    """What each role's model calls of this run took, read from the transcripts: the lead's
    from the events its transcript gained in the run, every session of it; a review's or a
    diagnosis's from its own transcript. ``prompt_tokens`` sums each call's whole prompt;
    ``new_tokens`` counts each token once, as an episode's allowance does; ``cached_tokens``
    are the prompt tokens the provider states it read from its cache."""
    from myrmidon.server.agent.transcript import Transcript
    from myrmidon.server.agent.workflow import LEAD_EPISODE

    roles = {}
    for name, sessions in (("lead", [LEAD_EPISODE]),
                           ("critic", [v.episode_id for v in result.critic_verdicts]),
                           ("operator", [e.episode_id for e in result.operator_episodes])):
        model = getattr(workflow, name)
        endpoint = None if model.endpoint == DIRECT_PROVIDER else model.endpoint
        row = dict(model=model.model, endpoint=endpoint, calls=0, episodes=0,
                   prompt_tokens=0, completion_tokens=0, new_tokens=0, cached_tokens=0)
        for episode_id in dict.fromkeys(sessions):
            events = Transcript(directory, episode_id=episode_id).events()
            if episode_id == LEAD_EPISODE:
                events = events[result.lead_events_before:]
            last = 0  # the prompt and completion of the episode's call before
            for event in events:
                if event["kind"] == "episode_end":
                    row["episodes"] += 1
                    last = 0
                if event["kind"] == "model_call":
                    row["calls"] += 1
                    usage = event.get("response", {}).get("usage") or {}
                    sent, answered = (usage.get(key) or 0
                                      for key in ("prompt_tokens", "completion_tokens"))
                    row["prompt_tokens"] += sent
                    row["completion_tokens"] += answered
                    row["cached_tokens"] += usage.get("cached_tokens") or 0
                    row["new_tokens"] += max(0, sent - last) + answered
                    last = (sent + answered) or last
        roles[name] = row
    return roles


def _journal_usage(workflow, result):
    """Read reconciled charges once, including interrupted and unmeasured calls: each role's
    row, the lead's sessions and the roles a session of which failed."""
    from myrmidon.orchestration.roles import RoleResult

    roles = {}
    counts = ("prompt_tokens", "completion_tokens", "new_tokens", "cached_tokens")
    for name in ("lead", "critic", "operator"):
        route = getattr(workflow, name)
        roles[name] = dict(model=route.model, endpoint=route.endpoint, episodes=0, calls=0,
                           **dict.fromkeys(counts, 0))
    lead = []
    failed = set()
    events = workflow.journal.events()[result.lead_events_before:]
    assigned = {e["assignment_id"] for e in events if e["kind"] == "role_assignment"}
    for event in events:
        if event["kind"] != "role_result" or event["assignment_id"] not in assigned:
            continue
        reply = RoleResult(**event["result"])
        row = roles[event["role"]]
        row["calls"] += reply.calls
        row["episodes"] += 1
        usage = {key: reply.usage.get(key, 0) for key in counts}
        for key in counts:
            row[key] += usage[key]
        if reply.outcome == "failed":
            failed.add(event["role"])
        if event["role"] == "lead":
            lead.append(dict(episode_id=reply.transcript_ref, stop_reason=reply.stop,
                             model_retries=0, **usage))
    return roles, lead, failed


def _workflow_summary(directory, workflow, result):
    """(each role's usage, the lead's sessions, whether a session failed): of a role run in
    this process from its transcripts, of any other from the study's journal."""
    from myrmidon.server.agent.loop import StopReason

    here = {name for name, agent in workflow.agents.items() if agent.in_process}
    kept = _transcript_usage(directory, workflow, result)
    charged, lead, ended = _journal_usage(workflow, result)
    sessions = [*result.lead_episodes, *result.operator_episodes,
                *(result.critic_verdicts if "critic" in here else [])]
    failed = bool(ended - here) or any(s.stop_reason == StopReason.MODEL_ERROR for s in sessions)
    if "lead" in here:
        lead = [e.model_dump(mode="json", include={
            "episode_id", "stop_reason", "prompt_tokens", "completion_tokens", "new_tokens",
            "cached_tokens", "error", "error_status", "error_body", "model_retries"},
            exclude_none=True) for e in result.lead_episodes]
    return {name: (kept if name in here else charged)[name] for name in kept}, lead, failed


def _role_settings(config: str, runner: str):
    """(each role's settings, the harness each runs in): the project's or machine's
    ``[roles]``, else those of the file ``--config`` names, with ``--runner`` in place of
    every harness. A role, harness, skill or setting the harness does not read is refused
    here, before a study is made or a model is asked; what a harness checks of itself (the
    Codex binary, model and effort) is refused where the role's agent is made, once the
    study is."""
    from pydantic import ValidationError

    from myrmidon.config import MyrmidonConfig, RoleSettings
    from myrmidon.errors import ConfigError
    from myrmidon.server.agent.workflow import ROLES, check_harness, check_roles

    try:
        stated = (MyrmidonConfig.from_file(config) if config else MyrmidonConfig.load()).roles
        if runner:
            check_harness(runner)
        check_roles(stated, runner)
    except ValidationError as exc:
        typer.echo("error: " + "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
        raise typer.Exit(2) from None
    except ConfigError as exc:
        typer.echo(f"error: {exc}")
        raise typer.Exit(2) from None
    settings = {role: stated.get(role, RoleSettings()) for role in ROLES}
    return settings, {role: runner or held.harness for role, held in settings.items()}


def _workflow_counts(ws):
    from myrmidon.core.mandate import read_mandate
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.orchestration.continuation import RECOVERY_FILE, State
    from myrmidon.orchestration.position import LedgerView, run_positions

    mandate = read_mandate(ws) if ws else None
    state = State(ws.state_dir / RECOVERY_FILE, mandate.digest) if mandate else None
    jobs = existing_jobstore(ws) if ws else None
    runs = run_positions(LedgerView.read(ws), jobs.list() if jobs else []) if ws else []
    latest = {r.stage: r for r in runs}
    chain = state.chain if state else {}
    return {"stages_completed": sum(r.state == "collected, unmeasured" for r in latest.values()),
            "walltime_continuations": sum(r.continues and r.submission in chain for r in runs),
            "identical_reruns": sum(state.reruns.values()) if state else 0,
            "fixes_used": state.fixes if state else 0}


@app.command("workflow", hidden=True)
def agent_workflow(
    question: str = typer.Argument("", help="the study's question; with --spec, its aim; "
                                   "a study is made when the project holds none"),
    runner: str = typer.Option(
        "", "--runner", help="run every role in this harness, native, pi or codex, in place "
        "of the one its [roles] settings name (default native)"),
    spec: str = typer.Option("", "--spec", help="a study spec (spec.yaml): build the study "
                             "it states in the lead's place, review it, and stop for the "
                             "approval; a study is made when the project holds none"),
    resume: bool = typer.Option(False, "--resume", help="carry on the study's workflow from "
                                "the researcher's approval of its mandate"),
    reply: str = typer.Option("", "--reply", help="with --resume, your reply to the review "
                              "of the report that stopped the study: recorded as your "
                              "decision, then the lead revises once and the report is "
                              "reviewed once more"),
    model: str = typer.Option("", "--model", "-m", help=MODEL_HELP),
    endpoint: str = typer.Option("", "--endpoint", "-e", help=ENDPOINT_HELP),
    critic_model: str = typer.Option("", help="model for both independent reviews"),
    critic_endpoint: str = typer.Option("", help="endpoint for both independent reviews, or "
                                        "'none' to use the model provider directly"),
    operator_model: str = typer.Option("", help="model for a stopped stage's diagnostic"),
    operator_endpoint: str = typer.Option("", help="endpoint for a stopped stage's diagnostic, "
                                          "or 'none' to use the model provider directly"),
    max_turns: int | None = typer.Option(None, help="model calls one lead session may make "
                                         "(default: [roles.lead.limits], else 40)"),
    study: str = typer.Option("", "--study", help="study to work in; needed when the "
                              "project holds studies (with --resume, default: active)"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
    mock: bool = typer.Option(False, "--mock", help="prepare with this machine's engines and "
                              "simulate every booked run: nothing is booked"),
) -> None:
    """One study from its question to its report, unattended, between two independent
    reviews (for scripts). The study it works in, new or existing, is named on stderr first.

    A lead session prepares the study and a fresh critic reviews the proposal; the run ends
    there for the researcher to approve the mandate. With --resume the lead carries on to a
    drafted report, which a fresh referee reviews. Printed as one JSON object: the status,
    whether it awaits approval, whether the study states a guided design, how its report
    stands, each review's verdict (with the digest it read, whether it saw the figures, why
    an answer was unread, whether it is superseded, and its tokens), the lead's phases and
    the study.

    Exit code: 0 completed; 4 the researcher is needed (the approval, or what a review
    could not pass); 1 stopped short; 3 the model or its endpoint failed. 2 is a usage
    error, as for every command.
    """
    import json

    from myrmidon.errors import MyrmidonError
    from myrmidon.server.agent.session import run_transcripts
    from myrmidon.server.agent.workflow import HARNESSES, WorkflowRunner, check_taken

    if not (question or spec or resume):
        typer.echo("error: give the study's question, or its spec (--spec)")
        raise typer.Exit(2)
    if reply:
        from myrmidon.cli.loop import inside_agent

        if not resume:
            typer.echo("error: --reply answers a review of a study carried on with --resume")
            raise typer.Exit(2)
        if client := inside_agent():
            typer.echo(f"refused: this shell is inside {client}. A reply to a review is the "
                       "researcher's own, given at a terminal")
            raise typer.Exit(2)
    settings, harnesses = _role_settings(config, runner)
    lead, critic, operator = settings["lead"], settings["critic"], settings["operator"]
    try:
        for role, named in (("lead", endpoint), ("critic", critic_endpoint),
                            ("operator", operator_endpoint)):
            check_taken(role, harnesses[role], endpoint=named)
    except MyrmidonError as exc:
        typer.echo(f"error: {exc}")
        raise typer.Exit(2) from None
    # a lead whose harness reads no endpoint resolves none, and remembers no choice
    endpoints = "endpoint" in HARNESSES[harnesses["lead"]].takes
    chosen = agent_endpoint(endpoint or lead.endpoint or "") if endpoints else None
    critic_endpoint, operator_endpoint = (
        agent_endpoint(name) if name else None for name in (
            critic_endpoint or critic.endpoint, operator_endpoint or operator.endpoint))
    model = agent_model(model or lead.model or "", chosen,
                        remember=endpoints and bool(model or not lead.model))
    try:
        ctx, standing = (loop_context(study, config, mock), "existing") if resume \
            else _workflow_context(question, spec, study, config, mock)
        typer.echo(f"study: {ctx.workspace.root} ({standing})", err=True)
        if spec and not question:
            from myrmidon.core.study_spec import read_spec

            question = read_spec(Path(spec)).aim
        directory = run_transcripts(ctx)
        workflow = WorkflowRunner(
            model, ctx, transcript_dir=directory, max_turns=max_turns, endpoint=chosen,
            critic_model=critic_model or critic.model,
            operator_model=operator_model or operator.model,
            critic_endpoint=critic_endpoint, operator_endpoint=operator_endpoint,
            spec=Path(spec) if spec and not resume else None, harnesses=harnesses)
        result = workflow.run(question, resume=resume, reply=reply)
    except MyrmidonError as exc:
        typer.echo(f"error: {exc}")
        raise typer.Exit(2) from None
    roles, sessions, failed = _workflow_summary(directory, workflow, result)
    typer.echo(json.dumps({
        "status": result.status, "awaits_approval": result.awaits_approval,
        "guided": result.guided, "report_status": result.report_status,
        "verdicts": [v.model_dump(mode="json", include={
            "checkpoint", "decision", "issues", "digest", "visual_inspection", "unread",
            "superseded", "prompt_tokens", "completion_tokens", "error"}, exclude_none=True)
            for v in result.critic_verdicts],
        "lead_episodes": sessions,
        "workspace": result.workspace, "blocker": result.blocker,
        "live_job_ids": result.live_job_ids,
        "execution_digest": result.execution_digest,
        **({"reply": {"recorded": result.reply_recorded, **({} if result.reply_recorded else {
            "reason": "the workflow stopped before it read the review the reply answers "
                      "(blocker); give the reply again once that review stops the study"})}}
           if reply else {}),
        "roles": roles, **_workflow_counts(ctx.workspace)}))
    raise typer.Exit(3 if failed else WORKFLOW_EXIT_CODES[result.status])


def _workflow_context(question: str, spec: str, study: str, config: str, mock: bool):
    """The study named, else one made for the question or spec in a project that holds none,
    with its booked runs simulated when asked; and whether it is new or existing. A project
    that holds studies is asked which one: the active one may not be the one meant."""
    from myrmidon.core.studies import free_name, project_dir, studies_dir
    from myrmidon.core.study_spec import read_spec
    from myrmidon.execution.simulated import simulated_runs
    from myrmidon.orchestration.lab import render_cards, study_cards
    from myrmidon.orchestration.study import StudyCreateRequest, create_study

    stated = read_spec(Path(spec)) if spec else None
    ctx = agent_context(study, config=config_file(config))
    root = studies_dir(ctx)
    if not study and (held := study_cards(
            root, origin=str(project_dir()), ctx=ctx,
            active=ctx.workspace.root if ctx.workspace else None)):
        typer.echo(f"error: this project already holds studies under {root}; say which to use")
        typer.echo(render_cards(held))
        typer.echo(f"  --study {root}/NAME   — work in one of them\n"
                   "  myrmidon study create NAME --description '…', then --study NAME   "
                   "— start a new one")
        raise typer.Exit(2)
    standing = "existing" if ctx.workspace else "new"
    if ctx.workspace is None:
        if stated is not None:
            name = "-".join(filter(None, [(stated.system.source.pdb or "").lower(),
                                          stated.design.kind,
                                          getattr(stated.design, "state", None)]))
            description = stated.aim
        else:
            name = "workflow"
            if (root / name).exists():
                name = free_name(root, name)
            description = question
        made = create_study(ctx, StudyCreateRequest(name=name, description=description))
        if not made.ok:
            typer.echo(f"error: {made.summary}")
            raise typer.Exit(2)
    return simulated_runs(ctx) if mock else ctx, standing


def agent_model(model: str, endpoint: str | None, remember: bool = True) -> str:
    """The model asked for, else the one used last on this endpoint. Remembered for next
    time unless ``remember`` is False (a tick's wake chooses nothing for the user)."""
    from myrmidon.server.agent.session import load_prefs, save_prefs

    prefs = load_prefs()
    previous_endpoint = None if prefs.endpoint == DIRECT_PROVIDER else prefs.endpoint
    current_endpoint = None if endpoint == DIRECT_PROVIDER else endpoint
    chosen = model or (prefs.model if previous_endpoint == current_endpoint else None)
    if not chosen:
        typer.echo("no model chosen: pass --model (`myrmidon endpoints --json` lists what each "
                   "endpoint serves)")
        raise typer.Exit(2)
    if remember and (chosen != prefs.model or endpoint != prefs.endpoint):
        save_prefs(endpoint, chosen)
    return chosen


@app.command("endpoints", hidden=True)
def endpoints_cmd(
    as_json: bool = typer.Option(False, "--json", help="machine-readable, for a client "
                                 "that registers the endpoints as model providers: each "
                                 "one's base URL, key variable and the models it serves "
                                 "(cached a day), and the secrets file's path. Never a key"),
    refresh: bool = typer.Option(False, "--refresh", help="with --json: ask each endpoint "
                                 "for its models again"),
) -> None:
    """The named model endpoints (endpoints.toml beside the machine config), and whether
    each one's key variable is set in this shell. Never prints a key."""
    import os

    from myrmidon.server.endpoints import EndpointError, endpoints_path, load_endpoints

    path = endpoints_path()
    try:
        endpoints = load_endpoints(path)
    except EndpointError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from None
    if as_json:
        import json

        from myrmidon.server.endpoints import apply_secrets, cached_models, secrets_path

        apply_secrets()  # this process only: the models list needs the key
        typer.echo(json.dumps({
            "secrets": str(secrets_path()),
            "endpoints": [
                {"name": name, "api_base": ep.api_base, "key_env": ep.key_env,
                 "key_set": bool(os.environ.get(ep.key_env)),
                 "context_window": ep.context_window,
                 "models": cached_models(ep, refresh=refresh)}
                for name, ep in sorted(endpoints.items())],
        }))
        return
    if not endpoints:
        typer.echo(f"no endpoints defined ({path} absent or empty). One per server:\n\n"
                   "  [endpoints.NAME]\n  api_base = \"https://host/v1\"\n"
                   "  key_env = \"NAME_API_KEY\"   # the variable, not the key")
        return
    typer.echo(f"{path}:")
    for name, ep in sorted(endpoints.items()):
        state = "set" if os.environ.get(ep.key_env) else "NOT SET"
        typer.echo(f"  {name:<16} {ep.api_base}   ${ep.key_env} {state}")
