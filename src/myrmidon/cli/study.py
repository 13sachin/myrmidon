"""The lab and its studies at a terminal: every study and what waits on a person
(`studies`, `attention`); and named commands that are one tool call: study create and open,
plan show (the mandate and the trace), input sets listed and shown."""

from __future__ import annotations

import typer

from myrmidon.cli._app import (
    CONFIG_HELP,
    PANEL_WORK,
    app,
    call_and_exit,
    config_file,
    studies_root_path,
    tool_context,
)

study_app = typer.Typer(
    help="Studies: one question each, with its directory, its ledger, and which is active.",
    no_args_is_help=True,
)


app.add_typer(study_app, name="study", rich_help_panel=PANEL_WORK)


# `workspace` is an alias for `study`, so existing scripts keep working; hidden so the
# help lists one word for it
app.add_typer(study_app, name="workspace", hidden=True)


def _lab(all_studies: bool, config: str):
    """(the studies root, the project whose studies are shown — None for all —, the study
    the active pointer names for this project)."""
    from pathlib import Path

    from myrmidon.config import MyrmidonConfig
    from myrmidon.core.studies import active_workspace_path, project_dir
    from myrmidon.core.tool import ToolContext

    ctx = ToolContext(config=config_file(config) or MyrmidonConfig.load())
    root = studies_root_path(ctx.config)
    return dict(studies_root=root, origin=None if all_studies else str(project_dir()),
                active=active_workspace_path(root, Path.cwd()), ctx=ctx)


@app.command("studies", rich_help_panel=PANEL_WORK)
def studies(
    all_studies: bool = typer.Option(False, "--all", help="every study under the studies "
                                     "root, other projects' and those recording none too"),
    scratch: bool = typer.Option(True, "--scratch/--no-scratch", help="with the studies "
                                 "under _scratch/ (shown with ~)"),
    as_json: bool = typer.Option(False, "--json", help="the cards as JSON"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
) -> None:
    """Every study of this project, those waiting on you first: what each asks, how far it
    ran, what it measured, its live jobs and what it waits on.

    Read from each study's own records, jobs as last recorded: no scheduler is asked, no
    model, and nothing is written. `myrmidon status --study PATH` opens one; `myrmidon study
    create NAME` makes one."""
    import json

    from myrmidon.orchestration.lab import render_cards, study_cards

    cards = study_cards(scratch=scratch, **_lab(all_studies, config))
    typer.echo(json.dumps([c.model_dump(mode="json") for c in cards], indent=2) if as_json
               else render_cards(cards))


@app.command("attention", rich_help_panel=PANEL_WORK)
def attention(
    all_studies: bool = typer.Option(False, "--all", help="across every study under the "
                                     "studies root"),
    scratch: bool = typer.Option(True, "--scratch/--no-scratch", help="with the studies "
                                 "under _scratch/"),
    as_json: bool = typer.Option(False, "--json", help="the items as JSON"),
    config: str = typer.Option("", "--config", help=CONFIG_HELP),
) -> None:
    """What waits on you across this project's studies: a mandate to approve, a question to
    answer, a finding to accept or resolve; each with its record and the command that
    answers it, which is named here and never run.

    Read from each study's own records: no scheduler is asked and nothing is written. An
    empty queue is an answer: `myrmidon studies` shows what is running."""
    import json

    from myrmidon.orchestration.lab import attention_items, render_attention

    items = attention_items(scratch=scratch, **_lab(all_studies, config))
    typer.echo(json.dumps([i.model_dump(mode="json") for i in items], indent=2) if as_json
               else render_attention(items))


@study_app.command("create")
def study_create(
    name: str = typer.Argument(..., help="short study name; it becomes the directory "
                               "under studies_root, and may name subdirectories "
                               "('_scratch/try-3' — where smoke runs belong)"),
    description: str = typer.Option(..., "--description", help="one line: what this "
                                    "study is for. It is the first thing in the ledger."),
) -> None:
    """Create a study under studies_root and make it the active one.

    NAME may contain slashes: `_scratch/tests/acetone` puts the workspace where
    `myrmidon doctor` expects a throwaway run to be.
    """
    call_and_exit("study_create", {"name": name, "description": description})


@study_app.command("open")
def study_open(
    path: str = typer.Argument("", help="path to an existing workspace; empty: report "
                               "the active one"),
) -> None:
    """Make a workspace active — or, with no path, say where the active one stands."""
    call_and_exit("study_open", {"path": path})


protocol_app = typer.Typer(
    help="Input sets: source-bearing parameter recipes for runs outside a mandate's "
         "stages, layered engine < site < project; a stage's values are its template's.",
    no_args_is_help=True,
)


app.add_typer(protocol_app, name="inputset", hidden=True)


plan_app = typer.Typer(
    help="What this study set out to do and what it did: the mandate and the trace.",
    no_args_is_help=True,
)


app.add_typer(plan_app, name="plan", hidden=True)


@plan_app.command("show")
def plan_show(
    workspace: str = typer.Option("", "--study", "-s", help="study directory"),
    detail: bool = typer.Option(False, "--detail", help="with what the engines are told per "
                                "stage, the locks, the measuring calls, the recovery terms "
                                "and the full digest"),
) -> None:
    """The study's mandate as the researcher approved it, beside its protocol as it stands and
    what its jobs booked, then the trace: every call the ledger records, with its outcome,
    its files and its job."""
    from myrmidon.core import mandate as mandates
    from myrmidon.core.evidence import study_decisions
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import spent_under_mandates
    from myrmidon.orchestration.report import trace_lines

    ctx = tool_context(workspace)
    ws = ctx.workspace
    mandate = mandates.read_mandate(ws)
    if mandate is None:
        typer.echo("this study has no mandate — the agent writes one with mandate_write")
    else:
        from myrmidon.orchestration.protocol import compiled

        spec = read_protocol(ws)
        comp = compiled(ctx, spec, mandate.locks)
        spent = spent_under_mandates(ws, mandates.approved_digests(ws), ctx.backend,
                                     ctx.config.compute)
        typer.echo(mandates.render(mandate, spec, comp=comp, spent=spent, detail=detail,
                                   decided=[d for _, d in study_decisions(ws.ledger.events())],
                                   concise=not detail))
    typer.echo("")
    typer.echo("TRACE")
    for line in trace_lines(ws.ledger.events()) or ["(nothing has run)"]:
        typer.echo(line)


@protocol_app.command("list")
def protocol_list() -> None:
    """Every input set this machine can see, with the layer it was found in."""
    from myrmidon.cli.cli_call import render_protocol_list
    from myrmidon.core.tool import REGISTRY

    ctx = tool_context("")
    obs = REGISTRY.call("catalog_lookup", ctx, {"kind": "inputset", "query": ""})
    typer.echo(render_protocol_list(obs) if obs.ok else obs.summary)
    raise typer.Exit(0 if obs.ok else 1)


@protocol_app.command("show")
def protocol_show(
    inputset: str = typer.Argument(..., help="inputset id, from `myrmidon inputset list`"),
) -> None:
    """One input set: every value, why it is that value, what it refuses to supply, and
    the sources behind it. Rendering it into a real file is `call inputset_apply`."""
    from myrmidon.cli.cli_call import render_protocol
    from myrmidon.core.tool import REGISTRY

    ctx = tool_context("")
    obs = REGISTRY.call("catalog_lookup", ctx, {"kind": "inputset", "query": inputset})
    hit = next((p for p in obs.inputsets if p.id == inputset), None)
    if hit is None:
        typer.echo(f"no inputset '{inputset}' — myrmidon inputset list")
        raise typer.Exit(2)
    typer.echo(render_protocol(hit))
