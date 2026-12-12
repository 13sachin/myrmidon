"""The study spec at a terminal: a starting spec written, its fields checked, and its table
shown."""

from __future__ import annotations

from pathlib import Path

import typer

from myrmidon import knowledge
from myrmidon.cli._app import PANEL_WORK, app, tool_context
from myrmidon.core.study_spec import workflow_data

spec_app = typer.Typer(help="A study spec (spec.yaml): start one, check it, show its fields.",
                       no_args_is_help=True)
app.add_typer(spec_app, name="spec", rich_help_panel=PANEL_WORK)

SPEC_HELP = "the spec file (default: spec.yaml here)"

#: a starting spec of each design by name, every value one to replace with the study's own:
#: those the workflow packages ship (``<package>/specs/``), then the framework's
STARTS = {path.stem: path for path in reversed(
    workflow_data("specs", "*.yaml") + sorted((Path(knowledge.__file__).parent / "specs")
                                              .glob("*.yaml")))}
TEMPLATES = sorted(STARTS)


def _read(path: str):
    from myrmidon.core.study_spec import SPEC_FILE, read_spec
    from myrmidon.errors import MyrmidonError

    try:
        return read_spec(Path(path or SPEC_FILE))
    except MyrmidonError as exc:
        typer.echo(f"✗ {exc}")
        raise typer.Exit(1) from None


@spec_app.command("new")
def spec_new(kind: str = typer.Argument(..., help=f"the design: {', '.join(TEMPLATES)}"),
             path: str = typer.Argument("", help=SPEC_HELP)) -> None:
    """Write a starting spec of a design, each value one to replace with the study's own;
    an existing file is kept."""
    target = Path(path or "spec.yaml")
    if kind not in TEMPLATES:
        typer.echo(f"✗ no starting spec of a {kind} design; there are {', '.join(TEMPLATES)}")
        raise typer.Exit(2)
    if target.exists():
        typer.echo(f"✗ {target} exists; name another file")
        raise typer.Exit(1)
    target.write_text(STARTS[kind].read_text())
    typer.echo(f"✓ {target}: edit it, then `myrmidon spec check {target}`")


@spec_app.command("check")
def spec_check(path: str = typer.Argument("", help=SPEC_HELP)) -> None:
    """Check the spec without building anything: each field it states wrongly, each value
    nobody decided, each design, measurement or lock this harness cannot bind yet."""
    from myrmidon.orchestration.spec import spec_problems

    problems = spec_problems(_read(path), tool_context(""))
    for problem in problems:
        typer.echo(f"✗ {problem}")
    if not problems:
        typer.echo("✓ the spec compiles: `myrmidon workflow --spec` builds it")
    raise typer.Exit(1 if problems else 0)


@spec_app.command("show")
def spec_show(path: str = typer.Argument("", help=SPEC_HELP),
              workspace: str = typer.Option("", "--study", help="the study whose decisions "
                                            "say who chose each field (default: active)"),
              criteria: bool = typer.Option(False, "--criteria", help="every criterion of "
                                            "the criteria set, not only those the study "
                                            "values itself or leaves undecided")
              ) -> None:
    """The spec's fields: each value, who decided it, the basis, and the locks."""
    from myrmidon.orchestration.spec import render_rows, spec_rows

    spec = _read(path)
    typer.echo(render_rows(spec_rows(tool_context(workspace), spec, every_criterion=criteria)))
