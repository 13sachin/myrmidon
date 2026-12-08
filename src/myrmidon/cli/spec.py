"""The study spec at a terminal: its fields checked, and its table shown."""

from __future__ import annotations

from pathlib import Path

import typer

from myrmidon.cli._app import PANEL_WORK, app, tool_context

spec_app = typer.Typer(help="A study spec (spec.yaml): check it, show its fields.",
                       no_args_is_help=True)
app.add_typer(spec_app, name="spec", rich_help_panel=PANEL_WORK)

SPEC_HELP = "the spec file (default: spec.yaml here)"


def _read(path: str):
    from myrmidon.core.study_spec import SPEC_FILE, read_spec
    from myrmidon.errors import MyrmidonError

    try:
        return read_spec(Path(path or SPEC_FILE))
    except MyrmidonError as exc:
        typer.echo(f"✗ {exc}")
        raise typer.Exit(1) from None


@spec_app.command("check")
def spec_check(path: str = typer.Argument("", help=SPEC_HELP)) -> None:
    """Check the spec without building anything: each field it states wrongly, each value
    nobody decided, each design, measurement or lock this harness cannot bind yet."""
    from myrmidon.orchestration.spec import spec_problems

    problems = spec_problems(_read(path))
    for problem in problems:
        typer.echo(f"✗ {problem}")
    if not problems:
        typer.echo("✓ the spec compiles: `myrmidon workflow --spec` builds it")
    raise typer.Exit(1 if problems else 0)


@spec_app.command("show")
def spec_show(path: str = typer.Argument("", help=SPEC_HELP),
              workspace: str = typer.Option("", "--study", help="the study whose decisions "
                                            "say who chose each field (default: active)")
              ) -> None:
    """The spec's fields: each value, who decided it, the basis, and the locks."""
    from myrmidon.orchestration.spec import render_rows, spec_rows

    spec = _read(path)
    ctx = tool_context(workspace)
    typer.echo(render_rows(spec_rows(ctx if ctx.workspace else None, spec)))
