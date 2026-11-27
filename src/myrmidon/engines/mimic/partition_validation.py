"""Validate selection commands and preserve prepqm's own refusal evidence."""

from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.qm_region import rejected_commands, unknown_commands
from myrmidon.engines.process import Completed
from myrmidon.engines.qm import PartitionRequest
from myrmidon.engines.registry import (
    RESIDUE_NUMBERS,
    SystemView,
    renumbered_message,
    residue_number_selections,
)
from myrmidon.text import tail


def command_findings(params: PartitionRequest) -> list[Finding]:
    """Refuse a selection command prepqm does not have, before it runs: it would skip the
    command and write the region the others make, exit 0."""
    unknown = unknown_commands(params.selections)
    if not unknown:
        return []
    return [Precondition(
        id="QM_SELECTION_COMMAND_UNKNOWN",
        message=f"prepqm has no command for {unknown}: it would skip "
        f"{'it' if len(unknown) == 1 else 'them'} and write the region the other commands "
        "make. Its commands are 'add SEL', 'add-bound SEL', 'delete SEL' and 'clear'.",
        suggestion="'delete SEL' removes atoms; each command is one verb and one selection",
    )]



def renumbered_findings(params: PartitionRequest, view: SystemView) -> list[Finding]:
    """Refuse a raw command that names residues by number when the view prepqm reads numbered
    them anew: prepqm would select the view's residue of that number, not the deposit's. The
    commands the harness wrote from resolved atoms name ids, which the view never changes."""
    if RESIDUE_NUMBERS not in view.changed:
        return []
    raw = residue_number_selections(params.selections)
    if not raw:
        return []
    return [Precondition(
        id="QM_SELECTION_RESIDUE_RENUMBERED",
        message=renumbered_message(params.topology, raw),
        suggestion="components with deposit labels ({of: protein, residues: ['A:SER195']}), "
        "or selections by 'id'", needs=["components", "selections"])]

def mimicpy_error(stdout: str, stderr: str, otherwise: str) -> str:
    """What a MiMiCPy command that stopped names as the cause: the Python error it raised,
    else the last line it printed (it prints its own errors on stdout, then exits), else
    ``otherwise``."""
    raised = "Traceback" in stderr
    # its prompt ("> ") leads every line it answers a selection command with
    lines = [said for ln in (stderr if raised else stdout).splitlines()
             if (said := ln.strip().lstrip("> ")) and not ln.startswith("=====>")]
    return lines[-1] if lines else otherwise


def _kept_log(ctx, stage: Path, argv: list[str], stdout: str, stderr: str) -> dict:
    """What an engine printed, kept in ``stage`` and named: the fields a failed call carries
    so its cause can be read in full."""
    log = fresh_path(stage / "prepqm.log")
    log.write_text(f"$ {' '.join(argv)}\n--- stdout\n{stdout}\n--- stderr\n{stderr}\n")
    return {"log": ctx.workspace.relpath(log),
            "artifacts": [ArtifactRef.from_path(log, "log", root=ctx.workspace.root)]}


def output_refusal(ctx: ToolContext, params: PartitionRequest, argv: list[str],
                   proc: Completed, inp: Path, ndx: Path) -> Observation | None:
    """Why the files prepqm left are not the region asked for; None when they are."""
    rejected = rejected_commands(proc.stdout, params.selections)
    if rejected:  # the files exist, and hold the region of the commands it did not skip
        return refused(
            [Precondition(
                id="QM_SELECTION_REJECTED",
                message="; ".join(f"{cmd!r}: {msg}" for cmd, msg in rejected),
                suggestion="fix those commands and select again; a selection that matched "
                "nothing names atoms this topology does not have",
            )],
            summary=f"prepqm skipped {len(rejected)} of {len(params.selections)} selection "
            "command(s); the region it wrote is not the one asked for",
            command=argv,
            log_tail=tail(proc.stdout, 40),
            selections=params.selections,
        )
    # mimicpy can exit 0 after an internal failure, an empty region among them: judge by the
    # artifacts, not the exit code
    if proc.returncode != 0 or not inp.exists() or not ndx.exists():
        return failed(
            "MIMICPY_PREPQM_FAILED",
            mimicpy_error(proc.stdout, proc.stderr, f"exit {proc.returncode}"),
            summary=f"mimicpy prepqm failed (exit {proc.returncode}; cpmd.inp "
            f"{'written' if inp.exists() else 'missing'}, index.ndx "
            f"{'written' if ndx.exists() else 'missing'})",
            command=argv,
            log_tail=tail(proc.stderr + "\n" + proc.stdout, 40),
            selections=params.selections,
            **_kept_log(ctx, inp.parent, argv, proc.stdout, proc.stderr),
        )
    return None
