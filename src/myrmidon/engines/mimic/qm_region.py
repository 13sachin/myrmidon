"""MiMiCPy's prepqm as a program: its binary and arguments, the commands it has and those it
refused, the charge it rounded, the elements it guessed, and what a selection leaves of the
region's chemistry."""

from __future__ import annotations

import re
from pathlib import Path

from myrmidon.core.contracts import define_kind
from myrmidon.core.manifest import Manifest, spans
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.mimic.view import MimicView
from myrmidon.errors import EngineNotFoundError

#: the selection commands a coupled run reads back, written beside the input
SELECTION_FILE = "sele.dat"
#: the commands prepqm's prompt dispatches (mimicpy/cli/prepqm.py). 'view' and 'help' only
#: print, and 'q'/'quit' end the input, which the tool appends itself
SELECTION_COMMANDS = ("add", "add-bound", "delete", "clear")
#: prepqm sums the selected atoms' topology charges into &SYSTEM CHARGE, and says so on
#: stderr when the sum is not an integer to two decimals (mimicpy/core/prepare.py)
_ROUNDED = re.compile(r"Total charge of QM region is (-?[\d.]+(?:e-?\d+)?), Rounding")
#: a row of the table prepqm prints for atom types it guessed an element for
_GUESSED_ROW = re.compile(r"^\|\s*(\S+)\s*\|\s*([A-Z][a-z]?)\s*\|\s*$")


class PotentialTableError(ValueError):
    """The ``-pp`` file is absent, unreadable or not the six-column table prepqm reads."""


def parse_pp_info(path: Path) -> dict[str, str]:
    """Prepqm's table, keyed by element.column, with values as written. The columns and
    comment syntax are those read by MiMiCPy core/prepare.py; ambiguous rows are unread."""
    columns = ("pp_name", "pp_bound_name", "labels", "lmax", "loc")
    values = {}
    try:
        lines = path.read_text().splitlines()
    except (OSError, ValueError) as exc:  # a missing path, or table text given as the path
        raise PotentialTableError(f"pp_info is not a readable table file: {exc}") from exc
    for number, line in enumerate(lines, 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) != 6:
            raise PotentialTableError(f"pseudopotential row {number}: expected six columns")
        element, *row = fields
        for column, value in zip(columns, row, strict=True):
            key = f"{element}.{column}"
            if key in values and values[key] != value:
                raise PotentialTableError(f"pseudopotential row {number}: ambiguous {element}")
            values[key] = value
    return values


define_kind("pp_info", parse_pp_info, lookup=lambda values, key: values.get(key))


def mimicpy_bin(ctx: ToolContext) -> str:
    info = ctx.engines.get("mimicpy")
    if info is None or not info.available:
        raise EngineNotFoundError("mimicpy", info.hint if info else "")
    return info.path


def prepqm_argv(binary: str, view: MimicView, coords: Path, stage: Path, qm_group: str,
                padding_nm: float, data_dir: str | None, template: Path | None,
                pp_info: Path | None, atomtypes_map: dict[str, str]) -> list[str]:
    """The prepqm command that writes the region into ``stage`` from the system as MiMiC
    reads it (its view); a map of atom types to elements is written beside it as prepqm's
    two-column non-standard atom types file."""
    argv = [binary, "prepqm", "-top", str(view.topology), "-coords", str(coords),
            "-out", "cpmd.inp", "-ndx", "index.ndx", "-qma", qm_group,
            "-path", str(stage.resolve()), "-pad", str(padding_nm)]
    if data_dir:
        argv += ["-ff", data_dir]  # where the topology's #include'd .ff live
    if template is not None:
        argv += ["-inp", str(template)]
    if pp_info is not None:
        argv += ["-pp", str(pp_info)]
    if atomtypes_map:
        nsa = stage / "atomtypes.dat"
        nsa.write_text("".join(f"{t} {e}\n" for t, e in atomtypes_map.items()))
        argv += ["-nsa", str(nsa)]
    return argv


def unknown_commands(selections: list[str]) -> list[str]:
    """The selection commands prepqm does not have: it reads an unknown one, prints that it
    is invalid and carries on, so a verb such as 'rm' leaves its atoms in the region with
    exit 0 (MiMiCPy 0.3.0)."""
    unknown = []
    for cmd in selections:
        verb, _, rest = cmd.strip().partition(" ")
        verb = verb.lower()
        if verb not in SELECTION_COMMANDS or (verb == "clear") == bool(rest.strip()):
            unknown.append(cmd)
    return unknown


# What prepqm prints when it skips a command: it prints the error and goes on to write the
# region from the commands it did apply, exit 0 (tests/fixtures/mimicpy/
# prepqm_rejected_commands.out). Each line follows the prompt of the command it rejects.
_REJECTION = re.compile(
    r"is an invalid command!|did not return any atoms|is not a valid (?:selection keyword"
    r"|logical operator|boolean operator)|bracket is missing in selection|selection cannot "
    r"be empty|were not found in the coordinates file"
)


def rejected_commands(stdout: str, selections: list[str]) -> list[tuple[str, str]]:
    """(command, prepqm's message) for each command prepqm printed an error for and skipped.

    After the line inviting a selection, every prompt '> ' is followed by what that command
    printed, so the n-th segment belongs to the n-th command."""
    _, _, prompts = stdout.partition("Please enter selection below")
    segments = prompts.split("\n", 1)[-1].split("> ")[1:]
    out = []
    for i, segment in enumerate(segments):
        message = segment.strip().splitlines()[0] if segment.strip() else ""
        if _REJECTION.search(message):
            out.append((selections[i] if i < len(selections) else "?", message))
    return out


def rounded_charge(output: str) -> float | None:
    """The non-integer sum prepqm says it rounded into &SYSTEM CHARGE; None when it did not."""
    found = _ROUNDED.search(output)
    return float(found.group(1)) if found else None


def guessed_elements(output: str) -> dict[str, str]:
    """Atom type -> the element prepqm guessed for it, from the table it prints for types the
    topology gives no atomic number (tests/fixtures/mimicpy/prepqm_acetone.err)."""
    _, _, table = output.partition("They were guessed as follows")
    return {m.group(1): m.group(2) for line in table.splitlines()
            if (m := _GUESSED_ROW.match(line.strip())) and m.group(1) != "Atom"}


def raw_selections(manifest: Manifest | None, view: MimicView, commands: list[str],
                   data_dir: str | None, atomtypes: dict[str, str]
                   ) -> tuple[list[dict], list[Finding]]:
    """Report each command through MiMiCPy's selector and the manifest's residue labels.

    The engine supplies ordinals, whose names must match the manifest before any label
    is attached. Missing evidence is reported per command, never guessed from its text.
    """
    from myrmidon.analysis.selection import _residue_rows

    rows, findings = [], []

    def unread(command, reason):
        rows.append({"command": command, "status": "unresolved", "reason": reason})
        findings.append(Finding(id="QM_SELECTION_UNVERIFIED", message=reason,
                                details={"command": command}))

    if manifest is None or manifest.status != "resolved":
        for command in commands:
            unread(command, "No resolved manifest is available for the command's atom labels.")
        return rows, findings
    try:
        from mimicpy import Mpt
        from mimicpy.utils.errors import MiMiCPyError
    except ImportError as exc:
        # No data lost: each command retains its unresolved status and failure finding.
        for command in commands:
            unread(command, str(exc))
        return rows, findings
    try:
        topology_atoms = Mpt.from_file(str(view.topology), gmxdata=data_dir,
                                      nonstandard_atomtypes=atomtypes)
    except (OSError, ValueError, MiMiCPyError) as exc:
        # No data lost: each command retains the topology reader's failure finding.
        for command in commands:
            unread(command, str(exc))
        return rows, findings
    for command in commands:
        verb, _, expression = command.strip().partition(" ")
        if verb == "clear":
            rows.append({"command": command, "status": "resolved", "spans": [], "residues": []})
            continue
        try:
            selected = topology_atoms.select(expression)
            atoms = [int(a) for a in selected.index]
            if any((held := manifest.atom(int(a))) is None or
                   (held[1].name, held[1].resname) != (row["name"], row["resname"])
                   for a, row in selected.iterrows()):
                raise ValueError("The engine's selected atom identities differ from the manifest.")
        except (ValueError, KeyError, MiMiCPyError) as exc:
            # No data lost: the command's failed selection is returned as a finding.
            unread(command, str(exc))
            continue
        residues = list(_residue_rows(manifest, set(atoms)))
        labels = [r.label or f"{r.resname} {r.number}" for r, _ in residues]
        rows.append({"command": command, "status": "resolved", "spans": spans(atoms),
                     "residues": labels})
        if re.search(r"\bresid\b", expression):
            mismatches = []
            for residue, members in residues:
                deposited = re.search(r"(-?\d+[A-Za-z]?)$", residue.label or "")
                engine_numbers = sorted({int(selected.loc[a, "resid"]) for a in members})
                if deposited and any(str(n) != deposited[1] for n in engine_numbers):
                    mismatches.append({"deposit": residue.label, "engine_resid": engine_numbers})
            if mismatches:
                findings.append(Finding(id="QM_SELECTION_NUMBERING",
                    message="The command uses engine residue numbers that differ from the deposit.",
                    details={"command": command, "residues": mismatches}))
    return rows, findings
