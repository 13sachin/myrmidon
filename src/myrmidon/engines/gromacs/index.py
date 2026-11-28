"""gmx make_ndx: the index it writes, its account of its commands and the groups an index
file holds.

make_ndx reads its commands from a prompt and carries on past one it cannot apply: it prints
the error and writes the index from the rest, exit 0, and a group number that shifted under
an earlier failure silently names the wrong group (tests/fixtures/gromacs/make_ndx_missing_group.*).
So the commands' output is read prompt by prompt, and the groups are reported from the
written index, never from what was asked."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import ToolContext, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.gromacs.common import run_gmx, tail
from myrmidon.engines.gromacs.run import gmx_error
from myrmidon.engines.inputs import resolve_in_ws, stage_output

_GROUP_LINE = re.compile(r"^\s*(\d+)\s+(.+?)\s*:\s+(\d+) atoms\s*$", re.MULTILINE)
_REJECTION = re.compile(r"Syntax error|Group is empty|does not exist|^Error", re.MULTILINE)


def ndx_groups(text: str) -> list[tuple[str, list[int]]]:
    """(name, atom numbers) for every group of a .ndx file, in order."""
    groups: list[tuple[str, list[int]]] = []
    for line in text.splitlines():
        s = line.split(";")[0].strip()
        if s.startswith("["):
            groups.append((s.strip("[] "), []))
        elif s and groups:
            groups[-1][1].extend(int(x) for x in s.split())
    return groups


def rejected_ndx_commands(stdout: str, commands: list[str]) -> list[tuple[str, str]]:
    """(command, make_ndx's message) for each command make_ndx printed an error for.
    The listing comes first; after it, each prompt '> ' is followed by its command's output."""
    segments = re.split(r"^> ", stdout, flags=re.MULTILINE)[1:]
    out = []
    for i, segment in enumerate(segments[: len(commands)]):
        m = _REJECTION.search(segment)
        if m:
            line = segment[m.start():].splitlines()[0].strip()
            out.append((commands[i], line))
    return out


_QUOTED = re.compile(r'"([^"]+)"')


def resolve_repeated_names(commands: list[str], groups: list[tuple[str, list[int]]]
                           ) -> tuple[list[str], list[str]]:
    """(the commands with each quoted group name that several groups share, all holding the
    same atoms, replaced by the first one's number; what was replaced). GROMACS's default
    groups repeat a name for one set of atoms (a ligand's residue and its molecule, an
    ion's), and make_ndx refuses the name as ambiguous; names whose groups differ are left
    for make_ndx to refuse. Only commands before the first that renumbers or renames groups
    (del, keep, name) are read against the listing; the rest go as written."""
    by_name: dict[str, list[int]] = {}
    for i, (name, _) in enumerate(groups):
        by_name.setdefault(name.lower(), []).append(i)
    said: list[str] = []

    def number(m: re.Match) -> str:
        found = by_name.get(m.group(1).lower(), [])
        if len(found) > 1 and len({tuple(groups[i][1]) for i in found}) == 1:
            said.append(f'"{m.group(1)}" -> group {found[0]} (groups {found} hold the same '
                        "atoms)")
            return str(found[0])
        return m.group(0)

    out: list[str] = []
    for i, c in enumerate(commands):
        if c.split()[:1] and c.split()[0] in ("del", "keep", "name"):
            return [*out, *commands[i:]], said
        out.append(_QUOTED.sub(number, c))
    return out, said


class IndexGroup(BaseModel):
    number: int
    name: str
    atoms: int


def listed_groups(ctx: ToolContext, source: list[str], stage: Path, name: str
                  ) -> list[tuple[str, list[int]]]:
    """The groups GROMACS offers for ``source`` (``-f`` and, given, ``-n``), with their
    atoms: the index make_ndx writes when told nothing but q; none when it writes none."""
    probe = stage / f".{name}.groups.ndx"
    probe.unlink(missing_ok=True)
    listed = run_gmx(ctx, ["make_ndx", *source, "-o", str(probe)], cwd=stage, stdin="q\n")
    groups = ndx_groups(probe.read_text()) if listed.returncode == 0 and probe.exists() else []
    probe.unlink(missing_ok=True)
    return groups


class MakeNdxRequest(BaseModel):
    """An index of atom groups built over a structure."""

    structure: str = Field(description="structure the groups are built over (.gro/.pdb/.tpr)")
    commands: list[str] = Field(
        min_length=1,
        description="make_ndx commands, applied in order; the tool ends the input itself. "
        "'r LIG' (residue name), 'a CA' (atom name), groups joined by '&' or '|' — by "
        "number bare ('1 | 13') or by name in double quotes ('\"Protein\" | \"Other\"'; a "
        "bare name is a syntax error), 'r LYS & a NZ', 'name 20 Protein_LIG', 'del 20'. A new "
        "group takes the next number after the existing ones, and the default groups depend on "
        "what the system holds: read them from a first call rather than assuming them",
    )
    index: str | None = Field(default=None, description="existing .ndx to extend (-n)")
    output: str = Field(default="index.ndx", description="bare file name, written in stage")
    stage: str = Field(default="prep")

    @field_validator("commands")
    @classmethod
    def _no_quit(cls, v: list[str]) -> list[str]:
        commands = []
        for given in v:
            text = given.strip()
            # the whole command quoted as a string ('r LIG', "r LIG\nname 1 X"): the quote
            # is the writing's. make_ndx never reads ', and reads "X" as copying group X,
            # whose name is one word: a " around words with a space between is the writing's
            q = text[:1]
            if len(text) > 1 and q in "'\"" and text.endswith(q) and q not in text[1:-1] \
                    and (q == "'" or any(ch.isspace() for ch in text[1:-1])):
                text = text[1:-1]
            commands += [c.strip() for c in text.splitlines() if c.strip()]
        while commands and commands[-1] == "q":  # the end the tool writes itself
            commands.pop()
        if "q" in commands:
            raise ValueError("leave out 'q': the tool ends make_ndx's input itself, and a "
                             "'q' before the last command drops the commands after it")
        return commands


@recorded("gmx_make_ndx", requires={"gromacs"},
          contract=Contract(consumes={"structure": ("structure", "tpr"), "index": "index"},
                            produces=(Produces("index"),)))
def make_ndx(ctx: ToolContext, params: MakeNdxRequest) -> Observation:
    """The index make_ndx writes from ``commands`` over ``structure`` (and ``index``), with
    every group as written; a command it could not apply refuses the index. The groups that
    existed before the commands are counted from its printed listing, which no library
    reads."""
    structure, commands, index = params.structure, params.commands, params.index
    output, stage_name = params.output, params.stage
    stage = ctx.workspace.stage(stage_name)
    out = stage_output(stage, output)
    source = ["-f", str(resolve_in_ws(ctx, structure))]
    if index:
        source += ["-n", str(resolve_in_ws(ctx, index))]
    args = ["make_ndx", *source, "-o", str(out)]
    sent, resolved = commands, []
    if any('"' in c for c in sent):  # the groups a quoted name could mean, as listed
        sent, resolved = resolve_repeated_names(
            sent, listed_groups(ctx, source, stage, out.name))
    proc = run_gmx(ctx, args, cwd=stage, stdin="\n".join([*sent, "q"]) + "\n")
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        why = gmx_error(proc)
        return failed("GMX_MAKE_NDX_FAILED", why, summary=f"make_ndx failed: {why}",
                      command=command,
                      log_tail=tail(proc.stdout + "\n" + proc.stderr, 40))  # the fatal error last
    listing = proc.stdout.split("\n> ", 1)[0]
    n_before = len(_GROUP_LINE.findall(listing))
    groups = [IndexGroup(number=i, name=name, atoms=len(members))
              for i, (name, members) in enumerate(ndx_groups(out.read_text()))]
    rejected = rejected_ndx_commands(proc.stdout, commands)
    for cmd in commands:  # 'name N X' on a group that does not exist is silent
        parts = cmd.split()
        if len(parts) == 3 and parts[0] == "name" and parts[1].isdigit() and not (
                int(parts[1]) < len(groups) and groups[int(parts[1])].name == parts[2]):
            rejected.append((cmd, "no group was renamed: that group number does not exist"))
    created = groups[n_before:]
    resolution = [Finding(id="NDX_NAME_RESOLVED", message="; ".join(resolved))] if resolved else []
    if rejected:
        return refused(
            [Precondition(
                id="NDX_COMMAND_REJECTED",
                message="; ".join(f"{c!r}: {m}" for c, m in rejected),
                suggestion="the index again from the commands meant, with group numbers read "
                "from `groups` (a failed command's group still counts)",
            ), *resolution],
            summary=f"make_ndx skipped {len(rejected)} of {len(commands)} command(s); "
            "the index it wrote is not the one asked for",
            command=command,
            log_tail=tail(proc.stdout, 40),
            groups=groups,
            created=created,
        )
    # a rename makes no group, so it is said with what the renamed group holds
    renamed = []
    for cmd in commands:
        parts = cmd.split()
        if len(parts) == 3 and parts[0] == "name" and parts[1].isdigit():
            number = int(parts[1])
            if number < len(groups) and groups[number].name == parts[2]:
                renamed.append(groups[number])
    # GROMACS matches a group's name whatever its case; its default groups repeat a name for
    # one set of atoms (a residue and its molecule), which any of them means alike
    held: dict[str, set[tuple[int, ...]]] = {}
    for name, members in ndx_groups(out.read_text()):
        held.setdefault(name.lower(), set()).add(tuple(members))
    repeated = sorted({g.name for g in groups if len(held[g.name.lower()]) > 1})
    return Observation(
        ok=True,
        summary=f"index with {len(groups)} groups; made "
        + (", ".join(f"{g.number} {g.name} ({g.atoms} atoms)" for g in created) or "none")
        + ("; renamed " + ", ".join(f"{g.number} to {g.name} ({g.atoms} atoms)"
                                    for g in renamed) if renamed else ""),
        command=command,
        artifacts=[ArtifactRef.from_path(out, "index", root=ctx.workspace.root)],
        groups=groups,
        created=created,
        findings=[*([Finding(
            id="NDX_GROUP_NAME_REPEATED",
            message="groups holding different atoms are named " + ", ".join(repeated)
            + ": a run parameter naming it takes the first, whatever the others hold",
            suggestion="build the index again with one group per name")] if repeated else []),
            *resolution],
    )
