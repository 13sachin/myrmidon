"""What system preparation reads back: the solvent a structure holds and how densely, what
pdb2gmx decided without being asked, the run input genion reads, and an output as an
artifact of the study."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import WATER_RESNAMES, PdbAtom


def artifact(ctx: ToolContext, path: Path, role: str) -> ArtifactRef:
    return ArtifactRef.from_path(path, role, root=ctx.workspace.root)


#: residue names that mean "this is already solvent". GROMACS' own water models plus the
#: two spellings the PDB uses.
SOLVENT_RESIDUES = frozenset({"SOL", "WAT", "HOH", "TIP3", "TIP3P", "SPC", "SPCE", "T3P"})

#: water molecules per nm³ above which a box is solvated: bulk water holds about 33, and a
#: handful of crystal waters kept in a fresh box well under 1
SOLVATED_DENSITY = 5.0


def count_solvent_residues(structure: Path) -> tuple[int, str]:
    """(how many solvent molecules the coordinate file already holds, their name).

    Read off the .gro's residue column — the same place GROMACS reads it.
    """
    seen: set[str] = set()
    name = ""
    for line in structure.read_text(errors="replace").splitlines()[2:]:
        if len(line) < 10:
            continue
        residue = line[5:10].strip().upper()
        if residue in SOLVENT_RESIDUES:
            name = residue
            seen.add(line[:10])
    return len(seen), name


def water_density(structure: Path) -> Reading[tuple[int, str, float | None]]:
    """Water count and density, with evidence when the box cannot be read."""
    read = Reading((0, "", None))
    try:
        count, name = count_solvent_residues(structure)
        lines = structure.read_text().splitlines()
    except OSError as exc:
        read.skip("structure", str(structure), str(exc))
        return read
    read.value = count, name, None
    row = lines[-1] if lines else ""
    try:
        box = [float(x) for x in row.split()]
        if len(box) not in (3, 9) or not all(map(math.isfinite, box)):
            raise ValueError("box requires three or nine fields")
    except ValueError:
        read.skip("box", row, "missing or invalid box vectors")
        return read
    volume = box[0] * box[1] * box[2]
    if volume <= 0:
        read.skip("box", row, "box has no positive volume")
    else:
        read.value = count, name, count / volume
    return read


_CHAIN = re.compile(r"Processing chain \d+ '(\S*)'")
_HIS = re.compile(r"Will use (\S+) for residue (\d+)")
_SS = re.compile(r"Linking (\w+)-(\d+) \S+ and (\w+)-(\d+) \S+")
_TERMINUS = re.compile(r"Identified residue (\S+) as a (starting|ending) terminus")
_CHARGE = re.compile(r"[Tt]otal charge( in system)?\s*[:=]?\s*(-?[\d.]+)")


def pdb2gmx_charge(text: str) -> float | None:
    """The net charge pdb2gmx reports: its total over the system when it prints one (a
    structure of several chains), else the one chain's."""
    found = _CHARGE.findall(text)
    if not found:
        return None
    totals = [q for in_system, q in found if in_system] or [q for _, q in found]
    return float(totals[-1])


def pdb2gmx_decisions(text: str) -> dict[str, list[str]]:
    """What pdb2gmx decided from its own heuristics, read from its output, by the chain it
    was processing: each histidine's tautomer (``"A:HIS15: HISD"``), each chain's termini
    (``"A:LYS1: start"``), each disulfide it linked (``"CYS6-CYS127"``, by residue number
    as pdb2gmx says it)."""
    out: dict[str, list[str]] = {"tautomers": [], "disulfides": [], "termini": []}
    chain = ""
    for line in text.splitlines():
        if m := _CHAIN.search(line):
            chain = f"{m.group(1)}:" if m.group(1) else ""
        elif m := _HIS.search(line):
            out["tautomers"].append(f"{chain}HIS{m.group(2)}: {m.group(1)}")
        elif m := _TERMINUS.search(line):
            out["termini"].append(
                f"{chain}{m.group(1)}: {'start' if m.group(2) == 'starting' else 'end'}")
        elif m := _SS.search(line):
            out["disulfides"].append(f"{m.group(1)}{m.group(2)}-{m.group(3)}{m.group(4)}")
    return out


class Pdb2gmxPromptError(ValueError):
    """An engine prompt cannot be answered by the choices supplied."""


_CHOICE_EVENT = re.compile(
    r"(?P<merge>Merge chain ending[^\n]+\[n/y\])"
    r"|(?P<processing>Processing chain \d+ '[^']*'[^\n]*\n)"
    r"|(?P<link>Link \S+-\d+ \S+-\d+ and \S+-\d+ \S+-\d+ \(y/n\) \?)"
    r"|(?P<menu>Select (?:start|end) terminus type for [^\n]+\n"
    r"(?:[ \t]*\d+: [^\n]+\n)*?[ \t]*\d+: None\r?\n)"
    r"|(?P<unknown>Select [^\n]+\n"
    r"(?:[ \t]*\d+: [^\n]+\n)*?[ \t]*\d+: None\r?\n)"
    r"|(?P<applied>(?:Start|End) terminus [^\n]+\n)"
    r"|(?P<merged>Merged chains into joint molecule definitions at \d+ places\.\r?\n)")


class Pdb2gmxAnswers:
    """Answer recorded pdb2gmx prompts from explicit choices, keeping deposited identities.

    The callable consumes output chunks, not lines: the link prompt has no newline.
    GROMACS' filter_ter places None last, so a menu is complete only at that option.
    Input atom positions (not PDB serials) identify special-bond partners within the
    molecule being processed. A merge retains the constituent chemical chains' termini.
    """

    def __init__(self, atoms: list[PdbAtom], *, termini: dict[str, dict[str, str]] | None = None,
                 disulfides: str | list[tuple[str, str]] = "as_found",
                 merge_chains: str | list[tuple[str, str]] = "no",
                 ignore_hydrogens: bool = False):
        self.atoms = [a for a in atoms if not ignore_hydrogens or a.element not in ("H", "D")]
        self.termini = termini or {}
        self.disulfides = disulfides
        self.merge_chains = merge_chains
        self.segments: list[list[PdbAtom]] = []
        self.atom_segments = []
        previous = None
        for atom in self.atoms:
            identity = (atom.chain, atom.segment)
            if identity != previous:
                self.segments.append([])
                previous = identity
            self.segments[-1].append(atom)
            self.atom_segments.append(len(self.segments) - 1)
        self.chemical_segments = [i for i, atoms in enumerate(self.segments)
                                  if any(a.resname not in WATER_RESNAMES for a in atoms)]
        self.groups = [[i] for i in self.chemical_segments]
        self.merge_all_count = max(0, len(self.groups) - 1)
        self.group = self.groups[0] if self.groups else []
        self.buffer = ""
        self.prompted: set[tuple[int, str]] = set()
        self.pending: list[tuple[int, str, str, str]] = []
        self.reported: dict[tuple[int, str], str] = {}
        self.linked: set[frozenset[str]] = set()
        self.merged: set[frozenset[int]] = set()
        self.merge_count: int | None = None

    def __call__(self, chunk: str) -> str | None:
        self.buffer += chunk
        answers = []
        while match := _CHOICE_EVENT.search(self.buffer):
            self.buffer = self.buffer[match.end():]
            event = match.lastgroup
            text = match.group()
            if event == "processing":
                number, chain = re.search(r"Processing chain (\d+) '([^']*)'", text).groups()
                index = int(number) - 1
                self.group = self.groups[index] if 0 <= index < len(self.groups) else []
                if not self.group or self.segments[self.group[0]][0].chain != chain.strip():
                    raise Pdb2gmxPromptError(f"cannot resolve {text.strip()} in the input")
            elif event == "merge":
                endpoints = re.findall(r"chain id '([^']*)', atom (\d+) ([^)]+)\)", text)
                indices = []
                for chain, number, name in endpoints:
                    index = int(number) - 1
                    atom = self.atoms[index] if 0 <= index < len(self.atoms) else None
                    if atom is None or atom.chain != chain.strip() or atom.name != name:
                        raise Pdb2gmxPromptError(f"cannot resolve merge endpoint: {text}")
                    indices.append(self.atom_segments[index])
                if len(indices) != 2 or indices[0] == indices[1]:
                    raise Pdb2gmxPromptError(f"cannot resolve distinct chemical segments: {text}")
                left, right = indices
                pair = frozenset(self.segments[i][0].chain for i in indices)
                requested = (self.merge_chains == "all" or
                             (isinstance(self.merge_chains, list) and
                              pair in map(frozenset, self.merge_chains)))
                answers.append("y\n" if requested else "n\n")
                if requested:
                    groups = [g for g in self.groups if left in g or right in g]
                    if len(groups) != 2:
                        raise Pdb2gmxPromptError(f"cannot resolve distinct input chains: {text}")
                    groups[0].extend(groups[1])
                    self.groups.remove(groups[1])
                    self.merged.add(frozenset(indices))
            elif event == "link":
                answers.append(self._link(text))
            elif event == "menu":
                answers.append(self._terminus(text))
            elif event == "applied":
                side, residue, name = re.fullmatch(
                    r"(Start|End) terminus (\S+): ([^\r\n]+)\r?\n", text).groups()
                candidates = [p for p in self.pending if p[1] == side.lower() and p[2] == residue]
                if candidates:
                    chain, side, _, _ = candidates[0]
                    self.pending.remove(candidates[0])
                    self.reported[chain, side] = name
            elif event == "merged":
                self.merge_count = int(re.search(r"at (\d+) places", text)[1])
            elif event == "unknown":
                raise Pdb2gmxPromptError(f"no answer for {text.splitlines()[0]}")
        return "".join(answers) or None

    def _terminus(self, text: str) -> str:
        side, residue = re.match(r"Select (start|end) terminus type for (\S+)", text).groups()
        candidates = []
        for segment in self.group:
            atoms = self.segments[segment]
            atom = atoms[0] if side == "start" else atoms[-1]
            if f"{atom.resname}-{atom.resseq}" == residue and (segment, side) not in self.prompted:
                candidates.append(segment)
        if not candidates:
            raise Pdb2gmxPromptError(f"cannot resolve input terminus: {text.splitlines()[0]}")
        segment = candidates[0]
        chain = self.segments[segment][0].chain
        wanted = self.termini.get(chain, {}).get(side)
        options = {name.strip(): number for number, name in
                   re.findall(r"^[ \t]*(\d+): ([^\n]+)", text, re.MULTILINE)}
        if wanted not in options:
            raise Pdb2gmxPromptError(f"{text.splitlines()[0]} (chain {chain}): requested "
                                   f"{wanted!r}; choices are {', '.join(options)}")
        self.prompted.add((segment, side))
        self.pending.append((segment, side, residue, wanted))
        return options[wanted] + "\n"

    def _link(self, text: str) -> str:
        endpoints = re.findall(r"(\S+)-(\d+) (\S+)-(\d+)", text)
        atoms = [a for segment in self.group for a in self.segments[segment]]
        labels = []
        for residue, number, name, index in endpoints:
            position = int(index) - 1
            atom = atoms[position] if 0 <= position < len(atoms) else None
            if (atom is None or atom.resname != residue or atom.resseq != int(number)
                    or atom.name != name or name != "SG" or atom.element != "S"):
                raise Pdb2gmxPromptError(f"cannot resolve a disulfide choice: {text}")
            labels.append(f"{atom.chain}:{atom.resname}{atom.resseq}{atom.icode}")
        pair = frozenset(labels)
        requested = (self.disulfides == "as_found" or
                     (isinstance(self.disulfides, list)
                      and pair in map(frozenset, self.disulfides)))
        if requested:
            self.linked.add(pair)
        return "y\n" if requested else "n\n"

    def unapplied(self) -> list[Finding]:
        """Differences from the engine's reports, including choices it never offered."""
        differences = []
        for chain, ends in self.termini.items():
            for side, wanted in ends.items():
                segments = [i for i in self.chemical_segments if self.segments[i][0].chain == chain]
                for segment in segments or [None]:
                    actual = self.reported.get((segment, side))
                    if actual != wanted:
                        differences.append(f"chain {chain} {side} terminus requested {wanted}; "
                                           f"segment {segment}; engine reported "
                                           f"{actual or 'no applied terminus'}")
        merged_labels = {frozenset(self.segments[i][0].chain for i in pair) for pair in self.merged}
        for choices, accepted, name in ((self.disulfides, self.linked, "disulfide"),
                                         (self.merge_chains, merged_labels, "chain merge")):
            if isinstance(choices, list):
                for pair in choices:
                    if frozenset(pair) not in accepted:
                        differences.append(f"requested {name} {' / '.join(pair)} was not offered")
        if self.merged and self.merge_count != len(self.merged):
            differences.append(f"requested {len(self.merged)} chain merges; engine reported "
                               f"{self.merge_count}")
        if self.merge_chains == "all" and len(self.merged) != self.merge_all_count:
            differences.append(f"requested all {self.merge_all_count} chain merges; "
                               f"engine offered {len(self.merged)}")
        return [Finding(id="BUILD_CHOICE_NOT_APPLIED", message=text,
                        suggestion="inspect the engine output and adjust the requested choices")
                for text in differences]


def genion_run_input(ctx: ToolContext, stage: Path, coords: Path, topology: Path):
    """(the .tpr genion reads, the files written for it, grompp's finished process). Rendered
    from the gromacs.genion template, with its sidecar, and preprocessed by grompp, so that no
    caller builds the scaffold by hand; the .tpr is None when grompp failed."""
    from myrmidon.engines.gromacs.common import run_gmx
    from myrmidon.engines.gromacs.mdp import render_mdp
    from myrmidon.knowledge.stage import TemplateStore, flattened

    store = TemplateStore.default()
    template = store.get("gromacs.genion")
    forms, sources = flattened(template, store)
    # every key a plain value: genion's run input reads nothing of a stage or the system
    values = {key: form.value for key, form in forms.items() if form.value is not None}
    origin = {key: f"template:{template.ref}" for key in values}
    mdp = stage / "ions.mdp"
    mdp.write_text(render_mdp(values, origin, [
        "written by myrmidon: the run input genion reads",
        f"inputset: {template.id} v{template.version}"]))
    mdp.with_name(mdp.name + ".myrmidon.json").write_text(json.dumps({
        "inputset": template.id, "protocol_version": template.version, "renders": "mdp",
        "values": values, "origin": origin, "overrides": {}, "invariants": [],
        "sources": [x.model_dump(exclude_none=True) for x in sources],
        "written_by": "genion"}, indent=1, sort_keys=True))
    tpr = stage / "ions.tpr"
    proc = run_gmx(ctx, ["grompp", "-f", str(mdp), "-c", str(coords), "-p", str(topology),
                         "-o", str(tpr), "-po", str(stage / "ions_mdout.mdp")], cwd=stage)
    ok = proc.returncode == 0 and tpr.exists()
    return (tpr if ok else None), [(mdp, "mdp"), *([(tpr, "tpr")] if ok else [])], proc
