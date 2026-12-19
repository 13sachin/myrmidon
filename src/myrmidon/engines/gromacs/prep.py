"""What system preparation reads back: the solvent a structure holds and how densely, what
pdb2gmx decided without being asked, the run input genion reads, and an output as an
artifact of the study."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.provenance import CALL_INPUTS
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure.gro import GroUnread, header
from myrmidon.engines.structure.gro import read as read_coordinates
from myrmidon.engines.structure.prepare import PdbAtom
from myrmidon.knowledge.chemistry import water_names


def artifact(ctx: ToolContext, path: Path, role: str) -> ArtifactRef:
    return ArtifactRef.from_path(path, role, root=ctx.workspace.root)


def structure_input(ctx: ToolContext, name: str, role: str = "structure") -> Path:
    """Bind a bare file name resolved in a stage, beyond the parameter walk."""
    path = resolve_in_ws(ctx, name)
    inputs = CALL_INPUTS.get()
    if inputs is not None and not any(ctx.workspace.root / a.path == path for a in inputs):
        inputs.append(artifact(ctx, path, role))
    return path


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
        if residue in water_names():
            name = residue
            seen.add(line[:10])
    return len(seen), name


def water_density(structure: Path) -> Reading[tuple[int, str, float | None]]:
    """Water count and density, with evidence when the box cannot be read."""
    read = Reading((0, "", None))
    try:
        count, name = count_solvent_residues(structure)
    except OSError as exc:
        read.skip("structure", str(structure), str(exc))
        return read
    read.value = count, name, None
    found = header(structure)
    if isinstance(found, GroUnread):  # no box line is found where the count is not read
        read.skip("box", found.row, f"the count line does not read: {found.reason}")
        return read
    if found.box_fields is None:
        read.skip("box", found.box_row, "missing or invalid box vectors")
        return read
    box = found.box_fields
    volume = box[0] * box[1] * box[2]
    if volume <= 0:
        read.skip("box", found.box_row, "box has no positive volume")
    else:
        read.value = count, name, count / volume
    return read


_PROCESSING = re.compile(r"Processing chain (\d+)(?: '([^']*)')? \(")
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
        if m := _PROCESSING.search(line):
            chain = f"{m[2].strip()}:" if m[2] and m[2].strip() else ""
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


def disulfide_evidence(pairs: list[tuple[PdbAtom, PdbAtom]], gro: Path, top: Path,
                       search: tuple[Path, ...] = ()) -> Reading[list[bool | None]]:
    """Verify links in immediate pdb2gmx products, before coordinates are transformed.

    True requires an explicit unconditional bond and unique input/output SG correspondence.
    False requires complete readable evidence of absence; None retains the unread evidence.
    This comparison is transient and does not create a residue-number mapping.
    """
    from myrmidon.engines.gromacs.itp import (
        bond_connectivity,
        expanded_topology,
        molecule_layout,
        molecule_of,
        parse_itp_atoms,
    )

    read = Reading([None] * len(pairs))
    if not pairs:
        return read
    products = read_coordinates(gro)
    try:
        if isinstance(products, GroUnread):
            raise ValueError(products.reason)
        text, missing = expanded_topology(top, search)
        coordinates = [tuple(xyz) for xyz in products.positions_nm * 10]
        if not all(math.isfinite(v) for xyz in coordinates for v in xyz):
            raise ValueError("nonfinite output coordinates")
    except (OSError, ValueError) as exc:
        read.skip("disulfide products", f"{gro}, {top}", str(exc))
        return read
    for include in missing:
        read.skip("includes", include, "topology include unavailable", file=str(top))
    atoms = parse_itp_atoms(text)
    bonds = bond_connectivity(text)
    read.unread.extend([*atoms.unread, *bonds.unread])
    layout = molecule_layout(text)
    names = []
    for mol, copies, size in layout:
        template = atoms.value.get(mol, [])
        if (size is None or copies < 0 or size != len(template)
                or [a['nr'] for a in template] != list(range(1, len(template) + 1))):
            read.skip("disulfide layout", mol, "missing or nonsequential atom definition")
            return read
        for left, right in bonds.value.get(mol, set()):
            if max(left, right) > size:
                read.skip("bonds", f"{mol}: {left} {right}",
                          "bond endpoint outside atom definition")
        names.extend([a['name'] for a in template] * copies)
    if (atoms.unread or any(u.section in ('atoms', 'molecules') for u in bonds.unread)
            or not names or names != list(products.names)):
        read.skip("disulfide layout", str(top),
                  "topology and output atom order are not established")
        return read
    matches = []
    for pair in pairs:
        indices = []
        for atom in pair:
            # pdb2gmx's default GRO precision is 0.001 nm, half a unit per coordinate.
            found = [i + 1 for i, (name, xyz) in enumerate(zip(names, coordinates, strict=True))
                     if name == atom.name == 'SG' and atom.element == 'S'
                     and all(abs(a - b) <= 0.0051 for a, b in zip(atom.xyz, xyz, strict=True))]
            indices.append(found[0] if len(found) == 1 else None)
        matches.append(indices)
    owners: dict[int, list[PdbAtom]] = {}
    for pair, indices in zip(pairs, matches, strict=True):
        for atom, index in zip(pair, indices, strict=True):
            if index is not None and atom not in owners.setdefault(index, []):
                owners[index].append(atom)
    for i, indices in enumerate(matches):
        if None in indices or len(set(indices)) != 2 or any(len(owners[n]) != 1 for n in indices):
            read.skip("disulfide correspondence", str(i), "SG coordinates do not match one-to-one")
            continue
        placed = molecule_of(layout, indices)
        if isinstance(placed, tuple):
            mol, first = placed
            local = tuple(sorted(n - first + 1 for n in indices))
            if local in bonds.value.get(mol, set()):
                read.value[i] = True
                continue
        if not read.unread:
            read.value[i] = False
    return read


_CHOICE_EVENT = re.compile(
    r"(?P<merge>Merge chain ending[^\n]+\[n/y\])"
    r"|(?P<processing>Processing chain \d+(?: '[^']*')? \([^\n]*\n)"
    r"|(?P<link>Link \S+-\d+ \S+-\d+ and \S+-\d+ \S+-\d+ \(y/n\) \?)"
    r"|(?P<automatic>Linking \S+-\d+ \S+-\d+ and \S+-\d+ \S+-\d+\.\.\.\r?\n)"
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
            identity = (atom.chain, atom.segment, atom.resname in water_names())
            if identity != previous:
                self.segments.append([])
                previous = identity
            self.segments[-1].append(atom)
            self.atom_segments.append(len(self.segments) - 1)
        self.chemical_segments = [i for i, atoms in enumerate(self.segments)
                                  if any(a.resname not in water_names() for a in atoms)]
        self.groups = [[i] for i in range(len(self.segments))]
        self.merge_all_count = max(0, len(self.chemical_segments) - 1)
        self.group = self.groups[0] if self.groups else []
        self.buffer = ""
        self.prompted: set[tuple[int, str]] = set()
        self.pending: list[tuple[int, str, str, str]] = []
        self.reported: dict[tuple[int, str], str] = {}
        self.linked: set[frozenset[str]] = set()
        self.link_pairs: list[tuple[PdbAtom, PdbAtom]] = []
        self.link_answers: list[bool] = []
        self.link_evidence: Reading[list[bool | None]] = Reading([])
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
                self.group = self._processing_group(text)
            elif event == "merge":
                endpoints = re.findall(
                    r"residue (\S+) \(chain id '([^']*)', atom (\d+) ([^)]+)\)", text)
                indices = []
                for residue, chain, number, name in endpoints:
                    matches = [i for i, a in enumerate(self.atoms) if a.serial == int(number)
                               and (a.chain == chain.strip()
                                    or (not chain.strip() and a.resname in water_names()))
                               and a.name == name
                               and f"{a.resname}{a.resseq}" == residue]
                    if len(matches) != 1:
                        raise Pdb2gmxPromptError(f"cannot resolve merge endpoint: {text}")
                    indices.append(self.atom_segments[matches[0]])
                if len(indices) != 2 or indices[0] == indices[1]:
                    raise Pdb2gmxPromptError(f"cannot resolve distinct chemical segments: {text}")
                left, right = indices
                pair = frozenset(self.segments[i][0].chain for i in indices)
                requested = ((self.merge_chains == "all"
                              and all(i in self.chemical_segments for i in indices)) or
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
            elif event == "automatic":
                self._link(text)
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

    def _processing_group(self, text: str) -> list[int]:
        number, chain = _PROCESSING.search(text).groups()
        # pdb2gmx puts all water blocks last and clears their printed chain identifiers.
        ordered = sorted(self.groups, key=lambda g: g[0] not in self.chemical_segments)
        index = int(number) - 1
        group = ordered[index] if 0 <= index < len(ordered) else []
        labels = {self.segments[group[0]][0].chain} if group else set()
        if group and group[0] not in self.chemical_segments:
            labels.add('')
        if not group or (chain or '').strip() not in labels:
            raise Pdb2gmxPromptError(f"cannot resolve {text.strip()} in the input")
        return group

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
        partners = []
        for residue, number, name, index in endpoints:
            position = int(index) - 1
            atom = atoms[position] if 0 <= position < len(atoms) else None
            if (atom is None or atom.resname != residue or atom.resseq != int(number)
                    or atom.name != name or name != "SG" or atom.element != "S"):
                raise Pdb2gmxPromptError(f"cannot resolve a disulfide choice: {text}")
            labels.append(f"{atom.chain}:{atom.resname}{atom.resseq}{atom.icode}")
            partners.append(atom)
        pair = frozenset(labels)
        requested = (self.disulfides == "as_found" or
                     (isinstance(self.disulfides, list)
                      and pair in map(frozenset, self.disulfides)))
        self.link_pairs.append(tuple(partners))
        self.link_answers.append(requested)
        self.link_evidence.value.append(None)
        return "y\n" if requested else "n\n"

    def verify(self, gro: Path, top: Path, search: tuple[Path, ...] = ()) -> None:
        """Read actual connectivity from the immediate preparation products."""
        self.link_evidence = disulfide_evidence(self.link_pairs, gro, top, search)
        self.linked = {frozenset(f"{a.chain}:{a.resname}{a.resseq}{a.icode}" for a in pair)
                       for pair, actual in zip(self.link_pairs, self.link_evidence.value,
                                               strict=True)
                       if actual is True}

    def _label(self, atom: PdbAtom) -> str:
        label = f"{atom.chain}:{atom.resname}{atom.resseq}{atom.icode}"
        same_chain = [i for i in self.chemical_segments if self.segments[i][0].chain == atom.chain]
        if len(same_chain) > 1:
            segment = self.atom_segments[self.atoms.index(atom)]
            label += f" [segment {segment + 1}]"
        return label

    def decisions(self, text: str) -> Reading[dict[str, list[str]]]:
        """Applied choices with input identities; ambiguous heuristic reports remain unread."""
        read = Reading({"tautomers": [], "disulfides": [], "termini": []})
        for (segment, side), name in self.reported.items():
            atom = self.segments[segment][0 if side == 'start' else -1]
            read.value['termini'].append(f"{self._label(atom)}: {side} ({name})")
        for pair, actual in zip(self.link_pairs, self.link_evidence.value, strict=True):
            if actual is True:
                read.value['disulfides'].append(' / '.join(self._label(a) for a in pair))
        group = []
        for line in text.splitlines():
            if _PROCESSING.search(line):
                group = self._processing_group(line)
            elif his := _HIS.search(line):
                candidates = {(i, a.residue): a for i in group for a in self.segments[i]
                              if a.resseq == int(his[2]) and a.resname.startswith('HIS')}
                if len(candidates) == 1:
                    atom = next(iter(candidates.values()))
                    read.value['tautomers'].append(f"{self._label(atom)}: {his[1]}")
                else:
                    read.skip('tautomers', line, 'reported residue has no unique input identity')
            elif not self.termini and (end := _TERMINUS.search(line)):
                side = 'start' if end[2] == 'starting' else 'end'
                candidates = [self.segments[i][0 if side == 'start' else -1] for i in group]
                candidates = [a for a in candidates if f"{a.resname}{a.resseq}" == end[1]]
                if len(candidates) == 1:
                    read.value['termini'].append(f"{self._label(candidates[0])}: {side}")
                else:
                    read.skip('termini', line, 'reported terminus has no unique input identity')
        return read

    def unapplied(self) -> list[Finding]:
        """Differences from the engine's reports, including choices it never offered."""
        differences = []
        for chain, ends in self.termini.items():
            for side, wanted in ends.items():
                segments = [i for i in self.chemical_segments if self.segments[i][0].chain == chain]
                for segment in segments or [None]:
                    actual = self.reported.get((segment, side))
                    if actual != wanted:
                        differences.append((
                            f"chain {chain} {side} terminus requested {wanted}; "
                            f"segment {segment}; engine reported {actual or 'no applied terminus'}",
                            {"kind": "terminus", "chain": chain, "segment": segment,
                             "side": side, "requested": wanted, "actual": actual}))
        merged_labels = {frozenset(self.segments[i][0].chain for i in pair) for pair in self.merged}
        answered = {frozenset(f"{a.chain}:{a.resname}{a.resseq}{a.icode}" for a in pair)
                    for pair, answer in zip(self.link_pairs, self.link_answers, strict=True)
                    if answer}
        for choices, accepted, name in ((self.disulfides, answered, "disulfide"),
                                         (self.merge_chains, merged_labels, "chain merge")):
            if isinstance(choices, list):
                for pair in choices:
                    if frozenset(pair) not in accepted:
                        differences.append((f"requested {name} {' / '.join(pair)} was not offered",
                                            {"kind": name, "endpoints": list(pair),
                                             "offered": False}))
        if self.merged and self.merge_count != len(self.merged):
            differences.append((f"requested {len(self.merged)} chain merges; engine reported "
                                f"{self.merge_count}", {"kind": "chain merge",
                                "requested": len(self.merged), "actual": self.merge_count}))
        if self.merge_chains == "all" and len(self.merged) != self.merge_all_count:
            differences.append((f"requested all {self.merge_all_count} chain merges; "
                                f"engine offered {len(self.merged)}", {"kind": "chain merge",
                                "requested": self.merge_all_count, "offered": len(self.merged)}))
        findings = [Finding(id="BUILD_CHOICE_NOT_APPLIED", message=text, details=details)
                    for text, details in differences]
        findings += self.link_evidence.findings("pdb2gmx products")
        for pair, wanted, actual in zip(self.link_pairs, self.link_answers,
                                        self.link_evidence.value, strict=True):
            if actual is wanted:
                continue
            labels = [f"{a.chain}:{a.resname}{a.resseq}{a.icode}" for a in pair]
            findings.append(Finding(
                id="BUILD_CHOICE_UNVERIFIED" if actual is None else "BUILD_CHOICE_NOT_APPLIED",
                message=f"disulfide {' / '.join(labels)}: requested {wanted}; verified {actual}",
                details={"kind": "disulfide", "endpoints": labels,
                         "requested": wanted, "actual": actual}))
        return findings


def genion_run_input(ctx: ToolContext, stage: Path, coords: Path, topology: Path):
    """(the .tpr genion reads, the files written for it, grompp's finished process). Rendered
    from the gromacs.genion template, with its sidecar, and preprocessed by grompp, so that no
    caller builds the scaffold by hand; the .tpr is None when grompp failed."""
    from myrmidon.engines.gromacs.common import run_gmx
    from myrmidon.engines.gromacs.mdp import render_mdp
    from myrmidon.knowledge.methods import TemplateStore, flattened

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
