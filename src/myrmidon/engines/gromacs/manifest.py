"""A GROMACS system's manifest: grompp preprocesses the topology under the stated context,
and Python reads what it wrote.

    topology + structure + context (defines, include paths)
      ──► include walk ──► the files the context reads, each hashed; inactive restraint
                           includes too, since the capability scan reads them
      ──► manifest beside the topology still holds? ──► reuse
      ──► grompp -pp <scratch>/preprocessed.top (bounded: one minimal step, all in scratch)
            ├─ fatal ──► manifest unresolved, grompp's own words as its finding
            └─ ok ──► templates, components, groups from the preprocessed text
                      structure ──► atom names and residues checked ordinal by ordinal
                      deposit residue map ──► labels when every polymer residue agrees
                      each restraint switch the include walk finds ──► grompp -pp again
                        under the context plus that switch ──► the atoms it restrains
      ──► <topology>.system.json, written whole

The include walk names files; it never decides an atom fact. Every atom, charge and
restraint is read from what grompp itself preprocessed (the force field's name and the
coupling groups are the system facts engines/gromacs/system.py reads, as a render does),
and the walk is checked against it: the molecules it reads under the context must be the
ones grompp read, in order, or the closure is unverified and the manifest is never reused.
"""

from __future__ import annotations

import re
import tempfile
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.contracts import AtomMapping, AtomRange, AtomSource, MappedAtoms
from myrmidon.core.manifest import (
    Capability,
    Component,
    Context,
    Correspondence,
    Coverage,
    FileRead,
    Manifest,
    ResidueLabel,
    TemplateAtom,
    manifest_location,
    read_manifest,
    spans,
    write_atomically,
)
from myrmidon.core.provenance import CALL_EVENT, CALL_INPUTS
from myrmidon.core.validation import Check, Finding
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.gromacs.itp import (
    connectivity,
    expanded_topology,
    itp_rows,
    molecule_components,
    molecule_layout,
)
from myrmidon.engines.reading import Reading, Unread
from myrmidon.engines.structure.gro import Gro
from myrmidon.knowledge.chemistry import element_from_mass

#: this reader's version: a manifest another version wrote is produced again
EXTRACTOR = "gromacs-manifest/9"
#: the kinds a [ molecules ] row is laid out as one population of copies
POPULATIONS = {"solvent", "ions"}

#: the groups gmx make_ndx writes of any system: its own parts, which the components and
#: their kinds already name
DEFAULT_INDEX_GROUPS = frozenset({
    "System", "Protein", "Protein-H", "C-alpha", "Backbone", "MainChain", "MainChain+Cb",
    "MainChain+H", "SideChain", "SideChain-H", "Prot-Masses", "non-Protein", "Non-Protein",
    "Water", "SOL", "non-Water", "Ion", "Water_and_ions", "Other"})

_TOPOLOGY_FILE = ("https://manual.gromacs.org/2021.6/reference-manual/topologies/"
                  "topology-file-formats.html")
#: a molecule whose [ bonds ] leave atoms apart: a ligand antechamber typed from guessed
#: bonds runs with its methyls drifting through the box, and grompp says nothing
MOLECULE_FRAGMENTED = Check(
    id="TOPOLOGY_MOLECULE_FRAGMENTED", stops=True,
    sources=("tests/fixtures/ligand/jq1_fragmented_GMX.itp", _TOPOLOGY_FILE),
    sha256="74b08c9f3022326feaeac7c33c4f663246f708a751b6df10a2d898fc17245c39")
CONNECTIVITY_NOT_CHECKED = Check(id="TOPOLOGY_CONNECTIVITY_NOT_CHECKED",
                                 sources=(_TOPOLOGY_FILE,))
CHECKS = (MOLECULE_FRAGMENTED, CONNECTIVITY_NOT_CHECKED)

_INCLUDE = re.compile(r'^\s*#\s*include\s+(["<])([^">]+)[">]')
_DIRECTIVE = re.compile(r"^\s*#\s*(\w+)\s*(\S*)")
_SECTION = re.compile(r"^\s*\[\s*(\w+)\s*\]")


def _rel(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        # No data lost: Path rendering fallback retains the absolute path.
        return str(path.resolve())


class Closure:
    """What an include walk under one context reads: every file it reaches (inactive
    branches too, each a file the restraint scan reads), the molecules it defines in the
    active branches, in order, and whether it could follow every directive."""

    def __init__(self, top: Path, search: list[Path], defines: list[str]):
        self.files: list[tuple[Path, bool]] = []  # (path, found)
        self.active: set[Path] = set()
        self.molecules: list[str] = []
        self.raw: list[str] = []  # every line, every branch: what the restraint scan reads
        self.verifiable = True
        self._search = search
        self._defined = {d[2:].split("=", 1)[0] for d in defines if d.startswith("-D")}
        self._walk(top, active=True, depth=0)
        # In manifest.files the topology precedes the includes in walk order.
        self.inactive = [i for i, (path, found) in enumerate(self.files, 1)
                         if found and path not in self.active]

    def _walk(self, path: Path, active: bool, depth: int) -> None:
        if depth > 20:
            self.verifiable = False
            return
        stack: list[tuple[bool, bool]] = []  # (this branch taken, the enclosing active)
        expect_mol = False
        for line in path.read_text(errors="replace").splitlines():
            on = active and all(taken for taken, _ in stack)
            inc = _INCLUDE.match(line)
            if inc:
                self.raw.append(line)
                bracket, name = inc.groups()
                if bracket == "<" or "$" in name:
                    self.verifiable = False
                    continue
                found = next((base / name for base in (path.parent, *self._search)
                              if (base / name).is_file()), None)
                target = found if found is not None else Path(name)
                if all(p != target for p, _ in self.files):
                    self.files.append((target, found is not None))
                if found is not None:
                    if on:
                        self.active.add(found)
                    self._walk(found, on, depth + 1)
                elif on:
                    self.verifiable = False
                continue
            d = _DIRECTIVE.match(line)
            if d and line.lstrip().startswith("#"):
                self.raw.append(line)
                kind, name = d.groups()
                if kind == "ifdef":
                    stack.append((name in self._defined, on))
                elif kind == "ifndef":
                    stack.append((name not in self._defined, on))
                elif kind == "else" and stack:
                    stack[-1] = (not stack[-1][0], stack[-1][1])
                elif kind == "endif" and stack:
                    stack.pop()
                elif kind == "define" and on:
                    self._defined.add(name)
                elif kind == "undef" and on:
                    self._defined.discard(name)
                elif kind not in ("define", "undef", "else", "endif"):
                    self.verifiable = False  # a directive this walk does not follow
                continue
            self.raw.append(line)
            body = line.split(";")[0].strip()
            s = _SECTION.match(body)
            if s:
                expect_mol = s.group(1).lower() == "moleculetype"
                continue
            if expect_mol and body:
                expect_mol = False
                if on:
                    self.molecules.append(body.split()[0])


def _defined_molecules(text: str) -> list[str]:
    return list(dict.fromkeys(mol for mol, _s, _f in itp_rows(text) if mol is not None))


def _stem_groups(closure: Closure, comps: list[Component], taken: set[str]
                 ) -> dict[str, list[str]]:
    """An included file outside a force field that defines one molecule of the system names
    that molecule by its file's stem (``acetone.itp`` defining ``ACT``): stem -> its copies.
    A stem that is already a name, or holds the molecule's own name, adds nothing."""
    out: dict[str, list[str]] = {}
    for path, found in closure.files:
        if not found or ".ff" in path.parent.name:
            continue
        mols = _defined_molecules(path.read_text(errors="replace"))
        if len(mols) != 1 or mols[0].lower() in re.split(r"[_\-.]", path.stem.lower()):
            continue  # a file named for its molecule says nothing its name does not
        ids = [c.id for c in comps if c.molecule == mols[0]]
        if ids and path.stem not in taken | set(out):
            out[path.stem] = ids
    return out


def _index_groups(text: str, comps: list[Component], n_atoms: int
                  ) -> tuple[dict[str, list[str]], dict[str, list[tuple[int, int]]]]:
    """A researcher's own groups in an index file: (those that are whole components, as
    their ids; the others, as spans of atoms). A default group make_ndx writes of any
    system, and one with atoms outside the system, are not read."""
    whole: dict[str, list[str]] = {}
    kept: dict[str, list[tuple[int, int]]] = {}
    for name, members in ndx_groups(text):
        atoms = set(members)
        if (name in DEFAULT_INDEX_GROUPS or not atoms or min(atoms) < 1
                or max(atoms) > n_atoms or name in whole or name in kept):
            continue
        inside = [c for c in comps if set(range(c.start, c.end + 1)) <= atoms]
        covered = {a for c in inside for a in range(c.start, c.end + 1)}
        if covered == atoms:
            whole[name] = [c.id for c in inside]
        else:
            kept[name] = spans(atoms)
    return whole, kept


def _type_masses(text: str) -> Reading[dict[str, float | None]]:
    """Declared masses, with optional bonded type and atomic number columns.

    GROMACS push_at locates these columns by the particle-type field; nonbonded
    parameters can have two or three columns, so their distance from the end is variable.
    """
    read = Reading({})
    for _mol, section, fields in itp_rows(text):
        if section != "atomtypes":
            continue
        particle = next((i for i in (5, 3, 4) if len(fields) > i
                         and len(fields[i]) == 1 and fields[i].upper() in "ANSBVD"), None)
        try:
            if particle is None or len(fields) < particle + 3:
                raise ValueError("missing atom-type fields")
            mass = float(fields[particle - 2])
        except ValueError:
            mass = None
            read.skip("atomic mass", " ".join(fields), "unread atom-type mass")
        read.value[fields[0]] = mass
    return read


def read_templates(text: str, only: Collection[str] | None = None
                   ) -> Reading[dict[str, list[TemplateAtom]]]:
    """Every moleculetype's atoms, or those of the moleculetypes in ``only``."""
    masses = _type_masses(text)
    read = Reading({}, masses.unread)
    for mol, section, f in itp_rows(text):
        if section != "atoms" or (only is not None and mol not in only):
            continue
        row = " ".join(f)
        if mol is None or len(f) < 5:
            read.skip("atoms", row, "missing molecule or atom fields")
            continue
        try:
            resnr = f[2] if re.fullmatch(r"-?\d+[A-Za-z]+", f[2]) else int(f[2])
        except ValueError:
            read.skip("atoms", row, "invalid residue number")
            continue
        try:
            charge = float(f[6]) if len(f) > 6 else None
        except ValueError:
            read.skip("atoms", row, "invalid partial charge")
            continue
        mass_row = f"{mol} atom {f[0]} ({f[4]}): " + row
        try:
            mass = float(f[7]) if len(f) > 7 else masses.value.get(f[1])
        except ValueError:
            read.skip("atomic mass", mass_row, "invalid atomic mass")
            mass = None
        element = element_from_mass(mass)
        if element is None and (mass is not None or len(f) <= 7):
            read.skip("atomic mass", mass_row, "mass has no unique element match")
        read.value.setdefault(mol, []).append(
            TemplateAtom(name=f[4], resname=f[3], resnr=resnr, charge=charge, element=element,
                         atom_type=f[1]))
    return read


def _instantiated_unread(text: str) -> list[Unread]:
    """The unread template rows of the moleculetypes ``[ molecules ]`` places. A force
    field's spare template (a pseudo-ion no system holds) has no atom in the system, so its
    unread rows cannot change the system's layout. Rows outside any moleculetype always
    count, and a text without ``[ molecules ]`` places nothing to exclude by."""
    layout = molecule_layout(text)
    if not layout:
        return read_templates(text).unread
    return read_templates(text, {mol for mol, copies, _ in layout if copies > 0}).unread


def molecule_pieces(text: str, templates: dict[str, list[TemplateAtom]]) -> list[Finding]:
    """Each moleculetype the system places, of more than one atom, held to be one covalent
    piece: its bonds, constraints and settles, and each virtual site with the atoms it is
    built from, join its atoms (``itp.connectivity``). A molecule of several pieces stops a
    run of it; a directive of it the reading does not know is said, and the count stands."""
    found: list[Finding] = []
    for mol in dict.fromkeys(m for m, copies, _ in molecule_layout(text) if copies > 0):
        atoms = templates.get(mol, [])
        if len(atoms) < 2:
            continue
        pairs, unread = connectivity((s, f) for m, s, f in itp_rows(text) if m == mol)
        if unread:
            found.append(CONNECTIVITY_NOT_CHECKED.finding(
                f"{mol}: {', '.join(unread)} not read for which atoms it joins; its pieces "
                "are counted without them"))
        pieces = molecule_components(len(atoms), pairs)
        if len(pieces) > 1:
            apart = [[atoms[i - 1].name for i in p] for p in pieces[1:]]
            finding = MOLECULE_FRAGMENTED.finding(
                f"{mol}: its {len(atoms)} atoms are {len(pieces)} pieces of "
                f"{', '.join(str(len(p)) for p in pieces)} atoms; apart from the largest: "
                + "; ".join(", ".join(a) for a in apart),
                means="the pieces move as separate molecules",
                suggestion="the molecule's topology again, from its bonded structure")
            finding.details = {"molecule": mol, "pieces": [len(p) for p in pieces],
                               "apart": apart}
            found.append(finding)
    return found


def _restraints(text: str) -> dict[str, list[tuple[int, list[str]]]]:
    """moleculetype -> (atom within it, the parameters after it) for every
    ``[ position_restraints ]`` row the preprocessed text holds."""
    out: dict[str, list[tuple[int, list[str]]]] = {}
    for mol, section, f in itp_rows(text):
        if section == "position_restraints" and mol is not None and f and f[0].isdigit():
            out.setdefault(mol, []).append((int(f[0]), f[1:]))
    return out


def _structure_atoms(path: Path) -> Reading[list[tuple[int, str, str]] | None]:
    """Read ordered residue and atom identities, retaining failed rows as evidence."""
    read = Reading(None)
    suffix = path.suffix.lower()
    if suffix not in (".gro", ".pdb"):
        read.skip("structure", str(path), "unsupported structure format")
        return read
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as exc:
        read.skip("structure", str(path), str(exc))
        return read
    if suffix == ".gro":
        try:
            n = int(lines[1].split()[0])
            if n < 0:
                raise ValueError("negative atom count")
        except (ValueError, IndexError):
            read.skip("atom_count", lines[1] if len(lines) > 1 else "", "invalid atom count")
            return read
        rows = lines[2:2 + n]
        if len(rows) < n:
            read.unread.append(Unread("atoms", n - len(rows), "", "missing atom row"))
    else:
        rows = [ln for ln in lines if ln.startswith(("ATOM", "HETATM"))]
    read.value = []
    for row in rows:
        try:
            if suffix == ".gro":
                number, residue, name = int(row[:5]), row[5:10].strip(), row[10:15].strip()
            else:
                number, residue, name = int(row[22:26]), row[17:21].strip(), row[12:16].strip()
            if not residue or not name:
                raise ValueError("missing atom identity")
            read.value.append((number, residue, name))
        except ValueError:
            read.skip("atoms", row, "invalid residue number or missing atom identity")
    return read


def _preprocess(ctx, top: Path, structure: Path, context: Context, scratch: Path,
                name: str) -> tuple[str | None, list[str], list]:
    """(the preprocessed text, what stopped grompp, its notes and warnings) under exactly
    this context."""
    from myrmidon.engines.gromacs.common import run_gmx
    from myrmidon.engines.gromacs.run import grompp_errors, grompp_warnings

    mdp = scratch / f"{name}.mdp"
    mdp.write_text("integrator = steep\nnsteps = 0\n"
                   + (f"define = {' '.join(context.defines)}\n" if context.defines else "")
                   + ("include = " + " ".join(f"-I{p}" for p in context.include_paths) + "\n"
                      if context.include_paths else ""))
    out = scratch / f"{name}.top"
    args = ["grompp", "-f", str(mdp), "-c", str(structure), "-p", str(top), "-pp", str(out),
            "-o", str(scratch / f"{name}.tpr"), "-po", str(scratch / f"{name}.out.mdp"),
            "-maxwarn", "99"]
    if any(d.startswith("-D") for d in context.defines):
        args += ["-r", str(structure)]
    proc = run_gmx(ctx, args, cwd=scratch)
    notes = grompp_warnings(proc.stderr)
    if proc.returncode != 0:
        stopped = [f.message for f in grompp_errors(proc.stderr)] or [
            f"grompp exited {proc.returncode}"]
        return None, stopped, notes
    return out.read_text(errors="replace"), [], notes


def _components(text: str, templates, kinds: dict[str, str]) -> tuple[list[Component], int]:
    comps: list[Component] = []
    seen: dict[str, int] = {}
    start = 1
    for mol, copies, size in molecule_layout(text):
        atoms = templates.get(mol, [])
        size = len(atoms) or (size or 0)
        charges = [a.charge for a in atoms]
        charge = (round(sum(charges), 4) + 0.0) if atoms and None not in charges else None
        elements = (dict(Counter(a.element for a in atoms))
                    if atoms and all(a.element is not None for a in atoms) else None)
        kind = kinds.get(mol, "ligand")
        first = seen.get(mol, 0) + 1
        seen[mol] = first + copies - 1
        if kind in POPULATIONS and copies > 1:
            comps.append(Component(id=f"{mol}#{first}-{first + copies - 1}", molecule=mol,
                                   kind=kind, index=first, copies=copies, start=start,
                                   atoms_per_copy=size, charge=charge, elements=elements))
        else:
            comps += [Component(id=f"{mol}#{first + k}", molecule=mol, kind=kind,
                                index=first + k, start=start + k * size, atoms_per_copy=size,
                                charge=charge, elements=elements) for k in range(copies)]
        start += copies * size
    return comps, start - 1


def _residues(comps: list[Component], templates, atoms) -> None:
    """Each molecule copy's residues: where they start, and the structure's numbers."""
    for comp in comps:
        if comp.copies > 1:
            continue
        rows, last = [], None
        for i, a in enumerate(templates.get(comp.molecule, [])):
            if (a.resnr, a.resname) != last:
                last = (a.resnr, a.resname)
                at = comp.start + i - 1
                number = atoms[at][0] if atoms is not None and at < len(atoms) else None
                rows.append(ResidueLabel(offset=i, resname=a.resname, number=number))
        comp.residues = rows


def _structure_match(atoms, comps, templates) -> Correspondence:
    if atoms is None:
        return Correspondence(status="unresolved", finding="the structure could not be read")
    expected = [(a.resname, a.name) for c in comps for _ in range(c.copies)
                for a in templates.get(c.molecule, [])]
    if len(expected) != len(atoms):
        observed = Counter((resname, name) for _, resname, name in atoms)
        required = Counter(expected)
        extra, missing = observed - required, required - observed
        details = {"structure_atoms": len(atoms), "topology_atoms": len(expected),
                   "structure_unpaired_count": sum(extra.values()),
                   "topology_unpaired_count": sum(missing.values()),
                   "structure_unpaired": [{"resname": r, "atom": a, "count": n}
                                          for (r, a), n in list(extra.items())[:5]],
                   "topology_unpaired": [{"resname": r, "atom": a, "count": n}
                                         for (r, a), n in list(missing.items())[:5]]}
        return Correspondence(status="unresolved", details=details,
            finding=f"the structure holds {len(atoms)} atoms, the topology lays out "
                    f"{len(expected)}; unpaired structure atom types: "
                    f"{details['structure_unpaired']}; unpaired topology atom types: "
                    f"{details['topology_unpaired']}")
    differ = [i for i, (want, got) in enumerate(zip(expected, atoms, strict=True))
              if want[1] != got[2]]
    if differ:
        i = differ[0]
        return Correspondence(
            status="unresolved",
            details={"mismatch_count": len(differ), "mismatches": [
                {"ordinal": k + 1,
                 "topology": {"resname": expected[k][0], "atom": expected[k][1]},
                 "structure": {"residue": atoms[k][0], "resname": atoms[k][1],
                               "atom": atoms[k][2]}} for k in differ[:5]]},
            finding=f"{len(differ)} atom name(s) differ between topology and structure, "
            f"first at atom {i + 1}: {expected[i][0]} {expected[i][1]} in the topology, "
            f"{atoms[i][1]} {atoms[i][2]} in the structure")
    return Correspondence(status="verified")


def _deposit_labels(comps: list[Component], residue_map: dict[int, str],
                    templates: dict[str, list[TemplateAtom]] | None = None) -> Correspondence:
    """Label every polymer residue with the deposit's, when the map holds as many residues
    as the polymer components do and each name agrees (a protonation state renamed)."""
    from myrmidon.knowledge.chemistry import protonation_variant

    polymer = [r for c in comps if c.kind in ("protein", "nucleic") for r in c.residues]
    if not residue_map:
        return Correspondence(status="absent")
    labels = [residue_map[k] for k in sorted(residue_map)]
    deposited = [re.sub(r"-?\d+[A-Za-z]*$", "", label.split(":", 1)[-1]) for label in labels]
    agrees = len(polymer) == len(labels) and all(
        name == res.resname or protonation_variant(name, res.resname)
        for res, name in zip(polymer, deposited, strict=False))
    if not agrees:
        # Alignment describes candidate unmatched identities; it never assigns deposit labels.
        names = sorted({*deposited, *(res.resname for res in polymer)})
        canonical = {name: next(other for other in names
                               if other == name or protonation_variant(name, other))
                     for name in names}
        alignment = SequenceMatcher(None, [canonical[r.resname] for r in polymer],
                                    [canonical[n] for n in deposited], autojunk=False)
        system_unpaired, deposit_unpaired = [], []
        for tag, i, j, a, b in alignment.get_opcodes():
            if tag != "equal":
                system_unpaired.extend({"residue": r.number, "resname": r.resname}
                                       for r in polymer[i:j])
                deposit_unpaired.extend(labels[a:b])
        comparison = "residue_name_alignment"
        if templates is not None:
            identities = [(canonical[r.resname], str(templates[c.molecule][r.offset].resnr))
                          for c in comps if c.kind in ("protein", "nucleic")
                          for r in c.residues]
            tokens = [re.search(r"(-?\d+[A-Za-z]*)$", label) for label in labels]
            if all(tokens):
                deposited_ids = [(canonical[name], token.group(1))
                                 for name, token in zip(deposited, tokens, strict=True)]
                remaining = Counter(identities)
                # Retained template identities can locate omissions even among repeated
                # residue names. This comparison does not assign deposited labels.
                if not (remaining - Counter(deposited_ids)):
                    deposit_unpaired = []
                    for label, identity in zip(labels, deposited_ids, strict=True):
                        if remaining[identity]:
                            remaining[identity] -= 1
                        else:
                            deposit_unpaired.append(label)
                    system_unpaired = []
                    comparison = "template_residue_identity"
        details = {"comparison": comparison, "system_residues": len(polymer),
                   "deposit_residues": len(labels),
                   "system_unpaired_count": len(system_unpaired),
                   "deposit_unpaired_count": len(deposit_unpaired),
                   "system_unpaired": system_unpaired[:5], "deposit_unpaired": deposit_unpaired[:5]}
        return Correspondence(status="unresolved", details=details,
            finding=f"the deposit's residue map holds {len(labels)} polymer residues, "
                    f"the system {len(polymer)}; {comparison.replace('_', ' ')} leaves "
                    f"{len(system_unpaired)} system residues {system_unpaired[:5]} and "
                    f"{len(deposit_unpaired)} deposit residues {deposit_unpaired[:5]} unpaired")
    for res, label in zip(polymer, labels, strict=True):
        res.label = label
    return Correspondence(status="verified")


def _coverage(text: str, comps: list[Component], without: str = "") -> list[Coverage]:
    """The restraints ``text`` holds that ``without`` (the same system preprocessed with
    the switch off) does not: what that one switch adds, never what was already on."""
    before = _restraints(without) if without else {}
    out = []
    for mol, all_rows in _restraints(text).items():
        # rows as a multiset: an identical row two switches each add is applied twice
        left = Counter((i, tuple(p)) for i, p in before.get(mol, []))
        rows = []
        for i, p in all_rows:
            if left[(i, tuple(p))]:
                left[(i, tuple(p))] -= 1
            else:
                rows.append((i, p))
        if not rows:
            continue
        params = [p for _, p in rows]
        uniform = all(p == params[0] for p in params)
        out.append(Coverage(molecule=mol, atoms=[i for i, _ in rows],
                            parameters=[params[0]] if uniform else params,
                            components=[c.id for c in comps if c.molecule == mol]))
    return out


def _capabilities(ctx, top, structure, context, closure: Closure, base_text: str,
                  comps, scratch: Path, data_dir: Path | None, ndx: Path | None
                  ) -> Reading[dict[str, Capability]]:
    from myrmidon.engines.gromacs.system import coupling_groups, forcefield, guarded_restraints

    reading = Reading({})
    caps = reading.value
    if (ff := forcefield(top)) is not None:
        caps["gromacs:forcefield"] = Capability(context=context, value=ff.value)
    if ndx is not None and ndx.is_file():
        search = [data_dir] if data_dir is not None else []
        residuetypes = data_dir / "residuetypes.dat" if data_dir is not None else None
        caps["gromacs:tc-grps"] = Capability(
            context=context, value=coupling_groups(top, search, ndx, residuetypes).value)
    base_layout = (molecule_layout(base_text), read_templates(base_text).value)
    base_unread = _instantiated_unread(base_text)
    switches = list(dict.fromkeys(name for name, _ in guarded_restraints(closure.raw)))
    for i, name in enumerate(switches):
        flag = f"-D{name}"
        on = flag in context.defines
        # the switch's own effect: the context with it on against the context with it off
        other = Context(defines=[d for d in context.defines if d != flag] if on
                        else [*context.defines, flag], include_paths=context.include_paths)
        text, stopped, _ = _preprocess(ctx, top, structure, other, scratch, f"switch{i}")
        under = context if on else other
        if text is None:
            caps[f"gromacs:define:{name}"] = Capability(context=under, status="unresolved",
                                                        finding="; ".join(stopped))
            continue
        other_reading = read_templates(text)
        other_unread = _instantiated_unread(text)
        reading.unread.extend(replace(u, section=f"{u.section} (defines: "
                                      f"{' '.join(other.defines) or 'none'})")
                              for u in other_unread)
        if base_unread or other_unread:
            caps[f"gromacs:define:{name}"] = Capability(
                context=under, status="unresolved",
                finding="the atom layout cannot be compared because topology rows are unread")
        elif (molecule_layout(text), other_reading.value) != base_layout:
            caps[f"gromacs:define:{name}"] = Capability(
                context=under, status="unresolved",
                finding=f"switching {flag} changes the system's atoms or their charges")
        else:
            with_it, without_it = (base_text, text) if on else (text, base_text)
            caps[f"gromacs:define:{name}"] = Capability(
                context=under, coverage=_coverage(with_it, comps, without_it))
    return reading


def _files(top: Path, closure: Closure, structure: Path, extra: Mapping[str, Path | None]
           ) -> list[FileRead]:
    base = top.parent
    out = [FileRead(role="topology", path=_rel(top, base), sha256=sha256_file(top))]
    out += [FileRead(role="include", path=_rel(p, base) if found else str(p),
                     sha256=sha256_file(p) if found else None) for p, found in closure.files]
    out.append(FileRead(role="structure", path=_rel(structure, base),
                        sha256=sha256_file(structure)))
    out += [FileRead(role=role, path=_rel(p, base), sha256=sha256_file(p))
            for role, p in extra.items() if p is not None and p.is_file()]
    return out


def _producer(ctx) -> dict[str, str]:
    gmx = (getattr(ctx, "engines", None) or {}).get("gromacs")
    return {"extractor": EXTRACTOR, "gromacs": getattr(gmx, "version", "unknown")}


def _read_under(files: Mapping[str, Path], data_dir: Path | None, context: Context,
                residue_map: tuple[Path, Reading[dict[int, str]]] | None
                ) -> tuple[Context, Closure, list[FileRead]]:
    """(the context with its include paths absolute, the include walk under it, every file a
    manifest of ``files`` is read from with its hash)."""
    top, structure = files["topology"], files["structure"]
    # grompp runs in scratch: an include path is read as an absolute one by both walks
    context = context.model_copy(update={"include_paths": [
        str(Path(p).resolve()) for p in context.include_paths]})
    search = [*(Path(p) for p in context.include_paths), *([data_dir] if data_dir else [])]
    closure = Closure(top, search, context.defines)
    extra = {"index": files.get("index"),
             "residue_map": residue_map[0] if residue_map else None,
             "classification": data_dir / "residuetypes.dat" if data_dir else None}
    return context, closure, _files(top, closure, structure, extra)


def stamped(ctx, made: Manifest, files: Mapping[str, Path], data_dir: Path | None,
            context: Context | None = None,
            residue_map: tuple[Path, Reading[dict[int, str]]] | None = None) -> Manifest:
    """``made``, sealed with what :func:`system_manifest` holds a manifest of ``files`` to
    before it reuses one: the producer, the context, and every file read with its hash."""
    context, closure, expected = _read_under(files, data_dir, context or Context(),
                                             residue_map)
    return made.model_copy(update={"producer": _producer(ctx), "context": context,
                                   "files": expected,
                                   "closure_verified": closure.verifiable}).sealed()


def system_manifest(ctx, files: Mapping[str, Path], data_dir: Path | None,
                    context: Context | None, out: Path,
                    residue_map: tuple[Path, Reading[dict[int, str]]] | None = None,
                    *, cached_only: bool = False
                    ) -> Manifest | None:
    """The manifest of the system ``files`` holds (a topology and its structure), read under
    ``context`` — None adopts the one the manifest at ``out`` was read under, else the empty
    one — reused from ``out`` while every file it was derived from still hashes the same,
    else produced and written there. cached_only returns None when a refresh is needed.
    None without a topology."""
    top, structure = files.get("topology"), files.get("structure")
    if top is None or not top.is_file():
        return None
    held = read_manifest(out) if out.is_file() else None
    if context is None:
        context = held.context if held is not None else Context()
    if structure is None or not structure.is_file():
        context = context.model_copy(update={"include_paths": [
            str(Path(p).resolve()) for p in context.include_paths]})
        return Manifest(producer=_producer(ctx), status="unresolved", context=context,
                        findings=["no structure: the topology's atoms have no coordinates "
                                  "to be checked against"]).sealed()
    context, closure, expected = _read_under(files, data_dir, context, residue_map)
    ndx = files.get("index")
    if (held is not None and held.closure_verified and held.context == context
            and held.producer == _producer(ctx) and held.files == expected):
        held.inactive_includes = closure.inactive
        return held
    if cached_only:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".manifest-") as tmp:
        scratch = Path(tmp)
        text, stopped, notes = _preprocess(ctx, top, structure, context, scratch, "system")
        from myrmidon.engines.gromacs.system import box_geometry

        box_read = box_geometry(structure)
        made = Manifest(producer=_producer(ctx), context=context, files=expected,
                        inactive_includes=closure.inactive, box=box_read.value)
        if held is not None and [f for f in held.files if f.role != "index"] == [
                f for f in expected if f.role != "index"]:
            made.solvent_replacement = held.solvent_replacement
            made.atom_mappings = held.atom_mappings
        if text is None:
            made.status, made.findings = "unresolved", stopped
        else:
            made = _read(ctx, made, text, notes, top, structure, closure, scratch,
                         data_dir, ndx, residue_map[1].value
                         if residue_map and not residue_map[1].unread else {})
            if held and held.atom_mappings and not made.atom_mappings:
                from myrmidon.analysis.selection import same_layout

                # A refreshed index or residue label does not reorder the coordinate rows.
                labels = {"index", "residue_map"}
                if ([f for f in held.files if f.role not in labels] ==
                        [f for f in expected if f.role not in labels] and same_layout(held, made)):
                    made.atom_mappings = held.atom_mappings
    if residue_map is not None:
        made.findings += residue_map[1].findings(str(residue_map[0]))
        if residue_map[1].unread:
            made.status = "unresolved"
            made.correspondence["deposit"] = Correspondence(
                status="unresolved", finding="deposited residue map contains unread data",
                details={"file": str(residue_map[0])})
    made.findings += box_read.findings(str(structure))
    if box_read.unread:
        made.status = "unresolved"
    made = made.sealed()
    write_atomically(out, made)
    return made


def _layout(made: Manifest, text: str, structure: Path, data_dir: Path | None,
            residue_map: dict[int, str]):
    """Read the template order and check it against the coordinate rows."""
    from myrmidon.engines.gromacs.system import molecule_kinds, parts_of_text

    residuetypes = data_dir / "residuetypes.dat" if data_dir is not None else None
    reading = read_templates(text)
    templates = reading.value
    comps, n_atoms = _components(text, templates, molecule_kinds(text, residuetypes))
    structure_reading = _structure_atoms(structure)
    # Missing rows break the ordinal correspondence needed for residue labels.
    atoms = structure_reading.value if not structure_reading.unread else None
    _residues(comps, templates, atoms)
    made.n_atoms = n_atoms
    made.templates = templates
    made.components = comps
    parts_read = parts_of_text(text, residuetypes)
    made.groups = {name: [c.id for c in comps if c.molecule in part["molecules"]]
                   for name, part in parts_read.value.items()}
    made.correspondence = {"structure": _structure_match(atoms, comps, templates),
                           "deposit": _deposit_labels(comps, residue_map, templates)}
    return reading, parts_read, structure_reading


def copy_source(ctx, path: Path, count: int) -> AtomSource:
    """Bind the input as recorded, or the intermediate product of this same call."""
    ws = ctx.workspace
    source = next((a for a in CALL_INPUTS.get() if ws.root / a.path == path), None)
    if source is None:
        source = ArtifactRef.from_path(path, "structure", ws.root)
        parent = CALL_EVENT.get()
    else:
        parent = ws.ledger.producer(source.model_copy(update={"role": "structure"}))
    supplied = False
    if not parent and source.role == "structure" and ws.supplied_input(source.path):
        top = next((a for a in CALL_INPUTS.get() if a.role == "topology"), None)
        if top:
            from myrmidon.engines.facts import data_dir_of

            data_dir = data_dir_of(ctx.engines)
            text, _ = expanded_topology(ws.root / top.path, (data_dir,) if data_dir else ())
            templates = read_templates(text).value
            components, size = _components(text, templates, {})
            atoms = _structure_atoms(path)
            match = _structure_match(atoms.value, components, templates)
            supplied = size == count and not atoms.unread and match.status == "verified"
    return AtomSource(source=source, source_atoms=count, source_event=parent, supplied=supplied)


def copy_target(ctx, output: Path, parts: list[tuple[Path, int]]) -> MappedAtoms:
    """The input blocks concatenated in file order, each with its own first row."""
    ws = ctx.workspace
    ranges = []
    start = 1
    for path, count in parts:
        ranges.append(AtomRange(source_start=1, target_start=start, count=count,
                                parent=copy_source(ctx, path, count)))
        start += count
    return MappedAtoms(target=ArtifactRef.from_path(output, "structure", ws.root), ranges=ranges)


def _solvent_ranges(target: MappedAtoms, product: Gro, manifest: Manifest) -> None:
    """Partition the appended rows by the verified molecule templates, including
    a population that starts with water already present in the input."""
    if manifest.status != "resolved" or manifest.n_atoms != product.n_atoms:
        return
    prefix, = target.ranges
    first = prefix.end + 1
    additions = []
    for component in manifest.components:
        if component.end < first:
            continue
        size = component.atoms_per_copy
        count, remainder = divmod(component.end - first + 1, size)
        if remainder or component.kind != "solvent":
            return
        for offset, atom in enumerate(manifest.templates[component.molecule]):
            rows = slice(first - 1 + offset, component.end, size)
            if not ((product.names[rows] == atom.name).all()
                    and (product.resnames[rows] == atom.resname).all()):
                return
        additions.append(AtomRange(
            source_start=None, target_start=first, count=count, source_stride=size,
            target_stride=size, offsets=tuple(range(size)), parent=prefix.parent))
        first = component.end + 1
    target.ranges.extend(additions)


def standalone_layout(ctx, top: Path, structure: Path) -> Manifest:
    """Check the written atom order without certifying a preprocessed topology."""
    from myrmidon.engines.facts import data_dir_of
    from myrmidon.engines.structure.prepare import load_residue_map, residue_map_file

    data_dir = data_dir_of(ctx.engines)
    text, _ = expanded_topology(top, (data_dir,) if data_dir else ())
    labels = load_residue_map(None, top)
    sidecar = residue_map_file(None, top)
    _, closure, files = _read_under({"structure": structure, "topology": top}, data_dir,
                              Context(), (sidecar, labels) if sidecar else None)
    manifest = Manifest(producer=_producer(ctx), files=files, inactive_includes=closure.inactive)
    _layout(manifest, text, structure, data_dir, labels.value if not labels.unread else {})
    if manifest.correspondence["structure"].status != "verified":
        manifest.status = "unresolved"
    return manifest


def publish_copies(ctx, top: Path, targets: list[MappedAtoms],
                   mapping: AtomMapping | None = None, manifest: Manifest | None = None,
                   *, solvent: tuple[MappedAtoms, Gro] | None = None,
                   final: Path | None = None) -> ArtifactRef:
    """Bind the copies in production order. The last target owns the manifest,
    and each preceding target is an unchanged prefix of its atom order."""
    ws = ctx.workspace
    if mapping is None:
        first = targets[0].ranges[0]
        mapping = AtomMapping(study=ws.root.name, producer=CALL_EVENT.get(),
                              **first.parent.model_dump())
        first.parent = None
    mapping.targets.extend(targets)
    mapping.topology = ArtifactRef.from_path(top, "topology", ws.root)
    if manifest is None:
        manifest = standalone_layout(ctx, top, ws.root / mapping.targets[-1].target.path)
    if solvent is not None:
        _solvent_ranges(*solvent, manifest)
    if final is not None:
        last = mapping.targets[-1]
        mapping.targets.append(last.model_copy(update={
            "target": ArtifactRef.from_path(final, "structure", ws.root), "copy_of": last.target}))
    mapping.inactive_includes = manifest.inactive_includes
    mapping.chains = {c.id: match[1] for c in manifest.components
                      if (match := re.fullmatch(r"Protein_chain_(\w+)", c.molecule))}
    ref = mapping.write(top.parent, ws.root)
    manifest.atom_mappings = [FileRead(role=ref.role, path=ref.path, sha256=ref.sha256)]
    manifest.digest = manifest.payload_digest()
    write_atomically(manifest_location(ws, top), manifest)
    return ref


def _read(ctx, made: Manifest, text: str, notes, top, structure, closure: Closure,
          scratch: Path, data_dir: Path | None, ndx: Path | None,
          residue_map: dict[int, str]) -> Manifest:
    reading, parts_read, structure_reading = _layout(made, text, structure, data_dir, residue_map)
    comps, n_atoms, templates = made.components, made.n_atoms, made.templates
    made.closure_verified = closure.verifiable and closure.molecules == _defined_molecules(text)
    names = set(made.groups) | {c.id for c in comps}
    made.groups.update(_stem_groups(closure, comps, names))
    shadowed: list[str] = []
    if ndx is not None and ndx.is_file():
        whole, kept = _index_groups(ndx.read_text(errors="replace"), comps, n_atoms)
        shadowed = [k for k, v in whole.items() if made.groups.get(k, v) != v]
        shadowed += [k for k in kept if k in made.groups]
        made.groups.update({k: v for k, v in whole.items() if k not in made.groups})
        made.index_groups = {k: v for k, v in kept.items() if k not in made.groups}
    capability_reading = _capabilities(ctx, top, structure, made.context, closure, text, comps,
                                       scratch, data_dir, ndx)
    made.capabilities = capability_reading.value
    unknown = [c.molecule for c in comps if c.charge is None]
    # grompp's warnings on the system as given; its notes are on this reader's own mdp
    made.findings = [n.message for n in notes if n.id != "GROMPP_NOTE"]
    made.findings += reading.findings(str(top))
    made.findings += parts_read.findings(str(top))
    made.findings += structure_reading.findings(str(structure))
    made.findings += capability_reading.findings(str(top))
    made.findings += molecule_pieces(text, templates)
    made.findings += [f"the index group {name} has another group's name and other atoms: "
                      f"{name} names the system's group" for name in shadowed]
    if unknown:
        made.findings.append(f"no partial charges read for {', '.join(dict.fromkeys(unknown))}")
    # Element metadata may be unknown while atom identities and ordinals remain readable.
    if any(u.section != "atomic mass" for u in reading.unread) or parts_read.unread:
        made.status = "unresolved"
    if made.correspondence["structure"].status != "verified":
        made.status = "unresolved"
        made.findings.append(made.correspondence["structure"].finding)
    return made
