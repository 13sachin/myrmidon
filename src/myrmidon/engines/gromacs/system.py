"""Facts read from a GROMACS system's own files: the force field its topology includes,
whether its structure carries velocities, the restraints it can switch on, how its atoms
split into temperature-coupling groups, and the QM group an index holds.

Each fact names the rule that read it and the hash of what it read, so a value an engine
input takes from the system is as traceable as one an input set states.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from myrmidon.core.artifacts import sha256_file
from myrmidon.core.contracts import declare_identity, declare_includes
from myrmidon.core.manifest import BoxGeometry
from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.gromacs.itp import expanded_topology, itp_rows, molecule_layout
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro
from myrmidon.knowledge.catalog import SystemFact
from myrmidon.knowledge.chemistry import water_names

#: what a GROMACS system is: its coordinates, its topology and the molecule files it
#: includes, its atom groups; and where a run continues from, its checkpoint
declare_identity("structure", "topology", "itp", "index", "checkpoint")

_FF_INCLUDE = re.compile(r'^\s*#include\s+"([^"/]+)\.ff/forcefield\.itp"', re.M)
_DIRECTIVE = re.compile(r"^\s*#\s*(ifdef|ifndef|else|endif)\b\s*(\S*)")
_SECTION = re.compile(r"^\s*\[\s*(\w+)\s*\]")


def _hash(*paths: Path) -> str:
    h = hashlib.sha256()
    for path in paths:
        h.update(path.read_bytes())
    return h.hexdigest()


def forcefield(top: Path) -> SystemFact | None:
    """The force-field directory the topology includes (`amber99sb-ildn` for
    `amber99sb-ildn.ff/forcefield.itp`), or None when it includes none."""
    m = _FF_INCLUDE.search(top.read_text(errors="replace"))
    if not m:
        return None
    return SystemFact(key="forcefield", value=m.group(1), rule="forcefield",
                      read=[str(top)], sha256=_hash(top))


def starting_state(structure: Path) -> list[SystemFact]:
    """Whether a run starting from `structure` continues a previous one: a .gro whose atom
    rows carry velocities continues it (continuation, no new velocities); one without, one
    that does not read, or a file that is not a .gro starts from rest and draws velocities
    at the run's temperature."""
    read = gro.read(structure) if structure.suffix.lower() == ".gro" else None
    moving = isinstance(read, gro.Gro) and read.velocities_nm_ps is not None
    common = {"rule": "starting_state:" + ("velocities" if moving else "at_rest"),
              "read": [str(structure)], "sha256": _hash(structure)}
    return [SystemFact(key="continuation", value="yes" if moving else "no", **common),
            SystemFact(key="gen-vel", value="no" if moving else "yes", **common)]


def _atoms_per_molecule(text: str) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for mol, section, _ in itp_rows(text):
        if section == "atoms" and mol is not None:
            sizes[mol] = sizes.get(mol, 0) + 1
    return sizes


_INCLUDE = re.compile(r'^\s*#include\s+"([^"]+)"')


def _walk(path: Path, search_dirs: list[Path], depth: int = 0):
    """The topology's lines with its includes inlined, as grompp reads them. An include
    that cannot be found (a force field's water or ion file, read without GROMACS's data
    directory) yields a `[ moleculetype ]` named after the file in its place."""
    for line in path.read_text(errors="replace").splitlines():
        m = _INCLUDE.match(line)
        if not m:
            yield line
            continue
        inc = m.group(1)
        found = next((base / inc for base in (path.parent, *search_dirs)
                      if (base / inc).is_file()), None)
        if found is not None and depth < 20:
            yield from _walk(found, search_dirs, depth + 1)
        elif not inc.endswith(("forcefield.itp", "ffnonbonded.itp", "ffbonded.itp")):
            yield "[ moleculetype ]"
            yield Path(inc).stem


def guarded_restraints(lines) -> list[tuple[str, str | None]]:
    """(the define, the molecule) for every ``[ position_restraints ]`` block an ``#ifdef``
    guards, in the order the lines hold them."""
    stack: list[str | None] = []
    mol = None
    found: list[tuple[str, str | None]] = []
    expect_mol = False
    for line in lines:
        d = _DIRECTIVE.match(line)
        if d:
            kind, name = d.groups()
            if kind == "ifdef":
                stack.append(name)
            elif kind == "ifndef":
                stack.append(None)
            elif kind == "else" and stack:
                stack[-1] = None
            elif kind == "endif" and stack:
                stack.pop()
            continue
        body = line.split(";")[0].strip()
        s = _SECTION.match(body)
        if s:
            section = s.group(1).lower()
            expect_mol = section == "moleculetype"
            if section == "position_restraints" and stack and stack[-1]:
                found.append((stack[-1], mol))
            continue
        if expect_mol and body:
            mol, expect_mol = body.split()[0], False
    return found


def restraint_defines(top: Path, search_dirs: list[Path]) -> SystemFact:
    """The `define` that switches on the solute's position restraints: every name an
    `#ifdef` guarding a `[ position_restraints ]` block tests, for molecules other than
    water and ions, and by molecule in ``parts``. Empty when the topology has none."""
    lines = list(_walk(top, search_dirs))
    sizes = _atoms_per_molecule("\n".join(lines))
    names: list[str] = []
    parts: dict[str, list[str]] = {}
    for name, molecule in guarded_restraints(lines):
        if _solvent(molecule, sizes):
            continue
        if name not in names:
            names.append(name)
        if molecule is not None and name not in parts.setdefault(molecule, []):
            parts[molecule].append(name)
    return SystemFact(key="define", value=" ".join(f"-D{n}" for n in names),
                      rule="restraint_defines", read=[str(top)], sha256=_hash(top),
                      parts={m: " ".join(f"-D{n}" for n in ns) for m, ns in parts.items()})


def _solvent(molecule: str | None, sizes: dict[str, int]) -> bool:
    """Water, or an ion: a one-atom molecule, or a force field's ion file."""
    name = (molecule or "").upper()
    return name in water_names() or name == "IONS" or sizes.get(molecule or "", 2) <= 1


def _protein_residues(residuetypes: Path | None) -> set[str]:
    if residuetypes is None or not residuetypes.is_file():
        return set()
    return {f[0] for line in residuetypes.read_text().splitlines()
            if len(f := line.split()) >= 2 and f[1] == "Protein"}


def coupling_groups(top: Path, search_dirs: list[Path], ndx: Path | None = None,
                    residuetypes: Path | None = None) -> SystemFact:
    """The temperature-coupling groups: an index's solute group beside Water_and_ions when
    the two partition the system; Protein and Non-Protein when a protein is present (both
    are GROMACS's default groups); otherwise the whole System."""
    text, _ = expanded_topology(top, search_dirs)
    read = [top]
    layout = molecule_layout(text)
    total = sum(n * (size or 0) for _, n, size in layout)
    if ndx is not None and ndx.is_file():
        read.append(ndx)
        groups = dict(ndx_groups(ndx.read_text()))
        total = len(set(groups.get("System", []))) or total
        solvent = set(groups.get("Water_and_ions", []))
        for name, atoms in groups.items():
            if (solvent and name != "Water_and_ions" and not solvent & set(atoms)
                    and len(solvent) + len(set(atoms)) == total):
                return SystemFact(key="tc-grps", value=f"{name} Water_and_ions",
                                  rule="coupling_groups:index", read=[str(p) for p in read],
                                  sha256=_hash(*read))
    protein = _protein_residues(residuetypes)
    molecules = {name for name, _, _ in layout}
    has_protein = any(m.startswith("Protein") for m in molecules) or any(
        mol in molecules and section == "atoms" and len(f) > 3 and f[3] in protein
        for mol, section, f in itp_rows(text))
    value, rule = (("Protein Non-Protein", "coupling_groups:protein") if has_protein
                   else ("System", "coupling_groups:solute"))
    return SystemFact(key="tc-grps", value=value, rule=rule, read=[str(p) for p in read],
                      sha256=_hash(*read))


def stage_index(system: Path | None, region: Path, output: Path) -> Path:
    """The stage's index: its classical groups together with the partition's QM atoms."""
    from myrmidon.engines.gromacs.build import index_with

    groups = ndx_groups(region.read_text())
    if len(groups) != 1 or not groups[0][1]:
        raise ValueError("the partition index must hold exactly one nonempty atom group")
    if system is None or system.read_bytes() == region.read_bytes():
        output.write_bytes(region.read_bytes())
    else:
        output.write_text(system.read_text())
        index_with(output, groups)
    sidecar_path(output.parent, output.name).write_text(json.dumps({
        "written_by": "stage_prepare", "qm_group": groups[0][0],
        "index_sha256": sha256_file(output)}, indent=1))
    return output


def qm_group(ndx: Path, name: str | None = None) -> Reading[SystemFact | None]:
    """The recorded QM group, or the unique group whose name starts with QM."""
    result = Reading(None)
    try:
        groups = [g for g, _ in ndx_groups(ndx.read_text())]
    except OSError as exc:
        result.skip("index", str(ndx), str(exc), file=str(ndx))
        return result
    read = [ndx]
    side = sidecar_path(ndx.parent, ndx.name)
    if side.is_file():
        raw = ""
        try:
            raw = side.read_text()
            identity = json.loads(raw)
            if not isinstance(identity, dict):
                raise ValueError("group identity must be an object")
            if identity.get("index_sha256") != sha256_file(ndx):
                raise ValueError("stale group identity: index digest does not match")
            recorded = identity.get("qm_group")
            if recorded not in groups:
                raise ValueError("recorded QM group is absent from index")
        except (OSError, ValueError) as exc:
            result.skip("QM group identity", raw, str(exc), file=str(side))
            return result
        name = recorded
        read.append(side)
    if name and name in groups:
        chosen = name
    else:
        qm = [g for g in groups if g.upper().startswith("QM")]
        if len(qm) != 1:
            return result
        chosen = qm[0]
    result.value = SystemFact(key="QMMM-grps", value=chosen, rule="qm_group",
                              read=[str(p) for p in read], sha256=_hash(*read))
    return result


def atom_count(structure: Path) -> Reading[SystemFact | None]:
    """The atom count declared on the second GRO line, with unread evidence."""
    result = Reading(None)
    read = gro.header(structure)
    if isinstance(read, gro.GroUnread):
        result.skip("GRO atom count", read.row, read.reason, file=str(structure))
        return result
    result.value = SystemFact(key="atoms", value=str(read.declared_atoms), rule="atoms",
                              read=[str(structure)], sha256=_hash(structure))
    return result


def box_geometry(structure: Path) -> Reading[BoxGeometry]:
    """Read GRO vectors in v1x,v2y,v3z,v1y,v1z,v2x,v2z,v3x,v3y order.

    Source: https://manual.gromacs.org/current/reference-manual/file-formats.html#gro
    """
    result = Reading(BoxGeometry())
    read = gro.header(structure)
    if isinstance(read, gro.GroUnread):
        result.skip("GRO box", read.row, read.reason, file=str(structure))
        return result
    fields = read.box_fields
    reason = ("box requires three or nine finite values" if fields is None else
              "box diagonal must be positive" if any(v <= 0 for v in fields[:3]) else "")
    if reason:
        result.skip("GRO box", read.box_row, reason, file=str(structure))
        return result
    values = list(fields) + [0.0] * (9 - len(fields))
    vectors = [(values[0], values[3], values[4]), (values[5], values[1], values[6]),
               (values[7], values[8], values[2])]
    lengths = [math.hypot(*row) for row in vectors]
    shape = "triclinic" if any(values[3:]) else (
        "cubic" if fields[0] == fields[1] == fields[2] else "rectangular")
    result.value = BoxGeometry(shape=shape, lengths_nm=lengths)
    return result


def system_facts(top: Path | None = None, ndx: Path | None = None,
                 structure: Path | None = None, data_dir: Path | None = None,
                 rules: set[str] | None = None) -> Reading[dict[str, SystemFact]]:
    """Every fact the given files hold, by the engine key it decides (``forcefield`` by its
    own name); ``rules`` keeps only the ones named."""
    def wanted(rule: str) -> bool:
        return rules is None or rule in rules

    search = [data_dir] if data_dir is not None else []
    facts: list[SystemFact] = []
    result = Reading({})
    if top is not None:
        if wanted("forcefield") and (ff := forcefield(top)) is not None:
            facts.append(ff)
        if wanted("coupling_groups"):
            facts.append(coupling_groups(
                top, search, ndx, data_dir / "residuetypes.dat" if data_dir else None))
        if wanted("restraint_defines"):
            facts.append(restraint_defines(top, search))
    if ndx is not None and wanted("qm_group"):
        read = qm_group(ndx)
        result.unread.extend(read.unread)
        if read.value is not None:
            facts.append(read.value)
    if structure is not None and wanted("starting_state"):
        facts += starting_state(structure)
    if structure is not None and wanted("atoms"):
        read = atom_count(structure)
        result.unread.extend(read.unread)
        if read.value is not None:
            facts.append(read.value)
    if structure is not None and wanted("box"):
        box_read = box_geometry(structure)
        result.unread.extend(box_read.unread)
        box = box_read.value
        facts += [SystemFact(key=key, value=value, rule="box", read=[str(structure)],
                             sha256=_hash(structure)) for key, value in (
            ("box_shape", box.shape),
            ("box_lengths_nm", " ".join(str(v) for v in box.lengths_nm))) if not box_read.unread]
    result.value = {f.key: f for f in facts}
    return result


def subsystems_of(top: Path, search_dirs: list[Path],
                  residuetypes: Path | None = None) -> Reading[dict[str, dict]]:
    """The system's parts as its topology lays them out, by what each molecule type is: the
    protein chains, nucleic acids, the solvent, the ions, the membrane's lipids, each
    cofactor and each other molecule — one ``ligand``, or each by its own name when there
    are several —, with the residue names its atoms carry and its net charge over its
    copies (None for a molecule whose definition was not read). A proposal the model
    confirms or corrects."""
    return parts_of_text(expanded_topology(top, search_dirs)[0], residuetypes)


def molecule_kinds(text: str, residuetypes: Path | None = None) -> dict[str, str]:
    """moleculetype -> what it is (protein, nucleic, solvent, ions, membrane, cofactor,
    ligand), for every molecule the text's ``[ molecules ]`` lays out."""
    from myrmidon.knowledge.chemistry import residue_classes

    resnames = _resnames(text)
    types = {}
    if residuetypes is not None and residuetypes.is_file():
        types = {f[0]: f[1] for line in residuetypes.read_text().splitlines()
                 if len(f := line.split()) >= 2}
    classes = residue_classes()
    kinds: dict[str, str] = {}
    for mol, _copies, size in molecule_layout(text):
        residues = {types.get(r) for r in resnames.get(mol, [])}
        named = {classes.get(r.upper()) for r in resnames.get(mol) or [mol]}
        if mol.upper().startswith("PROTEIN") or (residues and residues <= {"Protein"}):
            kinds[mol] = "protein"
        elif (residues and residues <= {"DNA", "RNA"}) or mol.upper().startswith(
                ("DNA", "RNA")):
            kinds[mol] = "nucleic"
        elif mol.upper() in water_names() or residues == {"Water"}:
            kinds[mol] = "solvent"
        elif named == {"ions"} or residues == {"Ion"} or (size == 1):
            kinds[mol] = "ions"
        elif named == {"membrane"}:
            kinds[mol] = "membrane"
        else:
            kinds[mol] = "cofactor" if named == {"cofactor"} else "ligand"
    return kinds


def _resnames(text: str) -> dict[str, list[str]]:
    resnames: dict[str, list[str]] = {}
    for mol, section, f in itp_rows(text):
        if section == "atoms" and mol is not None and len(f) >= 7 \
                and f[3] not in resnames.setdefault(mol, []):
            resnames[mol].append(f[3])
    return resnames


def parts_of_text(text: str, residuetypes: Path | None = None) -> Reading[dict[str, dict]]:
    """:func:`subsystems_of` over a topology's text, its includes already in it."""
    layout = molecule_layout(text)
    resnames = _resnames(text)
    charges: dict[str, float] = {}
    incomplete: set[str] = set()
    reading = Reading({})
    for mol, section, f in itp_rows(text):
        if section != "atoms" or mol is None:
            continue
        try:
            charge = float(f[6])
            total = charges.get(mol, 0.0) + charge
            if not math.isfinite(total):
                raise ValueError("nonfinite charge")
            charges[mol] = total
        except (ValueError, IndexError):
            reading.skip("atoms", " ".join(f), "missing or invalid partial charge")
            incomplete.add(mol)
    kinds = molecule_kinds(text, residuetypes)
    parts: dict[str, dict] = {}
    singles: dict[str, list[tuple[str, int, int | None]]] = {"ligand": [], "cofactor": []}

    def add(name: str, kind: str, mol: str, copies: int, size: int | None,
            own_resnames: bool) -> None:
        part = parts.setdefault(name, {"kind": kind, "molecules": [], "resnames": []})
        if mol not in part["molecules"]:
            part["molecules"].append(mol)
        if own_resnames:
            names = resnames.get(mol) or [mol]
            part["resnames"] += [r for r in names if r not in part["resnames"]]
        if kind in ("ligand", "cofactor"):
            known = (size is not None and mol in charges and mol not in incomplete
                     and part.get("charge", 0.0) is not None)
            part["charge"] = (round(part.get("charge", 0.0) + charges.get(mol, 0.0) * copies,
                                    3) + 0.0) if known else None

    for mol, copies, size in layout:
        kind = kinds[mol]
        if kind in singles:
            singles[kind].append((mol, copies, size))
        else:
            add(kind, kind, mol, copies, size, kind not in ("protein", "nucleic"))
    for kind, mols in singles.items():
        for mol, copies, size in mols:
            add(kind if len(mols) == 1 else mol.lower(), kind, mol, copies, size, True)
    reading.value = parts
    return reading


def local_includes(top: Path, depth: int = 0) -> list[Path]:
    """The files a topology ``#include``s from beside itself, and theirs in turn: its
    molecules' .itp files and their position restraints. A force field's directory
    (``*.ff/``) is the force field's, named by the force field itself, and is left out."""
    out: list[Path] = []
    for line in top.read_text(errors="replace").splitlines():
        m = _INCLUDE.match(line)
        if not m or ".ff/" in m.group(1).replace("\\", "/"):
            continue
        found = top.parent / m.group(1)
        if found.is_file() and found not in out:
            out.append(found)
            if depth < 10:
                out += [p for p in local_includes(found, depth + 1) if p not in out]
    return out


declare_includes("topology", local_includes)


#: the headers inside a residue or terminus entry, which name no entry themselves
_SUBSECTIONS = {"bondedtypes", "atoms", "bonds", "exclusions", "angles", "dihedrals",
                "impropers", "cmap", "replace", "add", "delete", "change"}
_ENTRY = re.compile(r"^\s*\[\s*(\S+)\s*\]")


def _entry_names(path: Path) -> Reading[list[str]]:
    """The residue or terminus entries a force field's ``.rtp`` / ``.tdb`` file names; no
    library reads these GROMACS database formats."""
    reading: Reading[list[str]] = Reading([])
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        reading.skip("entries", "", f"not read: {exc.strerror or exc}", file=path.name)
        return reading
    for line in text.splitlines():
        m = _ENTRY.match(line)
        if m and m.group(1).lower() not in _SUBSECTIONS:
            reading.value.append(m.group(1))
    return reading


def list_forcefields(ctx, query: str = "") -> dict:
    """The force fields installed beside the engine; for one named alone (``amber99sb-ildn``)
    its residue entries and N- and C-terminus entries, kept when each further word of
    ``query`` is part of the entry's name, and only the termini when a word is ``termini``."""
    info = ctx.engines.get("gromacs")
    data_dir = Path(info.data_dir) if info is not None and info.data_dir else None
    found = {"forcefields": [], "forcefield": None, "residues": [],
             "n_termini": [], "c_termini": [], "unread": []}
    if data_dir is None or not data_dir.is_dir():
        return found
    names = sorted(p.name.removesuffix(".ff") for p in data_dir.glob("*.ff") if p.is_dir())
    found["forcefields"] = names
    words = query.lower().split()
    chosen = [n for n in names if words and words[0] in n.lower()]
    exact = [n for n in chosen if n.lower() == words[0]]
    if len(exact or chosen) != 1:
        return found
    found["forcefield"] = (exact or chosen)[0]
    rest = [w for w in words[1:] if w != "termini"]
    termini_only = len(rest) != len(words) - 1
    folder = data_dir / f"{found['forcefield']}.ff"
    for key, name in (("residues", "aminoacids.rtp"), ("n_termini", "aminoacids.n.tdb"),
                      ("c_termini", "aminoacids.c.tdb")):
        read = _entry_names(folder / name)
        found["unread"] += [{"file": u.file, "reason": u.reason} for u in read.unread]
        if not (termini_only and key == "residues"):
            found[key] = [e for e in read.value if all(w in e.lower() for w in rest)]
    return found
