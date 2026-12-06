"""Reading a GROMACS topology (.itp/.top): one walk over its data rows, so every reader of
``[ atoms ]`` and the bonded sections shares one idea of where a section ends.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import networkx

from myrmidon.engines.reading import Reading

_SECTION_RE = re.compile(r"^\s*\[\s*(\w+)\s*\]")


def itp_rows(text: str) -> Iterator[tuple[str | None, str | None, list[str]]]:
    """(moleculetype, section, fields) for every data row; comments and blanks skipped."""
    for mol, section, fields, _ in _rows_with_conditions(text):
        yield mol, section, fields


def _rows_with_conditions(text: str):
    section = None
    mol = None
    depth = 0
    mol_guarded = section_guarded = False
    for line in text.splitlines():
        body = line.split(";")[0].strip()
        if not body:
            continue
        if body.startswith("#"):
            directive = body[1:].strip().split()
            if directive and directive[0] in ("if", "ifdef", "ifndef"):
                depth += 1
            elif directive and directive[0] == "endif":
                depth = max(0, depth - 1)
            continue
        m = _SECTION_RE.match(body)
        if m:
            section = m.group(1).lower()
            section_guarded = bool(depth)
            continue
        fields = body.split()
        if section == "moleculetype":
            mol = fields[0]
            mol_guarded = bool(depth) or section_guarded
            continue
        yield mol, section, fields, bool(depth) or section_guarded or mol_guarded


#: directives whose rows join a molecule's atoms, by the atoms one row names before its
#: function column (None: a ``virtual_sitesn`` row, its site then its function, then every
#: constructing atom); ``settles`` names the oxygen, and the two hydrogens follow it
_JOINING = {"bonds": 2, "constraints": 2, "settles": 1, "virtual_sites1": 2,
            "virtual_sites2": 3, "virtual_sites3": 4, "virtual_sites4": 5, "dummies2": 3,
            "dummies3": 4, "dummies4": 5, "virtual_sitesn": None}
#: directives of a molecule that state no connectivity of its own
_NOT_JOINING = frozenset({
    "atoms", "pairs", "pairs_nb", "angles", "dihedrals", "cmap", "exclusions",
    "polarization", "position_restraints", "distance_restraints", "dihedral_restraints",
    "orientation_restraints", "angle_restraints", "angle_restraints_z"})
#: directives after which no row belongs to a moleculetype
_SYSTEM = frozenset({"system", "molecules", "intermolecular_interactions"})


def molecule_components(n_atoms: int, pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
    """The covalent pieces of a molecule of atoms 1..``n_atoms`` joined by ``pairs``: each
    piece's atom numbers sorted, the largest piece first."""
    graph = networkx.Graph()
    graph.add_nodes_from(range(1, n_atoms + 1))
    graph.add_edges_from(pairs)
    return sorted((sorted(c) for c in networkx.connected_components(graph)),
                  key=lambda c: (-len(c), c[0]))


def connectivity(bonded: Iterable[tuple[str | None, list[str]]]
                 ) -> tuple[set[tuple[int, int]], list[str]]:
    """(atom pairs joined, directives not read for it) over the (section, fields) rows of
    one moleculetype: ``bonds``, ``constraints`` and ``settles`` join their atoms, a virtual
    site joins each atom it is built from. A directive outside both lists, or a row of a
    joining one that cannot be read, is named as not read: the pieces counted without it may
    be too many."""
    pairs: set[tuple[int, int]] = set()
    unread: list[str] = []
    for section, f in bonded:
        if section in _SYSTEM:
            break
        if section is None or section in _NOT_JOINING:
            continue
        if section not in _JOINING:
            unread.append(section)
            continue
        n = _JOINING[section]
        try:
            if section == "settles":
                first = int(f[0])
                joined = [(first, first + 1), (first, first + 2)]
            elif n is None:  # funct 3 (centre of weights) pairs each atom with a weight
                joined = [(int(f[0]), int(a)) for a in (f[2::2] if f[1] == "3" else f[2:])]
            else:
                site, *rest = (int(x) for x in f[:n])
                joined = [(site, a) for a in rest]
        except (IndexError, ValueError):
            # No data lost: the directive is returned among those not read
            unread.append(section)
            continue
        pairs.update(tuple(sorted(p)) for p in joined if p[0] != p[1])
    return pairs, list(dict.fromkeys(unread))


def parse_itp_atoms(text: str) -> Reading[dict[str, list[dict]]]:
    """moleculetype -> [{nr, type, name, charge}] from the [ atoms ] sections."""
    read = Reading({})
    for mol, section, f in itp_rows(text):
        if section != "atoms":
            continue
        if len(f) < 7:
            read.skip("atoms", " ".join(f), "missing atom fields")
            continue
        try:
            read.value.setdefault(mol or "?", []).append(
                {"nr": int(f[0]), "type": f[1], "name": f[4], "charge": float(f[6])}
            )
        except ValueError:
            read.skip("atoms", " ".join(f), "invalid atom number or partial charge")
    return read


def bond_connectivity(text: str) -> Reading[dict[str, set[tuple[int, int]]]]:
    """Explicit bond endpoints by molecule, independent of parameter representation.

    Conditional rows are unread until preprocessing establishes their applicability.
    Missing parameters are supplied by the force field and do not erase connectivity.
    Atom numbers are local to each molecule definition.
    """
    read = Reading({})
    for mol, section, fields, guarded in _rows_with_conditions(text):
        if section not in ("atoms", "molecules", "bonds"):
            continue
        if guarded:
            read.skip(section, " ".join(fields), "conditional connectivity requires preprocessing")
            continue
        if section != "bonds":
            continue
        try:
            left, right, function = map(int, fields[:3])
            if min(left, right, function) <= 0 or left == right or mol is None:
                raise ValueError("invalid bond endpoints or molecule")
        except ValueError:
            read.skip("bonds", " ".join(fields), "missing or invalid bond endpoints or function")
            continue
        read.value.setdefault(mol, set()).add(tuple(sorted((left, right))))
    return read


_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"', re.MULTILINE)


def expanded_topology(top: Path, search_dirs: tuple[Path, ...] = ()) -> tuple[str, list[str]]:
    """The topology's text with every ``#include`` it can find inlined, and the includes it
    could not. An include resolves as grompp's does: beside the file that includes it, then
    in each search directory (GROMACS's force-field directory). Conditionals are not
    evaluated; what they guard in a topology is restraints and flexible water, never a
    molecule's atoms."""
    missing: list[str] = []

    def walk(path: Path, depth: int) -> str:
        text = path.read_text(errors="replace")
        if depth > 20:
            return text

        def inline(m: re.Match) -> str:
            inc = m.group(1)
            for base in (path.parent, *search_dirs):
                if (base / inc).is_file():
                    return walk(base / inc, depth + 1)
            missing.append(inc)
            return ""

        return _INCLUDE_RE.sub(inline, text)

    return walk(top, 0), missing


def molecule_layout(text: str) -> list[tuple[str, int, int | None]]:
    """(moleculetype, copies, atoms per copy or None if no definition was read) for every
    ``[ molecules ]`` row, in order: how the topology lays out the structure's atoms."""
    sizes: dict[str, int] = {}
    rows: list[tuple[str, int]] = []
    for mol, section, f in itp_rows(text):
        if f[0].startswith("#"):
            continue
        if section == "atoms" and mol is not None and len(f) >= 5:
            sizes[mol] = sizes.get(mol, 0) + 1
        elif section == "molecules" and len(f) >= 2 and f[1].isdigit():
            rows.append((f[0], int(f[1])))
    return [(name, n, sizes.get(name)) for name, n in rows]


def molecule_of(layout: list[tuple[str, int, int | None]], atoms: list[int]):
    """Where atoms numbered over the whole structure sit in the topology's layout:
    ``(moleculetype, number of its first atom in the structure)`` when they all lie in one
    copy of one molecule, ``"spans"`` when they do not, None when a molecule before them
    has no definition and the layout cannot be followed that far."""
    lo, hi = min(atoms), max(atoms)
    start = 1
    for name, copies, size in layout:
        if size is None:
            return None
        end = start + copies * size  # first atom after this row
        if lo < end:
            if hi >= end:
                return "spans"
            first = start + (lo - start) // size * size
            return (name, first) if hi < first + size else "spans"
        start = end
    return "spans"


class IsolationRefused(ValueError):
    """Why one copy of a molecule cannot be given a moleculetype of its own: ``code`` names
    the refusal, the message its cause."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


#: what ends one molecule's definition: the next one, the system, or an include at no
#: conditional depth (an include under #ifdef POSRES is the molecule's own)
_BLOCK_END = re.compile(r"^\s*\[\s*(moleculetype|system|molecules)\s*\]", re.I)
_MOLECULETYPE = re.compile(r"^\s*\[\s*moleculetype\s*\]", re.I | re.M)


def _include_target(line: str, base: Path, search_dirs: tuple[Path, ...]) -> Path | None:
    m = _INCLUDE_RE.match(line)
    if m is None:
        return None
    return next((b / m.group(1) for b in (base, *search_dirs) if (b / m.group(1)).is_file()),
                None)


def _definition(path: Path, search_dirs: tuple[Path, ...], molecule: str, depth: int = 0
                ) -> tuple[Path, int, int] | None:
    """(the file, first line, line after the last) of ``molecule``'s definition, found by
    walking the includes as grompp reads them."""
    lines = path.read_text(errors="replace").splitlines()
    i = 0
    while i < len(lines):
        body = lines[i].split(";")[0].strip()
        included = _include_target(lines[i], path.parent, search_dirs)
        if included is not None and depth < 20:
            found = _definition(included, search_dirs, molecule, depth + 1)
            if found:
                return found
        if _MOLECULETYPE.match(body):
            name_row = next((j for j in range(i + 1, len(lines))
                             if lines[j].split(";")[0].strip()), None)
            if name_row is not None and lines[name_row].split(";")[0].split()[0] == molecule:
                return path, i, _block_end(lines, name_row + 1)
        i += 1
    return None


def _block_end(lines: list[str], start: int) -> int:
    depth = 0
    for j in range(start, len(lines)):
        body = lines[j].split(";")[0].strip()
        if body.startswith("#"):
            word = body[1:].strip().split()[:1]
            if word and word[0] in ("if", "ifdef", "ifndef"):
                depth += 1
            elif word and word[0] == "endif":
                depth = max(0, depth - 1)
            elif word and word[0] == "include" and depth == 0:
                return j
        elif _BLOCK_END.match(body):
            return j
    return len(lines)


def _relative_includes(lines: list[str], base: Path, search_dirs: tuple[Path, ...],
                       out_dir: Path) -> list[str]:
    """``lines`` with each include found beside ``base`` named from ``out_dir``, so a file
    written there reads what the original read; a force-field include grompp finds on its
    own search path stays as written."""
    import os

    out = []
    for line in lines:
        m = _INCLUDE_RE.match(line)
        if m and (base / m.group(1)).is_file():
            line = f'#include "{os.path.relpath(base / m.group(1), out_dir)}"'
        out.append(line)
    return out


def _atomtype_rows(text: str) -> dict[str, list[str]]:
    return {f[0]: f for mol, section, f in itp_rows(text)
            if section == "atomtypes" and mol is None and f}


def _cloned_row(fields: list[str], clone: str) -> str:
    """An ``[ atomtypes ]`` row for ``clone`` with its parent's values, its bonded type the
    parent's (written when the parent's row states none), so every bonded parameter grompp
    looks up by bonded type still applies. A row without a bonded type is (name, [at.num,]
    mass, charge, ptype, V, W): its second field is a number."""
    name, rest = fields[0], fields[1:]
    has_bonded_type = len(fields) >= 8 or (len(fields) == 7 and not _is_number(fields[1]))
    return " ".join([clone, *(rest if has_bonded_type else [name, *rest])])


def _is_number(word: str) -> bool:
    try:
        float(word)
    except ValueError:  # No data lost: a word that is no number is the row's bonded type
        return False
    return True


def isolate_copy(top: Path, search_dirs: tuple[Path, ...], atoms: list[int], name: str,
                 out_dir: Path, clone_atoms: list[int] = (), suffix: str = "_FM"
                 ) -> tuple[Path, list[Path], str, int, dict[str, str]]:
    """One copy of a molecule given a ``[ moleculetype ]`` of its own: the copy holding
    ``atoms`` (1-based over the system), its definition copied verbatim (``#define``
    preamble, pairs, impropers and its own conditional includes kept) under ``name``, every
    other copy left on the original. With ``clone_atoms``, those atoms of the copy take
    clones of their atom types (``<type><suffix>``), so their Lennard-Jones parameters can
    move without moving any other atom sharing the type. Atom order is unchanged: the
    ``[ molecules ]`` row is split around the copy.

    Returns (the derived topology, the files written, the parent moleculetype, the copy's
    number among that row's copies, parent type -> clone); raises
    :class:`IsolationRefused`."""
    text, missing = expanded_topology(top, search_dirs)
    if missing:
        raise IsolationRefused("FM_ISOLATION_UNREAD", f"{top.name} includes "
                               f"{', '.join(missing)}, which cannot be found")
    layout = molecule_layout(text)
    where = molecule_of(layout, list(atoms))
    if not isinstance(where, tuple):
        raise IsolationRefused("FM_ISOLATION_SPANS", "the target atoms do not lie in one copy "
                               "of one molecule of the topology's layout")
    molecule, first = where
    start, row_index = 1, None
    for i, (mol, copies, size) in enumerate(layout):
        if mol == molecule and start <= first < start + copies * size:
            row_index = i
            break
        start += copies * (size or 0)
    copies, size = layout[row_index][1], layout[row_index][2]
    copy = (first - start) // size  # 0-based within the row
    if copies == 1 and not clone_atoms:
        raise IsolationRefused("FM_ISOLATION_NEEDLESS", f"{molecule} has one copy: its "
                               "moleculetype is already the target's alone")
    found = _definition(top, search_dirs, molecule)
    if found is None:
        raise IsolationRefused("FM_ISOLATION_UNREAD", f"no [ moleculetype ] {molecule} is "
                               f"defined in {top.name} or what it includes")
    source, begin, end = found
    block = source.read_text(errors="replace").splitlines()[begin:end]
    if copies > 1 and any(re.match(r"^\s*\[\s*settles\s*\]", ln, re.I) for ln in block):
        # mdrun stops on a second [ moleculetype ] with [ settles ] in [ molecules ]
        raise IsolationRefused("FM_ISOLATION_SETTLES", f"{molecule} is held rigid by "
                               "[ settles ], and GROMACS runs one such moleculetype only: a "
                               "copy of it cannot be a moleculetype of its own")
    out_dir.mkdir(parents=True, exist_ok=True)
    block = _relative_includes(block, source.parent, search_dirs, out_dir)
    types: dict[str, str] = {}
    local = {a - first + 1 for a in clone_atoms}
    if any(n < 1 or n > size for n in local):
        raise IsolationRefused("FM_ISOLATION_SPANS", "an atom whose type is to be cloned lies "
                               f"outside the copy of {molecule}")
    rows = _atomtype_rows(text)
    section, named = None, False
    for i, line in enumerate(block):
        body, _, comment = line.partition(";")
        m = _SECTION_RE.match(body.strip())
        if m:
            section = m.group(1).lower()
            continue
        fields = body.split()
        if not fields or fields[0].startswith("#"):
            continue
        if section == "moleculetype" and not named:
            block[i] = line.replace(fields[0], name, 1)
            named = True
        elif section == "atoms" and local and fields[0].isdigit() and int(fields[0]) in local:
            parent = fields[1]
            if parent not in rows:
                raise IsolationRefused("FM_ISOLATION_UNREAD", f"atom type {parent} has no "
                                       "[ atomtypes ] row to clone")
            types[parent] = parent + suffix
            fields[1] = types[parent]
            block[i] = " ".join(fields) + (f" ;{comment}" if comment else "")
    overridden = sorted({f[k] for mol, sec, f in itp_rows(text)
                         if sec in ("pairtypes", "nonbond_params") for k in (0, 1)
                         if len(f) > 1 and f[k] in types})
    if overridden:  # the clone would silently lose the parent's pair overrides
        raise IsolationRefused("FM_ATOMTYPE_OVERRIDDEN", f"[ pairtypes ] or "
                               f"[ nonbond_params ] name {', '.join(overridden)}, which a "
                               "clone would not inherit")
    taken = set(rows) & set(types.values())
    if taken:
        raise IsolationRefused("FM_ISOLATION_NAME_TAKEN", f"atom type {', '.join(taken)} is "
                               "already defined")
    written = [out_dir / f"{name}.itp"]
    written[0].write_text("\n".join(
        [f"; [ moleculetype ] {molecule}, copy {copy + 1} of row {row_index + 1}, as its own",
         *block]) + "\n")
    lines = _relative_includes(top.read_text(errors="replace").splitlines(), top.parent,
                               search_dirs, out_dir)
    if types:
        written.append(out_dir / f"{name}_atomtypes.itp")
        written[1].write_text("[ atomtypes ]\n" + "".join(
            f"{_cloned_row(rows[parent], clone)}\n" for parent, clone in types.items()))
    lines = _place_includes(lines, out_dir, search_dirs, [w.name for w in written])
    lines = _split_molecules_row(lines, row_index, molecule, name, copy, copies)
    derived = out_dir / f"{name}.top"
    derived.write_text("\n".join(lines) + "\n")
    return derived, [derived, *written], molecule, copy + 1, types


def _place_includes(lines: list[str], out_dir: Path, search_dirs: tuple[Path, ...],
                    names: list[str]) -> list[str]:
    """The molecule's file included before ``[ system ]``; cloned atom types (the second
    name) before the first molecule is defined, where grompp still takes atom types."""
    system = next((i for i, ln in enumerate(lines)
                   if re.match(r"^\s*\[\s*system\s*\]", ln.split(";")[0], re.I)), None)
    if system is None:
        raise IsolationRefused("FM_ISOLATION_UNREAD", "the topology states no [ system ]")
    lines = [*lines[:system], f'#include "{names[0]}"', "", *lines[system:]]
    if len(names) == 1:
        return lines
    for i, line in enumerate(lines):
        body = line.split(";")[0].strip()
        target = _include_target(line, out_dir, search_dirs)
        defines = _MOLECULETYPE.match(body) or (
            target is not None and target.name != names[0]
            and _MOLECULETYPE.search(expanded_topology(target, search_dirs)[0]))
        if defines or i == len(lines) - 1:
            return [*lines[:i], f'#include "{names[1]}"', *lines[i:]]
    return lines


def _split_molecules_row(lines: list[str], row_index: int, molecule: str, name: str,
                         copy: int, copies: int) -> list[str]:
    section, seen = None, -1
    for i, line in enumerate(lines):
        body = line.split(";")[0].strip()
        m = _SECTION_RE.match(body)
        if m:
            section = m.group(1).lower()
            continue
        if section == "molecules" and body and not body.startswith("#"):
            seen += 1
            if seen == row_index:
                rows = [(molecule, copy), (name, 1), (molecule, copies - copy - 1)]
                return [*lines[:i], *(f"{mol:<16} {n}" for mol, n in rows if n),
                        *lines[i + 1:]]
    raise IsolationRefused("FM_ISOLATION_UNREAD", f"the topology's [ molecules ] holds no row "
                           f"{row_index + 1}")


def relocated(top: Path, out_dir: Path, search_dirs: tuple[Path, ...] = ()) -> Path:
    """A copy of ``top`` in ``out_dir`` that reads what the original reads, holding its own
    files: each include in the topology's own directory copied beside it (a revision's own
    itps, so a program rewriting one in place leaves the original's), every other include
    named from ``out_dir``, a force-field include left to grompp's search path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = top.read_text(errors="replace").splitlines()
    own = {m.group(1) for line in lines if (m := _INCLUDE_RE.match(line))
           and (top.parent / m.group(1)).is_file()
           and (top.parent / m.group(1)).parent == top.parent}
    for name in own:
        copied = _relative_includes((top.parent / name).read_text(errors="replace")
                                    .splitlines(), top.parent, search_dirs, out_dir)
        (out_dir / name).write_text("\n".join(copied) + "\n")
    rewritten = [line if (m := _INCLUDE_RE.match(line)) and m.group(1) in own else
                 _relative_includes([line], top.parent, search_dirs, out_dir)[0]
                 for line in lines]
    copy = out_dir / top.name
    copy.write_text("\n".join(rewritten) + "\n")
    return copy


def topology_includes(top: Path, search_dirs: tuple[Path, ...] = ()
                      ) -> list[tuple[Path, str, Path | None, bool]]:
    """Every ``#include`` a topology reads, transitively through the files found beside
    their includer: (the including file, the include as written, the file it resolves to as
    ``expanded_topology`` resolves it or None, whether that file lies beside its includer
    rather than on the search path). A file on the search path (a force-field library's) is
    grompp's to read, and not walked. Conditionals are not evaluated: an include under
    ``#ifdef POSRES`` is read like any other."""
    out: list[tuple[Path, str, Path | None, bool]] = []
    todo, seen = [top.resolve()], {top.resolve()}
    while todo:
        path = todo.pop(0)
        for m in _INCLUDE_RE.finditer(path.read_text(errors="replace")):
            inc = m.group(1)
            beside = (path.parent / inc).is_file()
            found = next((b / inc for b in (path.parent, *search_dirs) if (b / inc).is_file()),
                         None)
            found = found.resolve() if found is not None else None
            out.append((path, inc, found, beside))
            if beside and found not in seen:
                seen.add(found)
                todo.append(found)
    return out


def bundled(top: Path, out_dir: Path, search_dirs: tuple[Path, ...] = ()
            ) -> tuple[Path, list[Path]]:
    """A portable copy of ``top`` in ``out_dir``: the topology and every file it includes
    from beside an including file, transitively (its molecules' itps, cloned atom types,
    position restraints), each at its path from the directory holding them all, and each
    such include rewritten to its copy's path from the copy including it; an include found
    only on the search path (a force-field library's) is left as written, and one found
    nowhere too. Returns (the topology's copy, every file written)."""
    import os

    local = [top.resolve(), *dict.fromkeys(
        found for _, _, found, beside in topology_includes(top, search_dirs) if beside)]
    anchor = Path(os.path.commonpath([p.parent for p in local]))
    copy = {p: out_dir / p.relative_to(anchor) for p in local}
    for path in local:
        def rewrite(m: re.Match, path: Path = path) -> str:
            target = (path.parent / m.group(1)).resolve()
            if target not in copy or not (path.parent / m.group(1)).is_file():
                return m.group(0)
            named = Path(os.path.relpath(copy[target], copy[path].parent)).as_posix()
            return m.group(0)[:m.start(1) - m.start(0)] + named + '"'

        copy[path].parent.mkdir(parents=True, exist_ok=True)
        copy[path].write_text(_INCLUDE_RE.sub(rewrite, path.read_text(errors="replace")))
    return copy[top.resolve()], list(copy.values())


def bundle_problems(top: Path, root: Path, search_dirs: tuple[Path, ...] = ()
                    ) -> list[tuple[str, str]]:
    """(include as written, ``missing`` | ``escaping``) for each include of a topology staged
    under ``root`` that reads outside it: found nowhere, or found beside its includer but
    outside ``root`` (a path climbing out of it, or an absolute one). An include of the
    force-field library on the search path reads nothing the bundle must carry."""
    inside = root.resolve()
    return [(inc, "missing" if found is None else "escaping")
            for _, inc, found, beside in topology_includes(top, search_dirs)
            if found is None or (beside and not found.is_relative_to(inside))]
