"""Reading a GROMACS topology (.itp/.top): one walk over its data rows, and what the
force-matching fit and its report read from it — charges, and bonded parameters.

The fit and the report both read ``[ atoms ]`` and the bonded sections through this module,
so there is one idea of where a section ends.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import networkx

from myrmidon.engines.reading import Reading

_SECTION_RE = re.compile(r"^\s*\[\s*(\w+)\s*\]")
#: atoms per row of a bonded section
BONDED_N_ATOMS = {"bonds": 2, "angles": 3, "dihedrals": 4}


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


def atom_charges(text: str) -> Reading[list[tuple[str, float]]]:
    """(atom name, charge) for every readable atom, with any unread rows retained."""
    read = parse_itp_atoms(text)
    return Reading([(a["name"], a["charge"]) for atoms in read.value.values() for a in atoms],
                   read.unread)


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


def parse_itp_bonded(text: str) -> Reading[dict[str, dict[str, dict[tuple, list[float]]]]]:
    """moleculetype -> section -> (atom indices..., funct, occurrence) -> parameters.

    Occurrence disambiguates repeated rows for the same atoms (funct 9 dihedrals
    carry one row per multiplicity)."""
    read = Reading({})
    seen: dict[tuple, int] = {}
    for mol, section, f in itp_rows(text):
        n = BONDED_N_ATOMS.get(section or "")
        if n is None:
            continue
        if len(f) <= n:
            read.skip(section, " ".join(f), "missing bonded atom indices or function")
            continue
        try:
            atoms = tuple(int(x) for x in f[:n])
            funct = int(f[n])
            params = [float(x) for x in f[n + 1:]]
        except ValueError:
            read.skip(section, " ".join(f), "invalid bonded index, function or parameter")
            continue
        if not params:
            continue  # parameters come from the force field, nothing was fitted here
        base = (mol, section, atoms, funct)
        k = seen.get(base, 0)
        seen[base] = k + 1
        read.value.setdefault(mol or "?", {}).setdefault(section, {})[atoms + (funct, k)] = params
    return read


def bond_angle_rows(text: str) -> Reading[list[tuple[str, tuple[str, ...], float, float]]]:
    """(section, indices, equilibrium, force constant) for every bond and angle row.

    **Assumes GROMACS function type 1 column layout** — `b0 kb` for a bond, `th0 cth` for
    an angle. CHARMM Urey-Bradley angles (funct 5) parse correctly because their first two
    parameters are the same two; a Morse bond (funct 3) would have its `beta` read as a
    force constant. Nucleic acids and lipids bring other conventions, and on those the
    implausibility findings built on this would be reading the wrong column.
    """
    read = Reading([])
    for _mol, section, fields in itp_rows(text):
        if section not in ("bonds", "angles"):
            continue
        n_idx = BONDED_N_ATOMS[section]
        if len(fields) == n_idx + 1:
            continue  # no explicit parameters: the force field supplies them
        try:
            read.value.append((section, tuple(fields[:n_idx]), float(fields[n_idx + 1]),
                               float(fields[n_idx + 2])))
        except (IndexError, ValueError):
            read.skip(section, " ".join(fields), "missing or invalid equilibrium or force constant")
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
