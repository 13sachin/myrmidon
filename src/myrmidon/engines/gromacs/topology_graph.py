"""Complete supported covalent graphs through the established GROMACS topology reader."""

import math
from hashlib import sha256
from pathlib import Path

from myrmidon.core.manifest import Context
from myrmidon.core.tool import ToolContext
from myrmidon.engines.gromacs.itp import (
    _SECTION_RE,
    _rows_with_conditions,
    connectivity,
    molecule_layout,
    parse_itp_atoms,
)
from myrmidon.engines.partner import TopologyGraph
from myrmidon.engines.reading import Reading

# Functions whose atom connectivity the existing reader can account for completely.
_FUNCTIONS = {"bonds": set(range(1, 11)), "constraints": {1, 2}, "settles": {1}}
# Functions that join two atoms with no chemical bond: GROMACS neither excludes their pairs
# nor builds molecules over them (reference manual, topology file table of interactions:
# bond types 6 and 10, constraint type 2). Type 5, a connection without an interaction, is a
# chemical bond in that sense and stays.
_NOT_CHEMICAL = {"bonds": {6, 10}, "constraints": {2}}


def _edges(text: str, sizes: dict[str, int],
           chemical: dict[str, set[tuple[int, int]]] | None = None
           ) -> Reading[dict[str, set[tuple[int, int]]]]:
    """Each molecule's joined pairs; those a chemical bond joins also into ``chemical``."""
    result: Reading[dict[str, set[tuple[int, int]]]] = Reading({})
    chemical = {} if chemical is None else chemical
    for mol, section, fields, guarded in _rows_with_conditions(text):
        if guarded:
            result.skip("connectivity", " ".join(fields), "conditional source needs preprocessing")
            continue
        if section == "molecules":
            if len(fields) != 2 or not fields[1].isdigit() or int(fields[1]) < 1:
                result.skip(section, " ".join(fields), "invalid molecule population")
            continue
        if section and (section.startswith("virtual_sites") or section.startswith("dummies")):
            result.skip(section, " ".join(fields), "virtual-site boundary connectivity unsupported")
            continue
        if section not in _FUNCTIONS:
            continue
        try:
            n = 1 if section == "settles" else 2
            if mol not in sizes or len(fields) <= n or int(fields[n]) not in _FUNCTIONS[section]:
                raise ValueError("unknown molecule or unsupported connectivity function")
            pairs, unread = connectivity([(section, fields)])
            if unread or not pairs or any(a < 1 or b > sizes[mol] for a, b in pairs):
                raise ValueError("incomplete or out-of-bounds connectivity")
            result.value.setdefault(mol, set()).update(pairs)
            if int(fields[n]) not in _NOT_CHEMICAL.get(section, ()):
                chemical.setdefault(mol, set()).update(pairs)
        except (ValueError, IndexError) as exc:
            result.skip(section, " ".join(fields), str(exc))
    return result


def read_topology_graph(text: str) -> Reading[TopologyGraph | None]:
    """Expand checked molecule definitions in actual [molecules] order, one-based IDs."""
    atoms = parse_itp_atoms(text)
    result: Reading[TopologyGraph | None] = Reading(None, list(atoms.unread))
    if any((m := _SECTION_RE.match(line)) and m[1].lower() == "intermolecular_interactions"
           for line in text.splitlines()):
        result.skip("connectivity", "intermolecular_interactions",
                    "intermolecular connectivity requires a supported global reader")
    for mol, rows in atoms.value.items():
        if [row["nr"] for row in rows] != list(range(1, len(rows) + 1)):
            result.skip("atoms", mol, "atom IDs must be unique and sequential")
        if any(not math.isfinite(row["charge"]) for row in rows):
            result.skip("atoms", mol, "nonfinite atom charges")
    chemical: dict[str, set[tuple[int, int]]] = {}
    edges = _edges(text, {mol: len(rows) for mol, rows in atoms.value.items()}, chemical)
    result.unread.extend(edges.unread)
    names: list[str] = []
    charges: list[float] = []
    global_edges: set[tuple[int, int]] = set()
    chemical_edges: set[tuple[int, int]] = set()
    layout = molecule_layout(text)
    if not layout:
        result.skip("molecules", text[:80], "no explicit molecule layout")
    for mol, copies, size in layout:
        if size is None or mol not in atoms.value or copies < 1:
            result.skip("molecules", mol, "unknown molecule or invalid copy count")
            continue
        for _ in range(copies):
            offset = len(names)
            names.extend(row["name"] for row in atoms.value[mol])
            charges.extend(row["charge"] for row in atoms.value[mol])
            global_edges.update((a + offset, b + offset) for a, b in edges.value.get(mol, set()))
            chemical_edges.update((a + offset, b + offset) for a, b in chemical.get(mol, set()))
    if not result.unread:
        result.value = TopologyGraph(tuple(names), tuple(charges), frozenset(global_edges),
                                     sha256(text.encode()).hexdigest(),
                                     frozenset(chemical_edges))
    return result


def topology_graph(ctx: ToolContext, topology: Path, structure: Path,
                   context: Context) -> Reading[TopologyGraph | None]:
    """Read an approved view; preprocess directives with the manifest's exact context."""
    from tempfile import TemporaryDirectory

    from myrmidon.engines.gromacs.manifest import _preprocess

    text = topology.read_text()
    if any(line.lstrip().startswith("#") for line in text.splitlines()):
        with TemporaryDirectory(prefix="graph-") as directory:
            processed, stopped, _ = _preprocess(ctx, topology, structure, context, Path(directory),
                                           "connectivity")
        if processed is None:
            result: Reading[TopologyGraph | None] = Reading(None)
            result.skip("connectivity", str(topology), "; ".join(stopped))
            return result
        text = processed
    return read_topology_graph(text)
