"""A system built in one call: a polymer's topology, its components, a box, water, ions and
an index, each step writing files of its own.

    structure ──► pdb2gmx (or the topology given, or the force field alone)
      ──► components placed ──► editconf, and the translation it applied to the solute
      ──► the box and solvation guards ──► solvate
      ──► genion (when charged or salt is asked) ──► index

Where editconf moved the solute into its box by one vector, the build publishes it in the
two forms its users need, both in nm:

    box_translation_nm  = [dx, dy, dz]    = Δr = r_boxed − r_input, the translation applied
                                            to the solute's atoms; a volume in the input
                                            frame (a density map) moved by this same vector
                                            lies on the boxed solute
    map_shift_vector_nm = [−dx, −dy, −dz] = −Δr, the value of GROMACS's
                                            density-guided-simulation-shift-vector: GROMACS
                                            adds it to the atoms' coordinates before it
                                            evaluates the density forces, which brings the
                                            boxed atoms back into the frame of a map left
                                            where the input was

Neither is published where the solute was also turned.

A step's files are never edited by a later one: each writes its own copy of the topology,
so every file the ledger hashes is the file on disk. A failure at a step returns the files
of every step before it, so system_build continues from the last good files."""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict, deque
from collections.abc import Callable
from itertools import groupby, islice
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import (
    AtomMapping,
    AtomRange,
    Contract,
    MappedAtoms,
    Produces,
    new_atoms,
    preserves,
)
from myrmidon.core.manifest import (
    Context,
    FileRead,
    Manifest,
    SolventReplacement,
    spans,
    write_atomically,
)
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.provenance import CALL_EVENT, CALL_INPUTS
from myrmidon.core.tool import ToolContext, precheck, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.facts import manifest_location, system_manifest
from myrmidon.engines.gromacs import system
from myrmidon.engines.gromacs.common import read_gro_info, run_gmx, stage_topology
from myrmidon.engines.gromacs.complex import Component, Refusal, assemble, assembly_target
from myrmidon.engines.gromacs.index import ndx_groups
from myrmidon.engines.gromacs.itp import expanded_topology, molecule_layout, parse_itp_atoms
from myrmidon.engines.gromacs.manifest import (
    copy_source,
    copy_target,
    publish_copies,
    standalone_layout,
)
from myrmidon.engines.gromacs.prep import (
    SOLVATED_DENSITY,
    Pdb2gmxAnswers,
    Pdb2gmxPromptError,
    artifact,
    genion_run_input,
    pdb2gmx_charge,
    pdb2gmx_decisions,
    structure_input,
    water_density,
)
from myrmidon.engines.gromacs.run import gmx_error, grompp_warnings
from myrmidon.engines.inputs import require_input, resolve_in_ws, stage_output
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro as coordinates
from myrmidon.engines.structure.prepare import (
    SystemProfile,
    carry_residue_map,
    parse_pdb_atoms,
    read_structure_atoms,
)
from myrmidon.knowledge.chemistry import solvent_template, water_names
from myrmidon.text import tail

_IONS = re.compile(r"add\s+(\d+)\s+\S+\s+ions?\s+and\s+(\d+)\s+\S+\s+ions?")
_SOLVENT = re.compile(r"Number of solvent molecules:\s*(\d+)")
#: GROMACS' two wordings for a structure file with no atom records
_NO_ATOMS_RE = re.compile(
    r"Read 0 atoms|Number of atoms.*\bis 0\b|deduce atomnumbers when no pdb information"
)


def solvent_added(text: str) -> int | None:
    """The solvent molecules solvate says it added; None when it says none."""
    m = _SOLVENT.search(text)
    return int(m.group(1)) if m else None


def ions_added(text: str) -> tuple[int | None, int | None]:
    """(positive, negative) ions genion says it added; (None, None) when it says none."""
    m = _IONS.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def ion_charges(itp: Path) -> Reading[dict[str, int]]:
    """Complete ion charges, with unread atoms preventing partial charge totals."""
    read = parse_itp_atoms(itp.read_text(errors="replace"))
    return Reading({mol: round(sum(a["charge"] for a in atoms))
                    for mol, atoms in read.value.items()} if not read.unread else {}, read.unread)


def salt_of(ions: dict[str, int]) -> tuple[str | None, str | None]:
    """The cation and anion of the salt a build adds when none is named, under the names
    this force field's ions.itp gives them."""
    from myrmidon.knowledge.chemistry import salt_names

    positive, negative = salt_names()
    return (next((n for n in positive if ions.get(n) == 1), None),
            next((n for n in negative if ions.get(n) == -1), None))


def laid_out(top: Path, n_atoms: int, search: tuple[Path, ...]
             ) -> list[tuple[str, int, int, int]] | None:
    """(molecule, copies, atoms per copy, its first atom) for every [ molecules ] row, as
    the topology lays the structure's ``n_atoms`` out; None when the layout cannot be
    followed. A molecule whose definition is not read is sized from the atom count when it
    is the only one, in one copy."""
    layout = molecule_layout(expanded_topology(top, search)[0])
    unknown = [i for i, (_, _, size) in enumerate(layout) if size is None]
    known = sum(n * size for _, n, size in layout if size is not None)
    if len(unknown) > 1 or (unknown and layout[unknown[0]][1] != 1):
        return None
    out, start = [], 1
    for mol, n, size in layout:
        size = size if size is not None else n_atoms - known
        if size <= 0:
            return None
        out.append((mol, n, size, start))
        start += n * size
    return out if start - 1 == n_atoms else None


def _solvent_molecules(top: Path, search: tuple[Path, ...]) -> tuple[set[str], set[str]]:
    """(the water molecules, the ions) of a topology, as its subsystems read them."""
    molecules = system.molecule_kinds(expanded_topology(top, list(search))[0])
    kinds = [{mol for mol, found in molecules.items() if found == kind}
             for kind in ("solvent", "ions")]
    return kinds[0], kinds[1]


def layout_groups(top: Path, n_atoms: int, search: tuple[Path, ...]
                  ) -> tuple[list[int], list[int]] | None:
    """(the solute's atoms, the water's and ions') as the topology lays the structure out;
    None when the layout cannot be followed."""
    rows = laid_out(top, n_atoms, search)
    if rows is None:
        return None
    water, ions = _solvent_molecules(top, search)
    solute, solvent = [], []
    for mol, n, size, start in rows:
        (solvent if mol in water | ions else solute).extend(range(start, start + n * size))
    return solute, solvent


def bulk_water(top: Path, n_atoms: int, search: tuple[Path, ...]
               ) -> tuple[str, list[int]] | None:
    """(the molecule, the atoms) of the system's last water row: the bulk solvent genion
    replaces, apart from crystal waters kept before a component; None when the layout
    cannot be followed or holds no water."""
    rows = laid_out(top, n_atoms, search)
    water, _ = _solvent_molecules(top, search)
    last = next((r for r in reversed(rows or []) if r[0] in water), None)
    if last is None:
        return None
    mol, n, size, start = last
    return mol, list(range(start, start + n * size))


def with_water_model(text: str, forcefield: str, water: str) -> str:
    """A topology that defines no water, with the force field's model of ``water`` included
    before its ``[ system ]``, where grompp reads molecule definitions."""
    m = re.search(r"^\s*\[\s*system\s*\]", text, re.MULTILINE | re.IGNORECASE)
    at = m.start() if m else len(text)
    return text[:at] + f'; Include water topology\n#include "{forcefield}.ff/{water}.itp"\n\n' \
        + text[at:]


def index_with(ndx: Path, groups: list[tuple[str, list[int]]], keep: bool = True) -> None:
    """The index file with ``groups`` in place of any of the same name, appended to the
    groups it holds (``keep``) or alone."""
    names = {name.lower() for name, _ in groups}
    kept = [g for g in ndx_groups(ndx.read_text()) if g[0].lower() not in names] if keep \
        else []
    out = []
    for name, atoms in [*kept, *groups]:
        out.append(f"[ {name} ]")
        out += [" ".join(f"{a:4d}" for a in atoms[i:i + 15]) for i in range(0, len(atoms), 15)]
    ndx.write_text("\n".join(out) + "\n")


#: the largest per-atom deviation from one vector, in nm, that is still a pure translation:
#: two .gro files each round a coordinate to 0.001 nm
TRANSLATION_RESIDUAL_NM = 0.002


def box_translation(given: Path, boxed: Path) -> list[float] | None:
    """Δr = r_boxed − r_input in nm: the one vector editconf moved every atom of ``given``
    by to write ``boxed`` (the module docstring states both forms it is published in). None
    when the two files hold other atom counts or are unread, or when some atom moved
    otherwise by ``TRANSLATION_RESIDUAL_NM`` or more — the solute was turned as well, onto
    its principal axes say, and no translation alone relates the two frames."""
    import numpy as np

    before, after = coordinates.read(given), coordinates.read(boxed)
    if (isinstance(before, coordinates.GroUnread) or isinstance(after, coordinates.GroUnread)
            or before.n_atoms != after.n_atoms or not before.n_atoms):
        return None
    moved = after.positions_nm - before.positions_nm
    shift = moved.mean(axis=0)
    if np.linalg.norm(moved - shift, axis=1).max() >= TRANSLATION_RESIDUAL_NM:
        return None
    return [round(float(x), 3) + 0.0 for x in shift]


#: a box larger than any solute of its size fills: its volume in nm³, and for a solute large
#: enough to fill that, its volume per atom
BOX_VOLUME_NM3, BOX_VOLUME_PER_ATOM_NM3 = 25_000.0, 2.0


def box_unphysical(structure: Path) -> Precondition | None:
    """A box far larger than its atoms fill, refused before solvate fills it with water.

    Observed failure: a ligand's coordinates written in Å into the nm columns of a .gro put
    it tens of nm from its protein; editconf boxed the two in a cube of about 100 nm on an
    edge, and solvate, asked for tens of millions of waters, did not return. Refused when
    the box holds more than ``BOX_VOLUME_NM3`` and more than ``BOX_VOLUME_PER_ATOM_NM3``
    per atom. None for a physical box, or one that cannot be read (the reader's own finding
    says so)."""
    read, geometry = coordinates.header(structure), system.box_geometry(structure).value
    if isinstance(read, coordinates.GroUnread) or not geometry.lengths_nm:
        return None
    n, fields = read.declared_atoms, read.box_fields
    volume = fields[0] * fields[1] * fields[2]  # the box matrix is triangular
    if volume <= max(BOX_VOLUME_NM3, BOX_VOLUME_PER_ATOM_NM3 * n):
        return None
    lengths = " x ".join(f"{x:.1f}" for x in geometry.lengths_nm)
    return Precondition(
        id="SYSTEM_BOX_UNPHYSICAL",
        message=f"{structure.name}: a box of {lengths} nm ({volume:.0f} nm³) around {n} atoms "
        "is far larger than they fill; a .gro states coordinates in nm, a .pdb in Å",
        means="coordinates in Å read as nm place atoms ten times too far apart, and the box "
        "drawn around them takes millions of waters",
        suggestion="give each component's coordinates in the units of its format (a pose as "
        "its .pdb, which is laid on the .itp's atoms in nm), then build again",
        needs=["structure", "ligands"],
        details={"box_nm": [round(x, 3) for x in geometry.lengths_nm],
                 "volume_nm3": round(volume, 1), "atoms": n})


def structure_findings(p) -> list[Precondition]:
    """A parametrised system's structure that GROMACS cannot read beside its topology: its
    coordinates are read as a .gro, in the topology's atom order."""
    if p.topology is None or p.structure is None or p.structure.endswith(".gro"):
        return []
    return [Precondition(
        id="BUILD_STRUCTURE_NOT_GRO",
        message=f"{p.structure} is given with the topology {p.topology}, and a parametrised "
        "system's coordinates are read as a .gro in the topology's atom order",
        suggestion="give the system's .gro, or leave topology null to parametrise the "
        "structure", needs=["structure", "topology"])]


def rebox_solute(structure: Path, topology: Path, manifest: Manifest, target: Path
                 ) -> tuple[Path, Path, dict[str, tuple[int, int]]]:
    """Extract the manifest's solute without moving atoms and retain every ion population."""
    source = coordinates.read(structure)
    if isinstance(source, coordinates.GroUnread):
        raise ValueError(f"{source.path}: {source.reason}")
    if manifest.status != "resolved" or manifest.n_atoms != source.n_atoms:
        raise ValueError("reboxing needs a resolved manifest matching the source structure")
    kept = [c for c in manifest.components if c.kind not in ("solvent", "ions")]
    if not kept:
        raise ValueError("the source manifest contains no solute")
    ions = {}
    for c in manifest.components:
        if c.kind == "ions":
            if c.atoms_per_copy != 1:
                raise ValueError(f"genion cannot restore polyatomic ion {c.molecule}")
            if c.charge is None or not c.charge or abs(c.charge - round(c.charge)) > 1e-3:
                raise ValueError(f"the charge of ion {c.molecule} is unresolved")
            ions[c.molecule] = (ions.get(c.molecule, (0, 0))[0] + c.copies, round(c.charge))
    gro = target / "solute.gro"
    coordinates.subset(structure, [(c.start, c.end) for c in kept], gro)
    remove = {c.molecule for c in manifest.components if c.kind in ("solvent", "ions")}
    lines, section = [], ""
    for line in topology.read_text().splitlines():
        fields = line.split(";")[0].split()
        match = re.match(r"\s*\[\s*(\w+)\s*\]", line)
        if match:
            section = match[1].lower()
        if section == "molecules" and fields and fields[0] in remove:
            continue
        lines.append(line)
    top = target / "solute.top"
    top.write_text("\n".join(lines) + "\n")
    return gro, top, ions


def _converter_rows(index: str, elements: list[str], output: list[int],
                    matches: Callable[[int, int], bool]) -> dict[int, list[int]] | None:
    """Locate the complete indexed order among the final rows, allowing insertions."""
    if not elements:
        return None
    try:
        groups = ndx_groups(index)
    except ValueError:  # No data lost: a malformed index establishes no correspondence.
        return None
    if len(groups) == 1 and groups[0][0] == "prot_sort":
        order = groups[0][1]
        if sorted(order) != list(range(1, len(elements) + 1)):
            return None

        # The earliest and latest order-preserving placements bound every
        # assignment. Only their agreement identifies the retained rows.
        def place(rows, positions):
            placed = {}
            for row in rows:
                ordinal = next((i for i in positions if matches(row, i)), None)
                if ordinal is None:
                    return None
                placed[ordinal] = [row]
            return placed

        first = place(order, iter(output))
        if first and first == place(reversed(order), reversed(output)):
            return first
        return None

    # Paired groups describe unordered exchanges. Check each group as a whole
    # without using coordinates to narrow its set of candidates.
    sources = {k.removeprefix("prot_sort_source_"): v for k, v in groups
               if k.startswith("prot_sort_source_")}
    targets = {k.removeprefix("prot_sort_target_"): v for k, v in groups
               if k.startswith("prot_sort_target_")}
    expected = list(range(1, len(elements) + 1))
    if (len(output) != len(elements) or len(groups) != 2 * len(sources)
            or sources.keys() != targets.keys()
            or sorted(i for rows in sources.values() for i in rows) != expected
            or sorted(i for rows in targets.values() for i in rows) != expected):
        return None
    result = {}
    for key, rows in sources.items():
        remaining = set(rows)
        if len(rows) != len(targets[key]) or len({elements[i - 1] for i in rows}) != 1:
            return None
        for position in targets[key]:
            ordinal = output[position - 1]
            matched = next((i for i in remaining if matches(i, ordinal)), None)
            if matched is None:
                return None
            remaining.remove(matched)
            result[ordinal] = sorted(rows)
    return result


def _conversion_map(ctx, structure: Path, reorder: Path, manifest: Manifest,
                    output: Path, ignore_hydrogens: bool) -> AtomMapping | None:
    """Bind the indexed PDB rows to the converted block before any later copies."""
    # pdb2gmx writes a local index per chain to the same event-specific
    # name. Earlier indices survive as GROMACS's numbered backups.
    indices = []
    while (backup := reorder.with_name(f"#{reorder.name}.{len(indices) + 1}#")).is_file():
        indices.append(backup.read_text(errors="replace"))
        backup.unlink()
    indices.append(reorder.read_text(errors="replace"))
    reorder.unlink()
    source = artifact(ctx, structure, "structure")
    if source not in CALL_INPUTS.get() or manifest.status != "resolved":
        return None
    selected = parse_pdb_atoms(structure.read_text(errors="replace"))
    atoms, models, _ = selected.value
    if selected.unread or models != 1:
        return None
    # Later operations append components and solvent after the converted atoms.
    converted = coordinates.read(output)
    if isinstance(converted, coordinates.GroUnread):
        return None
    templates = list(islice((a for c in manifest.components for _ in range(c.copies)
                             for a in manifest.templates[c.molecule]), converted.n_atoms))
    if len(templates) != converted.n_atoms or any(
            (a.name, a.resname) != (converted.names[i], converted.resnames[i])
            for i, a in enumerate(templates)):
        return None
    omitted = {a.source_row for a in atoms if ignore_hydrogens and a.element in ("H", "D")}
    retained = [a for a in atoms if a.source_row not in omitted]
    # Uniform masses cannot distinguish atom identities. In that case require
    # the topology's type labels to match the PDB element symbols directly.
    labels = [t.element for t in templates]
    if len(set(labels)) == 1 and len({a.element for a in atoms}) > 1:
        labels = [t.atom_type for t in templates]
    # The converter sorts before adding atoms. With no input H in that sort,
    # every hydrogen in its product is new, even at an old H position.
    hydrogen = {i for i, label in enumerate(labels, 1)
                if label == "H" and templates[i - 1].element == "H"}
    added = hydrogen if not any(a.element in ("H", "D") for a in retained) else set()
    eligible = [i for i in range(1, converted.n_atoms + 1) if i not in added]
    unit = 10.0 ** -converted.decimals
    positions = converted.positions_nm.round(converted.decimals)

    def matches(row: int, ordinal: int) -> bool:
        atom = retained[row - 1]
        i = ordinal - 1
        template = templates[i]
        if atom.element != (labels[i] or "").upper():
            return False
        # Selected waters occupy their own chain and pdb2gmx renumbers them.
        water = (atom.resname in water_names() and template.resname in water_names()
                 and atom.name in ("O", "OW") and template.name == "OW")
        if not water:
            if (atom.resname, atom.resseq) != (template.resname, converted.resids[i]):
                return False
            if (atom.name != template.name
                    and not (atom.name in ("O", "OXT") and template.name in ("OC1", "OC2"))
                    and not (atom.resname == "ILE" and atom.name == "CD1"
                             and template.name == "CD")):
                return False
        return all(abs(x / 10 - y) <= unit / 2 + 1e-12
                   for x, y in zip(atom.xyz, positions[i], strict=True))

    if len(indices) == 1:
        indexed = _converter_rows(indices[0], [a.element for a in retained], eligible, matches)
        if not indexed:
            return None
    else:
        segments = [list(group) for _, group in groupby(retained, key=lambda a: a.segment)]
        components = [c for c in manifest.components if c.start <= converted.n_atoms]
        if len(indices) != len(segments) or len(segments) != len(components):
            return None
        indexed = {}
        offset = 0
        for index, segment, comp in zip(indices, segments, components, strict=True):
            if comp.molecule != f"Protein_chain_{segment[0].chain}" or comp.copies != 1:
                return None
            positions_in_chain = [i for i in range(comp.start, comp.end + 1) if i not in added]
            local = _converter_rows(index, [a.element for a in segment], positions_in_chain,
                                    lambda row, i, start=offset: matches(start + row, i))
            if not local:
                return None
            indexed.update({i: [offset + r for r in group] for i, group in local.items()})
            offset += len(segment)
    # After placing every retained input, the remaining hydrogen rows are
    # insertions, including those in a partially hydrogenated structure.
    added = hydrogen.difference(indexed)
    rows = {i: [retained[r - 1].source_row for r in group] for i, group in indexed.items()}
    single = [rows[i][0] if i in rows and len(rows[i]) == 1 else None
              for i in range(1, converted.n_atoms + 1)]
    target = MappedAtoms.selected(artifact(ctx, output, "structure"), single)
    target.added = sorted(added)
    target.candidates = {i: group for i, group in rows.items() if len(group) > 1}
    ws = ctx.workspace
    return AtomMapping(study=ws.root.name, producer=CALL_EVENT.get(), source=source,
                       source_event=ws.ledger.producer(source),
                       supplied=ws.supplied_input(source.path),
                       source_atoms=len(atoms), omitted=spans(omitted), targets=[target])


def _retained_rows(before: coordinates.Gro | coordinates.GroUnread,
                   after: coordinates.Gro | coordinates.GroUnread, *, boxing: bool) -> int:
    """Count a verified input prefix. GRO has no separate element column.

    The original rows must agree up to one translation at the written
    precision. Only solvation may append rows after that block.
    """
    import numpy as np

    if isinstance(before, coordinates.GroUnread) or isinstance(after, coordinates.GroUnread):
        return 0
    n = before.n_atoms
    if not n or after.n_atoms < n or (boxing and after.n_atoms != n):
        return 0
    if not (np.array_equal(before.names, after.names[:n])
            and np.array_equal(before.resnames, after.resnames[:n])
            and np.array_equal(before.resids, after.resids[:n])):
        return 0
    moved = (after.positions_nm[:n].round(after.decimals)
             - before.positions_nm.round(before.decimals))
    # Each output coordinate represents a rounding interval of one last digit.
    # A translation must lie in the intersection of all the intervals.
    unit = 10.0 ** -after.decimals
    return n if np.all(np.ptp(moved, axis=0) <= unit + 1e-12) else 0


def _boxed_rows(source: Path, output: Path) -> int:
    return _retained_rows(coordinates.read(source), coordinates.read(output), boxing=True)


def _solvated_atoms(ctx, source: Path, output: Path) -> tuple[MappedAtoms, coordinates.Gro] | None:
    product = coordinates.read(output)
    count = _retained_rows(coordinates.read(source), product, boxing=False)
    return (copy_target(ctx, output, [(source, count)]), product) if count else None


def _ion_mapping(ctx, source: Path, output: Path, log: str,
                 solvent: list[int] | None = None) -> AtomMapping | None:
    """Only genion's log identifies the displaced copies. Both indices are zero-based.

    The remaining solvent stays in source order, followed by the ions grouped by
    species. Check the reported sites against that order before claiming a link.
    """
    group = re.search(r"Number of \((\d+)-atomic\) solvent molecules:\s*(\d+)", log)
    sites = re.findall(r"Replacing solvent molecule (\d+) \(atom (\d+)\) with (\S+)", log)
    if not sites or not (group or solvent):
        return None
    before, after = coordinates.read(source), coordinates.read(output)
    if isinstance(before, coordinates.GroUnread) or isinstance(after, coordinates.GroUnread):
        return None
    if group:
        size, count = map(int, group.groups())
    else:
        # Each logged substitution exchanges one whole solvent for one ion.
        # The continuous group written to -n fixes both ends of that population.
        size = 1 + (before.n_atoms - after.n_atoms) // len(sites)
        if size <= 0:
            return None
        count = len(solvent) // size
    first = int(sites[0][1]) - size * int(sites[0][0])
    stop = first + size * count
    if solvent and (first + 1 != solvent[0] or stop != solvent[-1]):
        return None
    if (not size or first < 0 or stop > before.n_atoms
            or before.n_atoms - len(sites) * (size - 1) != after.n_atoms):
        return None
    removed = {}
    for copy, atom, ion in sites:
        row = int(atom)
        if int(copy) >= count or row != first + size * int(copy) or row in removed:
            return None
        removed[row] = ion

    target = MappedAtoms(target=artifact(ctx, output, "structure"), ranges=[])
    start = dest = 0
    by_ion = defaultdict(deque)
    for row in sorted(removed):
        if row > start:
            target.ranges.append(AtomRange(source_start=start + 1, target_start=dest + 1,
                                           count=row - start))
            dest += row - start
        start = row + size
        by_ion[removed[row]].append(row)
    if start < stop:
        target.ranges.append(AtomRange(source_start=start + 1, target_start=dest + 1,
                                       count=stop - start))
        dest += stop - start
    for i in range(dest, dest + len(sites)):
        rows = by_ion[after.names[i]]
        if not rows:
            return None
        row = rows.popleft()
        if not (after.positions_nm[i] == before.positions_nm[row]).all():
            return None
        target.exceptions.append((i + 1, None))
        target.replacements[i + 1] = (row + 1, row + size)
    if stop < before.n_atoms:
        target.ranges.append(AtomRange(source_start=stop + 1, target_start=dest + len(sites) + 1,
                                       count=before.n_atoms - stop))
    for block in target.ranges:
        i, j, n = block.source_start - 1, block.target_start - 1, block.count
        if not (before.positions_nm[i:i + n] == after.positions_nm[j:j + n]).all():
            return None
    return AtomMapping(study=ctx.workspace.root.name, producer=CALL_EVENT.get(),
                       **copy_source(ctx, source, before.n_atoms).model_dump(),
                       targets=[target], omitted=sorted(target.replacements.values()))


def build_system(ctx: ToolContext, p) -> Observation:
    precheck(ctx, structure_findings(p))
    ws = ctx.workspace
    run = ws.run_dir(ws.stage("prep"), p.output_prefix)
    gmx = ctx.engines.get("gromacs")
    search = (Path(gmx.data_dir),) if gmx is not None and gmx.data_dir else ()
    done: list[str] = []
    written: list[tuple[Path, str]] = []
    maps: list[ArtifactRef] = []
    said: list[str] = []
    facts: dict = {}
    findings: list[Finding] = []

    def refs(files) -> list[ArtifactRef]:
        return [ArtifactRef.from_path(path, role, root=ws.root) for path, role in files] + maps

    def stop(step: str, why: str, proc=None, found=(), code: str = "") -> Observation:
        """``step`` stopped: refused on its findings, else failed under ``code`` with
        ``why`` in the engine's own words."""
        retry = None
        if done:
            params = p.model_dump(mode="json")
            # Reboxing carries original-ion populations and atom descent from its source.
            # A partial rebox cannot be resumed as an ordinary build without losing them.
            if not p.rebox_from:
                params.update(structure=ws.relpath(gro), topology=ws.relpath(top), forcefield=None)
                params.update(termini={}, disulfides="as_found", merge_chains="no")
                if "components" in done:
                    params["ligands"] = []
                if "editconf" in done:
                    params.update(box_type=None, distance_nm=None)
                if "solvate" in done:
                    params["solvate"] = False
                if "genion" in done:
                    params.update(neutralize=False, concentration_mol_l=None)
            retry = {"tool": "system_build", "parameters": params}
        data = dict(
            summary=f"{step} failed: {why}" + (
                f"; completed {', '.join(done)}; call system_build with "
                + json.dumps(retry['parameters']) if retry else ""),
            failed_step=step, completed_steps=list(done), artifacts=refs(written),
            retry=retry,
            command=list(proc.args) if proc is not None else None,
            # GROMACS writes its progress on stdout and its fatal error on stderr: the error last
            log_tail=tail(proc.stdout + "\n" + proc.stderr, 30) if proc is not None else None,
            **facts)
        if found:
            return refused([*found, *findings], **data)
        return failed(code, why, findings=findings, **data)

    # (a) the topology: pdb2gmx on the structure, the one given, or the force field's alone
    structure = structure_input(ctx, p.structure) if p.structure else None
    charge: float | None = None
    decisions: dict[str, list[str]] = {}
    copies: list[MappedAtoms] = []
    wet_atoms = None
    reorder = run / f"{CALL_EVENT.get()}.reorder.ndx"
    if p.topology is not None:
        top = stage_topology(ctx, run, resolve_in_ws(ctx, p.topology))
        gro = structure
        forcefield = (fact.value if (fact := system.forcefield(top)) else None)
    elif structure is not None:
        gro, top = run / "processed.gro", run / "processed.top"
        args = ["pdb2gmx", "-f", str(structure), "-o", str(gro), "-p", str(top),
                "-i", str(run / "posre.itp"), "-ff", p.forcefield, "-water", p.water or "none"]
        if p.ignore_hydrogens:
            args.append("-ignh")
        if structure.suffix.lower() == ".pdb" and CALL_EVENT.get():
            args += ["-n", str(reorder)]
        answers = None
        try:
            if p.termini or p.disulfides != "as_found" or p.merge_chains != "no":
                read = read_structure_atoms(structure)
                atoms, _ = read.value
                if read.unread or not atoms:
                    raise Pdb2gmxPromptError("interactive preparation choices require a readable "
                                           "PDB or mmCIF with deposited chain and atom identities")
                answers = Pdb2gmxAnswers(atoms, termini=p.termini, disulfides=p.disulfides,
                                        merge_chains=p.merge_chains,
                                        ignore_hydrogens=p.ignore_hydrogens)
                if p.termini:
                    args.append("-ter")
                if p.disulfides != "as_found":
                    args.append("-ss")
                if p.merge_chains != "no":
                    args += ["-merge", "interactive"]
            proc = run_gmx(ctx, args, cwd=run, stdin=answers)
        except Pdb2gmxPromptError as exc:
            # No data lost: the unanswered prompt and its requested choice become the refusal.
            return stop("pdb2gmx", str(exc), found=[Precondition(
                id="BUILD_CHOICE_UNANSWERED", message=str(exc),
                needs=["termini", "disulfides", "merge_chains"])])
        if proc.returncode != 0 or not gro.exists():
            return stop("pdb2gmx", gmx_error(proc), proc, code="GMX_PDB2GMX_FAILED")
        if answers is not None:
            answers.verify(gro, top, search)
            findings += answers.unapplied()
        out = proc.stdout + proc.stderr
        if answers is not None:
            decision_read = answers.decisions(out)
            decisions = decision_read.value
            findings += decision_read.findings("pdb2gmx output")
        else:
            decisions = pdb2gmx_decisions(out)
        charge = pdb2gmx_charge(out)
        forcefield = p.forcefield
        written += [(gro, "structure"), (top, "topology")]
        done.append("pdb2gmx")
        said.append(f"pdb2gmx {p.forcefield}/{p.water or 'no water'}: "
                    f"{read_gro_info(gro)[0]} atoms, "
                    f"charge {charge if charge is not None else 'not reported'}"
                    + "".join(f"; {', '.join(v)}" for v in decisions.values() if v))
    else:
        forcefield = p.forcefield
        top, gro = run / "forcefield.top", None
        includes = ["forcefield.itp", *([f"{p.water}.itp"] if p.water else []), "ions.itp"]
        top.write_text("".join(f'#include "{forcefield}.ff/{inc}"\n\n' for inc in includes)
                       + f"[ system ]\n{p.output_prefix}\n\n[ molecules ]\n")
    initial_map = None
    original_ions = {}
    if p.rebox_from:
        source = system_manifest(ctx, {"structure": structure, "topology": top})
        if source is None:
            return stop("rebox", "no source manifest", code="REBOX_SOURCE_UNRESOLVED")
        try:
            gro, top, original_ions = rebox_solute(structure, top, source, run)
        except coordinates.GroNotWritten as exc:  # No data lost: the writer's code and reason
            return stop("rebox", str(exc), code=exc.code)
        except ValueError as exc:
            # No data lost: Coded refusal includes the extraction exception.
            return stop("rebox", str(exc), code="REBOX_SOURCE_UNRESOLVED")
        if CALL_EVENT.get():
            kept = [i for c in source.components if c.kind not in ("solvent", "ions")
                    for i in range(c.start, c.end + 1)]
            initial_map = AtomMapping(
                study=ws.root.name, producer=CALL_EVENT.get(),
                **copy_source(ctx, structure, source.n_atoms).model_dump(),
                omitted=[(c.start, c.end) for c in source.components
                         if c.kind in ("solvent", "ions")],
                targets=[MappedAtoms.selected(artifact(ctx, gro, "structure"), kept)])
        charge_read = _net_charge(top, search)
        charge = charge_read.value
        findings += charge_read.findings(str(top))
        written += [(gro, "structure"), (top, "topology")]
        done.append("rebox")
        facts["restored_ions"] = original_ions
        said.append("solute retained; solvent replaced and not equilibrated")
    facts["forcefield"] = forcefield

    # (b) the components, each with its atom types, restraints and one [ molecules ] row
    if p.ligands:
        components = [Component(
            structure=structure_input(ctx, c.structure, f"ligands[{i}].structure"),
            itp=resolve_in_ws(ctx, c.itp),
            restraints=resolve_in_ws(ctx, c.restraints) if c.restraints else None,
            define=c.restraints_define, label=f"ligands[{i}]") for i, c in enumerate(p.ligands)]
        made = assemble(gro, top, components, run, "complex", search)
        if isinstance(made, Refusal):
            return stop("components", made.summary, found=made.findings)
        gro, top = made.gro, made.top
        if CALL_EVENT.get():
            target, pose_maps = assembly_target(ctx, made, components)
            copies.append(target)
            maps.extend(pose_maps)
        findings += made.findings
        if made.net_charge is not None:
            charge = made.net_charge
        elif charge is not None:  # the polymer's charge from pdb2gmx, the components' added
            placed_read = parse_itp_atoms(expanded_topology(top, search)[0])
            findings += placed_read.findings(str(top))
            placed = placed_read.value
            charge = None if placed_read.unread else charge + sum(
                sum(a["charge"] for a in placed.get(c.molecule, [])) for c in made.placed)
        written += [(gro, "structure"), (top, "topology"),
                    *((path, "itp") for path in made.includes),
                    *((path, "structure") for path in made.posed)]
        done.append("components")
        facts["components"] = [vars(c) for c in made.placed]
        facts["convention_unchecked"] = [c.molecule for c in made.placed
                                         if not c.convention_checked]
        said.append("components " + ", ".join(
            f"{c.molecule} ({c.atoms} atoms" + (f", restrained under -D{c.define}"
                                                if c.define else "")
            + (f", laid on its parametrised atoms from the pose {c.posed_from} with "
               f"{c.hydrogens_placed} hydrogens placed" if c.posed_from else "") + ")"
            for c in made.placed))
    elif charge is None:
        charge_read = _net_charge(top, search)
        charge = charge_read.value
        findings += charge_read.findings(str(top))

    # (c) the box, then whether it already holds the solvent
    if p.box_type is not None:
        boxed = run / "boxed.gro"
        proc = run_gmx(ctx, ["editconf", "-f", str(gro), "-o", str(boxed), "-c",
                             "-d", str(p.distance_nm), "-bt", p.box_type], cwd=run)
        if proc.returncode != 0 or not boxed.exists():
            return stop("editconf", gmx_error(proc), proc, code="GMX_EDITCONF_FAILED")
        if p.rebox_from:
            try:
                coordinates.with_box(gro, boxed, boxed)
            except coordinates.GroNotWritten as exc:  # No data lost: the reason stops the build
                return stop("editconf", str(exc), code=exc.code)
        translation = box_translation(gro, boxed)
        if CALL_EVENT.get() and (count := _boxed_rows(gro, boxed)):
            copies.append(copy_target(ctx, boxed, [(gro, count)]))
        gro = boxed
        written.append((gro, "structure"))
        done.append("editconf")
        said.append(f"{p.box_type} box, {p.distance_nm} nm clearance: {read_gro_info(gro)[1]}")
        if translation is not None:
            facts["box_translation_nm"] = translation
            facts["map_shift_vector_nm"] = [-x + 0.0 for x in translation]
            said.append(
                "solute translated into the box by box_translation_nm "
                f"{translation} nm (r_boxed − r_input); map_shift_vector_nm "
                f"{facts['map_shift_vector_nm']} nm, its negative, is the "
                "density-guided-simulation-shift-vector for a map left in the input frame")
        if p.distance_nm < 1.0:
            findings.append(Finding(
                id="BOX_CLEARANCE_TIGHT",
                message=f"solute-box distance {p.distance_nm} nm < 1.0 nm: with 1.0-1.2 nm "
                "cutoffs the solute may see its periodic image"))
    facts["box_nm"] = read_gro_info(gro)[1]
    if p.solvate:
        oversized = box_unphysical(gro)
        if oversized is not None:
            return stop("solvate", oversized.message, found=[oversized])
        density_reading = water_density(gro)
        count, name, density = density_reading.value
        findings += density_reading.findings(str(gro))
        if density is not None and density > SOLVATED_DENSITY:
            return stop("solvate", f"the box already holds {count} {name}", found=[Precondition(
                id="SOLVATE_ALREADY_SOLVATED",
                message=f"{ws.relpath(gro)} holds {count} {name} molecules, {density:.1f} per "
                "nm³ of its box: it is solvated, and a second solvation wraps a shell around it",
                suggestion="build it with solvate false, or from the bare solute",
                needs=["solvate"])])

        # (d) water, from the template of the water model's geometry, its molecule defined
        solvated, top_s = run / "solvated.gro", run / "solvated.top"
        shutil.copy(top, top_s)
        solvent_read = parse_itp_atoms(expanded_topology(top_s, search)[0])
        findings += solvent_read.findings(str(top_s))
        if "SOL" not in solvent_read.value and not forcefield:
            return stop("solvate", "the topology defines no water and names no force field",
                        found=[Precondition(id="SOLVATE_WATER_UNDEFINED",
                            message="The supplied topology has no SOL molecule definition or "
                                    "parent force field from which to include the water model.",
                            suggestion="the components in ligands with forcefield and water, "
                                       "or the system's complete topology with its water model",
                            needs=["topology", "ligands", "forcefield", "water"])])
        if "SOL" not in solvent_read.value and forcefield:
            top_s.write_text(with_water_model(top_s.read_text(), forcefield, p.water))
        proc = run_gmx(ctx, ["solvate", "-cp", str(gro), "-cs", solvent_template(p.water),
                             "-o", str(solvated), "-p", str(top_s)], cwd=run)
        if proc.returncode != 0 or not solvated.exists():
            return stop("solvate", gmx_error(proc), proc, code="GMX_SOLVATE_FAILED")
        facts["n_solvent"] = solvent_added(proc.stdout + proc.stderr)
        if CALL_EVENT.get():
            wet_atoms = _solvated_atoms(ctx, gro, solvated)
            if wet_atoms is not None:
                copies.append(wet_atoms[0])
        gro, top = solvated, top_s
        written += [(gro, "structure"), (top, "topology")]
        done.append("solvate")
        said.append(f"{facts['n_solvent']} waters from {solvent_template(p.water)}")

    copied_top = top
    ion_maps = []

    # (e) ions, when the system is charged or salt is asked
    charged = charge is None or abs(charge) > 1e-3
    # water to replace: this call's, or a box brought solvated; crystal waters kept in a
    # vacuum build are solute, never counter-ions
    density_reading = water_density(gro)
    density = density_reading.value[2]
    findings += density_reading.findings(str(gro))
    wet = p.solvate or (density is not None and density > SOLVATED_DENSITY)
    ion_passes = list(original_ions.items()) if p.rebox_from else [(None, None)]
    for ion_name, population in ion_passes:
        if not wet or (not p.rebox_from and not (
                (p.neutralize and charged) or p.concentration_mol_l)):
            continue
        ions_itp = next((d / f"{forcefield}.ff" / "ions.itp" for d in (run, *search)
                         if forcefield and (d / f"{forcefield}.ff" / "ions.itp").is_file()), None)
        ions_read = ion_charges(ions_itp) if ions_itp is not None else Reading({})
        findings += ions_read.findings(str(ions_itp))
        salt = salt_of(ions_read.value)
        pos, neg = p.positive_ion or salt[0], p.negative_ion or salt[1]
        if population:
            count, valence = population
            pos, neg = ion_name, ion_name
        if pos is None or neg is None:
            return stop("genion", "no ion names", found=[Precondition(
                id="BUILD_IONS_UNRESOLVED",
                message="no ions are named, and "
                + (f"{forcefield}.ff/ions.itp" if forcefield else "no force field")
                + " names no sodium and chloride molecules here",
                suggestion="positive_ion and negative_ion as the force field's ions.itp names "
                "them", needs=["positive_ion", "negative_ion"])])
        facts.update(positive_ion=pos, negative_ion=neg, ions_from=", ".join(dict.fromkeys(
            "given" if given else f"{forcefield}.ff/ions.itp"
            for given in (p.positive_ion, p.negative_ion))))
        if population:
            facts["ions_from"] = "source manifest"
        ion_run = run / f"ions_{len(done)}" if p.rebox_from else run
        ion_run.mkdir(exist_ok=True)
        tpr, files, proc = genion_run_input(ctx, ion_run, gro, top)
        written += files
        if tpr is None:
            return stop("genion", f"grompp could not make genion's run input: "
                        f"{gmx_error(proc)}", proc, code="GROMPP_FAILED")
        suffix = f"ionized_{len(done)}" if p.rebox_from else "ionized"
        ionized, top_i = run / f"{suffix}.gro", run / f"{suffix}.top"
        shutil.copy(top, top_i)
        # genion replaces molecules of one continuous group, named as the molecule it edits
        # in [ molecules ]: the bulk water alone, not crystal waters kept before a component
        bulk = bulk_water(top, read_gro_info(gro)[0], search)
        group = bulk[0] if bulk else "SOL"
        args = ["genion", "-s", str(tpr), "-o", str(ionized), "-p", str(top_i),
                "-pname", pos, "-nname", neg, *(["-neutral"] if p.neutralize else []),
                *(["-conc", str(p.concentration_mol_l)] if p.concentration_mol_l else [])]
        if population:
            count, valence = population
            args = ["genion", "-s", str(tpr), "-o", str(ionized), "-p", str(top_i),
                    "-pname" if valence > 0 else "-nname", ion_name,
                    "-pq" if valence > 0 else "-nq", str(valence),
                    "-np" if valence > 0 else "-nn", str(count)]
        if bulk is not None:
            index_with(run / "genion.ndx", [bulk], keep=False)
            args += ["-n", str(run / "genion.ndx")]
        proc = run_gmx(ctx, args, cwd=run, stdin=f"{group}\n")
        if proc.returncode != 0 or not ionized.exists():
            return stop("genion", gmx_error(proc), proc, code="GMX_GENION_FAILED")
        n_pos, n_neg = ions_added(proc.stdout + proc.stderr)
        facts.update(n_ions_positive=n_pos, n_ions_negative=n_neg)
        if CALL_EVENT.get():
            ions = _ion_mapping(ctx, gro, ionized, proc.stderr, bulk[1] if bulk else None)
            if ions:
                ion_maps.append((top_i, ions))
        gro, top = ionized, top_i
        written += [(gro, "structure"), (top, "topology")]
        done.append("genion")
        said.append(f"+{n_pos} {pos} / -{n_neg} {neg} ({facts['ions_from']})")
        if charge is not None and population:
            charge = round(charge + population[0] * population[1], 4)
        elif charge is not None and n_pos is not None:
            charge = round(charge + n_pos - n_neg, 4)
    if not wet and charged and p.neutralize:
        said.append("no water: no ions added")

    # the system's own names, then (f) its index: make_ndx's default groups, and the solute
    # and its solvent as the topology lays them out
    final_gro, final_top = run / f"{p.output_prefix}.gro", run / f"{p.output_prefix}.top"
    for made, final in ((gro, final_gro), (top, final_top)):
        if made.resolve() != final.resolve():
            shutil.copy(made, final)
    carry_residue_map([structure, resolve_in_ws(ctx, p.topology) if p.topology else None],
                      [final_gro, final_top])
    ndx = run / "index.ndx"
    proc = run_gmx(ctx, ["make_ndx", "-f", str(final_gro), "-o", str(ndx)], cwd=run, stdin="q\n")
    if proc.returncode != 0 or not ndx.exists():
        written[:0] = [(final_gro, "structure"), (final_top, "topology")]
        return stop("index", gmx_error(proc), proc, code="GMX_MAKE_NDX_FAILED")
    n_atoms, box = read_gro_info(final_gro)
    split = layout_groups(final_top, n_atoms, search)
    if split is not None and split[1]:
        index_with(ndx, [("Solute", split[0]), ("Water_and_ions", split[1])])
    done.append("index")

    residuetypes = search[0] / "residuetypes.dat" if search else None
    defines = system.restraint_defines(final_top, list(search))
    profile = SystemProfile(
        forcefield=forcefield,
        restraint_defines=[d for d in defines.value.split() if d],
        tc_grps=system.coupling_groups(final_top, list(search), ndx, residuetypes).value,
        **decisions)
    net_read = _net_charge(final_top, search)
    net = net_read.value
    findings += net_read.findings(str(final_top))
    net = net if net is not None else charge
    final = [(final_gro, "structure"), (final_top, "topology"), (ndx, "index")]
    manifest = system_manifest(ctx, {"topology": final_top, "structure": final_gro,
                                     "index": ndx}, Context())
    apart = [f for f in (manifest.findings if manifest is not None else [])
             if isinstance(f, Finding) and f.severity == "block"]
    if apart:
        return stop("manifest", apart[0].message, found=apart)
    mapping_input = []
    mapped_top, mapped_layout = final_top, manifest
    if CALL_EVENT.get() and reorder.is_file() and manifest is not None:
        # An unboxed conversion can fail preprocessing before a layout is read.
        # Verify the converter's own topology against the direct coordinate copy,
        # leaving the system's unresolved manifest and compiler findings intact.
        converted = run / "processed.gro"
        if (gro == converted and top != final_top and not manifest.n_atoms
                and "structure" not in manifest.correspondence):
            mapped_top = top
            mapped_layout = standalone_layout(ctx, top, final_gro)
        initial_map = _conversion_map(ctx, structure, reorder, mapped_layout, converted,
                                      p.ignore_hydrogens)
    if (CALL_EVENT.get() and gro == structure and p.topology and n_atoms
            and manifest and manifest.status == "resolved"):
        # The final file is a direct copy even when no preparation step ran.
        copies.append(copy_target(ctx, final_gro, [(structure, n_atoms)]))
    if copies or initial_map:
        # Publish only against the last witnessed layout. A later change of
        # composition has its own topology and cannot inherit these ordinals.
        last = copies[-1] if copies else initial_map.targets[-1]
        final_copy = None
        if last.target.path in (ws.relpath(gro), ws.relpath(final_gro)):
            if last.target.path != ws.relpath(final_gro):
                if p.rebox_from:
                    final_copy = final_gro
                else:
                    copies.append(copy_target(ctx, final_gro, [(gro, n_atoms)]))
        else:
            mapped_top = copied_top
            mapped_layout = manifest if copied_top == final_top else None
            if (mapped_top, "topology") not in written:
                written.append((mapped_top, "topology"))
        ref = publish_copies(ctx, mapped_top, copies, initial_map, mapped_layout,
                             solvent=wet_atoms, final=final_copy)
        maps.append(ref)
        if p.rebox_from:
            mapping_input.append(ref)
            if manifest is not None:
                manifest.solvent_replacement = SolventReplacement(mapping=FileRead(
                    role=ref.role, path=ref.path, sha256=ref.sha256))
    for ion_top, ions in ion_maps:
        last_pass = ion_top == top
        ref = publish_copies(ctx, final_top if last_pass else ion_top, [], ions,
                             manifest if last_pass else None,
                             final=final_gro if last_pass and gro != final_gro else None)
        maps.append(ref)
    if manifest is not None and mapping_input:
        manifest = manifest.sealed()
        write_atomically(manifest_location(ws, final_top), manifest)
    box_read = system.box_geometry(final_gro)
    findings += box_read.findings(str(final_gro))
    return Observation(
        ok=True,
        summary=f"Built {ws.relpath(final_gro)}: " + "; ".join(said)
        + f"; {n_atoms} atoms, net charge " + (f"{net:g}" if net is not None else "not read"),
        artifacts=refs([*final, *written]), inputs=mapping_input,
        findings=findings,
        structure=ws.relpath(final_gro), topology=ws.relpath(final_top),
        index=ws.relpath(ndx), completed_steps=done, n_atoms=n_atoms,
        net_charge=net,
        manifest=manifest.view() if manifest is not None else None,
        system_profile=profile.model_dump(exclude_defaults=True),
        **{**facts, "box_nm": box, "box": box_read.value.model_dump()})


def _net_charge(top: Path, search: tuple[Path, ...]) -> Reading[float | None]:
    """The complete system charge, or unknown with the rows that could not be read."""
    text, missing = expanded_topology(top, search)
    read = parse_itp_atoms(text)
    charges = {m: sum(a["charge"] for a in atoms) for m, atoms in read.value.items()}
    layout = molecule_layout(text)
    # Explicit charges for every molecule do not depend on force-field parameters.
    if any(m not in charges for m, _, _ in layout):
        for name in missing:
            read.skip("include", name, "topology include not found")
    value = None
    if not read.unread and layout and all(m in charges for m, _, _ in layout):
        value = round(sum(n * charges[m] for m, n, _ in layout), 4) + 0.0
    return Reading(value, read.unread)


class Pdb2gmxRequest(BaseModel):
    """A GROMACS topology generated from a structure in a named force field."""

    structure: str = Field(description="input structure (.pdb/.gro), study-relative")
    forcefield: str = Field(
        description="force field name, e.g. 'amber99sb-ildn' (required — never defaulted)"
    )
    water: str = Field(description="water model, e.g. 'tip3p' (required — never defaulted)")
    ignore_hydrogens: bool = Field(default=False, description="drop the structure's hydrogens "
                                   "and rebuild them from the force field")
    output_prefix: str = Field(default="processed")


@recorded("gmx_pdb2gmx", requires={"gromacs"},
          contract=Contract(consumes={"structure": "structure"},
                            produces=(Produces("structure", layout_of=new_atoms,
                                               mapped_by="atom_mapping"),
                                      Produces("topology"))))
def pdb2gmx(ctx: ToolContext, params: Pdb2gmxRequest) -> Observation:
    """pdb2gmx on ``structure`` in the named force field and water model: its coordinates and
    topology, with the atom count, and the net charge and choices read from its output."""
    structure, forcefield, water = params.structure, params.forcefield, params.water
    ignore_hydrogens, output_prefix = params.ignore_hydrogens, params.output_prefix
    stage = ctx.workspace.stage("prep")
    source = structure_input(ctx, structure)
    prefix = stage_output(stage, output_prefix).name  # into its own stage
    gro = stage / f"{prefix}.gro"
    top = stage / f"{prefix}.top"
    itp = stage / f"{prefix}_posre.itp"
    args = [
        "pdb2gmx", "-f", str(source), "-o", str(gro), "-p", str(top),
        "-i", str(itp), "-ff", forcefield, "-water", water,
    ]
    if ignore_hydrogens:
        args.append("-ignh")
    reorder = stage / f"{CALL_EVENT.get()}.reorder.ndx"
    if source.suffix.lower() == ".pdb" and CALL_EVENT.get():
        args += ["-n", str(reorder)]
    proc = run_gmx(ctx, args, cwd=stage)
    command = list(proc.args)
    if proc.returncode != 0 or not gro.exists():
        advisory = []
        if _NO_ATOMS_RE.search(proc.stderr + proc.stdout):
            advisory.append(Finding(
                id="STRUCTURE_HAS_NO_ATOMS",
                message=f"GROMACS read no atoms from {structure}: the file has no "
                "parsable ATOM/HETATM records: no force field, water model or -ignh changes "
                "that",
                suggestion="report the input as corrupt",
            ))
        data = dict(command=command, log_tail=tail(proc.stderr))
        if advisory:
            return refused(advisory, summary=f"pdb2gmx failed (exit {proc.returncode}): the "
                           "input structure contains no atoms", **data)
        why = gmx_error(proc)
        return failed("GMX_PDB2GMX_FAILED", why, summary=f"pdb2gmx failed: {why}", **data)
    mappings = []
    if CALL_EVENT.get() and reorder.is_file():
        manifest = standalone_layout(ctx, top, gro)
        mapping = _conversion_map(ctx, source, reorder, manifest, gro, ignore_hydrogens)
        if mapping:
            mappings.append(publish_copies(ctx, top, [], mapping, manifest))
    n_atoms, box = read_gro_info(gro)
    charge = pdb2gmx_charge(proc.stderr + proc.stdout)
    gmx_info = ctx.engines.get("gromacs")
    search = [Path(gmx_info.data_dir)] if gmx_info and gmx_info.data_dir else []
    defines_fact = system.restraint_defines(top, search)
    tc_fact = system.coupling_groups(top, search)
    defines_list = [d for d in defines_fact.value.split() if d]
    profile = SystemProfile(
        protein_atoms=n_atoms,
        forcefield=forcefield,
        restraint_defines=defines_list,
        tc_grps=tc_fact.value,
        **pdb2gmx_decisions(proc.stdout + proc.stderr),
    )
    return Observation(
        ok=True,
        summary=(
            f"Topology generated with {forcefield}/{water}: "
            f"{n_atoms} atoms, net charge "
            f"{charge if charge is not None else 'not reported by GROMACS'}"
        ),
        command=command,
        artifacts=[
            artifact(ctx, gro, "structure"),
            artifact(ctx, top, "topology"),
            *mappings,
        ],
        n_atoms=n_atoms,
        box_nm=box,
        net_charge=charge,
        forcefield=forcefield,
        water_model=water,
        system_profile=profile.model_dump(exclude_defaults=True),
    )


class EditconfRequest(BaseModel):
    """The periodic box defined around a structure."""

    structure: str
    box_type: str = Field(description="cubic | triclinic | dodecahedron | octahedron")
    distance_nm: float = Field(
        description="minimum solute-box distance in nm (required — never defaulted)"
    )
    output: str = Field(default="boxed.gro")


@recorded("gmx_editconf", requires={"gromacs"},
          contract=Contract(consumes={"structure": "structure"},
                            produces=(Produces("structure", layout_of=preserves("structure")),)))
def editconf(ctx: ToolContext, params: EditconfRequest) -> Observation:
    """editconf centring ``structure`` in a ``box_type`` box at ``distance_nm`` from the
    solute; a clearance below 1.0 nm is said."""
    structure, box_type = params.structure, params.box_type
    distance_nm, output = params.distance_nm, params.output
    stage = ctx.workspace.stage("prep")
    source = structure_input(ctx, structure)
    out = stage_output(stage, output)
    args = [
        "editconf", "-f", str(source), "-o", str(out),
        "-c", "-d", str(distance_nm), "-bt", box_type,
    ]
    proc = run_gmx(ctx, args, cwd=stage)
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        why = gmx_error(proc)
        return failed("GMX_EDITCONF_FAILED", why, summary=f"editconf failed: {why}",
                      command=command, log_tail=tail(proc.stderr))
    n_atoms, box = read_gro_info(out)
    warnings = []
    if distance_nm < 1.0:
        warnings.append(
            Finding(
                id="BOX_CLEARANCE_TIGHT",
                message=f"solute-box distance {distance_nm} nm < 1.0 nm — with "
                "typical 1.0-1.2 nm cutoffs the solute may see its periodic image",
            )
        )
    return Observation(
        ok=True,
        summary=f"Box defined: {box_type}, d = {distance_nm} nm, "
        f"box = {box} nm",
        command=command,
        artifacts=[artifact(ctx, out, "structure")],
        preserved_order=bool(_boxed_rows(source, out)),
        findings=warnings,
        n_atoms=n_atoms,
        box_nm=box,
    )


def solvation_findings(ctx: ToolContext, structure: str) -> tuple[list[Finding], list[str]]:
    """(findings, checks made) on solvating ``structure``: one that is already solvated, or
    whose box is far larger than its atoms fill (:func:`box_unphysical`), is refused.

    A second solvation shell is not an error GROMACS reports: it wraps thousands of waters
    around a box that is already solvated, and every later step runs on a system many
    times the size that was meant.
    """
    warnings: list[Finding] = []
    checked = ["input_files"]
    path, missing = require_input(ctx, "structure", structure)
    if missing:
        return [missing], checked
    reading = water_density(path)
    count, residue, density = reading.value
    warnings += reading.findings(str(path))
    if not reading.unread:
        checked.append("already_solvated")
    if density is not None and density > SOLVATED_DENSITY:
        warnings.append(Finding(
            id="SOLVATE_ALREADY_SOLVATED",
            message=f"{structure} already holds {count} {residue} molecules, "
            f"{density:.1f} per nm³ of its box: solvating it again wraps a second shell "
            "around it",
            suggestion="the bare solute structure",
        ))
    oversized = box_unphysical(path)
    if oversized is not None:
        warnings.append(oversized)
    return warnings, checked


class SolvateRequest(BaseModel):
    """The boxed structure filled with solvent."""

    structure: str
    topology: str
    solvent_coords: str = Field(default="spc216.gro", description="solvent template")
    output: str = Field(default="solvated.gro")


@recorded("gmx_solvate", requires={"gromacs"},
          contract=Contract(consumes={"structure": "structure", "topology": "topology"},
                            produces=(Produces("structure", layout_of=new_atoms,
                                               mapped_by="atom_mapping"), Produces("topology"))))
def solvate(ctx: ToolContext, params: SolvateRequest) -> Observation:
    """solvate filling the box of ``structure`` with ``solvent_coords``, on a copy of
    ``topology`` in the stage, refused on a structure already solvated; the solvent count is
    read from its output."""
    precheck(ctx, solvation_findings(ctx, params.structure)[0])
    structure, topology = params.structure, params.topology
    solvent_coords, output = params.solvent_coords, params.output
    stage = ctx.workspace.stage("prep")
    source = structure_input(ctx, structure)
    given = resolve_in_ws(ctx, topology)
    # solvate rewrites the topology it is given. Edit a copy in this stage rather than the
    # file the study started from: mutating a planted input destroys the starting point
    # the ledger's input hash names.
    consumed = [artifact(ctx, source, "structure"), artifact(ctx, given, "topology")]
    staged = stage_topology(ctx, stage, given)
    out = stage_output(stage, output)
    args = [
        "solvate", "-cp", str(source), "-cs", solvent_coords,
        "-o", str(out), "-p", str(staged),
    ]
    proc = run_gmx(ctx, args, cwd=stage)
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        why = gmx_error(proc)
        return failed("GMX_SOLVATE_FAILED", why, summary=f"solvate failed: {why}",
                      command=command, log_tail=tail(proc.stderr))
    n_atoms, box = read_gro_info(out)
    n_solvent = solvent_added(proc.stderr + proc.stdout)
    mappings = []
    target = _solvated_atoms(ctx, source, out)
    if target:
        carry_residue_map([source, given], [out, staged])
        mappings.append(publish_copies(ctx, staged, [target[0]], solvent=target))
    return Observation(
        ok=True,
        summary=f"Solvated: {n_solvent if n_solvent is not None else '?'} solvent "
        f"molecules, {n_atoms} atoms total",
        command=command,
        inputs=consumed,
        artifacts=[
            artifact(ctx, out, "structure"),
            artifact(ctx, staged, "topology"),
            *mappings,
        ],
        n_atoms=n_atoms,
        n_solvent=n_solvent,
        box_nm=box,
    )


class GenionRequest(BaseModel):
    """Solvent molecules replaced with ions to neutralise or reach a concentration."""

    structure: str | None = Field(default=None, description="the solvated structure the "
                                  "ions' run input is built from; this or tpr")
    tpr: str | None = Field(default=None, description="a run input already made for genion")
    topology: str = Field(description="the solvated topology")
    output: str = Field(default="ionized.gro")
    neutralize: bool = Field(default=True)
    concentration_mol_l: float | None = Field(
        default=None, description="add ions to this concentration (mol/l)"
    )
    positive_ion: str = Field(default="NA")
    negative_ion: str = Field(default="CL")
    replace_group: str = Field(default="SOL", description="the group of solvent molecules "
                               "replaced, named as the molecule [ molecules ] lists them")
    index: str | None = Field(default=None, description="an index holding replace_group, "
                              "when it is not a default group (the bulk water apart from "
                              "crystal waters kept before a ligand)")

    @model_validator(mode="after")
    def _one_input(self) -> GenionRequest:
        if (self.structure is None) == (self.tpr is None):
            raise ValueError("give structure (the solvated .gro; genion's run input is built "
                             "from it) or tpr (one already made), not both and not neither")
        return self


@recorded("gmx_genion", requires={"gromacs"},
          contract=Contract(consumes={"tpr": "tpr", "structure": "structure",
                                      "topology": "topology", "index": "index"},
                            produces=(Produces("structure", layout_of=new_atoms,
                                               mapped_by="atom_mapping"), Produces("topology"))))
def genion(ctx: ToolContext, p: GenionRequest) -> Observation:
    """genion replacing ``p.replace_group`` with ions, from ``p.tpr`` or a run input built
    from ``p.structure``, on a copy of ``p.topology`` in the stage; the ion counts are read
    from its output."""
    stage = ctx.workspace.stage("prep")
    given = resolve_in_ws(ctx, p.topology)
    if given.parent == stage:
        # Keep the solvated topology and its sealed layout intact.
        stage = ctx.workspace.run_dir(stage, "genion")
    built = []
    if p.tpr is not None:
        tpr = resolve_in_ws(ctx, p.tpr)
    else:
        source = structure_input(ctx, p.structure)
        tpr, built, stopped = _genion_run_input(ctx, stage, source, given)
        if stopped is not None:
            return stopped
    # genion rewrites the topology too — see solvate
    consumed = [artifact(ctx, tpr, "tpr"), artifact(ctx, given, "topology")]
    topology = stage_topology(ctx, stage, given)
    out = stage_output(stage, p.output)
    args = [
        "genion", "-s", str(tpr), "-o", str(out), "-p", str(topology),
        "-pname", p.positive_ion, "-nname", p.negative_ion,
    ]
    if p.neutralize:
        args.append("-neutral")
    if p.concentration_mol_l is not None:
        args += ["-conc", str(p.concentration_mol_l)]
    if p.index:
        args += ["-n", str(resolve_in_ws(ctx, p.index))]
    proc = run_gmx(ctx, args, cwd=stage, stdin=p.replace_group + "\n")
    command = list(proc.args)
    if proc.returncode != 0 or not out.exists():
        # genion rewrites -p before it writes -o; GROMACS keeps the prior version as
        # #name.N#. If one is there, the topology this call used is not the one it was
        # given any more, and a retry against it adds a second round of ions.
        backups = sorted(stage.glob(f"#{topology.name}.*#"))
        advisory = []
        if backups:
            advisory.append(Finding(
                id="GENION_TOPOLOGY_ALREADY_EDITED",
                message=f"genion failed after rewriting {topology.name} "
                f"({len(backups)} GROMACS backup(s): {backups[-1].name}): a retry on it adds "
                "ions on top of those already counted",
                suggestion=f"the original topology ({p.topology}) or {backups[-1].name}",
            ))
        why = gmx_error(proc)
        return failed("GMX_GENION_FAILED", why,
                      advisory[0].suggestion if advisory else "",
                      summary=f"genion failed: {why}"
                      + (f" after editing {topology.name}" if advisory else ""),
                      command=command, log_tail=tail(proc.stderr), findings=advisory)
    n_atoms, box = read_gro_info(out)
    n_pos, n_neg = ions_added(proc.stderr + proc.stdout)
    if p.structure:
        ions = _ion_mapping(ctx, source, out, proc.stderr)
        if ions:
            carry_residue_map([source, given], [out, topology])
            built.append(publish_copies(ctx, topology, [], ions))
    return Observation(
        ok=True,
        summary=f"Ions added: +{n_pos if n_pos is not None else '?'} / "
        f"-{n_neg if n_neg is not None else '?'}; {n_atoms} atoms total",
        command=command,
        inputs=consumed,
        artifacts=[
            *built,
            artifact(ctx, out, "structure"),
            artifact(ctx, topology, "topology"),
        ],
        n_atoms=n_atoms,
        n_ions_positive=n_pos,
        n_ions_negative=n_neg,
        box_nm=box,
    )


def _genion_run_input(ctx: ToolContext, stage: Path, structure: Path, topology: Path):
    """(the .tpr genion reads, its artifacts, a failed observation or None)."""
    tpr, files, proc = genion_run_input(ctx, stage, structure, topology)
    if tpr is None:
        why = gmx_error(proc)
        return None, [], failed(
            "GROMPP_FAILED", why, summary=f"grompp could not make genion's run input from "
            f"{ctx.workspace.relpath(structure)} and {ctx.workspace.relpath(topology)}: {why}",
            command=list(proc.args), findings=grompp_warnings(proc.stderr),
            log_tail=tail(proc.stderr, 30))
    return tpr, [artifact(ctx, path, role) for path, role in files], None
