"""Components placed into a system: one coordinate file and one topology.

grompp reads a topology top to bottom: every ``[ atomtypes ]`` before the first
``[ moleculetype ]``, a molecule's position restraints inside its own moleculetype, and the
``[ molecules ]`` rows in the order the coordinates lay the atoms out. A component's .itp as
acpype writes it opens with its own ``[ atomtypes ]``, so including it where the molecule
belongs puts atom types after the host's moleculetype, which grompp refuses. The assembly
splits each component's atom types from its molecule, keeps one row per atom-type name
(two components of one family define the same types with the same numbers; a name with two
parameter sets is refused), checks that each component was built for the force field's
combination rule and fudge factors, places each where grompp reads it, and appends the
components' coordinates after the host's. Coordinates that are another pose of a molecule
parametrised here are first laid on its .itp's atoms (engines/gromacs/ligand.py ``posed``),
so two poses of one ligand run on the same atom types and charges. Copies of one molecule
(the chains of a homodimer, cofactors bound at several sites) share one definition and
take one ``[ molecules ]`` row each. Each component's heavy atoms are held to the host's
and to those placed before it: atoms on top of each other give forces no minimisation
resolves, and a component out of contact with the host is in another frame or meant to be
in bulk solvent, which the solvent box then grows around."""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import (
    AtomMapping,
    AtomRange,
    AtomSource,
    Contract,
    MappedAtoms,
    Produces,
    new_atoms,
)
from myrmidon.core.manifest import spans
from myrmidon.core.observation import Observation, refused
from myrmidon.core.provenance import CALL_EVENT, CALL_INPUTS
from myrmidon.core.tool import Refused, ToolContext, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.gromacs.common import read_gro_info, stage_topology
from myrmidon.engines.gromacs.itp import (
    expanded_topology,
    itp_rows,
    molecule_layout,
    parse_itp_atoms,
)
from myrmidon.engines.gromacs.ligand import PoseRows, heavy_by_molecule, parametrised_beside, posed
from myrmidon.engines.gromacs.manifest import copy_source, copy_target, publish_copies
from myrmidon.engines.gromacs.prep import structure_input
from myrmidon.engines.gromacs.system import coupling_groups, forcefield, restraint_defines
from myrmidon.engines.inputs import resolve_in_ws, stage_output
from myrmidon.engines.structure import gro
from myrmidon.engines.structure.prepare import (
    COMPONENT_FILE_KINDS,
    ComponentFiles,
    SystemProfile,
    carry_residue_map,
)

_SECTION = re.compile(r"^\s*\[\s*(\w+)\s*\]")
_FORCEFIELD_INCLUDE = re.compile(r'^\s*#include\s+"[^"]*forcefield\.itp"')
_FF_INCLUDE = re.compile(r'^\s*#include\s+"[^"/]+\.ff/[^"]+"')
#: the closest heavy atoms of a component and of what is already placed, in nm, below which
#: two atoms lie on top of each other (half a carbon-carbon bond), and above which the
#: component touches nothing placed (no contact of any kind reaches 1 nm)
CLASH_NM, DETACHED_NM = 0.08, 1.0


@dataclass
class Component:
    """One component's files, and how a finding names it (``ligands[1]``)."""

    structure: Path
    itp: Path
    restraints: Path | None = None
    define: str | None = None  # None: POSRES_<MOLECULE>
    label: str = "ligand"


@dataclass
class Placed:
    molecule: str
    atoms: int
    restrained: int
    define: str | None
    #: whether its [ defaults ] were compared with the force field's
    convention_checked: bool
    #: the pose its coordinates were laid on its parametrised atoms from, and the hydrogens
    #: placed on it (engines/gromacs/ligand.py ``posed``); None for coordinates used as given
    posed_from: str | None = None
    hydrogens_placed: int | None = None


@dataclass
class Assembly:
    gro: Path
    top: Path
    placed: list[Placed]
    host_atoms: int
    n_atoms: int
    net_charge: float | None
    sources: list[tuple[Path, int]]
    unresolved: list[str] = field(default_factory=list)
    includes: list[Path] = field(default_factory=list)
    #: each pose's coordinates as written in its molecule's atom order
    posed: dict[Path, PoseRows] = field(default_factory=dict)
    #: what the placement noticed and let run (a component out of contact)
    findings: list[Finding] = field(default_factory=list)


@dataclass
class Refusal:
    summary: str
    findings: list[Finding]

    def __post_init__(self):
        hints = {
            "COMPLEX_LIGAND_DEFAULTS": "Give the component's molecule .itp, not its whole "
            "topology; the host force field supplies [ defaults ].",
            "COMPLEX_LIGAND_NOT_ONE_MOLECULE": "Give a component .itp defining exactly one "
            "moleculetype and its matching coordinates.",
            "COMPLEX_MOLECULE_NAME_TAKEN": "Choose a distinct name in ligand_parametrize "
            "and use its matching structure and itp outputs.",
            "COMPLEX_COMPONENT_CLASH": "Give the component's pose in the host's frame "
            "without atoms on the host's or another component's.",
            "COMPLEX_ATOMTYPE_CONFLICT": "Use component parameters compatible with the "
            "host atom types; do not overwrite a type with different parameters.",
            "COMPLEX_DEFAULTS_MISMATCH": "Parametrize the component under the host force "
            "field's nonbonded convention before assembling it.",
            "COMPLEX_LIGAND_ATOM_ORDER": "Give coordinates and itp from the same "
            "parametrization, with atoms in matching order; or another pose of that molecule "
            "(.pdb or .gro) with the .itp ligand_parametrize wrote, left in its directory.",
            "COMPLEX_RESTRAINTS_OUT_OF_RANGE": "Give restraints numbered within the "
            "component's own atoms, or omit restraints if none are intended.",
            "COMPLEX_NO_FORCEFIELD_INCLUDE": "Give a host topology including the "
            "forcefield.itp for these component parameters.",
            "READER_DATA_UNREAD": "Correct the file, section and rows named by the "
            "reader before retrying assembly with complete component data.",
            gro.UNREAD: "Correct the coordinate file named before retrying assembly.",
            gro.PRECISION_NOT_KEPT: "Give coordinates written at three decimals, as GROMACS "
            "writes a .gro by default.",
            gro.NOT_WRITTEN: "The combined coordinates did not read back as the parts given "
            "and were removed; the same inputs fail the same way.",
        }
        self.findings = [f.model_copy(update={"suggestion": hints[f.id]})
                         if not f.suggestion and f.id in hints else f for f in self.findings]


def split_atomtypes(text: str) -> tuple[str, str]:
    """(the ``[ atomtypes ]`` sections, everything else) of an .itp."""
    types, rest = [], []
    target = rest
    for line in text.splitlines():
        m = _SECTION.match(line.split(";")[0])
        if m:
            target = types if m.group(1).lower() == "atomtypes" else rest
        target.append(line)
    return "\n".join(types).strip() + "\n", "\n".join(rest).strip() + "\n"


def place_components(top: str, types_itp: str | None,
                     blocks: list[tuple[str, str, str | None, str]],
                     copies: list[str]) -> str | None:
    """The topology with the components' atom types after the force field, each molecule
    (``(molecule, its .itp, its restraints' .itp or None, their define)``) before the first
    force-field include that follows (water, ions) or ``[ system ]``, and one row of
    ``[ molecules ]`` for each of ``copies`` at its end, in order; None when it has no force
    field include."""
    lines = top.splitlines()
    ff = next((i for i, ln in enumerate(lines) if _FORCEFIELD_INCLUDE.match(ln)), None)
    if ff is None:
        return None
    after = ff + 1
    if types_itp:
        lines[after:after] = ["", "; component atom types: before any moleculetype",
                              f'#include "{types_itp}"']
        after += 3
    at = next((i for i, ln in enumerate(lines) if i >= after and (
        _FF_INCLUDE.match(ln) or (_SECTION.match(ln) and "system" in ln.lower()))), len(lines))
    while at > after and lines[at - 1].lstrip().startswith(";"):
        at -= 1  # keep the next block's comment with it
    placed: list[str] = []
    for molecule, mol_itp, posre_itp, define in blocks:
        placed += [f"; Include {molecule} topology", f'#include "{mol_itp}"']
        if posre_itp:
            placed += [f"#ifdef {define}", f'#include "{posre_itp}"', "#endif"]
        placed.append("")
    lines[at:at] = placed
    section = None
    last = len(lines) - 1
    for i, ln in enumerate(lines):
        m = _SECTION.match(ln.split(";")[0])
        if m:
            section = m.group(1).lower()
        elif section == "molecules" and ln.split(";")[0].strip():
            last = i
    lines[last + 1:last + 1] = [f"{molecule:<20}1" for molecule in copies]
    return "\n".join(lines) + "\n"


def itp_block(fid: str, message: str, needs: list[str] | None = None) -> Finding:
    return Precondition(id=fid, message=message, needs=needs)


def defaults_of(text: str) -> list[str] | None:
    """The ``[ defaults ]`` row of a topology: nbfunc, comb-rule, gen-pairs, fudgeLJ,
    fudgeQQ; None when it states none."""
    return next((f for _, s, f in itp_rows(text) if s == "defaults" and len(f) >= 2), None)


def same_defaults(a: list[str], b: list[str]) -> bool:
    """Whether two ``[ defaults ]`` rows state one convention: the integers equal, the
    fudge factors to three decimals (0.8333 and 0.8333333333 are one)."""
    pad = ["1", "1", "no", "1.0", "1.0"]
    a, b = (list(x) + pad[len(x):] for x in (a, b))
    try:
        return (int(a[0]), int(a[1]), a[2].lower()) == (int(b[0]), int(b[1]), b[2].lower()) \
            and all(math.isclose(float(x), float(y), abs_tol=1e-3) for x, y in
                    zip(a[3:5], b[3:5], strict=True))
    except ValueError:
        # No data lost: Text fallback compares full convention fields.
        return a[:5] == b[:5]


def _same_type(a: list[str], b: list[str]) -> bool:
    """Whether two ``[ atomtypes ]`` rows give one type the same Lennard-Jones numbers."""
    try:
        return all(math.isclose(float(x), float(y), rel_tol=1e-4, abs_tol=1e-9)
                   for x, y in zip(a[-2:], b[-2:], strict=True))
    except ValueError:
        # No data lost: Text fallback compares complete parameter fields.
        return a[-2:] == b[-2:]


def _heavy(text: str) -> dict[str, list[bool]]:
    """Whether each atom of each moleculetype is heavy (``ligand.heavy_by_molecule``)."""
    return {mol: [heavy for _, heavy in atoms]
            for mol, atoms in heavy_by_molecule(text).value.items()}


def _host_heavy(host_gro: Path | None, host_text: str) -> tuple[np.ndarray, list[str]]:
    """The host's heavy-atom positions (nm) and labels, as its topology lays its atoms out;
    none when its coordinates are not read or are not laid out by it."""
    coords = gro.read(host_gro) if host_gro is not None else None
    if coords is None or isinstance(coords, gro.GroUnread):
        return np.zeros((0, 3)), []
    heavy = _heavy(host_text)
    flags = [h for name, n, _ in molecule_layout(host_text) for h in heavy.get(name, []) * n]
    if len(flags) != coords.n_atoms:
        return np.zeros((0, 3)), []
    at = np.flatnonzero(flags)
    return coords.positions_nm[at], [
        f"{coords.resnames[i]}{coords.resids[i]}:{coords.names[i]}" for i in at]


def assemble(host_gro: Path | None, host_top: Path, components: list[Component], stage: Path,
             prefix: str, search: tuple[Path, ...]) -> Assembly | Refusal:
    """The host (a polymer's coordinates and topology, or a force field's alone) with each
    component placed in order: ``<prefix>.gro`` and ``<prefix>.top`` in ``stage``, beside
    each component's molecule, restraints and the atom types they bring. Components with
    one moleculetype definition are copies of it, defined once. With host coordinates, a
    component a heavy atom of which lies within ``CLASH_NM`` of one of the host's or an
    earlier component's is refused (``COMPLEX_COMPONENT_CLASH``), and one none of whose
    heavy atoms comes within ``DETACHED_NM`` of theirs is said
    (``COMPLEX_COMPONENT_DETACHED``)."""
    from scipy.spatial import cKDTree

    host_text, _ = expanded_topology(host_top, search)
    host_read = parse_itp_atoms(host_text)
    if host_read.unread:
        return Refusal("the host topology has unread atoms", host_read.findings(str(host_top)))
    taken = set(host_read.value) | {
        f[0] for _, s, f in itp_rows(host_text) if s == "moleculetype" and f}
    ff_types = {f[0]: f for _, s, f in itp_rows(host_text) if s == "atomtypes"}
    ff_defaults = defaults_of(host_text)
    kept_types: dict[str, list[str]] = {}
    type_rows: list[str] = []
    blocks: list[tuple[str, str, str | None, str]] = []
    placed: list[Placed] = []
    coords: list[tuple[str, Path]] = []
    posed_files: dict[Path, PoseRows] = {}
    defined: dict[str, str] = {}  # each component's moleculetype, by its definition
    near, near_labels = _host_heavy(host_gro, host_text)
    noticed: list[Finding] = []

    for c in components:
        itp_text = c.itp.read_text(errors="replace")
        if "defaults" in {s for _, s, _ in itp_rows(itp_text)}:
            return Refusal(f"{c.label}'s .itp defines [ defaults ]", [itp_block(
                "COMPLEX_LIGAND_DEFAULTS",
                f"{c.itp.name} ({c.label}) carries a [ defaults ] section, which only the "
                "force field states once; give the molecule's .itp, not a whole topology",
                [c.label])])
        molecule_read = parse_itp_atoms(itp_text)
        if molecule_read.unread:
            return Refusal("the component topology has unread atoms",
                           molecule_read.findings(str(c.itp)))
        molecules = molecule_read.value
        if len(molecules) != 1:
            return Refusal(f"{c.itp.name} defines {len(molecules)} molecules", [itp_block(
                "COMPLEX_LIGAND_NOT_ONE_MOLECULE",
                f"{c.itp.name} ({c.label}) defines {sorted(molecules)}; a component is one "
                "moleculetype", [c.label])])
        molecule, itp_atoms = next(iter(molecules.items()))
        _, mol_text = split_atomtypes(itp_text)
        copy = defined.get(molecule) == mol_text
        if molecule in taken and not copy:
            return Refusal(f"a moleculetype {molecule} is already defined", [itp_block(
                "COMPLEX_MOLECULE_NAME_TAKEN",
                f"a moleculetype {molecule!r} is already in the system; {c.label} needs a "
                "name of its own (ligand_parametrize's name)", [c.label])])
        clashes = []
        for _, s, f in itp_rows(itp_text):
            if s != "atomtypes" or not f:
                continue
            known = ff_types.get(f[0]) or kept_types.get(f[0])
            if known is None:
                kept_types[f[0]] = f
                type_rows.append(" ".join(f))
            elif not _same_type(known, f):
                clashes.append(f[0])
        if clashes:
            return Refusal(f"{c.label} redefines atom types {sorted(set(clashes))}", [itp_block(
                "COMPLEX_ATOMTYPE_CONFLICT",
                f"atom types {sorted(set(clashes))} of {c.itp.name} ({c.label}) are defined "
                "with other parameters by the force field or another component; grompp keeps "
                "one definition for every molecule")])
        sibling = c.itp.with_suffix(".top")
        own = defaults_of(sibling.read_text(errors="replace")) if sibling.is_file() else None
        if own is not None and ff_defaults is not None and not same_defaults(own, ff_defaults):
            return Refusal(f"{c.label} was built for another convention", [itp_block(
                "COMPLEX_DEFAULTS_MISMATCH",
                f"{sibling.name} states [ defaults ] {' '.join(own[:5])}, and the force field "
                f"{' '.join(ff_defaults[:5])}: {molecule} was parametrised for another "
                "combination rule or 1-4 scaling, and one topology has one", [c.label])])
        coordinates = gro.read(c.structure)
        itp_names = [a["name"] for a in itp_atoms]
        structure, hydrogens_placed = c.structure, None
        if ((isinstance(coordinates, gro.GroUnread) or list(coordinates.names) != itp_names)
                and parametrised_beside(c.itp) is not None):
            # another pose of the molecule this .itp parametrises: laid on its atoms
            nth = 1 + sum(m == molecule for m, _ in coords)
            structure = stage / (f"{molecule}_pose" + (f"_{nth}" if nth > 1 else "") + ".gro")
            try:
                rows = PoseRows()
                hydrogens_placed = posed(c.structure, c.itp, structure, rows=rows)
            except Refused as exc:  # No data lost: the reason is the refusal's finding
                return Refusal(f"{c.label}'s pose is not laid on its .itp's atoms", [itp_block(
                    "COMPLEX_LIGAND_ATOM_ORDER", f"{c.structure.name} ({c.label}) is not "
                    f"another pose of the molecule {c.itp.name} parametrises: "
                    f"{exc.findings[0].message} ({exc.findings[0].id})", [c.label])])
            except gro.GroNotWritten as exc:  # No data lost: the reason is the refusal's finding
                return Refusal(f"{c.label}'s pose was not written", [itp_block(exc.code,
                                                                                str(exc))])
            coordinates = gro.read(structure)
            posed_files[structure] = rows
        if isinstance(coordinates, gro.GroUnread):
            return Refusal(f"{c.label}'s coordinates are unread", [itp_block(
                "READER_DATA_UNREAD", f"{c.structure.name} ({c.label}): {coordinates.reason}",
                [c.label])])
        gro_names = list(coordinates.names)
        if gro_names != itp_names:
            pairs = enumerate(zip(gro_names, itp_names, strict=False))
            first = next((i for i, (a, b) in pairs if a != b),
                         min(len(gro_names), len(itp_names)))
            return Refusal(f"{c.label}'s coordinates and its .itp list different atoms",
                           [itp_block(
                               "COMPLEX_LIGAND_ATOM_ORDER",
                               f"{c.structure.name} has {len(gro_names)} atoms and "
                               f"{c.itp.name} {len(itp_names)}; they first differ at atom "
                               f"{first + 1}: the coordinates must be the ones the .itp was "
                               "written with", [c.label])])
        if host_gro is not None:
            heavy = np.array(_heavy(mol_text)[molecule], dtype=bool)
            mine, labels = coordinates.positions_nm[heavy], [
                f"{c.label} {molecule}:{n}" for n in np.asarray(itp_names)[heavy]]
            if len(near) and len(mine):
                gaps, partners = cKDTree(near).query(mine)
                k = int(np.argmin(gaps))
                closest = float(gaps[k])
                if closest < CLASH_NM:
                    return Refusal(f"{c.label} lies on atoms already placed", [itp_block(
                        "COMPLEX_COMPONENT_CLASH",
                        f"{labels[k]} is {closest:.3f} nm from {near_labels[partners[k]]}: "
                        f"heavy atoms closer than {CLASH_NM} nm overlap, and no minimisation "
                        "separates them", [c.label])])
                if closest > DETACHED_NM:
                    centre, placed_centre = (np.round(x.mean(axis=0), 3).tolist()
                                             for x in (mine, near))
                    noticed.append(Finding(
                        id="COMPLEX_COMPONENT_DETACHED",
                        message=f"{c.label} ({molecule}) is {closest:.2f} nm from anything "
                        f"placed before it: its centre at {centre} nm, theirs at "
                        f"{placed_centre} nm",
                        means="it is in another coordinate frame than the host, or in bulk "
                        "solvent; solvation fills the space between and enlarges the box",
                        suggestion="give the pose aligned to the host's frame, unless the "
                        "component is meant to start unbound",
                        details={"component": c.label, "min_distance_nm": round(closest, 3),
                                 "centroid_nm": centre, "placed_centroid_nm": placed_centre}))
            near, near_labels = np.vstack([near, mine]), [*near_labels, *labels]
        restrained: list[int] = []
        if c.restraints is not None:
            restrained = [int(f[0]) for _, s, f in itp_rows(c.restraints.read_text())
                          if s == "position_restraints" and f[0].isdigit()]
            if not restrained or max(restrained) > len(itp_atoms):
                return Refusal(f"{c.label}'s restraints are not numbered within it", [itp_block(
                    "COMPLEX_RESTRAINTS_OUT_OF_RANGE",
                    f"{c.restraints.name} restrains atoms up to {max(restrained, default=0)}, "
                    f"and {molecule} has {len(itp_atoms)}; restraints are numbered from the "
                    "molecule's first atom", [c.label])])
        define = c.define or f"POSRES_{molecule.upper()}"
        if not copy:  # a copy's definition and restraints are its first's
            taken.add(molecule)
            defined[molecule] = mol_text
            (stage / f"{molecule}.itp").write_text(mol_text)
            posre = None
            if c.restraints is not None:
                posre = f"posre_{molecule}.itp"
                if c.restraints.resolve() != (stage / posre).resolve():
                    shutil.copy(c.restraints, stage / posre)
            blocks.append((molecule, f"{molecule}.itp", posre, define))
        placed.append(Placed(molecule, coordinates.n_atoms, len(restrained),
                             define if restrained else None,
                             own is not None and ff_defaults is not None,
                             c.structure.name if hydrogens_placed is not None else None,
                             hydrogens_placed))
        coords.append((molecule, structure))

    types_itp = None
    if type_rows:
        types_itp = f"{prefix}_atomtypes.itp"
        (stage / types_itp).write_text(
            "[ atomtypes ]\n;name   bond_type     mass     charge   ptype   sigma   epsilon\n"
            + "\n".join(type_rows) + "\n")
    text = place_components(host_top.read_text(errors="replace"), types_itp, blocks,
                            [m for m, _ in coords])
    if text is None:
        return Refusal(f"{host_top.name} includes no forcefield.itp", [itp_block(
            "COMPLEX_NO_FORCEFIELD_INCLUDE",
            f"{host_top.name} has no #include of a force field's forcefield.itp, after which "
            "the components' atom types go", ["topology"])])
    top = stage / f"{prefix}.top"
    top.write_text(text)

    out = stage / f"{prefix}.gro"
    title = gro.title(host_gro).strip() if host_gro is not None else ""
    names = " + ".join(m for m, _ in coords)
    try:
        made = gro.combine(host_gro, [path for _, path in coords], out,
                           f"{title} + {names}".strip(" +"))
    except gro.GroNotWritten as exc:  # No data lost: the reason is the refusal's finding
        return Refusal("the coordinates were not combined", [itp_block(exc.code, str(exc))])
    host_atoms = made.n_atoms - sum(p.atoms for p in placed)

    written, unresolved = expanded_topology(top, search)
    written_read = parse_itp_atoms(written)
    if written_read.unread:
        return Refusal("the assembled topology has unread atoms", written_read.findings(str(top)))
    charges = {m: sum(a["charge"] for a in atoms)
               for m, atoms in written_read.value.items()}
    layout = molecule_layout(written)
    net = (round(sum(n * charges[m] for m, n, _ in layout), 4)
           if all(m in charges for m, _, _ in layout) else None)
    includes = [stage / path for _, molecule, restraints, _ in blocks
                for path in (molecule, restraints) if path]
    if types_itp:
        includes.append(stage / types_itp)
    sources = [(host_gro, host_atoms)] if host_gro is not None else []
    sources.extend((path, part.atoms) for (_, path), part in zip(coords, placed, strict=True))
    return Assembly(out, top, placed, host_atoms, made.n_atoms, net, sources, unresolved, includes,
                    posed_files, noticed)


def assembly_target(ctx, made: Assembly, components: list[Component]
                    ) -> tuple[MappedAtoms, list[ArtifactRef]]:
    """Bind the written coordinate blocks and their separate, in-order ITP rows."""
    ws = ctx.workspace
    target = copy_target(ctx, made.gro, made.sources)
    first = len(made.sources) - len(components)
    target.parameters = target.ranges[:first]
    maps = []
    definitions = {}
    for part, placed, (path, count), block in zip(
            components, made.placed, made.sources[first:], target.ranges[first:], strict=True):
        # Copies share the definition actually included in the topology.
        itp = definitions.setdefault(placed.molecule, part.itp)
        source = next((a for a in CALL_INPUTS.get() if ws.root / a.path == itp), None)
        parameters = []
        if source:
            producer = ws.ledger.producer(source.model_copy(update={"role": "itp"}))
            parent = AtomSource(source=source, source_atoms=count, source_event=producer)
            parameters.append(AtomRange(source_start=1, target_start=1, count=count,
                                        parent=parent))
            target.parameters.append(parameters[0].model_copy(
                update={"target_start": block.target_start}))
        rows = made.posed.get(path)
        if rows is None:
            continue
        position = copy_source(ctx, part.structure, rows.count)
        position.supplied = ws.ledger.last_output(position.source.path) is None
        pose = rows.target(block.parent.source)
        pose.parameters = parameters
        mapping = AtomMapping(study=ws.root.name, producer=CALL_EVENT.get(),
                              **position.model_dump(), targets=[pose], molecule=placed.molecule,
                              atom_names=rows.names, omitted=spans(
                                  set(range(1, rows.count + 1)).difference(rows.copied)))
        try:
            maps.append(mapping.write(path.parent, ws.root, label=path.stem))
        except OSError:
            # No data lost: assembly still has its ITP rows and the product itself.
            continue
    return target, maps


class ComplexRequest(BaseModel):
    """A polymer assembled with its components into one system."""

    structure: str = Field(description="the polymer's coordinates (.gro)")
    topology: str = Field(description="the polymer's topology (.top)")
    ligands: list[ComponentFiles] = Field(
        default_factory=list, description="the components, in order; or one through the "
        "ligand_* parameters")
    ligand_structure: str | None = Field(
        default=None, description="one ligand's coordinates in the polymer's frame: the .gro "
        "its .itp was written with, or another pose of that molecule (.pdb in Å or .gro in "
        "nm, atoms in any order), laid on the .itp's atoms and charges")
    ligand_itp: str | None = Field(default=None, description="its topology (.itp)")
    ligand_restraints: str | None = Field(
        default=None, description="its [ position_restraints ] (.itp), numbered within it; "
        "None leaves it unrestrained")
    restraints_define: str = Field(
        default="POSRES_LIG", description="the define that switches its restraints on; the "
        "run's mdp names it in define (-DPOSRES_LIG)")
    output_prefix: str = Field(default="complex", description="bare name of the .gro/.top")

    @model_validator(mode="after")
    def _one_form(self) -> ComplexRequest:
        single = self.ligand_structure is not None or self.ligand_itp is not None
        if single == bool(self.ligands) or (single and None in (self.ligand_structure,
                                                                self.ligand_itp)):
            raise ValueError("give ligands, or one ligand as ligand_structure and ligand_itp")
        return self


@recorded("complex_assemble", contract=Contract(
    consumes={"structure": "structure", "topology": "topology",
              "ligands": COMPONENT_FILE_KINDS, "ligand_structure": "structure",
              "ligand_itp": "itp", "ligand_restraints": "position_restraints"},
    produces=(Produces("structure", layout_of=new_atoms, mapped_by="atom_mapping"),
              Produces("topology"),
              Produces("itp"))))
def assemble_complex(ctx: ToolContext, p: ComplexRequest) -> Observation:
    """``p.structure`` and ``p.topology`` (a polymer's, pdb2gmx's) assembled in the stage with
    each of ``p.ligands`` in order, or the one ligand ``p.ligand_structure`` and
    ``p.ligand_itp`` name: the counts and the net charge read back from what was written."""
    protein_gro = structure_input(ctx, p.structure)
    protein_top = resolve_in_ws(ctx, p.topology)
    given = [(c.structure, c.itp, c.restraints, c.restraints_define) for c in p.ligands] or [
        (p.ligand_structure, p.ligand_itp, p.ligand_restraints, p.restraints_define)]
    components = [Component(
        structure=structure_input(ctx, structure, f"ligands[{i}].structure" if p.ligands
                                  else "ligand_structure"), itp=resolve_in_ws(ctx, itp),
        restraints=resolve_in_ws(ctx, restraints) if restraints else None,
        define=define, label=f"ligands[{i}]" if p.ligands else "ligand_itp")
        for i, (structure, itp, restraints, define) in enumerate(given)]
    gmx_info = ctx.engines.get("gromacs")
    search = (Path(gmx_info.data_dir),) if gmx_info is not None and gmx_info.data_dir else ()
    stage = ctx.workspace.stage("complex")
    staged = stage_topology(ctx, stage, protein_top)
    prefix = stage_output(stage, f"{p.output_prefix}.top").stem
    made = assemble(protein_gro, staged, components, stage, prefix, search)
    if staged.name != f"{prefix}.top":
        staged.unlink()
    if isinstance(made, Refusal):
        return refused(made.findings, summary=made.summary)

    n_atoms, box_nm = read_gro_info(made.gro)
    charge = (f"{made.net_charge:g}" if made.net_charge is not None
              else f"not read (unresolved includes: {', '.join(made.unresolved)})")
    ff = forcefield(made.top)
    profile = SystemProfile(
        protein_atoms=made.host_atoms,
        ligand=made.placed[0].molecule if len(made.placed) == 1 else None,
        ligand_atoms=sum(c.atoms for c in made.placed),
        forcefield=ff.value if ff else None,
        restraint_defines=[d for d in restraint_defines(made.top, list(search)).value.split()
                           if d],
        tc_grps=coupling_groups(made.top, list(search)).value,
    )
    one = made.placed[0] if len(made.placed) == 1 else None
    root = ctx.workspace.root
    carry_residue_map([protein_gro, protein_top], [made.gro, made.top])
    target, pose_maps = assembly_target(ctx, made, components)
    mapping = publish_copies(ctx, made.top, [target])
    return Observation(
        ok=True,
        summary=f"Complex assembled: {made.host_atoms} polymer atoms + "
        + " + ".join(f"{c.atoms} {c.molecule} atoms" for c in made.placed)
        + f" = {n_atoms}; net charge {charge}"
        + "".join(f"; {c.restrained} {c.molecule} atoms restrained under -D{c.define}"
                  if c.define else f"; {c.molecule} unrestrained" for c in made.placed)
        + "".join(f"; {c.molecule} laid on its parametrised atoms from the pose "
                  f"{c.posed_from}, {c.hydrogens_placed} hydrogens placed"
                  for c in made.placed if c.posed_from),
        artifacts=[ArtifactRef.from_path(made.gro, "structure", root=root),
                   ArtifactRef.from_path(made.top, "topology", root=root),
                   *(ArtifactRef.from_path(path, "itp", root=root) for path in made.includes),
                   *(ArtifactRef.from_path(path, "structure", root=root)
                     for path in made.posed), *pose_maps, mapping],
        n_atoms=n_atoms,
        box_nm=box_nm,
        net_charge=made.net_charge,
        protein_atoms=made.host_atoms,
        components=[vars(c) for c in made.placed],
        convention_unchecked=[c.molecule for c in made.placed if not c.convention_checked],
        molecule=one.molecule if one else None,
        ligand_atoms=one.atoms if one else None,
        restrained_atoms=one.restrained if one else None,
        restraints_define=one.define if one else None,
        system_profile=profile.model_dump(exclude_defaults=True),
        findings=made.findings,
    )
