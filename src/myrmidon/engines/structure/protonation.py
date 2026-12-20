"""A deposited molecule's protonation: its hydrogens and charges as a file states them, and a
state given as a graph (a SMILES, or Dimorphite-DL's pKa rules at a pH on it) laid on the
deposited heavy atoms."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from myrmidon.core.tool import Refused, ToolContext
from myrmidon.engines import process
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure.prepare import parse_pdb_atoms
from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS
from myrmidon.text import tail

#: atomic numbers of the elements GAFF and GAFF2 type: a small organic molecule's
ATOMIC_NUMBER = {e.upper(): ATOMIC_NUMBERS[e] for e in
                 ("H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I")}

ATOMIC_NUMBER["D"] = ATOMIC_NUMBERS["H"]


def _complete_pdb(text: str, source: str = "PDB structure"):
    """A complete molecule for geometry/charge work, or an explicit read refusal."""
    reading = parse_pdb_atoms(text)
    if reading.unread:
        raise Refused(reading.findings(source))
    return reading.value


def hydrogen_count(path: Path) -> int:
    """The hydrogens a file carries as atoms: a .pdb's, or a bonded .sdf/.mol2's."""
    if path.suffix.lower() != ".pdb":
        return sum(a.GetAtomicNum() == 1 for a in read_bonded(path).GetAtoms())
    atoms, _, _ = _complete_pdb(path.read_text(errors="replace"), str(path))
    return sum(a.element in ("H", "D") for a in atoms)


def _stated_elements(path: Path) -> list[str] | None:
    """The element of each atom of a PDB molecule, as its element column states it; None for
    another format or a record without the column (a name such as CL1 does not say whether
    it is chlorine)."""
    if path.suffix.lower() != ".pdb":
        return None
    atoms, _, _ = _complete_pdb(path.read_text(errors="replace"), str(path))
    elements = [a.element if a.element_stated else None for a in atoms]
    return elements if atoms and None not in elements else None


def _session_env(ctx: ToolContext, info) -> dict[str, str]:
    """The environment a quick call of acpype's tools runs in: their directory first on the
    PATH, threads held to the session's cores."""
    return {**os.environ,
            "PATH": str(Path(info.path).parent) + os.pathsep + os.environ.get("PATH", ""),
            "OMP_NUM_THREADS": str(ctx.config.session.max_cores)}


# ---------------------------------------------------------------------------------------
# One molecule object from a state graph to the bonded file acpype reads. RDKit holds the
# chemistry (atoms, formal charges, bond orders, stereo); the deposit gives only coordinates,
# atom names and the residue name. No function here removes a formal charge, moves a
# hydrogen or changes a bond order of a graph it is given.

#: how many graph matches a mapping considers: every symmetry of a drug-sized molecule
_MAX_MATCHES = 100_000


def atom_name(atom) -> str:
    """An RDKit atom's name, as its residue information holds it; empty when it has none."""
    info = atom.GetPDBResidueInfo()
    return info.GetName().strip() if info is not None else ""


def _heavy_atoms(mol):
    """``mol`` without its hydrogens, deuterium included, as a deposit of heavy atoms holds
    it. RDKit by default keeps a hydrogen that alone defines a double bond's stereo (the H of
    a terminal ``C=NH``); a deposit has no such hydrogen, so its stereo is dropped with it."""
    from rdkit import Chem

    params = Chem.RemoveHsParameters()
    params.removeDefiningBondStereo = True
    params.removeIsotopes = True
    return Chem.RemoveHs(mol, params)


def _named(atom, name: str, resname: str) -> None:
    from rdkit import Chem

    info = Chem.AtomPDBResidueInfo()
    info.SetName(name)
    info.SetResidueName(resname)
    info.SetIsHeteroAtom(True)
    atom.SetMonomerInfo(info)


def _skeleton(mol):
    """Elements and connectivity alone: every bond single, no charge, no aromaticity."""
    from rdkit import Chem

    bare = Chem.RWMol()
    for a in mol.GetAtoms():
        atom = Chem.Atom(a.GetAtomicNum())
        atom.SetNoImplicit(True)
        bare.AddAtom(atom)
    for b in mol.GetBonds():
        bare.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    return bare.GetMol()


def _signature(state, reference, match) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((atom_name(reference.GetAtomWithIdx(j)),
                         state.GetAtomWithIdx(i).GetTotalNumHs()) for i, j in enumerate(match)))


def _refused(id: str, message: str, details: dict | None = None):
    from myrmidon.core.validation import Precondition

    return Refused([Precondition(
        id=id, message=message, needs=["smiles", "structure"],
        suggestion="this molecule's SMILES, atom-mapped to the dictionary's heavy atoms "
        "(index + 1) where the graph leaves the placement open",
        details=details or {})])


def _place(graph, reference, resname: str, *, assignments: list | None = None):
    """``graph`` (a state: its heavy atoms, formal charges and hydrogens) on ``reference``
    (heavy atoms named and at the deposited coordinates): matched exactly (same charge and
    hydrogens on each atom), else on elements and connectivity alone; matches restricted
    to the atom-map numbers ``graph`` carries (reference index + 1). Every match must give
    each named atom the same hydrogens, and the deposited coordinates must give the stereo
    the graph specifies. Returns the graph's heavy atoms, named, at the deposited
    coordinates; its ``tautomer_atoms`` property names atoms whose hydrogens the map
    numbers alone fixed. Its atoms are in the reference's order."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    state = _heavy_atoms(graph)
    kept = {a.GetIdx(): a.GetAtomMapNum() - 1 for a in state.GetAtoms() if a.GetAtomMapNum()}
    for a in state.GetAtoms():
        a.SetAtomMapNum(0)
    if state.GetNumAtoms() != reference.GetNumAtoms():
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES",
                       f"the state has {state.GetNumAtoms()} heavy atoms and the deposited "
                       f"molecule {reference.GetNumAtoms()}: another molecule")
    def agree(found) -> list:
        return [m for m in found if all(m[i] == j for i, j in kept.items())]

    found = reference.GetSubstructMatches(state, uniquify=False, maxMatches=_MAX_MATCHES)
    exact = [m for m in found
             if all(reference.GetAtomWithIdx(j).GetFormalCharge()
                    == state.GetAtomWithIdx(i).GetFormalCharge()
                    and reference.GetAtomWithIdx(j).GetTotalNumHs()
                    == state.GetAtomWithIdx(i).GetTotalNumHs() for i, j in enumerate(m))]
    free = exact if agree(exact) else list(_skeleton(reference).GetSubstructMatches(
        _skeleton(state), uniquify=False, maxMatches=_MAX_MATCHES))
    matches = agree(free)
    if not matches:
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES",
                       "the state's atoms and bonds are not the deposited molecule's: "
                       "another molecule")
    signatures = {_signature(state, reference, m) for m in matches}
    if len(signatures) > 1:
        varies = _varying(signatures)
        raise _refused("LIGAND_MAPPING_AMBIGUOUS",
                       "which deposited atoms carry the state's hydrogens depends on how it "
                       f"is laid on them: {', '.join(varies)}; a SMILES does not say which "
                       "atom of the pose is which", {"atoms": varies})
    placed = Chem.RWMol(state)
    conformer = Chem.Conformer(placed.GetNumAtoms())
    position = reference.GetConformer()
    for i, j in enumerate(matches[0]):
        original = reference.GetAtomWithIdx(j)
        atom = placed.GetAtomWithIdx(i)
        _named(atom, atom_name(original), resname)
        if original.HasProp("_source_row"):
            atom.SetIntProp("_source_row", original.GetIntProp("_source_row"))
        conformer.SetAtomPosition(i, Point3D(*position.GetAtomPosition(j)))
    placed.RemoveAllConformers()
    placed.AddConformer(conformer, assignId=True)
    made = placed.GetMol()
    _same_stereo(state, made)
    if assignments is not None and max(len(found), len(free)) < _MAX_MATCHES:
        # Keep the writer's first match. A different match contributes to the
        # correspondence only if the same stereo check accepts its coordinates.
        assignments.append(matches[0])
        for match in matches[1:]:
            other = Chem.Mol(made)
            for i, j in enumerate(match):
                other.GetConformer().SetAtomPosition(i, position.GetAtomPosition(j))
            try:
                _same_stereo(state, other)
            except Refused:  # No data lost: this match contradicts the specified stereo.
                continue
            assignments.append(match)
    made = _ordered(Chem.RenumberAtoms(made, sorted(range(len(matches[0])),
                                                    key=lambda i: matches[0][i])))
    if kept:
        made.SetProp("tautomer_atoms", ",".join(_varying(
            {_signature(state, reference, m) for m in free})))
    return made


def _ordered(mol):
    """``mol`` with its bonds in one order (by the atoms they join) and its stereo read from
    its coordinates: one state laid on the deposit is one molecule, atom for atom and bond
    for bond, whichever graph it came from, so its hydrogens are placed alike."""
    from rdkit import Chem

    rebuilt = Chem.RWMol()
    for atom in mol.GetAtoms():
        rebuilt.AddAtom(atom)
    for bond in sorted(mol.GetBonds(), key=lambda b: sorted((b.GetBeginAtomIdx(),
                                                             b.GetEndAtomIdx()))):
        i, j = sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        rebuilt.AddBond(i, j, bond.GetBondType())
        rebuilt.GetBondBetweenAtoms(i, j).SetIsAromatic(bond.GetIsAromatic())
    rebuilt.AddConformer(Chem.Conformer(mol.GetConformer()), assignId=True)
    made = rebuilt.GetMol()
    for atom in made.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    Chem.SanitizeMol(made)
    Chem.AssignStereochemistryFrom3D(made)
    if mol.HasProp("tautomer_atoms"):
        made.SetProp("tautomer_atoms", mol.GetProp("tautomer_atoms"))
    return made


def _varying(signatures) -> list[str]:
    seen: dict[str, set[int]] = {}
    for signature in signatures:
        for name, h in signature:
            seen.setdefault(name, set()).add(h)
    return sorted(n for n, hs in seen.items() if len(hs) > 1)


def _same_stereo(state, placed) -> None:
    """Refused unless the deposited coordinates give every stereo centre and double bond
    the state specifies as the state specifies it; centres it leaves open are not
    compared."""
    from rdkit import Chem

    meant = Chem.Mol(state)
    Chem.AssignStereochemistry(meant, cleanIt=True, force=True)
    seen = Chem.Mol(placed)
    Chem.AssignStereochemistryFrom3D(seen)
    for a, b in zip(meant.GetAtoms(), seen.GetAtoms(), strict=True):
        if a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            b.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for a, b in zip(meant.GetBonds(), seen.GetBonds(), strict=True):
        if a.GetStereo() == Chem.BondStereo.STEREONONE:
            b.SetStereo(Chem.BondStereo.STEREONONE)
    if Chem.MolToSmiles(seen) != Chem.MolToSmiles(meant):
        raise _refused("LIGAND_STEREO_DIFFERS",
                       f"the deposited coordinates give {Chem.MolToSmiles(seen)} and the "
                       f"state is {Chem.MolToSmiles(meant)}: another stereoisomer")


def perceived(rows, source: str, bonds=None):
    """Heavy atoms (name, atomic number, Å), named, bonded as ``bonds`` states (index
    pairs: a file's CONECT records), else as RDKit perceives from their positions. Refused
    as ``LIGAND_ATOMS_NOT_THE_STATES`` when no bond joins atoms of a molecule of several."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    seen = Chem.RWMol()
    conformer = Chem.Conformer(len(rows))
    for k, (name, number, xyz) in enumerate(rows):
        atom = Chem.Atom(number)
        atom.SetNoImplicit(True)
        _named(atom, name, "LIG")  # the names an ambiguous laying is told by
        seen.AddAtom(atom)
        conformer.SetAtomPosition(k, Point3D(*map(float, xyz)))
    seen.AddConformer(conformer, assignId=True)
    try:
        if bonds:
            for i, j in bonds:
                seen.AddBond(i, j, Chem.BondType.SINGLE)
        else:
            rdDetermineBonds.DetermineConnectivity(seen)
    except (ValueError, RuntimeError) as exc:
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES", f"{source}: RDKit perceives no bonds "
                       f"between its atoms ({exc})") from exc
    if len(rows) > 1 and not seen.GetNumBonds():
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES", f"{source}: RDKit perceives no bonds "
                       "between its atoms")
    return seen.GetMol()


def heavy_atom_order(graph, rows, source: str) -> list[int]:
    """Which of a pose's heavy atoms is each heavy atom of ``graph``, in the graph's order:
    ``rows`` are the pose's heavy atoms (name, atomic number, Å) in any order. A graph
    whose atoms are all named, by the names the rows carry, is laid on them by name, each
    element and the rows' bonds as RDKit perceives them held to its own; any other graph
    (a SMILES) is laid on elements and connectivity alone, any one of the matches its
    symmetry allows, and held to the stereo it specifies, as ``_place`` lays a state on a
    deposit. Refused as ``LIGAND_ATOMS_NOT_THE_STATES`` when the atoms or bonds are not the
    graph's, ``LIGAND_STEREO_DIFFERS`` for another stereoisomer."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    state = (graph if all(a.GetAtomicNum() > 1 for a in graph.GetAtoms())
             else _heavy_atoms(graph))
    if state.GetNumAtoms() != len(rows):
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES",
                       f"{source}: {len(rows)} heavy atoms, and the molecule "
                       f"{state.GetNumAtoms()}: another molecule")
    pose = perceived(rows, source)
    bonds = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in pose.GetBonds()}
    names = [atom_name(a).upper() for a in state.GetAtoms()]
    given = [str(name).upper() for name, _, _ in rows]
    if all(names) and sorted(names) == sorted(given) and len(set(given)) == len(given):
        order = [given.index(n) for n in names]
        wrong = sorted(names[i] for i, a in enumerate(state.GetAtoms())
                       if rows[order[i]][1] != a.GetAtomicNum())
        drawn = {frozenset((order[b.GetBeginAtomIdx()], order[b.GetEndAtomIdx()]))
                 for b in state.GetBonds()}
        unbonded = sorted("-".join(sorted(given[i] for i in pair)) for pair in drawn ^ bonds)
        if wrong or unbonded:
            raise _refused("LIGAND_ATOMS_NOT_THE_STATES",
                           f"{source}: the atoms named as the molecule's are not its atoms "
                           f"bonded as its own: {', '.join(wrong + unbonded)}",
                           {"atoms": wrong + unbonded})
        return order
    match = next(iter(_skeleton(pose).GetSubstructMatches(
        _skeleton(state), uniquify=False, maxMatches=1)), None)
    if match is None:
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES", f"{source}: the atoms and bonds are not "
                       "the molecule's: another molecule")
    placed = Chem.Mol(state)
    conformer = Chem.Conformer(placed.GetNumAtoms())
    for i, j in enumerate(match):
        conformer.SetAtomPosition(i, Point3D(*map(float, rows[j][2])))
    placed.RemoveAllConformers()
    placed.AddConformer(conformer, assignId=True)
    _same_stereo(state, placed)
    return list(match)


def _deposit(deposited: Path) -> tuple[list, str, list[tuple[int, int]]]:
    """The deposit's heavy atoms, its residue name, and the bonds among them its CONECT
    records state, as index pairs."""
    atoms, _, conect = _complete_pdb(deposited.read_text(errors="replace"), str(deposited))
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    at = {a.serial: k for k, a in enumerate(heavy)}
    bonds = set()
    for line in conect:
        serials = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5)
                   if line[i:i + 5].strip().isdigit()]
        bonds |= {tuple(sorted((at[serials[0]], at[n]))) for n in serials[1:]
                  if serials[0] in at and n in at and n != serials[0]}
    return heavy, (heavy[0].resname if heavy else "UNL"), sorted(bonds)


def state_mol(graph, deposited: Path, entry: dict):
    """A state graph laid on a deposited ligand (heavy atoms, atom names): its heavy atoms
    named and at the deposited coordinates, its formal charges and hydrogens its own. A
    graph whose atoms carry names (the dictionary's) is laid by name; any other is matched
    onto the dictionary's heavy-atom graph (``_place``), or, for a residue code the
    dictionary has no molecule of (a docked pose, a new compound, an intermediate), onto the
    deposit's own heavy atoms bonded as its CONECT records state or RDKit perceives them
    (``perceived``). Refused (``Refused``) as
    ``LIGAND_ATOMS_NOT_THE_STATES``, ``LIGAND_MAPPING_AMBIGUOUS`` or
    ``LIGAND_STEREO_DIFFERS``; a deposit whose heavy atoms are not the dictionary's by name
    as ``LIGAND_ATOMS_DIFFER_FROM_CCD``."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from myrmidon.knowledge.databases import ccd_rdkit_mol

    heavy, resname, bonds = _deposit(deposited)
    where = {a.name.strip(): a for a in heavy}
    by_name = all(atom_name(a) for a in graph.GetAtoms())
    if by_name:
        reference = _heavy_atoms(graph)
    else:
        drawn = ccd_rdkit_mol(entry)
        if drawn.value is not None:
            reference = _heavy_atoms(drawn.value)
        else:
            unknown = sorted({a.element.upper() for a in heavy} - set(ATOMIC_NUMBER))
            if unknown:
                raise _refused("LIGAND_ATOMS_NOT_THE_STATES", f"{deposited.name}: no "
                               f"dictionary molecule, and elements {', '.join(unknown)} "
                               "are not an organic molecule's")
            reference = perceived([(a.name.strip(), ATOMIC_NUMBER[a.element.upper()],
                                    (a.x, a.y, a.z)) for a in heavy], deposited.name, bonds)
    names = [atom_name(a) for a in reference.GetAtoms()]
    extra, missing = sorted(set(where) - set(names)), sorted(set(names) - set(where))
    if extra or missing:
        from myrmidon.core.validation import Precondition

        raise Refused([Precondition(
            id="LIGAND_ATOMS_DIFFER_FROM_CCD",
            message=f"the deposit's heavy atoms {', '.join(extra) or 'none'} are not the "
            f"dictionary's, and its {', '.join(missing) or 'none'} are not deposited",
            suggestion="the deposited molecule's SMILES, as deposited",
            needs=["structure", "smiles"], details={"extra": extra, "missing": missing})])
    conformer = Chem.Conformer(reference.GetNumAtoms())
    for i, name in enumerate(names):
        source = where[name]
        conformer.SetAtomPosition(i, Point3D(*source.xyz))
        atom = reference.GetAtomWithIdx(i)
        if (len(where) == len(heavy) and source.element_stated
                and source.element.upper() == atom.GetSymbol().upper()):
            atom.SetIntProp("_source_row", source.source_row)
    reference.RemoveAllConformers()
    reference.AddConformer(conformer, assignId=True)
    if by_name:
        for a in reference.GetAtoms():
            _named(a, atom_name(a), resname)
        _same_stereo(_heavy_atoms(graph), reference)
        return _ordered(reference)
    return _place(graph, reference, resname)


def with_hydrogens(mol):
    """``mol`` with its hydrogens as atoms (``Chem.AddHs`` with coordinates): the heavy
    atoms unmoved, each new hydrogen named uniquely (H1, H2, ... past the names taken)."""
    import numpy as np
    from rdkit import Chem

    made = Chem.AddHs(mol, addCoords=True)
    n = mol.GetNumAtoms()
    before = mol.GetConformer().GetPositions()
    if not np.allclose(made.GetConformer().GetPositions()[:n], before, atol=1e-6):
        raise ValueError("placing hydrogens moved a heavy atom")
    taken = {atom_name(a) for a in mol.GetAtoms()}
    resname = next((a.GetPDBResidueInfo().GetResidueName() for a in mol.GetAtoms()
                    if a.GetPDBResidueInfo() is not None), "UNL")
    k = 0
    for atom in list(made.GetAtoms())[n:]:
        k += 1
        while f"H{k}" in taken:
            k += 1
        atom.SetBoolProp("_added_hydrogen", True)
        _named(atom, f"H{k}", resname)
        taken.add(f"H{k}")
    return made


def with_names(mol, resname: str):
    """``mol`` with every atom named and of residue ``resname``: a name it carries is kept,
    an atom without one is named by its element and a count (C1, C2, ...)."""
    from rdkit import Chem

    named = Chem.Mol(mol)
    taken = {atom_name(a) for a in named.GetAtoms()} - {""}
    counts: dict[str, int] = {}
    for atom in named.GetAtoms():
        name, symbol = atom_name(atom), atom.GetSymbol()
        while not name or name in taken and not atom_name(atom):
            counts[symbol] = counts.get(symbol, 0) + 1
            name = f"{symbol}{counts[symbol]}"[:4]
        taken.add(name)
        _named(atom, name, resname)
    return named


def ph_states(start, ph: float) -> Reading[list]:
    """Dimorphite-DL's states of ``start`` (a state laid on the deposit, ``state_mol``) at
    ``ph``, at its default precision: every state it gives, each laid on the deposit by the
    atom-map numbers it keeps and the graph together (``_place``). A state that cannot be
    laid there is unread with the reason."""
    import dimorphite_dl
    from rdkit import Chem

    read: Reading[list] = Reading([])
    heavy = _heavy_atoms(start)
    tagged = Chem.Mol(heavy)
    for a in tagged.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    resname = next((a.GetPDBResidueInfo().GetResidueName() for a in start.GetAtoms()
                    if a.GetPDBResidueInfo() is not None), "UNL")
    for smiles in dimorphite_dl.protonate_smiles(Chem.MolToSmiles(tagged), ph_min=ph,
                                                 ph_max=ph):
        graph = Chem.MolFromSmiles(smiles)
        if graph is None:
            read.skip("ph_states", smiles, "RDKit cannot read the state Dimorphite-DL gave")
            continue
        try:
            read.value.append(_place(graph, heavy, resname))
        except Refused as exc:
            read.skip("ph_states", smiles, exc.findings[0].message)
    return read


def write_bonded(ctx: ToolContext, mol, path: Path, env: dict[str, str],
                 timeout: float) -> str | None:
    """``mol`` (every atom named, hydrogens as atoms, coordinates) as a bonded ``.mol2`` at
    ``path``, for acpype: RDKit writes its bonds, orders and charges as an ``.sdf`` beside it
    (its atom names as a property list), Open Babel converts that to Sybyl types and bond
    types, and ParmEd gives the atoms their names and residue. The conversion is checked
    before the file is written: the same element at each position, coordinates within
    2e-4 Å, the same bonded pairs (the orders acpype reads from the Sybyl bond types Open
    Babel wrote from RDKit's). None when written; else why not."""
    import numpy as np
    import parmed
    from rdkit import Chem

    sdf, raw = path.with_suffix(".sdf"), path.with_suffix(".obabel.mol2")
    named = Chem.Mol(mol)
    for a in named.GetAtoms():
        a.SetProp("name", atom_name(a))
    Chem.CreateAtomStringPropertyList(named, "name")
    with Chem.SDWriter(str(sdf)) as writer:
        writer.SetKekulize(True)
        writer.write(named)
    obabel = shutil.which("obabel", path=env["PATH"]) or "obabel"
    try:
        proc = process.run(ctx, "obabel", [obabel, str(sdf), "-O", str(raw)], path.parent,
                           env=env, timeout=timeout)
    except (OSError, process.TimeoutExpired) as exc:
        # No data lost: why the conversion did not run is returned to the caller
        return f"Open Babel did not run: {exc}"
    if proc.returncode != 0 or not raw.is_file():
        return f"Open Babel exited {proc.returncode}: {tail(proc.stderr, 3)}"
    made = parmed.load_file(str(raw), structure=True)
    raw.unlink()
    elements = [a.type.split(".")[0].upper() for a in made.atoms]
    if elements != [a.GetSymbol().upper() for a in mol.GetAtoms()]:
        return "Open Babel's atoms are not the molecule's elements in its order"
    if np.abs(np.asarray(made.coordinates) - mol.GetConformer().GetPositions()).max() > 2e-4:
        return "Open Babel moved the molecule's atoms"
    bonds = {frozenset((b.atom1.idx, b.atom2.idx)) for b in made.bonds}
    if bonds != {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}:
        return "Open Babel's bonds are not the molecule's"
    resname = next((a.GetPDBResidueInfo().GetResidueName() for a in mol.GetAtoms()
                    if a.GetPDBResidueInfo() is not None), "UNL")
    for atom, rd in zip(made.atoms, mol.GetAtoms(), strict=True):
        atom.name = atom_name(rd)
    for residue in made.residues:
        residue.name = resname
    made.save(str(path), overwrite=True)
    return None


def read_bonded(path: Path):
    """The molecule a bonded file states, its hydrogens as atoms and its atom names kept:
    an ``.sdf`` (with a ``name`` atom property list, as ``write_bonded`` writes) or a
    ``.mol2``. Raises ValueError when RDKit cannot read it."""
    from rdkit import Chem

    if path.suffix.lower() == ".sdf":
        mol = next(iter(Chem.SDMolSupplier(str(path), removeHs=False)), None)
        key = "name"
    else:
        mol = Chem.MolFromMol2File(str(path), removeHs=False)
        key = "_TriposAtomName"
    if mol is None:
        raise ValueError(f"RDKit cannot read {path.name}")
    for a in mol.GetAtoms():
        if a.HasProp(key):
            _named(a, a.GetProp(key), "UNL")
    return mol


def mapped_smiles(mol) -> str:
    """A state laid on the deposit as a SMILES whose atom-map numbers are its atoms' places
    in the dictionary's heavy-atom order (index + 1): given back as ``smiles``, it is laid
    on the same atoms where the graph alone would leave the placement open."""
    from rdkit import Chem

    tagged = _heavy_atoms(mol)
    for a in tagged.GetAtoms():
        a.SetAtomMapNum(a.GetIdx() + 1)
    return Chem.MolToSmiles(tagged)
