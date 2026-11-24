"""A deposited molecule's protonation: its hydrogens and charges as stated, as the
chemical component dictionary bonds them, and as Open Babel completes them by valence or
for a pH."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from myrmidon.core.tool import Refused, ToolContext
from myrmidon.engines import process
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure.prepare import parse_pdb_atoms, pdb_atom_line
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


def hydrogen_count(path: Path) -> int | None:
    if path.suffix.lower() != ".pdb":
        return None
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


def nuclear_charge(path: Path) -> int | None:
    """The sum of a PDB molecule's atomic numbers: its electron count when neutral. None
    when its elements are not all stated, or one is outside ATOMIC_NUMBER."""
    elements = _stated_elements(path)
    if elements is None or any(e not in ATOMIC_NUMBER for e in elements):
        return None
    return sum(ATOMIC_NUMBER[e] for e in elements)


def atoms_differ(atoms, entry: dict) -> tuple[list[str], list[str]]:
    """(the deposit's heavy atoms the dictionary does not name, the dictionary's heavy atoms
    the deposit lacks), by atom name."""
    deposited = {a.name.strip() for a in atoms if a.element not in ("H", "D")}
    named = {a[0] for a in entry.get("atoms", []) if a[1] not in ("H", "D")}
    return sorted(deposited - named), sorted(named - deposited)


def bonds_without_protonation(entry: dict) -> bool:
    """Whether the dictionary's bond orders hold whatever the protonation: the entry states
    every bond's order, its reference charge and every atom's charge, and its hydrogens when
    it has charged atoms (without them it cannot say which cation is protonated), its atoms'
    charges add up to that charge, and none of them sets the protonation
    (``knowledge.databases.protonation_charges``, which looks one bond away)."""
    from myrmidon.knowledge.databases import atom_charges_account, protonation_charges

    atoms = entry.get("atoms", [])
    charged = any(a[2] for a in atoms)
    if any(order is None for _, _, order in entry.get("bonds", [])) or (
            charged and not any(a[1] in ("H", "D") for a in atoms)):
        return False
    return atom_charges_account(entry) == "yes" and not protonation_charges(entry)


def bonded_sdf(text: str, entry: dict, *, source: str = "PDB structure") -> str:
    """A deposited molecule's heavy atoms in an SDF that states the dictionary's bond orders
    and its atoms' formal charges, in the deposit's atom order: what Open Babel completes by
    valence or for a pH, for an entry whose charges set no protonation
    (``bonds_without_protonation``)."""
    atoms, _, _ = _complete_pdb(text, source)
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    index = {a.name.strip(): i for i, a in enumerate(heavy, start=1)}
    bonds = [(index[x], index[y], order) for x, y, order in entry["bonds"]
             if x in index and y in index]
    rows = [f"{a.x:10.4f}{a.y:10.4f}{a.z:10.4f} {a.element.capitalize():<3s} 0  0  0  0  0  0"
            for a in heavy]
    charged = [(index[a[0]], int(a[2])) for a in entry["atoms"] if a[0] in index and a[2]]
    charges = [f"M  CHG{len(chunk):3d}" + "".join(f"{i:4d}{q:4d}" for i, q in chunk)
               for chunk in (charged[k:k + 8] for k in range(0, len(charged), 8))]
    return "\n".join([heavy[0].resname, "  myrmidon", "",
                       f"{len(heavy):3d}{len(bonds):3d}  0  0  0  0  0  0  0  0999 V2000",
                       *rows, *(f"{i:3d}{j:3d}{o:3d}  0" for i, j, o in bonds),
                       *charges, "M  END", "$$$$"]) + "\n"


def named_as_deposited(text: str, deposited: str, *, source: str = "PDB structure",
                       deposited_source: str = "deposited PDB structure") -> str:
    """Open Babel's output from a bonded SDF, its heavy atoms (first, in the deposit's order)
    given back the deposit's names and residue; as written when its heavy atoms are not the
    deposit's elements in order."""
    atoms, _, _ = _complete_pdb(deposited, deposited_source)
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    made, _, _ = _complete_pdb(text, source)
    if [a.element for a in made[:len(heavy)]] != [a.element for a in heavy]:
        return text  # not the deposit's order: its own names, rather than another atom's
    first = heavy[0]
    out = []
    for i, a in enumerate(made):
        name = heavy[i].name.strip() if i < len(heavy) else a.name
        out.append(pdb_atom_line(i + 1, name, first.resname, first.chain, first.resseq,
                                 first.icode, a.xyz, a.element, record="HETATM"))
    return "\n".join([*out, "END"]) + "\n"


def _session_env(ctx: ToolContext, info) -> dict[str, str]:
    """The environment a quick call of acpype's tools runs in: their directory first on the
    PATH, threads held to the session's cores."""
    return {**os.environ,
            "PATH": str(Path(info.path).parent) + os.pathsep + os.environ.get("PATH", ""),
            "OMP_NUM_THREADS": str(ctx.config.session.max_cores)}


def open_babel_hydrogens(ctx: ToolContext, given: Path, entry: dict, out: Path,
                         ph: float | None, env: dict[str, str], timeout: float):
    """Open Babel's hydrogens for a molecule, written to ``out``: every valence filled, or
    for a pH. It reads the dictionary's bond orders and charges when the entry's atoms are the
    deposit's and its reference form sets no protonation (``bonds_without_protonation``): a
    deposit states none, and Open Babel guessing them from geometry can misread a double
    bond. (the call's outcome, its argv, the file it read, the charge of the formal charges
    it was given, the sum of the formal charges it wrote: ``written_charge``, and the
    hydrogens it bonded to each heavy atom, in the order written: ``attached_hydrogens``)."""
    deposited = given.read_text(errors="replace")
    read, charge = given, 0
    if (given.suffix.lower() == ".pdb" and entry.get("atoms")
            and bonds_without_protonation(entry)
            and not any(atoms_differ(_complete_pdb(deposited, str(given))[0], entry))):
        read = out.with_name(f"{out.stem}_bonds.sdf")
        read.write_text(bonded_sdf(deposited, entry, source=str(given)))
        charge = sum(a[2] for a in entry["atoms"] if a[1] not in ("H", "D"))
    obabel = shutil.which("obabel", path=env["PATH"]) or "obabel"
    argv = [obabel, str(read), "-O", str(out)]
    argv += ["-p", f"{ph:g}"] if ph is not None else ["-h"]
    proc = process.run(ctx, "obabel", argv, out.parent, env=env, timeout=timeout)
    written = attached = None
    if proc.returncode == 0 and out.is_file():
        made = out.read_text(errors="replace")
        written, attached = written_charge(made), attached_hydrogens(made)
        if read != given:
            out.write_text(named_as_deposited(made, deposited, source=str(out),
                                              deposited_source=str(given)))
    return proc, argv, read, charge, written, attached


def attached_hydrogens(text: str) -> list[int] | None:
    """The hydrogens bonded to each heavy atom of a PDB molecule, in the order its heavy
    atoms are written, from its CONECT records; None when a record is unread or a hydrogen
    is bonded to no heavy atom or to several there (the file states no such bonds)."""
    reading = parse_pdb_atoms(text)
    if reading.unread:
        return None
    atoms = reading.value[0]
    heavy = {a.serial: i for i, a in enumerate(a for a in atoms if a.element not in ("H", "D"))}
    hydrogens = {a.serial for a in atoms if a.element in ("H", "D")}
    bonded: dict[int, set[int]] = {serial: set() for serial in hydrogens}
    for ln in text.splitlines():
        if not ln.startswith("CONECT"):
            continue
        ids = [int(ln[i:i + 5]) for i in range(6, len(ln.rstrip()), 5)
               if ln[i:i + 5].strip().isdigit()]
        for other in ids[1:]:
            for h, x in ((ids[0], other), (other, ids[0])):
                if h in hydrogens and x in heavy:
                    bonded[h].add(x)
    if any(len(partners) != 1 for partners in bonded.values()):
        return None
    counts = [0] * len(heavy)
    for partners in bonded.values():
        counts[heavy[next(iter(partners))]] += 1
    return counts


def written_charge(text: str) -> int | None:
    """The sum of the formal charges a PDB file's atom records state in columns 79-80
    (``1+``, ``2-``; blank is 0); None when one of them is not a charge."""
    total = 0
    for ln in text.splitlines():
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        field = ln[78:80].strip()
        if not field:
            continue
        m = re.fullmatch(r"(\d)([+-])", field)
        if m is None:
            return None
        total += int(m.group(1)) * (1 if m.group(2) == "+" else -1)
    return total


def _open_babel_form(ctx: ToolContext, path: Path, entry: dict, ph: float | None, info,
                     reading: Reading, section: str) -> dict | None:
    """Open Babel's hydrogens on a deposited molecule, every valence filled (``ph`` None) or
    for a pH: ``hydrogens``, ``nuclear_charge`` of the output, ``given`` (the formal charges
    it was given), ``written`` (those it wrote) and ``by``; None, with the reason skipped on
    ``reading``, when it fails."""
    import tempfile

    flag = f"-p {ph:g}" if ph is not None else "-h"
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        out = Path(tmp) / path.name
        try:
            proc, _, read, charge, written, attached = open_babel_hydrogens(
                ctx, path, entry, out, ph, _session_env(ctx, info),
                ctx.config.session.max_minutes * 60)
        except (OSError, process.TimeoutExpired) as exc:
            reading.skip(section, str(path), str(exc))
            return None
        if proc.returncode != 0 or not out.is_file():
            reading.skip(section, tail(proc.stderr, 3),
                         f"conversion produced no readable structure (exit {proc.returncode})")
            return None
        names = [a.name.strip() for a in _complete_pdb(out.read_text(errors="replace"),
                                                       str(out))[0]
                 if a.element not in ("H", "D")]
        return {"hydrogens": hydrogen_count(out), "nuclear_charge": nuclear_charge(out),
                "given": charge, "written": written,
                "attached": dict(zip(names, attached, strict=True))
                if attached is not None and len(attached) == len(names)
                and len(set(names)) == len(names) else None,
                "by": f"Open Babel {flag} on the dictionary's bond orders and charges"
                if read != path else
                f"Open Babel {flag} on bond orders it perceives from the deposited geometry"}


def _closed_shell_charge(form: dict, charge: int | None) -> str | None:
    """Why a form's charge cannot stand: unstated hydrogens or elements, or an odd number of
    electrons at that charge (a group whose charge Open Babel did not state); None when it
    is a closed shell."""
    if charge is None or form["hydrogens"] is None or form["nuclear_charge"] is None:
        return "the formal charges, hydrogens or elements of the form are not stated"
    if (form["nuclear_charge"] - charge) % 2:
        return (f"{form['hydrogens']} hydrogens at charge {charge:+d} leave an odd number of "
                "electrons: a group's charge is not stated")
    return None


def valence_form(ctx: ToolContext, path: Path, entry: dict,
                 ph: float | None = None) -> Reading[dict | None]:
    """The deposited heavy atoms of a molecule as Open Babel completes them, from the same
    bond orders (``by`` says which it read): ``by_valence``, every valence filled, as
    hydrogens 'add_by_valence' fills them; and with a ``ph``, ``at_ph``, Open Babel's pH
    model at that pH, as 'add_at_ph' does (with its ``ph``). Each form's ``hydrogens`` are
    counted in Open Babel's output and its ``charge`` is the formal charges Open Babel wrote
    there (those it was given, for a filled form whose written charges are not readable),
    held to a closed shell. The pH form's charge is also the filled form's plus the protons
    the model added, when the filled form's charge stands: its heavy atoms are the filled
    form's and it moved protons only. A charge that does not stand is None with its
    ``reason``; a pH form that does not is unread (section ``ph_form``, ``at_ph`` None).
    None where the filled form cannot be computed here: no acpype (whose Open Babel it is),
    a file that is not PDB, Open Babel failing."""
    reading = Reading(None)
    info = ctx.engines.get("acpype")
    if info is None or not info.available:
        reading.skip("valence_form", str(path), "acpype environment unavailable")
        return reading
    if path.suffix.lower() != ".pdb":
        reading.skip("valence_form", str(path), "unsupported structure format")
        return reading
    filled = _open_babel_form(ctx, path, entry, None, info, reading, "valence_form")
    if filled is None:
        return reading
    charge = filled["given"] if filled["written"] is None else filled["written"]
    why = _closed_shell_charge(filled, charge)
    reading.value = {"by_valence": {"hydrogens": filled["hydrogens"],
                                    "attached": filled["attached"],
                                    "charge": None if why else charge, "by": filled["by"],
                                    **({"reason": why} if why else {})},
                     "at_ph": None}
    if ph is None:
        return reading
    at_ph = _open_babel_form(ctx, path, entry, ph, info, reading, "ph_form")
    if at_ph is None:
        return reading
    problem = _closed_shell_charge(at_ph, at_ph["written"])
    if problem is None and why is None:
        added = at_ph["hydrogens"] - filled["hydrogens"]
        if at_ph["nuclear_charge"] - added != filled["nuclear_charge"]:
            problem = ("its heavy atoms are not the filled form's: the pH model changed more "
                       "than protons")
        elif at_ph["written"] != charge + added:
            problem = (f"its formal charges sum to {at_ph['written']:+d} and the {added:+d} "
                       f"protons it added give {charge + added:+d}: the pH model changed more "
                       "than protons")
    if problem is not None:
        reading.skip("ph_form", at_ph["by"], f"the pH form: {problem}")
    else:
        reading.value["at_ph"] = {"ph": ph, "hydrogens": at_ph["hydrogens"],
                                  "attached": at_ph["attached"],
                                  "charge": at_ph["written"], "by": at_ph["by"]}
    return reading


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
        id=id, message=message, needs=["state", "hydrogens", "smiles", "structure"],
        suggestion="name another of the states computed for it (state), give the state as "
        "a SMILES of this molecule (hydrogens 'from_smiles'), or give a bonded .sdf or .mol2 "
        "with its hydrogens and coordinates (hydrogens 'present')", details=details or {})])


def _place(graph, reference, resname: str):
    """``graph`` (a state: its heavy atoms, formal charges and hydrogens) on ``reference``
    (heavy atoms named and at the deposited coordinates): matched exactly (same charge and
    hydrogens on each atom), else on elements and connectivity alone; matches restricted
    to the atom-map numbers ``graph`` carries (reference index + 1). Every match must give
    each named atom the same hydrogens, and the deposited coordinates must give the stereo
    the graph specifies. Returns the graph's heavy atoms, named, at the deposited
    coordinates; its ``tautomer_atoms`` property names atoms whose hydrogens the map
    numbers alone fixed."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    state = Chem.RemoveHs(graph)
    kept = {a.GetIdx(): a.GetAtomMapNum() - 1 for a in state.GetAtoms() if a.GetAtomMapNum()}
    for a in state.GetAtoms():
        a.SetAtomMapNum(0)
    if state.GetNumAtoms() != reference.GetNumAtoms():
        raise _refused("LIGAND_ATOMS_NOT_THE_STATES",
                       f"the state has {state.GetNumAtoms()} heavy atoms and the deposited "
                       f"molecule {reference.GetNumAtoms()}: another molecule")
    exact = [m for m in reference.GetSubstructMatches(state, uniquify=False,
                                                      maxMatches=_MAX_MATCHES)
             if all(reference.GetAtomWithIdx(j).GetFormalCharge()
                    == state.GetAtomWithIdx(i).GetFormalCharge()
                    and reference.GetAtomWithIdx(j).GetTotalNumHs()
                    == state.GetAtomWithIdx(i).GetTotalNumHs() for i, j in enumerate(m))]
    free = exact or list(_skeleton(reference).GetSubstructMatches(
        _skeleton(state), uniquify=False, maxMatches=_MAX_MATCHES))
    matches = [m for m in free if all(m[i] == j for i, j in kept.items())]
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
        _named(placed.GetAtomWithIdx(i), atom_name(reference.GetAtomWithIdx(j)), resname)
        conformer.SetAtomPosition(i, Point3D(*position.GetAtomPosition(j)))
    placed.RemoveAllConformers()
    placed.AddConformer(conformer, assignId=True)
    made = placed.GetMol()
    _same_stereo(state, made)
    if kept:
        made.SetProp("tautomer_atoms", ",".join(_varying(
            {_signature(state, reference, m) for m in free})))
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


def _deposit(deposited: Path) -> tuple[list, str]:
    atoms, _, _ = _complete_pdb(deposited.read_text(errors="replace"), str(deposited))
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    return heavy, (heavy[0].resname if heavy else "UNL")


def state_mol(graph, deposited: Path, entry: dict):
    """A state graph laid on a deposited ligand (heavy atoms, atom names): its heavy atoms
    named and at the deposited coordinates, its formal charges and hydrogens its own. A
    graph whose atoms carry names (the dictionary's) is laid by name; any other is matched
    onto the dictionary's heavy-atom graph (``_place``). Refused (``Refused``) as
    ``LIGAND_ATOMS_NOT_THE_STATES``, ``LIGAND_MAPPING_AMBIGUOUS`` or
    ``LIGAND_STEREO_DIFFERS``; a deposit whose heavy atoms are not the dictionary's by name
    as ``LIGAND_ATOMS_DIFFER_FROM_CCD``."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    from myrmidon.knowledge.databases import ccd_rdkit_mol

    heavy, resname = _deposit(deposited)
    where = {a.name.strip(): (a.x, a.y, a.z) for a in heavy}
    by_name = all(atom_name(a) for a in graph.GetAtoms())
    if by_name:
        reference = Chem.RemoveHs(graph)
    else:
        drawn = ccd_rdkit_mol(entry)
        if drawn.value is None:
            raise _refused("LIGAND_ATOMS_NOT_THE_STATES", "no dictionary molecule to lay the "
                           "state on the deposited atoms by: " + "; ".join(
                               u.reason for u in drawn.unread))
        reference = Chem.RemoveHs(drawn.value)
    names = [atom_name(a) for a in reference.GetAtoms()]
    extra, missing = sorted(set(where) - set(names)), sorted(set(names) - set(where))
    if extra or missing:
        from myrmidon.core.validation import Precondition

        raise Refused([Precondition(
            id="LIGAND_ATOMS_DIFFER_FROM_CCD",
            message=f"the deposit's heavy atoms {', '.join(extra) or 'none'} are not the "
            f"dictionary's, and its {', '.join(missing) or 'none'} are not deposited",
            suggestion="complete or rename the molecule's atoms as the dictionary names them, "
            "or give a bonded .sdf or .mol2 of it (hydrogens 'present')",
            needs=["structure", "hydrogens"], details={"extra": extra, "missing": missing})])
    conformer = Chem.Conformer(reference.GetNumAtoms())
    for i, name in enumerate(names):
        conformer.SetAtomPosition(i, Point3D(*where[name]))
    reference.RemoveAllConformers()
    reference.AddConformer(conformer, assignId=True)
    if by_name:
        for a in reference.GetAtoms():
            _named(a, atom_name(a), resname)
        _same_stereo(Chem.RemoveHs(graph), reference)
        return reference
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
        _named(atom, f"H{k}", resname)
        taken.add(f"H{k}")
    return made


def state_signature(mol) -> dict[str, int]:
    """Each named heavy atom's hydrogens: two graphs are one state when these agree."""
    return {atom_name(a): a.GetTotalNumHs(includeNeighbors=True)
            for a in mol.GetAtoms() if a.GetAtomicNum() > 1}


def ph_states(start, ph: float) -> Reading[list]:
    """Dimorphite-DL's states of ``start`` (a state laid on the deposit, ``state_mol``) at
    ``ph``, at its default precision: every state it gives, each laid on the deposit by the
    atom-map numbers it keeps and the graph together (``_place``). A state that cannot be
    laid there is unread with the reason."""
    import dimorphite_dl
    from rdkit import Chem

    read: Reading[list] = Reading([])
    heavy = Chem.RemoveHs(start)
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
    2e-4 Å, the same bonds. None when written; else why not."""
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
    raw.unlink()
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
