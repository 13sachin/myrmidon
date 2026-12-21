"""Ligand parameters from acpype: GAFF or GAFF2 atom types and AM1-BCC or Gasteiger
charges, as a GROMACS molecule with its heavy atoms' position restraints.

The state is given: a bonded file as drawn, or a SMILES (Dimorphite-DL at a pH on it, where
asked) laid on the deposited heavy atoms, with its net charge. The molecule handed to acpype
is that one RDKit molecule, written as a bonded .mol2 (``engines.structure.protonation``):
acpype never guesses a bond. The written topology is held to that molecule (one piece, its
elements, heavy bonds and hydrogens), its charges must sum to the net charge stated, and its
heavy-atom restraints are checked against its atoms, their force constant set when another is
asked (acpype has no flag for it)."""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from myrmidon.core.access import SessionPolicy
from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.contracts import AtomMapping, MappedAtoms
from myrmidon.core.evidence import PreparedForm
from myrmidon.core.manifest import spans
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.provenance import CALL_EVENT, CALL_INPUTS, collection_event_id
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.gromacs.itp import (
    connectivity,
    itp_rows,
    molecule_components,
    parse_itp_atoms,
)
from myrmidon.engines.inputs import require_input, resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import gro as coordinates
from myrmidon.engines.structure.gro import GroUnread, header
from myrmidon.engines.structure.prepare import parse_pdb_atoms
from myrmidon.engines.structure.protonation import (
    _MAX_MATCHES,
    ATOMIC_NUMBER,
    _complete_pdb,
    _deposit,
    _heavy_atoms,
    _place,
    _same_stereo,
    _session_env,
    _skeleton,
    _stated_elements,
    atom_name,
    hydrogen_count,
    mapped_smiles,
    perceived,
    ph_states,
    read_bonded,
    state_mol,
    with_hydrogens,
    with_names,
    write_bonded,
)
from myrmidon.errors import EngineNotFoundError
from myrmidon.execution.backend import place
from myrmidon.text import tail

CHARGE_METHODS = {"bcc": "AM1-BCC (sqm)", "gas": "Gasteiger"}

_CHARGE_RETRY = "charge_keywords (sqm convergence controls), or the multiplicity meant"


def _charge_label(method: str, keywords: str | None) -> str:
    return ("BCC (sqm; custom method unverified)" if method == "bcc" and keywords
            else CHARGE_METHODS[method])

#: what acpype writes when a run fails without a non-zero exit
_ACPYPE_ERROR = re.compile(r"^\s*(?:ERROR|Error)\b.*$", re.MULTILINE)


def residue_name(path: Path) -> str | None:
    if path.suffix.lower() == ".mol2":
        rows = path.read_text(errors="replace").split("@<TRIPOS>ATOM", 1)
        fields = rows[1].split("@<TRIPOS>", 1)[0].split() if len(rows) > 1 else []
        return fields[7] if len(fields) > 7 else None
    atoms, _, _ = _complete_pdb(path.read_text(errors="replace"), str(path))
    return atoms[0].resname if atoms else None


def heavy_by_molecule(itp_text: str) -> Reading[dict[str | None, list[tuple[int, bool]]]]:
    """Each moleculetype's atoms as (number, whether heavy): by explicit mass, or by GAFF
    type where mass is absent."""
    read = Reading({})
    for mol, section, f in itp_rows(itp_text):
        if section != "atoms":
            continue
        if len(f) < 7:
            read.skip("atoms", " ".join(f), "missing atom fields")
            continue
        try:
            number = int(f[0])
            light = float(f[7]) < 1.5 if len(f) > 7 else f[1].lower().startswith("h")
        except ValueError:
            read.skip("atoms", " ".join(f), "invalid atom number or mass")
            continue
        read.value.setdefault(mol, []).append((number, not light))
    return read


def heavy_atoms(itp_text: str) -> Reading[list[int]]:
    """Heavy atom numbers (``heavy_by_molecule``)."""
    read = heavy_by_molecule(itp_text)
    return Reading([n for atoms in read.value.values() for n, heavy in atoms if heavy],
                   read.unread)


def restrained_atoms(text: str) -> Reading[list[int]]:
    """Atom numbers a position-restraint table holds, with unread identity rows."""
    read = Reading([])
    for _, section, fields in itp_rows(text):
        if section != "position_restraints":
            continue
        try:
            read.value.append(int(fields[0]))
        except ValueError:
            read.skip(section, " ".join(fields), "invalid atom number")
    return read


def with_force_constant(text: str, fc: float) -> str:
    """The restraints with every row's three force constants set to ``fc`` (kJ/mol/nm²)."""
    out, section = [], None
    for line in text.splitlines():
        body = line.split(";")[0].split()
        m = re.match(r"^\s*\[\s*(\w+)\s*\]", line)
        if m:
            section = m.group(1).lower()
        elif section == "position_restraints" and len(body) >= 5 and body[0].isdigit():
            line = f"{int(body[0]):6d} {body[1]:>5} {fc:g} {fc:g} {fc:g}"
        out.append(line)
    return "\n".join(out) + "\n"


def dictionary_entry(source: Path) -> Reading[dict]:
    """The residue code's dictionary entry its selection wrote beside a ligand (formula,
    reference charge, atoms and bonds); empty when none was written, unread apart."""
    path = sidecar_path(source.parent, source.name)
    read = Reading({})
    if not path.is_file():
        return read
    text = ""
    try:
        text = path.read_text()
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("selection metadata must be an object")
        found = data.get("ccd")
        found = {} if found is None else found
        if not isinstance(found, dict):
            raise ValueError("ccd must be an object")
        read.value = found
    except (OSError, ValueError) as exc:
        read.skip("ccd", text.splitlines()[0] if text else str(path), str(exc))
    return read


#: the checks of a written ligand topology that need the molecule meant to compare with
_IDENTITY_CHECKS = ("elements", "heavy_bonds", "hydrogens")


def bonded_graph(mol) -> dict:
    """The molecule handed to acpype, as a written topology is held to it
    (``topology_identity``): its heavy atoms by name with their elements, its heavy-heavy
    bonds, and the hydrogens on each heavy atom."""
    from myrmidon.engines.structure.protonation import atom_name

    heavy = {atom_name(a).upper(): a.GetSymbol().upper() for a in mol.GetAtoms()
             if a.GetAtomicNum() > 1}
    return {"atoms": heavy,
            "bonds": [[atom_name(b.GetBeginAtom()).upper(), atom_name(b.GetEndAtom()).upper()]
                      for b in mol.GetBonds() if b.GetBeginAtom().GetAtomicNum() > 1
                      and b.GetEndAtom().GetAtomicNum() > 1],
            "hydrogens": {atom_name(a).upper(): a.GetTotalNumHs(includeNeighbors=True)
                          for a in mol.GetAtoms() if a.GetAtomicNum() > 1}}


def topology_identity(text: str, oracle: dict | None, why: str = "") -> list[Finding]:
    """A written ligand topology held to the molecule meant. Its ``[ bonds ]`` must join its
    atoms into one piece. Against ``oracle`` (``atoms``: heavy atom name -> element;
    ``bonds``: heavy-heavy pairs by name; ``hydrogens``: heavy atom name -> hydrogens bonded
    to it, or None when the molecule meant states none), each atom keeps its element, the
    heavy-heavy bonds are the same, and each heavy atom carries as many hydrogens. Atoms
    are mapped by name, case aside: acpype keeps its input's names and order. A check with
    no oracle, or whose atoms cannot be mapped, is said as not run, with ``why``; it never
    passes and never refuses."""
    from myrmidon.engines.gromacs.manifest import read_templates

    templates = read_templates(text).value
    mol = next(iter(templates), None)
    atoms = templates.get(mol, [])
    pairs, _ = connectivity((s, f) for m, s, f in itp_rows(text) if m == mol)
    names = [a.name.upper() for a in atoms]
    found: list[Finding] = []
    pieces = molecule_components(len(atoms), pairs)
    if len(pieces) > 1:
        detached = [[names[i - 1] for i in piece] for piece in pieces[1:]]
        found.append(Precondition(
            id="LIGAND_TOPOLOGY_FRAGMENTED",
            message=f"the topology's bonds join its {len(atoms)} atoms into {len(pieces)} "
            f"pieces of {', '.join(str(len(p)) for p in pieces)} atoms; apart from the "
            "largest: " + "; ".join(", ".join(d) for d in detached),
            means="the molecule's bonds were lost before acpype typed it",
            suggestion="a bonded .mol2 with its hydrogens", needs=["structure"],
            details={"pieces": [len(p) for p in pieces], "detached": detached}))
    unchecked = list(_IDENTITY_CHECKS)
    if oracle is None:
        why = why or "no molecule to compare with"
    elif len(set(names)) != len(names):
        why = "the topology names two atoms alike"
    elif any(a.element is None for a in atoms):
        why = "an atom's mass gives no element"
    else:
        index = {name: i + 1 for i, name in enumerate(names)}
        element = {i + 1: a.element.upper() for i, a in enumerate(atoms)}
        heavy = oracle["atoms"]
        extra = sorted(n for n, i in index.items() if n not in heavy and element[i] != "H")
        missing = sorted(set(heavy) - set(index))
        if extra or missing:
            why = (f"the topology's heavy atoms {', '.join(extra) or 'none'} are not the "
                   f"molecule's, and its {', '.join(missing) or 'none'} are not in the topology")
        else:
            found += _identity_against(index, element, pairs, oracle)
            unchecked = [] if oracle.get("hydrogens") is not None else ["hydrogens"]
            why = why or "the molecule meant states no hydrogens per atom"
    if unchecked:
        found.append(Finding(
            id="LIGAND_GRAPH_NOT_CHECKED",
            message=f"not checked against the molecule meant: {', '.join(unchecked)} ({why})",
            details={"checks": unchecked, "why": why}))
    return found


def _identity_against(index: dict[str, int], element: dict[int, str],
                      pairs: set[tuple[int, int]], oracle: dict) -> list[Finding]:
    """The elements, heavy-heavy bonds and hydrogens per heavy atom of a topology whose
    atoms map onto ``oracle``'s by name (``topology_identity``)."""
    heavy = oracle["atoms"]
    name = {i: n for n, i in index.items()}
    found: list[Finding] = []
    altered = sorted(n for n, el in heavy.items() if element[index[n]] != el)
    if altered:
        found.append(Precondition(
            id="LIGAND_ELEMENT_ALTERED",
            message="the topology's masses give other elements than the molecule's for "
            + ", ".join(f"{n} ({element[index[n]]}, meant {heavy[n]})" for n in altered),
            needs=["structure"], details={"atoms": altered}))
    written = {frozenset((name[a], name[b])) for a, b in pairs
               if name[a] in heavy and name[b] in heavy}
    meant = {frozenset(b) for b in oracle["bonds"]}
    lost, added = sorted(map(sorted, meant - written)), sorted(map(sorted, written - meant))
    if lost or added:
        found.append(Precondition(
            id="LIGAND_BONDS_ALTERED",
            message="the topology's heavy-atom bonds are not the molecule's: missing "
            + (", ".join("-".join(b) for b in lost) or "none") + "; not in the molecule "
            + (", ".join("-".join(b) for b in added) or "none"),
            needs=["structure", "smiles"], details={"missing": lost, "added": added}))
    if oracle.get("hydrogens") is not None:
        carried = {n: 0 for n in heavy}
        for a, b in pairs:
            for x, y in ((a, b), (b, a)):
                if name[x] in heavy and element[y] == "H":
                    carried[name[x]] += 1
        differ = sorted(n for n in heavy if carried[n] != oracle["hydrogens"].get(n, 0))
        if differ:
            found.append(Precondition(
                id="LIGAND_HYDROGENS_ALTERED",
                message="the topology's hydrogens are not the molecule's on "
                + ", ".join(f"{n} ({carried[n]}, meant {oracle['hydrogens'].get(n, 0)})"
                            for n in differ),
                needs=["structure", "smiles"], details={"atoms": differ}))
    return found


#: residue codes a docking program or a hand-built file gives a molecule no dictionary names
_PLACEHOLDER_RESNAMES = frozenset({"LIG", "UNL", "MOL", "DRG", "UNK"})


def _residue_ccd(ctx: ToolContext, source: Path) -> dict:
    """The dictionary entry of the residue code of a .pdb that carries no selection sidecar
    of its own (a pose copied or docked into the study): a sidecar a selection in this study
    wrote for the same code, else the RCSB Chemical Component Dictionary's; empty for a
    placeholder code or one neither holds."""
    code = (residue_name(source) or "").strip().upper() if source.suffix.lower() == ".pdb" else ""
    if not code or code in _PLACEHOLDER_RESNAMES:
        return {}
    for meta in sorted(ctx.workspace.root.glob("*/*.pdb.myrmidon.json")):
        try:
            data = json.loads(meta.read_text())
        except (OSError, ValueError):  # No data lost: another sidecar, or the dictionary's
            continue
        if (isinstance(data, dict) and str(data.get("resname", "")).upper() == code
                and isinstance(data.get("ccd"), dict) and data["ccd"]):
            return data["ccd"]
    from myrmidon.knowledge.databases import ccd_table_of

    return {} if ctx.blinded else ccd_table_of(code, timeout=10)


def formula_finding(source: Path, mol, net_charge: int,
                    entry: dict | None = None) -> Finding | None:
    """The molecule about to be parametrised beside its residue code's dictionary drawing,
    when its selection wrote one beside it: the state's own formula at its net charge and
    the dictionary's at its reference charge, two facts. A difference is a fact for the
    researcher, not a refusal: which state the molecule takes in this system the dictionary
    does not establish. None when they agree or there is nothing to compare with."""
    from myrmidon.knowledge.databases import formula_counts, hill_formula

    reading = dictionary_entry(source)
    if reading.unread:
        return reading.findings(str(sidecar_path(source.parent, source.name)))[0]
    ccd = reading.value or (entry or {})
    counts = formula_counts(ccd.get("formula") or "")
    if not counts or ccd.get("reference_charge") is None:
        return None
    mine: dict[str, int] = {}
    for a in mol.GetAtoms():
        mine[a.GetSymbol().upper()] = mine.get(a.GetSymbol().upper(), 0) + 1
    reference = int(ccd["reference_charge"])
    if (mine, net_charge) == (counts, reference):
        return None
    source_url = (ccd.get("source") or {}).get("url")
    return Finding(
        id="LIGAND_FORMULA_DIFFERS_FROM_CCD",
        message=f"the molecule parametrised: {hill_formula(mine)} at net charge {net_charge}; "
        f"the dictionary draws {ccd['formula']} at its reference charge {reference}",
        means="the dictionary's drawing is one form of the compound, not its state in "
        "this system", sources=[source_url] if source_url else [],
        details={"formula": hill_formula(mine), "net_charge": net_charge,
                 "dictionary_formula": ccd["formula"], "reference_charge": reference})


def ligand_findings(ctx: ToolContext, params) -> list:
    """What stops a ligand's parametrisation before anything runs: no structure, a state
    given in the wrong form for it (a .pdb takes a SMILES; a bonded file states its own),
    an unreadable one, an element GAFF has no type for."""
    structure, missing = require_input(ctx, "structure", params.structure)
    if missing:
        return [missing]
    if (structure.suffix.lower() == ".pdb") != (params.smiles is not None):
        return [Precondition(
            id="LIGAND_STATE_UNDERSPECIFIED",
            message=f"{params.structure}: " + (
                "a .pdb states no bond orders, charges or hydrogens" if params.smiles is None
                else "a bonded file states its own state, and a SMILES is laid on a .pdb"),
            suggestion="the state as smiles with a .pdb; a bonded .sdf or .mol2 without it",
            needs=["smiles", "structure"])]
    if structure.suffix.lower() == ".pdb":
        read = parse_pdb_atoms(structure.read_text(errors="replace"))
        if read.unread:
            return [Precondition(id="LIGAND_STRUCTURE_UNREAD",
                                 message="ligand atom records could not all be read",
                                 needs=["structure"]), *read.findings(str(structure))]
    elements = _stated_elements(structure) or []
    outside = sorted({e for e in elements if e not in ATOMIC_NUMBER})
    if outside:
        return [Precondition(
            id="LIGAND_OUTSIDE_GAFF",
            message=f"{params.structure} holds {', '.join(outside)}, for which GAFF and GAFF2 "
            "have no atom type: a metal centre or an element outside a small organic molecule",
            suggestion="its own structure, .itp and restraints as a system_build ligand",
            needs=["structure"])]
    found = dictionary_entry(structure).findings(
        str(sidecar_path(structure.parent, structure.name)))
    unchecked = ["elements_supported"] if _stated_elements(structure) is None else []
    if unchecked:
        found.append(Finding(
            id="LIGAND_CHECKS_NOT_RUN",
            message=f"{params.structure}: could not run {', '.join(unchecked)}; these checks "
                    "require readable PDB atoms with stated elements",
            details={"file": params.structure, "checks": unchecked}))
    placement = place(params.resources(), ctx.config.session)
    if not any(f.severity == "block" for f in found) and not placement.in_session:
        minutes, why = charge_walltime(ctx, params)
        booked = params.resources().walltime_min
        found.append(Finding(
            id="LIGAND_CHARGES_BOOKED",
            message=f"the charge calculation is booked as a job of {booked} min "
            f"({placement.reason}); estimated {minutes} min: {why}"))
    return found


def _underspecified(message: str, **details) -> Refused:
    return Refused([Precondition(
        id="LIGAND_STATE_UNDERSPECIFIED", message=message,
        suggestion="this molecule's SMILES, in the state meant",
        needs=["smiles", "structure"], details=details)])


def state_of(params, given: Path, entry: dict):
    """The molecule a parametrisation hands acpype: every atom named, its hydrogens as atoms,
    at its coordinates. A bonded .sdf/.mol2 is taken as drawn, a valence it leaves open
    filled; a .pdb's heavy atoms take the state of ``params.smiles``, or of Dimorphite-DL's
    one state of it at ``params.ph``, laid on them (``state_mol``, by the dictionary's
    ``entry``). Refused (``Refused``) when the SMILES is unreadable, the pH gives several
    states, or the state's charge is not ``params.net_charge``. No step changes a charge, a
    hydrogen or a bond order of the graph it was given."""
    from rdkit import Chem

    if params.smiles is None:
        try:
            drawn = read_bonded(given)
        except ValueError as exc:
            raise Refused([Precondition(id="LIGAND_STRUCTURE_UNREAD", message=str(exc),
                                        needs=["structure"])]) from exc
        mol = with_names(with_hydrogens(drawn), params.name or "LIG")
    else:
        graph = Chem.MolFromSmiles(params.smiles)
        if graph is None:
            raise _underspecified(f"RDKit cannot read the SMILES {params.smiles}")
        laid = state_mol(graph, given, entry)
        mol = with_hydrogens(laid if params.ph is None else _one_ph_state(laid, params.ph))
    if Chem.GetFormalCharge(mol) != params.net_charge:
        raise Refused([Precondition(
            id="LIGAND_CHARGE_NOT_THE_STATES",
            message=f"the state given is at net charge {Chem.GetFormalCharge(mol)}, not "
            f"{params.net_charge}",
            suggestion=f"set net_charge to {Chem.GetFormalCharge(mol)} for this state, or "
            "give the state meant", needs=["net_charge", "smiles"],
            details={"charge": Chem.GetFormalCharge(mol)})])
    return mol


def _one_ph_state(start, ph: float):
    """Dimorphite-DL's state at ``ph`` of the SMILES laid on the deposit; refused when it
    gives none or several (``LIGAND_PH_STATES_SEVERAL``, each with its SMILES)."""
    states = ph_states(start, ph)
    if len(states.value) == 1:
        return states.value[0]
    if not states.value:
        raise _underspecified(f"Dimorphite-DL gives no state at pH {ph:g} that lies on the "
                              "deposit: " + "; ".join(u.reason for u in states.unread))
    smiles = [mapped_smiles(m) for m in states.value]
    raise Refused([Precondition(
        id="LIGAND_PH_STATES_SEVERAL",
        message=f"at pH {ph:g} Dimorphite-DL gives {len(smiles)} states (a group's pKa is "
        "near this pH): " + "; ".join(smiles),
        suggestion="name the one meant: its SMILES, without ph",
        needs=["smiles", "ph"], details={"smiles": smiles})])


def _bonded_records(path: Path, mol) -> int:
    """Check physical atom records because RDKit can silently omit MOL2 lone pairs."""
    import numpy as np

    text = path.read_text(errors="replace")
    atoms = [a for a in mol.GetAtoms() if not a.HasProp("_added_hydrogen")]
    if path.suffix.lower() == ".mol2":
        block = text.partition("@<TRIPOS>ATOM")[2].partition("@<TRIPOS>")[0]
        records = [line.split() for line in block.splitlines() if line.strip()]
        if any(len(r) < 6 for r in records):
            return 0
        if [r[1] for r in records] != [atom_name(a) for a in atoms]:
            return 0
        elements = [r[5].split(".")[0].upper() for r in records]
        xyz = [r[2:5] for r in records]
    else:
        lines = text.splitlines()
        if len(lines) < 4 or "V2000" not in lines[3]:
            return 0
        records = lines[4:4 + int(lines[3][:3])]
        elements = [r[31:34].strip().upper() for r in records]
        xyz = [[r[i:i+10] for i in (0, 10, 20)] for r in records]
    if elements != [a.GetSymbol().upper() for a in atoms]:
        return 0
    positions = mol.GetConformer().GetPositions()[[a.GetIdx() for a in atoms]]
    return len(records) if np.allclose(np.array(xyz, float), positions, atol=1e-8, rtol=0) else 0


def _bonded_map(ctx, given: Path, mol, path: Path, name: str) -> list[ArtifactRef]:
    """Bind the rows actually copied into the hydrogenated molecule before dispatch."""
    import numpy as np

    ws = ctx.workspace
    source = next((a for a in CALL_INPUTS.get() or () if a.role == "structure"), None)
    if not source or sha256_file(given) != source.sha256:
        return []
    try:
        written = read_bonded(path)
        if not _bonded_records(path, written):
            return []
        count = 0 if given.suffix.lower() == ".pdb" else _bonded_records(given, mol)
    except (OSError, ValueError):
        # No data lost: an unread conversion cannot witness the row order.
        return []
    if ([a.GetAtomicNum() for a in written.GetAtoms()] != [a.GetAtomicNum() for a in mol.GetAtoms()]
            or not np.allclose(written.GetConformer().GetPositions(),
                               mol.GetConformer().GetPositions(), atol=2e-4, rtol=0)):
        return []
    rows = [a.GetIntProp("_source_row") if a.HasProp("_source_row") else None
            for a in mol.GetAtoms()]
    ref = ArtifactRef.from_path(path, "bonded_structure", ws.root)
    added = [a.GetIdx() + 1 for a in mol.GetAtoms() if a.HasProp("_added_hydrogen")]
    omitted = []
    if given.suffix.lower() == ".pdb":
        atoms, models, _ = _complete_pdb(given.read_text(errors="replace"))
        if models != 1:
            return []
        count = len(atoms)
        omitted = spans(a.source_row for a in atoms if a.element in ("H", "D"))
    else:
        if not count:
            return []
        records = iter(range(1, count + 1))
        rows = [None if a.HasProp("_added_hydrogen") else next(records) for a in mol.GetAtoms()]
    target = MappedAtoms.selected(ref, rows)
    target.added = added
    mapping = AtomMapping(study=ws.root.name, producer=CALL_EVENT.get(), source=source,
                          source_event=ws.ledger.producer(source), source_atoms=count,
                          supplied=ws.supplied_input(source.path),
                          molecule=name, atom_names=[atom_name(a) for a in written.GetAtoms()],
                          targets=[target], omitted=omitted)
    try:
        return [ref, mapping.write(path.parent, ws.root)]
    except OSError:
        # No data lost: a failed publication leaves no layout reference.
        return []


def _export_rows(mol, gro: Path, text: str, *, parameters: bool = False
                 ) -> list[list[int]] | None:
    """Check the common GRO/ITP export against the actual bonded input, in Å.

    Amber writes intermediate coordinates to 0.001 Å. Allow half that unit plus
    half a GRO unit per component. Never choose between overlapping positions by
    distance. Only a complete, preserved graph can witness a non-copying export.
    """
    import numpy as np
    from rdkit import Chem

    from myrmidon.engines.gromacs.manifest import read_templates
    from myrmidon.engines.gromacs.topology_graph import _edges

    product = coordinates.read(gro)
    n = mol.GetNumAtoms()
    templates = read_templates(text)
    if (isinstance(product, GroUnread) or product.n_atoms != n or templates.unread
            or len(templates.value) != 1):
        return None
    name, atoms = next(iter(templates.value.items()))
    numbers = [a["nr"] for a in parse_itp_atoms(text).value[name]]
    if (numbers != list(range(1, n + 1)) or list(product.names) != [a.name for a in atoms]
            or list(product.resnames) != [a.resname for a in atoms]
            or any(not a.element for a in atoms)):
        return None
    chemical = {}
    edges = _edges(text, {name: n}, chemical)
    bonds = chemical.get(name, set())
    if edges.unread or len(bonds) != mol.GetNumBonds():
        return None
    xyz = mol.GetConformer().GetPositions()
    positions = product.positions_nm.round(product.decimals) * 10
    tolerance = 0.0005 + 5 * 10.0 ** -product.decimals + 1e-12
    elements = np.array([a.GetSymbol().upper() for a in mol.GetAtoms()])
    possible = [set(np.flatnonzero((elements == a.element.upper()) &
                                    (np.abs(xyz - pos) <= tolerance).all(axis=1)))
                for a, pos in zip(atoms, positions, strict=True)]
    # A graph automorphism can exchange whole groups of coordinates.
    # The common GRO/ITP map may narrow candidates by position only if
    # the persistent identifiers agree with every row, including overlaps.
    by_name = {atom_name(a): a.GetIdx() for a in mol.GetAtoms()}
    corroborated = not parameters
    if len(by_name) == n and by_name.keys() == set(product.names):
        corroborated = all(by_name[label] in group for label, group in
                           zip(product.names, possible, strict=True))
    if all(len(group) == 1 for group in possible):
        order = [int(next(iter(group))) for group in possible]
        if len(set(order)) != n or any(mol.GetBondBetweenAtoms(order[i - 1], order[j - 1]) is None
                                       for i, j in bonds):
            return None
        if corroborated:
            return [[i + 1] for i in order]

    # A partial position copy must admit a complete assignment. With no
    # position evidence, retain every element- and bond-preserving assignment.
    copied = any(possible)
    if copied and not all(possible):
        return None
    graph = Chem.RWMol()
    for atom in atoms:
        graph.AddAtom(Chem.Atom(atom.element.title()))
    for i, j in bonds:
        graph.AddBond(i - 1, j - 1, Chem.BondType.SINGLE)
    matches = _skeleton(mol).GetSubstructMatches(
        _skeleton(graph), uniquify=False, maxMatches=_MAX_MATCHES + 1)
    if len(matches) > _MAX_MATCHES:
        return None
    if copied:
        consistent = [match for match in matches
                      if all(j in possible[i] for i, j in enumerate(match))]
        if not consistent:
            return None
        if corroborated:
            matches = consistent
    rows = [set() for _ in atoms]
    for match in matches:
        for i, j in enumerate(match):
            rows[i].add(j + 1)
    return [sorted(group) for group in rows] if all(rows) else None


def _record_export(ctx, made, bonded: ArtifactRef, producer: str, event: str) -> None:
    """Bind both products to the molecule that was present at dispatch."""
    ws = ctx.workspace
    gro, itp = made.artifacts[:2]
    try:
        path = SessionPolicy.of(ctx).artifact(bonded.path)
        if sha256_file(path) != bonded.sha256:
            return
        mol = read_bonded(path)
        if not _bonded_records(path, mol):
            return
        text = ws.resolve(itp.path).read_text()
        rows = _export_rows(mol, ws.resolve(gro.path), text, parameters=True)
    except (OSError, ValueError, Refused):
        # No data lost: unavailable evidence leaves the products unmapped.
        return
    if not rows:
        return
    name, atoms = next(iter(parse_itp_atoms(text).value.items()))
    single = [group[0] if len(group) == 1 else None for group in rows]
    targets = [MappedAtoms.selected(ref, single) for ref in (gro, itp)]
    for target in targets:
        target.candidates = {i: group for i, group in enumerate(rows, 1) if len(group) > 1}
    mapping = AtomMapping(study=ws.root.name, producer=event, source=bonded,
                          source_event=producer, source_atoms=len(rows), topology=itp,
                          molecule=name, atom_names=[a["name"] for a in atoms], targets=targets)
    try:
        made.artifacts.append(mapping.write(path.parent, ws.root))
    except OSError:
        # No data lost: a failed publication leaves no layout reference.
        return
    if producer != event:
        made.inputs.append(bonded)


def parametrize_ligand(ctx: ToolContext, params):
    """acpype on one molecule: its .gro, .itp, topology and heavy-atom restraints, with the
    charge calculation in the session when it fits there; else the job (a ``StageJob``) its
    tool submits. Its tool checks ``ligand_findings`` first."""
    info = ctx.engines.get("acpype")
    if info is None or not info.available:
        raise EngineNotFoundError("acpype", info.hint if info is not None else "")
    source = resolve_in_ws(ctx, params.structure)
    name = params.name or residue_name(source) or "LIG"
    stage = ctx.workspace.stage("ligand")
    run = ctx.workspace.run_dir(stage, name)
    given = run / f"{name}_input{source.suffix.lower()}"
    shutil.copy(source, given)

    envelope = ctx.config.session
    env, timeout = _session_env(ctx, info), envelope.max_minutes * 60

    entry_reading = dictionary_entry(source)
    entry = entry_reading.value or (
        _residue_ccd(ctx, source) if not entry_reading.unread else {})
    try:
        mol = state_of(params, given, entry)
    except Refused as exc:
        # No data lost: the refusal's findings are the observation's
        return refused([*exc.findings, *entry_reading.findings(
            str(sidecar_path(source.parent, source.name)))], molecule=name,
            summary=f"{name}: {exc.findings[0].message}")
    structure = run / f"{name}_h.mol2"
    why = write_bonded(ctx, mol, structure, env, timeout)
    if why is not None:
        return failed("LIGAND_BONDED_FILE_UNWRITTEN", why,
                      summary=f"the bonded file acpype reads could not be written for {name}: "
                      f"{why}", molecule=name)
    h = sum(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
    added = h - hydrogen_count(given)

    differs = [f for f in [formula_finding(source, mol, params.net_charge, entry)] if f]
    electrons = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - params.net_charge
    unpaired = params.multiplicity - 1
    if params.charge_method == "bcc" and (electrons < unpaired or (electrons - unpaired) % 2):
        return refused(
            [Precondition(
                id="LIGAND_ODD_ELECTRONS" if params.multiplicity == 1 else "LIGAND_SPIN_ELECTRONS",
                message=f"{h} hydrogens and net charge {params.net_charge} leave "
                f"{electrons} electrons, incompatible with multiplicity {params.multiplicity}",
                suggestion="the net charge the hydrogens give, or another state and its "
                "multiplicity",
                needs=["net_charge", "smiles", "multiplicity"],
                details={"hydrogens": h}), *differs],
            molecule=name, hydrogens=h, hydrogens_added=added, electrons=electrons,
            summary=f"{name} with {h} hydrogens and net charge {params.net_charge} has "
            f"{electrons} electrons: incompatible with multiplicity {params.multiplicity}")

    argv = [info.path, "-i", structure.name, "-b", name, "-c", params.charge_method,
            "-a", params.atom_types, "-n", str(params.net_charge), "-o", "gmx"]
    if params.multiplicity != 1:  # ACPYPE's documented default is a singlet.
        argv += ["-m", str(params.multiplicity)]
    if params.charge_keywords is not None:
        argv += ["-k", params.charge_keywords]
    facts = {"molecule": name, "run": ctx.workspace.relpath(run),
             "multiplicity": params.multiplicity, "charge_keywords": params.charge_keywords,
             "net_charge": params.net_charge, "charge_method": params.charge_method,
             "atom_types": params.atom_types, "restraint_fc": params.restraint_fc,
             "mode": ("bonded file" if params.smiles is None else "smiles"
                      if params.ph is None else "smiles at pH"),
             "ph": params.ph, "smiles": params.smiles, "hydrogens_added": added,
             "by": params.by, "said": params.said,
             "differs": [f.model_dump() for f in differs],
             "basis": params.basis.model_dump() if params.basis else None}
    resources = params.resources()
    placement = place(resources, envelope)
    evidence = _bonded_map(ctx, given, mol, structure, name)
    # A later import of a working copy or the SDF must see its writer even
    # when no atom correspondence was established for that intermediate.
    intermediates = []
    if CALL_EVENT.get():
        for path in (given, structure.with_suffix(".sdf")):
            try:
                ref = ArtifactRef.from_path(path, "conversion_intermediate", ctx.workspace.root)
            except OSError:
                # No data lost: a missing working file leaves the charge input intact.
                continue
            intermediates.append(ref)
    if not placement.in_session:
        job = _booked(run, argv, resources, facts, placement.reason,
                      {"PATH": env["PATH"], "OMP_NUM_THREADS": "1"})
        job.artifacts.extend([*evidence, *intermediates])
        return job
    started = time.monotonic()
    try:
        proc = process.run(ctx, "acpype", argv, run, env=env, timeout=timeout)
    except process.TimeoutExpired:
        # No data lost: Timeout becomes a coded failure with limits.
        return failed(
            "LIGAND_CHARGES_TIMEOUT",
            f"{_charge_label(params.charge_method, params.charge_keywords)} charges for {name} "
            "did not finish in the "
            f"session's {envelope.max_minutes} min; nothing it started is left running",
            "book it: walltime_min above the session's minutes (preview=true shows the "
            "price); or charge_method='gas', which costs nothing", molecule=name,
            command=argv, session_envelope=envelope.model_dump())
    made = charged(ctx, run, facts, proc.stdout + proc.stderr, proc.returncode, argv)
    if made.ok and params.charge_method == "bcc":
        record_charge_pace(ctx, made.n_atoms, time.monotonic() - started, run)
    if made.ok and evidence:
        made.artifacts.extend(evidence)
        _record_export(ctx, made, evidence[0], CALL_EVENT.get(), CALL_EVENT.get())
    made.artifacts.extend(intermediates)
    made.session_envelope, made.placement = envelope.model_dump(), "session"
    # the envelope it ran under, on its ledger event: a report states one the machine's
    # config does not (orchestration/report.py)
    made.refs = [*made.refs, envelope.ref()]
    return made


def _booked(run: Path, argv: list[str], resources, facts: dict, why: str,
            env: dict[str, str]):
    """The charge calculation as a job for its tool to submit, the parametrisation's facts
    with it, so the collection runs the checks a call in the session does."""
    from myrmidon.engines.registry import StageJob
    from myrmidon.execution.backend import JobSpec

    spec = JobSpec(argv=argv, cwd=run, env=env, stdout="acpype.out", stderr="acpype.err",
                   resources=resources)
    return StageJob(spec=spec, kind=CHARGES_JOB, label=f"ligand:{facts['molecule']}",
                    meta=facts, summary=f"{facts['molecule']}'s "
                    f"{_charge_label(facts['charge_method'], facts.get('charge_keywords'))} "
                    f"charges ({why}); job_status "
                    "collects the parameters, checked as in the session")


#: the kind of job a charge calculation booked as one is collected as
CHARGES_JOB = "ligand_charges"


def collect_charges(ctx: ToolContext, record, state, exit_code: int | None) -> Observation:
    """A charge calculation that ran as a job, read as a call in the session reads it."""
    from myrmidon.core.observation import JobState

    run = ctx.workspace.root / record.meta["run"]
    log = "".join((run / n).read_text(errors="replace") for n in ("acpype.out", "acpype.err")
                  if (run / n).is_file())
    if state is JobState.TIMEOUT:
        return failed("LIGAND_CHARGES_TIMEOUT",
                      f"the charge calculation of {record.meta['molecule']} reached its "
                      "walltime", "book it again with a longer walltime_min, or "
                      "charge_method='gas'", molecule=record.meta["molecule"],
                      log_tail=tail(log, 30))
    code = 0 if state is JobState.COMPLETED else (exit_code if exit_code else 1)
    made = charged(ctx, run, record.meta, log, code, list(record.spec.argv))
    if made.ok and record.meta.get("event_id"):
        ws = ctx.workspace
        submission = ws.ledger.get(record.meta["event_id"])
        event = collection_event_id(record.job_id)
        prior = ws.ledger.get(event)
        if prior:
            made.artifacts.extend(a for a in prior.outputs if a.role == "atom_mapping")
        elif submission:
            for source in submission.outputs:
                if source.role == "bonded_structure":
                    _record_export(ctx, made, source, submission.event_id, event)
    elapsed = getattr(ctx.backend, "elapsed_s", None)
    seconds = elapsed(record.handle, record.spec) if made.ok and elapsed else None
    if seconds and record.meta.get("charge_method") == "bcc":
        record_charge_pace(ctx, made.n_atoms, seconds, run)
    return made


def charged(ctx: ToolContext, run: Path, facts: dict, log: str, returncode: int,
            argv: list[str]) -> Observation:
    """What acpype wrote for a molecule, checked: its charges sum to the net charge stated,
    its coordinates are its topology's atoms, sqm completed, its restraints are its heavy
    atoms, and its bonds hold it in one piece and are the molecule's (``topology_identity``
    against the bonded ``<name>_h.sdf`` beside the ``.mol2`` acpype read); the files the
    study builds on, at the top of the ligand's directory."""
    name, method_key = facts["molecule"], facts["charge_method"]
    differs = [Finding.read(f) for f in facts.get("differs", [])]
    added = facts.get("hydrogens_added")
    out_dir = run / f"{name}.acpype"
    itp, gro, top = (out_dir / f"{name}_GMX{ext}" for ext in (".itp", ".gro", ".top"))
    posre = out_dir / f"posre_{name}.itp"
    errors = _ACPYPE_ERROR.findall(log)
    if returncode != 0 or errors or not (itp.is_file() and gro.is_file()):
        return failed(
            "ACPYPE_FAILED", errors[0].strip() if errors else f"exit {returncode}",
            hint=_CHARGE_RETRY if method_key == "bcc" else "inspect the reported input error",
            summary=f"acpype failed for {name} (exit {returncode})"
            + (f": {errors[0].strip()}" if errors else ""),
            molecule=name, command=argv, log_tail=tail(log, 30))

    text = itp.read_text()
    atoms_read = parse_itp_atoms(text)
    if atoms_read.unread:
        return refused(atoms_read.findings(str(itp)), summary="ligand topology has unread atoms")
    atoms = [a for mol in atoms_read.value.values() for a in mol]
    total = round(sum(a["charge"] for a in atoms), 4)
    atomtypes = [f[0] for _, section, f in itp_rows(text) if section == "atomtypes"]
    coordinates = header(gro)
    if isinstance(coordinates, GroUnread):
        unread = Reading(None)
        unread.skip("GRO atom count", coordinates.row, coordinates.reason, file=str(gro))
        return refused(unread.findings(str(gro)), summary="ligand coordinates have an unread "
                                                          "atom count")
    n_gro = coordinates.declared_atoms
    sqm = out_dir / "sqm.out"
    completed = ("Calculation Completed" in sqm.read_text(errors="replace")
                 if method_key == "bcc" and sqm.is_file() else None)
    heavy_reading = heavy_atoms(text)
    restraint_reading = restrained_atoms(posre.read_text()) if posre.is_file() else Reading([])
    heavy, restrained = heavy_reading.value, restraint_reading.value
    method = _charge_label(method_key, facts.get("charge_keywords"))
    if method_key == "bcc" and facts.get("charge_keywords"):
        differs.append(Finding(
            id="LIGAND_CHARGE_METHOD_UNVERIFIED",
            message="custom charge_keywords replace sqm settings; a completion marker "
                    "does not establish that these charges use the AM1-BCC method",
            details={"charge_method": method_key, "charge_keywords": facts["charge_keywords"]}))
    define = f"POSRES_{name.upper()}"
    fc = facts["restraint_fc"]
    basis = facts.get("basis")
    from myrmidon.knowledge.methods import spin_multiplicity

    base = dict(molecule=name, n_atoms=len(atoms), hydrogens_added=added, net_charge=total,
                multiplicity=spin_multiplicity(facts.get("multiplicity")),
                charge_keywords=facts.get("charge_keywords"),
                charge_method=method, atom_types=facts["atom_types"], atomtypes=atomtypes,
                sqm_completed=completed, restrained_atoms=len(restrained),
                restraint_fc=fc, command=argv)
    findings = [*heavy_reading.findings(str(itp)), *restraint_reading.findings(str(posre))]
    if abs(total - facts["net_charge"]) > 1e-3:
        findings.append(Precondition(
            id="LIGAND_CHARGE_SUM",
            message=f"the written charges sum to {total:g} e, not the net charge "
            f"{facts['net_charge']} stated", needs=["net_charge"]))
    if n_gro != len(atoms):
        findings.append(Precondition(
            id="LIGAND_COORDINATES_MISMATCH",
            message=f"{gro.name} holds {n_gro} atoms and {itp.name} defines {len(atoms)}",
            suggestion="the molecule's parameters built outside, as a system_build ligand",
            needs=["structure"]))
    if method_key == "bcc" and not completed:
        findings.append(Precondition(
            id="LIGAND_SQM_INCOMPLETE",
            message="sqm did not report a completed calculation; the requested charges "
            "are not from a converged one",
            suggestion=_CHARGE_RETRY))
    if not heavy_reading.unread and not restraint_reading.unread and sorted(restrained) != heavy:
        findings.append(Precondition(
            id="LIGAND_RESTRAINTS_MISNUMBERED",
            message=f"{posre.name} restrains atoms {_ranges(restrained) or 'none'}, and the "
            f"heavy atoms of {name} are {_ranges(heavy)}: the restraints are not the "
            "molecule's heavy atoms numbered within it",
            suggestion="the molecule's parameters built outside, as a system_build ligand",
            needs=["structure"]))
    bonded = run / f"{name}_h.sdf"
    try:
        oracle, why = bonded_graph(read_bonded(bonded)), ""
    except (OSError, ValueError) as exc:
        # No data lost: the gate says which checks did not run, and why
        oracle, why = None, f"the bonded file handed to acpype is not read: {exc}"
    identity = topology_identity(text, oracle, why)
    findings += [f for f in identity if f.severity == "block"]
    differs += [f for f in identity if f.severity != "block"]
    if findings:
        return refused([*findings, *differs], summary=f"{name}: {findings[0].message}",
                       log_tail=tail(log, 30), **base)
    # acpype nests its products in <name>.acpype/; the ones the study builds on are written
    # at the top of the ligand's own directory, where the next calls look for them
    for f in (gro, itp, top):
        shutil.copy2(f, run / f.name)
    gro, itp, top = (run / f.name for f in (gro, itp, top))
    restraints = run / posre.name
    restraints.write_text(posre.read_text() if fc == 1000.0
                          else with_force_constant(posre.read_text(), fc))
    root = ctx.workspace.root
    ph = facts.get("ph")
    hydro = (f"{added} hydrogens added" if added else "hydrogens as given") + (
        f", Dimorphite-DL's state at pH {ph:g}" if ph is not None else "")
    return Observation(
        ok=True,
        summary=f"{name} parametrised: {facts['atom_types'].upper()} atom types, {method} "
        f"charges summing to {total:g} e, {len(atoms)} atoms ({hydro}); "
        f"{len(atomtypes)} atom types defined in the itp; {len(restrained)} heavy atoms "
        f"restrained at {fc:g} kJ/mol/nm² under -D{define}; "
        + (f"basis: {basis['says']}" if basis else "no basis stated"),
        artifacts=[ArtifactRef.from_path(gro, "structure", root=root),
                   ArtifactRef.from_path(itp, "itp", root=root),
                   ArtifactRef.from_path(top, "topology", root=root),
                   ArtifactRef.from_path(restraints, "position_restraints", root=root)],
        restraints_define=define,
        findings=differs,
        result=PreparedForm(molecule=name, hydrogens=len(atoms) - len(heavy),
                            net_charge=facts["net_charge"], mode=facts.get("mode", ""),
                            ph=ph, by=facts.get("by", "model"), said=facts.get("said", ""),
                            basis=basis),
        **base,
    )


def parametrised_beside(itp: Path) -> tuple[Path, Path] | None:
    """(the coordinates in the .itp's atom order, the bonded molecule acpype was handed)
    that a parametrisation left beside its ``.itp`` (:func:`charged`: ``<name>_GMX.gro`` and
    ``<name>_h.sdf``); None for an .itp no parametrisation here wrote."""
    reference = itp.with_suffix(".gro")
    bonded = itp.with_name(itp.stem.removesuffix("_GMX") + "_h.sdf")
    return (reference, bonded) if reference.is_file() and bonded.is_file() else None


def _not_the_molecule(message: str) -> Refused:
    return Refused([Precondition(id="LIGAND_ATOMS_NOT_THE_STATES", message=message,
                                 needs=["structure"])])


@dataclass
class PoseRows:
    """One-based pose rows in reference order, with None for regenerated H."""

    count: int = 0
    names: list[str] = field(default_factory=list)
    copied: list[int | None] = field(default_factory=list)
    alternatives: dict[int, list[int]] = field(default_factory=dict)

    def target(self, ref: ArtifactRef) -> MappedAtoms:
        rows = [None if i in self.alternatives else row
                for i, row in enumerate(self.copied, 1)]
        target = MappedAtoms.selected(ref, rows)
        target.added = [i for i, row in enumerate(self.copied, 1) if row is None]
        target.candidates = {i: group for i, group in self.alternatives.items() if group}
        target.copied = {i: self.copied[i - 1] for i in self.alternatives}
        return target


def posed(pose: Path, itp: Path, out: Path, *, rows: PoseRows | None = None) -> int:
    """Another pose of a parametrised molecule written as coordinates its ``.itp`` reads, so
    two poses run on one set of atom types and charges: ``out``, a .gro in nm of the .itp's
    atoms in its order under its names. ``pose`` is a .pdb (Å) or a .gro (nm) of the same
    molecule, its atoms in any order. Its heavy atoms are found by the .itp's atom names
    where the atoms so named are bonded as the molecule's (RDKit's connectivity of the pose),
    or, where a .pdb names them otherwise, by laying the parametrised molecule's graph (the
    bonded file beside the .itp, :func:`parametrised_beside`) on the pose's connectivity as
    RDKit perceives it — never by their position in the file — and held to the molecule's
    stereo either way. A pose that names every atom of the molecule, each hydrogen bonded
    as the molecule's, keeps its own hydrogens; otherwise RDKit places the molecule's
    hydrogens on the pose's heavy atoms (``Chem.AddHs`` with coordinates). Returns the
    number of hydrogens placed. Refused (``Refused``) as ``LIGAND_ATOMS_NOT_THE_STATES``
    when the pose's atoms are not the molecule's, ``LIGAND_MAPPING_AMBIGUOUS`` when its
    graph leaves open which atom carries which hydrogens, ``LIGAND_STEREO_DIFFERS`` for
    another stereoisomer; ``GroNotWritten`` when the reference coordinates cannot be
    rewritten."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    beside = parametrised_beside(itp)
    if beside is None:
        raise _not_the_molecule(f"no parametrisation left its coordinates and bonded molecule "
                                f"beside {itp.name} to lay the pose on")
    reference, bonded = beside
    given = coordinates.read(reference)
    if isinstance(given, GroUnread):
        raise _not_the_molecule(f"{reference.name}: {given.reason}")
    names = [str(n).upper() for n in given.names]
    try:
        drawn = read_bonded(bonded)
    except (OSError, ValueError) as exc:
        raise _not_the_molecule(f"the bonded molecule beside {itp.name} is not read: "
                                f"{exc}") from exc
    index = {atom_name(a).upper(): a.GetIdx() for a in drawn.GetAtoms()}
    if len(index) != len(names) or set(index) != set(names):
        raise _not_the_molecule(f"{bonded.name} does not name the atoms of {reference.name}")
    mol = Chem.RenumberAtoms(drawn, [index[n] for n in names])  # the .itp's atom order
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]

    # the pose's atoms: name, element where the file states one, position in Å
    if pose.suffix.lower() == ".gro":
        read = coordinates.read(pose)
        if isinstance(read, GroUnread):
            raise _not_the_molecule(f"{pose.name}: {read.reason}")
        atoms = [(str(n).upper(), None, 10.0 * xyz)
                 for n, xyz in zip(read.names, read.positions_nm, strict=True)]
    else:
        records, _, _ = _complete_pdb(pose.read_text(errors="replace"), str(pose))
        atoms = [(a.name.strip().upper(), a.element.upper(), np.array([a.x, a.y, a.z]))
                 for a in records]
    where = {name: xyz for name, _, xyz in atoms}
    positions = np.zeros((len(names), 3))
    own = {names[i] for i in heavy}
    light = set(names) - own
    heavy_rows = [i for i, (n, el, _) in enumerate(atoms, 1)
                  if (el not in ("H", "D") if el is not None else n not in light)]
    found = [atoms[i - 1] for i in heavy_rows]
    state = _heavy_atoms(mol)
    for k, atom in enumerate(state.GetAtoms()):
        atom.SetIntProp("_itp_heavy", k)

    def bonds_of(m) -> set[frozenset[int]]:
        return {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in m.GetBonds()}

    # names are trusted only where the atoms they put side by side are the molecule's bonds:
    # the same names on other atoms of it are another correspondence, not this one
    named_as_parametrised = (
        len(found) == len(own) and {n for n, _, _ in found} == own
        and bonds_of(perceived([(names[i], mol.GetAtomWithIdx(i).GetAtomicNum(),
                                 where[names[i]]) for i in heavy], pose.name)) == bonds_of(state))
    if named_as_parametrised:
        laid = Chem.RWMol(state)
        conformer = Chem.Conformer(laid.GetNumAtoms())
        for k, i in enumerate(heavy):
            conformer.SetAtomPosition(k, Point3D(*where[names[i]]))
        laid.RemoveAllConformers()
        laid.AddConformer(conformer, assignId=True)
        laid = laid.GetMol()
        _same_stereo(state, laid)
    elif any(el is None for _, el, _ in found):
        raise _not_the_molecule(
            f"{pose.name} does not name the heavy atoms of {itp.name} where they are "
            "bonded as its molecule's, and a .gro states no elements to match them by "
            "the molecule's graph: give the pose as a .pdb")
    else:
        pose_graph = perceived([(n, ATOMIC_NUMBER.get(el, 0), xyz)
                                for n, el, xyz in found], pose.name)
        assignments = None
        if rows is not None:
            # The writer uses perceived connectivity. Only a complete, stated
            # graph can witness the correspondence when names did not match.
            deposited, _, bonds = _deposit(pose)
            if (all(a.element_stated for a in deposited)
                    and len({a.serial for a in deposited}) == len(found)
                    and {frozenset(b) for b in bonds} == bonds_of(pose_graph)
                    and len(bonds) == state.GetNumBonds()):
                assignments = []
        laid = _place(state, pose_graph, "LIG", assignments=assignments)
    # the pose's own hydrogens are kept only where every atom it names, hydrogens included,
    # is bonded as the molecule's: a hydrogen named as another atom's is not that atom's
    if (named_as_parametrised and len(where) == len(atoms) == len(names)
            and set(where) == set(names)
            and bonds_of(perceived([(n, mol.GetAtomWithIdx(i).GetAtomicNum(), where[n])
                                    for i, n in enumerate(names)], pose.name)) == bonds_of(mol)):
        positions[:] = [where[n] for n in names]
        placed = 0
    else:
        at = {a.GetIntProp("_itp_heavy"): a.GetIdx() for a in laid.GetAtoms()}
        whole = Chem.AddHs(laid, addCoords=True)
        xyz = whole.GetConformer().GetPositions()
        added: dict[int, list[int]] = {}
        for atom in list(whole.GetAtoms())[laid.GetNumAtoms():]:
            added.setdefault(atom.GetNeighbors()[0].GetIdx(), []).append(atom.GetIdx())
        for k, i in enumerate(heavy):
            positions[i] = xyz[at[k]]
            carried = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()
                             if n.GetAtomicNum() == 1)
            new = added.get(at[k], [])
            if len(new) != len(carried):
                raise _not_the_molecule(
                    f"{names[i]} carries {len(carried)} hydrogens in {itp.name} and "
                    f"{len(new)} as its valence places them on the pose")
            for h, j in zip(carried, new, strict=True):
                positions[h] = xyz[j]
        placed = len(names) - len(heavy)
    shifts = positions / 10.0 - given.positions_nm
    coordinates.displaced(reference, {i + 1: tuple(shift) for i, shift in enumerate(shifts)},
                          out)
    if rows is not None:
        rows.names = list(given.names)
        rows.count = len(atoms)
        by_name = {n: i for i, (n, _, _) in enumerate(atoms, 1)}
        rows.copied = [by_name.get(n) if not placed or n in own else None for n in names]
        if not named_as_parametrised:
            # _place returns its atoms in the pose's heavy-atom order.
            for k, i in enumerate(heavy):
                rows.copied[i] = heavy_rows[at[k]]
                possible = sorted({heavy_rows[m[k]] for m in assignments or ()})
                if len(possible) != 1:
                    rows.alternatives[i + 1] = possible
    return placed


def record_charge_pace(ctx: ToolContext, n_atoms: int, seconds: float, run: Path) -> None:
    """How long a charge calculation of so many atoms took here, kept as the machine's pace:
    the next molecule's is priced from it. A study whose runs are simulated keeps none."""
    from myrmidon.execution.pace import Pace, record_pace
    from myrmidon.execution.simulated import SimulatedBackend

    if n_atoms > 0 and seconds > 0 and not isinstance(ctx.backend, SimulatedBackend):
        record_pace(ctx.config.pace_file, Pace(
            engine="acpype", atoms=n_atoms, cores=1, s_per_step=round(seconds, 3),
            where=f"{ctx.workspace.root.name}/{ctx.workspace.relpath(run)}"))


def charge_walltime(ctx: ToolContext, params) -> tuple[int, str]:
    """(minutes, why) a molecule's charge calculation is booked for: the pace measured here
    on the nearest size, scaled by the cube of the atom count (an AM1 calculation's cost
    grows about so), else the machine config's plausible pace; Gasteiger charges take a
    minute. The atoms are the dictionary's when its entry is beside the structure, else
    twice the deposited heavy atoms."""
    import math

    from myrmidon.execution.pace import MARGIN, read_paces

    if params.charge_method != "bcc":
        return 1, "Gasteiger charges take no quantum calculation"
    source = ctx.workspace.resolve(params.structure)
    entry_reading = dictionary_entry(source)
    entry = entry_reading.value
    if entry.get("atoms"):
        n = len(entry["atoms"])
    else:
        atoms = _complete_pdb(source.read_text(errors="replace"), str(source))[0] \
            if source.suffix.lower() == ".pdb" and source.is_file() else []
        n = 2 * sum(a.element not in ("H", "D") for a in atoms)
    n = max(n, 1)
    paces = [p for p in read_paces(ctx.config.pace_file)
             if p.engine == "acpype" and p.s_per_step]
    if paces:
        ref = min(paces, key=lambda p: abs(p.atoms - n))
        seconds = ref.s_per_step * (n / ref.atoms) ** 3
        why = f"{ref.s_per_step:g} s measured here for {ref.atoms} atoms, scaled to {n}"
    else:
        seconds = ctx.config.compute.plausible_charge_s * (n / 50) ** 3
        why = (f"unmeasured here: {ctx.config.compute.plausible_charge_s:g} s for 50 atoms "
               f"(compute.plausible_charge_s), scaled to {n}")
    if entry_reading.unread:
        why += "; " + "; ".join(f.message for f in entry_reading.findings(
            str(sidecar_path(source.parent, source.name))))
    return math.ceil(seconds * MARGIN / 60) + 1, why


def _ranges(numbers: list[int]) -> str:
    """1-5, 9 for [1, 2, 3, 4, 5, 9]."""
    runs: list[list[int]] = []
    for n in sorted(numbers):
        if runs and runs[-1][1] == n - 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in runs)
