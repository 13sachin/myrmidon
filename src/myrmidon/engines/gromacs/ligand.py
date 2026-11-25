"""Ligand parameters from acpype: GAFF or GAFF2 atom types and AM1-BCC or Gasteiger
charges, as a GROMACS molecule with its heavy atoms' position restraints.

The force-field family, the state and the net charge are the researcher's. The molecule
handed to acpype is one RDKit molecule built from the source of its state (the dictionary's
drawing, a compound record, a SMILES, Dimorphite-DL at a pH, or a bonded file), laid on the
deposited atoms and written as a bonded .mol2 (``engines.structure.protonation``): acpype
never guesses a bond. The written topology is held to that molecule (one piece, its elements,
heavy bonds and hydrogens), its charges must sum to the net charge stated, and its heavy-atom
restraints are checked against its atoms, their force constant set when another is asked
(acpype has no flag for it)."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import PreparedForm
from myrmidon.core.lineage import choice_met
from myrmidon.core.observation import Observation, failed, refused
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
from myrmidon.engines.structure.gro import GroUnread, header
from myrmidon.engines.structure.prepare import parse_pdb_atoms
from myrmidon.engines.structure.protonation import (
    ATOMIC_NUMBER,
    _complete_pdb,
    _session_env,
    _stated_elements,
    atoms_differ,
    hydrogen_count,
    mapped_smiles,
    ph_states,
    read_bonded,
    state_mol,
    with_hydrogens,
    with_names,
    write_bonded,
)
from myrmidon.errors import EngineNotFoundError
from myrmidon.execution.placement import place
from myrmidon.text import tail

CHARGE_METHODS = {"bcc": "AM1-BCC (sqm)", "gas": "Gasteiger"}

_CHARGE_RETRY = ("Set charge_keywords to adjust sqm convergence or optimisation controls; "
                 "check multiplicity against the intended electronic state")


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


def heavy_atoms(itp_text: str) -> Reading[list[int]]:
    """Heavy atom numbers from explicit masses, or GAFF types where mass is absent."""
    read = Reading([])
    for _, section, f in itp_rows(itp_text):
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
        if not light:
            read.value.append(number)
    return read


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


def _selection_record(source: Path, key: str) -> Reading[dict]:
    """One selection metadata section, with unread data separate from absent metadata."""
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
        found = data.get(key)
        found = {} if found is None else found
        if not isinstance(found, dict):
            raise ValueError(f"{key} must be an object")
        read.value = found
    except (OSError, ValueError) as exc:
        read.skip(key, text.splitlines()[0] if text else str(path), str(exc))
    return read


def dictionary_entry(source: Path) -> Reading[dict]:
    """The residue code's dictionary entry its selection wrote beside a ligand (formula,
    reference charge, atoms and bonds); empty when none was written."""
    return _selection_record(source, "ccd")


def stated_choice(ctx: ToolContext, source: Path):
    """The statement of the possible states of a ligand file, as the study's ledger holds it
    about that file at its present bytes; None when no selection stated one."""
    met = choice_met(ctx.workspace, "ligand_state", str(source))
    return met[0] if met else None


def form_taken_finding(ctx: ToolContext, source: Path, params) -> Finding:
    """The state a parametrisation takes beside each computed state it does not take, by
    their labels, as the statement about the file names them, with where the state taken
    came from (``provenance``) and, where a protocol settled it, the protocol, its version,
    the pH and the graph it started from. A fact: it names no state as preferred. ``taken``
    is the key of the candidate taken, None for a state that is not among those computed or
    a file no selection stated."""
    choice = stated_choice(ctx, source)
    taken = choice.candidate(params.state) if choice else None
    others = [c for c in (choice.candidates if choice else ()) if c is not taken]
    if choice is None:
        said = "no selection computed the possible states of this file"
    elif taken is None:
        said = ("a state that is not among those computed for it: "
                + "; ".join(c.label for c in others))
    elif not others:
        said = f"{taken.label}, the one state computed for it"
    else:
        said = f"{taken.label}; not taken: " + "; ".join(c.label for c in others)
    details = {"taken": taken.key if taken else None, "not_taken": [c.key for c in others]}
    if taken is not None:
        details["provenance"] = list(taken.provenance)
        said += f" (from: {', '.join(p.replace('_', ' ') for p in taken.provenance)})"
    if taken is not None and getattr(params, "by", None) == "protocol":
        from importlib.metadata import version

        # the harness writes the protocol's settlement onto the call: its own way, at its pH
        details |= {"protocol": params.protocol, "version": version("dimorphite_dl"),
                    "ph": params.ph, "started_from": taken.started_from}
        said += (f"; settled by Dimorphite-DL {details['version']} at pH "
                 f"{details['ph']:g}, started from the "
                 f"{taken.started_from.replace('_', ' ')}")
    return Finding(id="LIGAND_FORM_TAKEN", message=f"taken: {said}", details=details)


def dictionary_findings(source: Path, params) -> list[Finding]:
    """What stops the dictionary's hydrogens being given to a ligand: no entry with its
    atoms beside it, a net charge other than the entry's reference charge (the form asked
    for is the entry's), or heavy atoms the deposit and the entry do not share by name."""
    if params.hydrogens != "from_dictionary":
        return []
    reading = dictionary_entry(source)
    entry = reading.value
    if not entry.get("atoms") or entry.get("reference_charge") is None:
        return [*reading.findings(str(sidecar_path(source.parent, source.name))), Precondition(
            id="LIGAND_DICTIONARY_ABSENT",
            message=f"{params.structure} has no dictionary entry with its atoms beside it",
            suggestion="take another of the states computed for it (state); or give the "
            "state's source without state ('from_record', 'from_smiles' with its SMILES, or "
            "'add_at_ph') and its net_charge, with by and said", needs=["state", "hydrogens"])]
    reference = int(entry["reference_charge"])
    if params.net_charge != reference:
        return [Precondition(
            id="LIGAND_CHARGE_NOT_THE_DICTIONARYS",
            message=f"from_dictionary gives the dictionary's reference form, at net charge "
            f"{reference}; net charge {params.net_charge} is another form",
            suggestion=f"set net_charge to {reference} for the reference form, or hydrogens "
            "'from_record', 'from_smiles' or 'add_at_ph' with the charge of the state meant",
            needs=["net_charge", "hydrogens"])]
    atoms, _, _ = _complete_pdb(source.read_text(errors="replace"), str(source))
    extra, missing = atoms_differ(atoms, entry)
    if extra or missing:
        return [Precondition(
            id="LIGAND_ATOMS_DIFFER_FROM_CCD",
            message=f"the deposit's heavy atoms {', '.join(extra) or 'none'} are not the "
            f"dictionary's, and its {', '.join(missing) or 'none'} are not deposited",
            suggestion="give the state as a SMILES of the deposited molecule (hydrogens "
            "'from_smiles'); a bonded file of it ('present') is one the researcher supplies, "
            "not one to build", needs=["structure", "hydrogens"])]
    return []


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
            means="the molecule's bonds were lost before acpype typed it: the detached atoms "
            "would drift through the box as molecules of their own",
            suggestion="give the molecule its bonds: a bonded .mol2 with hydrogens "
            "('present'), or another way of placing them", needs=["structure", "hydrogens"],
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
            needs=["structure", "hydrogens"], details={"missing": lost, "added": added}))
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
                needs=["structure", "hydrogens"], details={"atoms": differ}))
    return found


def formula_finding(source: Path, mol, net_charge: int) -> Finding | None:
    """The molecule about to be parametrised beside its residue code's dictionary drawing,
    when its selection wrote one beside it: the state's own formula at its net charge and
    the dictionary's at its reference charge, two facts. A difference is a fact for the
    researcher, not a refusal: which state the molecule takes in this system the dictionary
    does not establish. None when they agree or there is nothing to compare with."""
    from myrmidon.knowledge.databases import formula_counts, hill_formula

    reading = dictionary_entry(source)
    if reading.unread:
        return reading.findings(str(sidecar_path(source.parent, source.name)))[0]
    ccd = reading.value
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


def _states_said(ctx: ToolContext, source: Path) -> list[str]:
    """The states computed for a ligand file, by label, as one clause; none without them."""
    choice = stated_choice(ctx, source)
    if choice is None:
        return []
    return ["the states computed for it: " + "; ".join(c.label for c in choice.candidates)]


def ligand_findings(ctx: ToolContext, params) -> list:
    """What stops a ligand's parametrisation before anything runs: no structure, an
    unreadable one, an element GAFF has no type for, a dictionary form the dictionary does
    not give."""
    structure, missing = require_input(ctx, "structure", params.structure)
    if missing:
        return [missing]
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
            suggestion="bring the component's parameters built outside (its structure, .itp "
            "and restraints) as one of system_build's ligands",
            needs=["structure"])]
    found = dictionary_findings(structure, params)
    unchecked = ["elements_supported"] if _stated_elements(structure) is None else []
    if unchecked:
        found.append(Finding(
            id="LIGAND_CHECKS_NOT_RUN",
            message=f"{params.structure}: could not run {', '.join(unchecked)}; these checks "
                    "require readable PDB atoms with stated elements",
            suggestion="supply a PDB with explicit elements to run these checks",
            details={"file": params.structure, "checks": unchecked}))
    if params.hydrogens != "from_dictionary":
        found += dictionary_entry(structure).findings(
            str(sidecar_path(structure.parent, structure.name)))
    found.append(form_taken_finding(ctx, structure, params))
    placement = place(params.resources(), ctx.config.session)
    if not any(f.severity == "block" for f in found) and not placement.in_session:
        minutes, why = charge_walltime(ctx, params)
        booked = params.resources().walltime_min
        found.append(Finding(
            id="LIGAND_CHARGES_BOOKED",
            message=f"the charge calculation is booked as a job of {booked} min "
            f"({placement.reason}); estimated {minutes} min: {why}",
            suggestion="charge_method='gas' runs in the session and costs nothing; on a "
            "machine that bills nodes whole, the job's node is billed whole"))
    return found


def _underspecified(message: str, **details) -> Refused:
    return Refused([Precondition(
        id="LIGAND_STATE_UNDERSPECIFIED", message=message,
        suggestion="name one of the states computed for it (state), or give the state as a "
        "SMILES of this molecule (hydrogens 'from_smiles'); a bonded file ('present' with its "
        "hydrogens, 'add_by_valence' filled as drawn) is one the researcher supplies, not one "
        "to build",
        needs=["state", "hydrogens", "smiles", "structure"], details=details)])


def state_of(params, given: Path, source: Path, entry: dict):
    """The molecule a parametrisation hands acpype: every atom named, its hydrogens as atoms,
    at its coordinates, built from the source of its state (``params.hydrogens``): the
    dictionary's drawing, the compound record beside the structure, the researcher's SMILES
    or Dimorphite-DL's one state at ``params.ph``, each laid on the deposited heavy atoms; or
    a bonded .sdf/.mol2 as given ('present') or filled as drawn ('add_by_valence'). Refused
    (``Refused``) when the source states no state, the pH gives several, or the state's
    charge is not ``params.net_charge``. No step changes a charge, a hydrogen or a bond
    order of the graph it was given."""
    from rdkit import Chem

    from myrmidon.knowledge.databases import ccd_rdkit_mol

    mode = params.hydrogens
    if mode in ("present", "add_by_valence"):
        if given.suffix.lower() == ".pdb":
            raise _underspecified(f"'{mode}' on a .pdb: the file states no bond orders or "
                                  "charges, so the molecule's state is not in it")
        try:
            drawn = read_bonded(given)
        except ValueError as exc:
            raise Refused([Precondition(id="LIGAND_STRUCTURE_UNREAD", message=str(exc),
                                        needs=["structure"])]) from exc
        if mode == "present" and not any(a.GetAtomicNum() == 1 for a in drawn.GetAtoms()):
            raise Refused([Precondition(
                id="LIGAND_HYDROGENS_ABSENT",
                message=f"{params.structure} carries no hydrogens, and charges computed for "
                "it would be a radical's", suggestion="'add_by_valence' fills them as drawn",
                needs=["hydrogens"])])
        mol = with_names(drawn if mode == "present" else with_hydrogens(drawn),
                         params.name or "LIG")
    elif mode == "from_dictionary":
        graph = ccd_rdkit_mol(entry)
        if graph.value is None:
            raise _underspecified("the dictionary's molecule cannot be read: "
                                  + "; ".join(u.reason for u in graph.unread))
        mol = with_hydrogens(state_mol(graph.value, given, entry))
    elif mode in ("from_record", "from_smiles"):
        smiles = (params.smiles if mode == "from_smiles" else
                  _selection_record(source, "compound_record").value.get("smiles"))
        graph = Chem.MolFromSmiles(smiles) if smiles else None
        if graph is None:
            raise _underspecified("no compound record beside the structure" if not smiles
                                  else f"RDKit cannot read the SMILES {smiles}")
        mol = with_hydrogens(state_mol(graph, given, entry))
    else:
        mol = with_hydrogens(_one_ph_state(given, source, entry, params.ph))
    if Chem.GetFormalCharge(mol) != params.net_charge:
        raise Refused([Precondition(
            id="LIGAND_CHARGE_NOT_THE_STATES",
            message=f"the state '{mode}' gives is at net charge "
            f"{Chem.GetFormalCharge(mol)}, not {params.net_charge}",
            suggestion=f"set net_charge to {Chem.GetFormalCharge(mol)} for this state, or "
            "give the state meant", needs=["net_charge", "hydrogens", "smiles"],
            details={"charge": Chem.GetFormalCharge(mol)})])
    return mol


def _one_ph_state(given: Path, source: Path, entry: dict, ph: float):
    """Dimorphite-DL's state at ``ph``, started from the compound record's graph laid on the
    deposit where it lays there, else from the dictionary's; refused when it gives none or
    several (``LIGAND_PH_STATES_SEVERAL``, each with its SMILES for 'from_smiles')."""
    from rdkit import Chem

    from myrmidon.knowledge.databases import ccd_rdkit_mol

    starts = [Chem.MolFromSmiles(s) for s in
              [_selection_record(source, "compound_record").value.get("smiles")] if s]
    if (drawn := ccd_rdkit_mol(entry).value) is not None:
        starts.append(drawn)
    start = None
    for graph in starts:
        try:
            start = state_mol(graph, given, entry)
            break
        except Refused:
            # No data lost: the next graph is tried, and none laid is refused below
            continue
    if start is None:
        raise _underspecified("no state of the molecule lies on the deposit for Dimorphite-DL "
                              "to start from")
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
        suggestion="name the one meant: hydrogens 'from_smiles' with its SMILES",
        needs=["hydrogens", "smiles"], details={"smiles": smiles})])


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
    entry = entry_reading.value
    try:
        mol = state_of(params, given, source, entry)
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
    added = h - (hydrogen_count(given) or 0) if params.hydrogens != "present" else 0

    differs = [f for f in [formula_finding(source, mol, params.net_charge)] if f]
    electrons = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - params.net_charge
    unpaired = params.multiplicity - 1
    if params.charge_method == "bcc" and (electrons < unpaired or (electrons - unpaired) % 2):
        choice = stated_choice(ctx, source)
        return refused(
            [Precondition(
                id="LIGAND_ODD_ELECTRONS" if params.multiplicity == 1 else "LIGAND_SPIN_ELECTRONS",
                message=f"{h} hydrogens and net charge {params.net_charge} leave "
                f"{electrons} electrons, incompatible with multiplicity {params.multiplicity}",
                means="electron count and multiplicity must permit nonnegative integer "
                "populations of both spin states"
                + "".join(f"; {said}" for said in _states_said(ctx, source)),
                suggestion="state the net charge of the protonation the hydrogens give, or "
                "another protonation and its multiplicity",
                needs=["net_charge", "hydrogens", "multiplicity"],
                details={"hydrogens": h, "states": [
                    c.key for c in (choice.candidates if choice else ())]}), *differs],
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
             "hydrogens": params.hydrogens, "ph": params.ph, "smiles": params.smiles,
             "hydrogens_added": added,
             "differs": [f.model_dump() for f in differs],
             "basis": params.basis.model_dump() if params.basis else None}
    resources = params.resources()
    placement = place(resources, envelope)
    if not placement.in_session:
        return _booked(run, argv, resources, facts, placement.reason,
                       {"PATH": env["PATH"], "OMP_NUM_THREADS": "1"})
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
            suggestion="verify the charge method from the sqm input/output before using "
                       "the parameters",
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
            suggestion="the parametrisation's own files disagree: bring the molecule's "
            "parameters built outside as one of system_build's ligands, or another "
            "structure of it", needs=["structure"]))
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
            suggestion="the parametrisation's own files disagree: bring the molecule's "
            "parameters built outside as one of system_build's ligands, or another "
            "structure of it", needs=["structure"]))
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
    hydro = {"present": "hydrogens as given",
             "add_by_valence": f"{added} hydrogens filling the drawn valences",
             "add_at_ph": f"{added} hydrogens of Dimorphite-DL's state at pH {ph:g}"
             if ph is not None else "",
             "from_dictionary": f"{added} hydrogens of the dictionary's drawing",
             "from_record": f"{added} hydrogens of the compound as PubChem registers it",
             "from_smiles": f"{added} hydrogens of the SMILES given"}[facts["hydrogens"]]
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
                            net_charge=facts["net_charge"], mode=facts["hydrogens"],
                            ph=facts.get("ph"), basis=basis),
        **base,
    )


def record_charge_pace(ctx: ToolContext, n_atoms: int, seconds: float, run: Path) -> None:
    """How long a charge calculation of so many atoms took here, kept as the machine's pace:
    the next molecule's is priced from it."""
    from myrmidon.execution.pace import Pace, record_pace

    if n_atoms > 0 and seconds > 0:
        record_pace(ctx.config.studies_root, Pace(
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
        heavy = sum(a.element not in ("H", "D") for a in atoms)
        n = len(atoms) if params.hydrogens == "present" else 2 * heavy
    n = max(n, 1)
    paces = [p for p in read_paces(ctx.config.studies_root)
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
