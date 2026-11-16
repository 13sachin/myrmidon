"""Ligand parameters from acpype: GAFF or GAFF2 atom types and AM1-BCC or Gasteiger
charges, as a GROMACS molecule with its heavy atoms' position restraints.

The force-field family, the protonation and the net charge are the researcher's. A
deposited ligand carries no hydrogens, and AM1-BCC charges computed for a molecule without
them describe a radical: hydrogens are added by Open Babel only when asked, and a ligand
said to carry its hydrogens that has none is refused before sqm runs. The charges are read
back from the written topology and must sum to the net charge stated. acpype writes the
restraints of the molecule's heavy atoms, numbered within it; they are checked against the
molecule's atoms, and their force constant set when another is asked (acpype has no flag
for it)."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import PreparedForm
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.gromacs.itp import itp_rows, parse_itp_atoms
from myrmidon.engines.inputs import require_input, resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.engines.structure import parse_pdb_atoms, pdb_atom_line
from myrmidon.errors import EngineNotFoundError
from myrmidon.execution.placement import place
from myrmidon.knowledge.elements import ATOMIC_NUMBERS
from myrmidon.knowledge.structures import form_said
from myrmidon.text import tail

CHARGE_METHODS = {"bcc": "AM1-BCC (sqm)", "gas": "Gasteiger"}
_CHARGE_RETRY = ("Set charge_keywords to adjust sqm convergence or optimisation controls; "
                 "check multiplicity against the intended electronic state")


def _charge_label(method: str, keywords: str | None) -> str:
    return ("BCC (sqm; custom method unverified)" if method == "bcc" and keywords
            else CHARGE_METHODS[method])

#: what acpype writes when a run fails without a non-zero exit
_ACPYPE_ERROR = re.compile(r"^\s*(?:ERROR|Error)\b.*$", re.MULTILINE)
#: Open Babel's error: a header naming the routine, then the error's own line
_OBABEL_ERROR = re.compile(r"\*\*\* Open Babel Error.*\n\s*(.+)")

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


def residue_name(path: Path) -> str | None:
    if path.suffix.lower() == ".mol2":
        rows = path.read_text(errors="replace").split("@<TRIPOS>ATOM", 1)
        fields = rows[1].split("@<TRIPOS>", 1)[0].split() if len(rows) > 1 else []
        return fields[7] if len(fields) > 7 else None
    atoms, _, _ = _complete_pdb(path.read_text(errors="replace"), str(path))
    return atoms[0].resname if atoms else None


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


def dictionary_electrons(counts: dict[str, int], reference_charge: int) -> int | None:
    """The electrons a dictionary formula counts at its reference charge; None when an
    element of it is outside ATOMIC_NUMBER."""
    if any(el not in ATOMIC_NUMBER for el in counts):
        return None
    return sum(ATOMIC_NUMBER[el] * n for el, n in counts.items()) - reference_charge


def closed_shell(h: int, z: int, net_charge: int) -> str:
    """Which net charges leave a molecule of nuclear charge ``z`` closed-shell, as said of
    the stated one."""
    if (z - net_charge) % 2 == 0:
        return f"with these {h} hydrogens net charge {net_charge} is a closed shell"
    return (f"with these {h} hydrogens net charge {net_charge} leaves an odd number of "
            f"electrons; a closed shell has net charge {net_charge - 1} or {net_charge + 1}")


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
        found = data.get(key, {})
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


def selection_state(source: Path) -> Reading[dict]:
    """The facts of a ligand's state its selection wrote beside it (``state``: as deposited,
    the dictionary's reference form, every valence filled, how they differ); empty when none
    was written."""
    return _selection_record(source, "state")


def _forms(state: dict) -> tuple[list[dict], float | None]:
    """The distinct candidate forms a selection computed (each its hydrogens, charge and the
    modes giving it) and the reference pH of its pH-model form; compared again from the
    forms themselves when the record states no comparison of them."""
    from myrmidon.knowledge.structures import compare_forms

    ph = (state.get("at_ph") or {}).get("ph")
    difference = state.get("difference") or {}
    if "forms" in difference:
        return difference["forms"], ph
    if not state.get("deposited"):
        return [], ph
    return compare_forms(state.get("dictionary"), state.get("by_valence"),
                         state["deposited"]["heavy_atoms"], state.get("at_ph"))["forms"], ph


def basis_finding(source: Path, basis) -> Finding | None:
    """No basis stated for the form prepared where the selection's facts show more than one
    form of the molecule across the modes it computed (the dictionary's reference form,
    every valence filled, Open Babel's pH model at its reference pH): every form named, the
    call unchanged. None with a basis, or where the facts show one form or none."""
    if basis is not None:
        return None
    reading = selection_state(source)
    if reading.unread:
        return reading.findings(str(sidecar_path(source.parent, source.name)))[0]
    forms, ph = _forms(reading.value)
    if len(forms) < 2:
        return None
    return Finding(
        id="LIGAND_BASIS_NOT_STATED",
        message=f"no basis is stated for the form prepared, where the selection shows "
        f"{len(forms)}: " + "; ".join(form_said(f, ph) for f in forms),
        suggestion="state basis: why this form, and what it rests on; approval shows it",
        details={"forms": forms})


def form_taken_finding(source: Path, params) -> Finding:
    """The form a parametrisation takes (its hydrogens and net charge, and the modes of the
    selection's candidate forms that give it) beside each candidate form it does not take.
    A fact, with or without a basis: it names no form as preferred. ``matches``: True or
    False where the form's hydrogens are known before anything runs, None where they are
    not (a pH the selection did not compute, a structure whose hydrogens are not read, a
    filled form whose charge is not stated) or
    the selection's record cannot be read; then the form is said not compared."""
    reading = selection_state(source)
    state = reading.value
    forms, ph = _forms(state)
    hydrogens = {
        "present": hydrogen_count(source) if source.suffix.lower() == ".pdb" else None,
        "from_dictionary": (state.get("dictionary") or {}).get("hydrogens"),
        "add_by_valence": (state.get("by_valence") or {}).get("hydrogens")
        if (state.get("by_valence") or {}).get("charge") is not None else None,
        "add_at_ph": (state.get("at_ph") or {}).get("hydrogens")
        if params.ph is not None and params.ph == ph else None}[params.hydrogens]
    matched = next((f for f in forms if hydrogens is not None
                    and (f["hydrogens"], f["charge"]) == (hydrogens, params.net_charge)), None)
    taken = matched or {"hydrogens": hydrogens, "charge": params.net_charge, "modes": []}
    not_taken = [f for f in forms if f is not matched]
    matches = None if reading.unread or hydrogens is None or not forms else matched is not None
    listed = "; ".join(form_said(f, ph) for f in forms)
    if reading.unread:
        rest = ("not compared: the selection's record could not be read ("
                + reading.unread[0].reason + ")")
    elif not forms:
        rest = "no candidate forms were computed for this structure"
    elif hydrogens is None:
        rest = (f"not compared: the selection states no form of this mode at this pH "
                f"(its hydrogens or its charge); the candidate forms: {listed}")
    elif matched is None:
        rest = f"it matches no candidate form computed: {listed}"
    elif not not_taken:
        rest = "the only candidate form computed"
    else:
        rest = "not taken: " + "; ".join(form_said(f, ph) for f in not_taken)
    return Finding(
        id="LIGAND_FORM_TAKEN",
        message=f"taken: {form_said(taken, ph)} by hydrogens '{params.hydrogens}'"
        + (f" at pH {params.ph:g}" if params.ph is not None else "") + f"; {rest}",
        details={"taken": taken, "matches": matches, "not_taken": not_taken})


def atoms_differ(atoms, entry: dict) -> tuple[list[str], list[str]]:
    """(the deposit's heavy atoms the dictionary does not name, the dictionary's heavy atoms
    the deposit lacks), by atom name."""
    deposited = {a.name.strip() for a in atoms if a.element not in ("H", "D")}
    named = {a[0] for a in entry.get("atoms", []) if a[1] not in ("H", "D")}
    return sorted(deposited - named), sorted(named - deposited)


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
            suggestion="give one of structure_select's ligand files, or hydrogens "
            "'add_by_valence' or 'add_at_ph'", needs=["structure", "hydrogens"])]
    reference = int(entry["reference_charge"])
    if params.net_charge != reference:
        return [Precondition(
            id="LIGAND_CHARGE_NOT_THE_DICTIONARYS",
            message=f"from_dictionary gives the dictionary's reference form, at net charge "
            f"{reference}; net charge {params.net_charge} is another form",
            suggestion=f"set net_charge to {reference} for the reference form, or hydrogens "
            "'add_by_valence' or 'add_at_ph' with the charge of the form meant",
            needs=["net_charge", "hydrogens"])]
    atoms, _, _ = _complete_pdb(source.read_text(errors="replace"), str(source))
    extra, missing = atoms_differ(atoms, entry)
    if extra or missing:
        return [Precondition(
            id="LIGAND_ATOMS_DIFFER_FROM_CCD",
            message=f"the deposit's heavy atoms {', '.join(extra) or 'none'} are not the "
            f"dictionary's, and its {', '.join(missing) or 'none'} are not deposited",
            suggestion="complete or rename the molecule's atoms as the dictionary names them, "
            "or hydrogens 'add_by_valence' or 'add_at_ph'", needs=["structure", "hydrogens"])]
    return []


def _kabsch(moving, fixed):
    """(rotation, translation) taking the points ``moving`` onto ``fixed``, least squares."""
    import numpy as np

    mc, fc = moving.mean(axis=0), fixed.mean(axis=0)
    u, _, vt = np.linalg.svd((moving - mc).T @ (fixed - fc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, fc - rot @ mc


def with_dictionary_hydrogens(text: str, entry: dict, *, source: str = "PDB structure") -> str:
    """A deposited molecule's heavy atoms, unmoved, and the dictionary's hydrogens: each turned
    as the superposition of the entry's ideal coordinates of its parent atom and the parent's
    heavy neighbours (and theirs, until three points) onto the deposited ones turns them, at
    the dictionary's distance from its deposited parent."""
    import numpy as np

    atoms, _, _ = _complete_pdb(text, source)
    heavy = [a for a in atoms if a.element not in ("H", "D")]
    where = {a.name.strip(): np.array(a.xyz) for a in heavy}
    ideal = {a[0]: np.array(a[3:6], dtype=float) for a in entry["atoms"]}
    element = {a[0]: a[1] for a in entry["atoms"]}
    bonded: dict[str, set[str]] = {}
    for x, y, _ in entry["bonds"]:
        bonded.setdefault(x, set()).add(y)
        bonded.setdefault(y, set()).add(x)
    lines = [a.model_copy(update={"serial": i}).line for i, a in enumerate(heavy, start=1)]
    first = heavy[0]
    for name in (n for n in ideal if element[n] in ("H", "D")):
        parent = next(n for n in bonded.get(name, ()) if n in where)
        points = [parent, *sorted(n for n in bonded[parent] if n in where)]
        for n in list(points[1:]):
            if len(points) >= 3:
                break
            points += sorted(m for m in bonded[n] if m in where and m not in points)
        if len(points) < 3:
            points = sorted(where)
        rot, _ = _kabsch(np.array([ideal[n] for n in points]),
                         np.array([where[n] for n in points]))
        # turned as the neighbourhood is, and held to its parent at the dictionary's length
        xyz = tuple(float(v) for v in rot @ (ideal[name] - ideal[parent]) + where[parent])
        lines.append(pdb_atom_line(len(lines) + 1, name, first.resname, first.chain,
                                   first.resseq, first.icode, xyz, "H", record="HETATM"))
    return "\n".join([*lines, "END"]) + "\n"


def bonds_without_protonation(entry: dict) -> bool:
    """Whether the dictionary's bond orders hold whatever the protonation: the entry states
    every bond's order, its reference charge and every atom's charge, and its hydrogens when
    it has charged atoms (without them it cannot say which cation is protonated), its atoms'
    charges add up to that charge, and none of them sets the protonation
    (``knowledge.structures.protonation_charges``, which looks one bond away)."""
    from myrmidon.knowledge.structures import atom_charges_account, protonation_charges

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


def shifted_hydrogens(entry: dict, net_charge: int) -> int | None:
    """The hydrogens of the dictionary's molecule at ``net_charge``: its formula's, shifted by
    one per unit the charge differs from the reference charge. Only a reference charge that
    is all protonation (``knowledge.structures.reference_charge_is_protons``) differs from
    another by protons; for any other, and for an entry stating no formula or reference
    charge, None (the stated charge itself is the reference charge's form: its formula's)."""
    from myrmidon.knowledge.structures import formula_counts, reference_charge_is_protons

    counts = formula_counts(entry.get("formula") or "")
    if not counts or entry.get("reference_charge") is None:
        return None
    reference = int(entry["reference_charge"])
    if net_charge != reference and not reference_charge_is_protons(entry):
        return None
    return counts.get("H", 0) + net_charge - reference


def formula_finding(source: Path, structure: Path, net_charge: int) -> Finding | None:
    """The molecule about to be parametrised beside its residue code's dictionary form, when
    its selection wrote one beside it: two facts, the dictionary's formula and hydrogens at
    its reference charge and the structure's heavy atoms and hydrogens at the stated charge,
    and the hydrogens expected at the stated charge where the reference form's charge is
    protons (``shifted_hydrogens``). A difference is a fact for the researcher, not a
    refusal: which form the molecule takes in this system the difference does not
    establish. None when they agree or there is nothing to compare with."""
    from myrmidon.knowledge.structures import formula_counts

    reading = dictionary_entry(source)
    if reading.unread:
        return reading.findings(str(sidecar_path(source.parent, source.name)))[0]
    ccd = reading.value
    counts = formula_counts(ccd.get("formula") or "")
    if not counts or structure.suffix.lower() != ".pdb" or ccd.get("reference_charge") is None:
        return None
    atoms, _, _ = _complete_pdb(structure.read_text(errors="replace"), str(structure))
    h = sum(a.element in ("H", "D") for a in atoms)
    heavy = len(atoms) - h
    reference = int(ccd["reference_charge"])
    want_h = shifted_hydrogens(ccd, net_charge)
    want_heavy = sum(n for el, n in counts.items() if el not in ("H", "D"))
    if (h, heavy) == (want_h, want_heavy):
        return None
    said = []
    if heavy != want_heavy:
        said.append(f"the structure holds {heavy} heavy atoms and the dictionary's molecule "
                    f"{want_heavy}: atoms the deposit does not resolve, or another molecule")
    if want_h is None:
        said.append(f"the dictionary's reference charge {reference} is not all protonation "
                    "(or its atoms' charges are not stated), so the hydrogens of its form at "
                    f"net charge {net_charge} are not derived from it")
    entry = dictionary_electrons(counts, reference)
    if entry is not None and entry % 2:
        said.append(f"the dictionary's formula at its reference charge {reference} counts "
                    f"{entry} electrons, an odd number: it states no closed-shell form")
    z = nuclear_charge(structure)
    if z is not None:
        said.append(closed_shell(h, z, net_charge))
    forms, ph = _forms(selection_state(source).value)
    said += [f"the selection's form of these {h} hydrogens: {form_said(f, ph)}"
             for f in forms if f["hydrogens"] == h]
    source_url = (ccd.get("source") or {}).get("url")
    return Finding(
        id="LIGAND_FORMULA_DIFFERS_FROM_CCD",
        message=f"the structure: {heavy} heavy atoms and {h} hydrogens at net charge "
        f"{net_charge}; the dictionary's {ccd['formula']}: {want_heavy} heavy atoms and "
        f"{counts.get('H', 0)} hydrogens at its reference charge {reference}"
        + (f", {want_h} hydrogens at net charge {net_charge}"
           if want_h is not None and net_charge != reference else ""),
        means="; ".join(said) or None, sources=[source_url] if source_url else [],
        suggestion="hydrogens 'from_dictionary' gives the dictionary's reference form at its "
        "reference charge, when that form is the one meant; else state the charge and the "
        "hydrogens of the form meant")


def ligand_findings(ctx: ToolContext, params) -> list:
    """What stops a ligand's parametrisation before anything runs: no structure, a structure
    said to carry hydrogens that has none, an element GAFF has no type for."""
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
    if params.hydrogens == "present" and hydrogen_count(structure) == 0:
        return [Precondition(
            id="LIGAND_HYDROGENS_ABSENT",
            message=f"{params.structure} carries no hydrogens, and charges computed for it "
            "would be a radical's",
            suggestion="state the protonation: hydrogens 'add_by_valence', 'add_at_ph' or "
            "'from_dictionary', or give a structure that carries them",
            needs=["hydrogens"])]
    found = dictionary_findings(structure, params)
    unchecked = []
    if hydrogen_count(structure) is None:
        unchecked.append("hydrogens_present")
    if _stated_elements(structure) is None:
        unchecked.append("elements_supported")
    if nuclear_charge(structure) is None:
        unchecked.append("electron_parity")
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
    found.append(form_taken_finding(structure, params))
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
    it was given, the sum of the formal charges it wrote: ``written_charge``)."""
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
    written = None
    if proc.returncode == 0 and out.is_file():
        made = out.read_text(errors="replace")
        written = written_charge(made)
        if read != given:
            out.write_text(named_as_deposited(made, deposited, source=str(out),
                                              deposited_source=str(given)))
    return proc, argv, read, charge, written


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
            proc, _, read, charge, written = open_babel_hydrogens(
                ctx, path, entry, out, ph, _session_env(ctx, info),
                ctx.config.session.max_minutes * 60)
        except (OSError, process.TimeoutExpired) as exc:
            reading.skip(section, str(path), str(exc))
            return None
        if proc.returncode != 0 or not out.is_file():
            reading.skip(section, tail(proc.stderr, 3),
                         f"conversion produced no readable structure (exit {proc.returncode})")
            return None
        return {"hydrogens": hydrogen_count(out), "nuclear_charge": nuclear_charge(out),
                "given": charge, "written": written,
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
                                  "charge": at_ph["written"], "by": at_ph["by"]}
    return reading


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

    structure, added = given, None
    entry_reading = dictionary_entry(source)
    entry = entry_reading.value
    deposited = given.read_text(errors="replace")
    if params.hydrogens == "from_dictionary":
        structure = run / f"{name}_h.pdb"
        structure.write_text(with_dictionary_hydrogens(deposited, entry, source=str(given)))
        added = (hydrogen_count(structure) or 0) - (hydrogen_count(given) or 0)
    elif params.hydrogens != "present":
        structure = run / f"{name}_h{source.suffix.lower()}"
        proc, argv, _, _, _ = open_babel_hydrogens(ctx, given, entry, structure, params.ph,
                                                   env, timeout)
        if proc.returncode != 0 or not structure.is_file():
            said = _OBABEL_ERROR.search(proc.stderr + proc.stdout)
            return failed("OBABEL_HYDROGENS_FAILED",
                          said.group(1).strip() if said else f"exit {proc.returncode}",
                          summary=f"Open Babel could not add hydrogens to "
                          f"{params.structure} (exit {proc.returncode})", molecule=name,
                          command=argv, log_tail=tail(proc.stderr + proc.stdout),
                          findings=entry_reading.findings(
                              str(sidecar_path(source.parent, source.name))))
        before, after = hydrogen_count(given), hydrogen_count(structure)
        added = after - before if before is not None and after is not None else None

    differs = [f for f in [formula_finding(source, structure, params.net_charge)] if f]
    z = nuclear_charge(structure)
    electrons = z - params.net_charge if z is not None else None
    unpaired = params.multiplicity - 1
    if params.charge_method == "bcc" and electrons is not None and (
            electrons < unpaired or (electrons - unpaired) % 2):
        h = hydrogen_count(structure)
        forms, ph = _forms(selection_state(source).value)
        mine = [f for f in forms if f["hydrogens"] == h]
        stated = [f for f in forms if f["charge"] == params.net_charge and f not in mine]
        return refused(
            [Precondition(
                id="LIGAND_ODD_ELECTRONS" if params.multiplicity == 1 else "LIGAND_SPIN_ELECTRONS",
                message=f"{h} hydrogens and net charge {params.net_charge} leave "
                f"{electrons} electrons, incompatible with multiplicity {params.multiplicity}",
                means="electron count and multiplicity must permit nonnegative integer "
                "populations of both spin states"
                + "".join(f"; the selection's form of these {h} hydrogens: {form_said(f, ph)}"
                          for f in mine)
                + "".join(f"; net charge {params.net_charge} is the form of "
                          f"{form_said(f, ph)}" for f in stated),
                suggestion="state the net charge of the protonation the hydrogens give, or "
                "another protonation and its multiplicity",
                needs=["net_charge", "hydrogens", "multiplicity"],
                details={"hydrogens": h, "forms_of_these_hydrogens": mine,
                         "forms_at_this_charge": stated}), *differs],
            molecule=name, hydrogens=h, hydrogens_added=added,
            electrons=z - params.net_charge,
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
             "hydrogens": params.hydrogens, "ph": params.ph, "hydrogens_added": added,
             "differs": [f.model_dump() for f in differs],
             "basis": params.basis.model_dump() if params.basis else None,
             "advisory": [f.model_dump() for f in [basis_finding(source, params.basis)] if f]}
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
    atoms; the files the study builds on, at the top of the ligand's directory."""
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
    n_gro = int(gro.read_text().splitlines()[1].strip())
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
    from myrmidon.knowledge.stage import spin_multiplicity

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
            message=f"{gro.name} holds {n_gro} atoms and {itp.name} defines {len(atoms)}"))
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
            "molecule's heavy atoms numbered within it"))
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
             "add_by_valence": f"{added} hydrogens added by valence with Open Babel",
             "add_at_ph": f"{added} hydrogens added for pH {ph:g} with Open Babel"
             if ph is not None else "",
             "from_dictionary": f"{added} hydrogens of the dictionary's reference form"
             }[facts["hydrogens"]]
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
        findings=[*differs, *(Finding.read(f) for f in facts.get("advisory", []))],
        result=PreparedForm(molecule=name, hydrogens=len(atoms) - len(heavy),
                            net_charge=facts["net_charge"], mode=facts["hydrogens"],
                            ph=facts.get("ph"), basis=basis),
        **base,
    )


def record_charge_pace(ctx: ToolContext, n_atoms: int, seconds: float, run: Path) -> None:
    """How long a charge calculation of so many atoms took here, kept as the machine's pace:
    the next molecule's is priced from it."""
    from myrmidon.execution.pace import record_pace
    from myrmidon.knowledge.stage import Pace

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

    from myrmidon.execution.pace import read_paces
    from myrmidon.knowledge.stage import MARGIN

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
