"""The outside databases a value is grounded in.

RCSB PDB text search and the chemical component dictionary (fetch_pdb lives in
engines/structure/tools_structure.py; this finds entries, and says what a deposited ligand's
code is).

PubChem lookup: ground molecular facts (formula, charge, SMILES) in a
citable database instead of the model's memory.

Literature search: arXiv + Crossref, returning citable records.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel, Field

from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import (
    CHOICE_KINDS,
    Candidate,
    ChoiceKind,
    ModelingChoice,
    Precondition,
    declare_choice_kind,
)
from myrmidon.engines.reading import Reading

if TYPE_CHECKING:
    from rdkit import Chem

_RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"

_RCSB_CHEMCOMP = "https://data.rcsb.org/rest/v1/core/chemcomp/{code}"

_RCSB_CHEMCOMP_CIF = "https://files.rcsb.org/ligands/view/{code}.cif"

#: a dictionary bond's order as its CIF states it; an aromatic bond is SDF's 4
BOND_ORDERS = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 4}


class PdbHit(BaseModel):
    pdb_id: str
    score: float | None = None


class PdbSearchParams(BaseModel):
    query: str = Field(description="free-text query, e.g. 'a miniprotein'")
    max_results: int = Field(default=10, ge=1, le=50)


def search_pdb(ctx: ToolContext, params: PdbSearchParams) -> Observation:
    payload = {
        "query": {
            "type": "terminal",
            "service": "full_text",
            "parameters": {"value": params.query},
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": params.max_results}},
    }
    try:
        resp = httpx.post(_RCSB_SEARCH, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as exc:
        return failed("RCSB_REQUEST_FAILED", f"RCSB search failed: {exc}")
    except ValueError:
        return failed("RCSB_RESPONSE_UNREADABLE", "RCSB returned unparsable JSON")
    hits = [
        PdbHit(pdb_id=item["identifier"], score=item.get("score"))
        for item in data.get("result_set", [])
        if item.get("identifier")
    ]
    return Observation(
        ok=True,
        summary=f"{len(hits)} PDB entr{'y' if len(hits) == 1 else 'ies'} matched "
        f"'{params.query}'"
        + (f"; top: {hits[0].pdb_id}" if hits else ""),
        hits=hits,
    )


def chem_component(code: str, timeout: float = 30) -> Observation:
    """What a residue code of the PDB names: its chemical component's name, formula,
    weight, SMILES and the charge of the dictionary's reference form — not the charge it
    carries at a study's pH, which is the protonation the researcher states."""
    code = code.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{1,5}", code):
        return failed("CCD_CODE_INVALID", f"{code!r} is no PDB residue code: 1-5 letters "
                      "or digits, as the deposit names the residue",
                      "set query to the residue code as the deposit names it")
    try:
        resp = httpx.get(_RCSB_CHEMCOMP.format(code=code), timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return _no_component(code)
        return failed("RCSB_REQUEST_FAILED", f"RCSB chemical component lookup failed: {exc}")
    except httpx.HTTPError as exc:
        return failed("RCSB_REQUEST_FAILED", f"RCSB chemical component lookup failed: {exc}")
    except ValueError:
        return failed("RCSB_RESPONSE_UNREADABLE", "RCSB returned unparsable JSON")
    comp = data.get("chem_comp") or {}
    if not comp:
        return _no_component(code)
    descriptor = data.get("rcsb_chem_comp_descriptor") or {}
    charge = comp.get("pdbx_formal_charge")
    return Observation(
        ok=True, source="rcsb-chemcomp",
        summary=(f"PDB chemical component {code}: {comp.get('name')}, {comp.get('formula')}; "
                 f"formal charge {charge} in the dictionary's reference form, not its "
                 "protonation at the study's pH (cite as: wwPDB Chemical Component "
                 f"Dictionary, {code})"),
        name=comp.get("name"), formula=comp.get("formula"),
        molecular_weight=comp.get("formula_weight"), reference_charge=charge,
        smiles=descriptor.get("SMILES_stereo") or descriptor.get("SMILES"),
    )


def _no_component(code: str) -> Observation:
    return failed("CCD_CODE_NOT_FOUND", f"RCSB holds no component {code!r}",
                  "look the compound up by name with source=pubchem")


#: the facts of a residue code a selection carries beside each copy it writes
CCD_FACTS = ("name", "formula", "reference_charge", "smiles")


def ccd_facts(code: str) -> dict:
    """The dictionary's name, formula, reference charge and SMILES of a residue code, with
    its atoms and bonds when its entry can be read, and the entry's ``source``: the URL read
    and the SHA-256 of its text (null when only the summary could be read). Empty when they
    cannot be looked up (offline, or a code the dictionary does not hold)."""
    found = chem_component(code, timeout=10)
    if not found.ok:
        return {}
    table = ccd_table_of(code, timeout=10)
    source = table.pop("source", None) or {
        "url": _RCSB_CHEMCOMP.format(code=code.strip().upper()), "sha256": None}
    return {**{key: getattr(found, key, None) for key in CCD_FACTS}, **table, "source": source}


def ccd_table_of(code: str, timeout: float = 30) -> dict:
    """A residue code's atoms and bonds as its dictionary entry states them
    (``ccd_table``), with the ``source`` read (its URL and the SHA-256 of its text); empty
    when the entry cannot be read."""
    import hashlib

    url = _RCSB_CHEMCOMP_CIF.format(code=code.strip().upper())
    try:
        resp = httpx.get(url, timeout=timeout)
        resp.raise_for_status()
        table = ccd_table(resp.text)
    except Exception:  # noqa: BLE001 — the table adds to the entry, which holds without it
        return {}
    digest = hashlib.sha256(resp.text.encode()).hexdigest()
    return {**table, "source": {"url": url, "sha256": digest}} if table else {}


def ccd_table(text: str) -> dict:
    """The atoms and bonds of a dictionary entry's CIF: ``atoms`` as [name, element, formal
    charge, x, y, z] at the entry's ideal coordinates (Å), ``bonds`` as [name, name, order]
    (``BOND_ORDERS``), and its ``inchikey`` descriptor (None when it states none); a charge
    or an order the entry does not state is None, never 0 or a single bond. Empty when the
    text holds no atom table."""
    import gemmi

    def stated(value: str) -> str | None:
        return None if value in ("?", ".", "") else value

    block = gemmi.cif.read_string(text).sole_block()
    rows = [[gemmi.cif.as_string(v) for v in r] for r in block.find("_chem_comp_atom.", [
        "atom_id", "type_symbol", "charge", "pdbx_model_Cartn_x_ideal",
        "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal"])]
    atoms = [[r[0], r[1].upper(), int(r[2]) if stated(r[2]) else None,
              *(float(v) for v in r[3:6])] for r in rows
             if all(stated(v) and math.isfinite(float(v)) for v in r[3:6])]
    bonds = [[gemmi.cif.as_string(r[0]), gemmi.cif.as_string(r[1]),
              BOND_ORDERS.get(r[2].upper())]
             for r in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2",
                                                      "value_order"])]
    inchikey = next((gemmi.cif.as_string(r[1]) for r in block.find(
        "_pdbx_chem_comp_descriptor.", ["type", "descriptor"])
        if gemmi.cif.as_string(r[0]) == "InChIKey"), None)
    return {"atoms": atoms, "bonds": bonds, "inchikey": inchikey,
            "ideal_coordinates_complete": len(atoms) == len(rows)} if atoms else {}


def ccd_rdkit_mol(entry: dict) -> Reading[Chem.Mol | None]:
    """The molecule a dictionary entry draws, as RDKit holds it: every atom with its formal
    charge and its name (``AtomPDBResidueInfo``), every bond with its order, the ideal
    conformer, and the stereo the ideal coordinates give. None, with the reason unread,
    for an entry without atoms, with an atom, a charge or a bond order it does not state,
    or one RDKit cannot sanitize."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    read: Reading[Chem.Mol | None] = Reading(None)
    atoms, bonds = entry.get("atoms") or [], entry.get("bonds") or []
    source = (entry.get("source") or {}).get("url") or "dictionary entry"
    if not atoms or entry.get("ideal_coordinates_complete") is False:
        read.skip("ccd_mol", source, "the entry does not state every atom at ideal coordinates")
        return read
    if any(a[2] is None for a in atoms) or any(o is None for _, _, o in bonds):
        read.skip("ccd_mol", source, "the entry does not state every atom charge and bond order")
        return read
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
              4: Chem.BondType.AROMATIC}
    mol = Chem.RWMol()
    index = {}
    for name, element, charge, *_ in atoms:
        atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(int(charge))
        atom.SetNoImplicit(True)
        info = Chem.AtomPDBResidueInfo()
        info.SetName(name)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
        index[name] = mol.AddAtom(atom)
    try:
        for x, y, order in bonds:
            mol.AddBond(index[x], index[y], orders[order])
            if order == 4:
                for n in (x, y):
                    mol.GetAtomWithIdx(index[n]).SetIsAromatic(True)
        conformer = Chem.Conformer(mol.GetNumAtoms())
        for i, (_, _, _, *xyz) in enumerate(atoms):
            conformer.SetAtomPosition(i, Point3D(*map(float, xyz[:3])))
        mol.AddConformer(conformer)
        made = mol.GetMol()
        Chem.SanitizeMol(made)
        Chem.AssignStereochemistryFrom3D(made)
    except (KeyError, ValueError, RuntimeError) as exc:
        read.skip("ccd_mol", source, f"RDKit cannot hold the entry's molecule: {exc}")
        return read
    read.value = made
    return read


#: the pH at which a selection asks the pKa model (Dimorphite-DL) for a ligand's states: a
#: reference value (physiological pH), since the study's own pH is not known when a structure
#: is selected; ``ligand_parametrize`` takes any pH
PROBE_PH = 7.4

#: how a way of placing hydrogens is said beside the state it gives, in plain words, in the
#: order shown; the key is the value of the parametrisation's own parameter that realises it
FORM_NOTES = {
    "from_record": "the compound as PubChem registers it (CID {cid})",
    "add_at_ph": "Dimorphite-DL's pKa rules at pH {ph:g}, started from {started}; it does "
                 "not see the pocket and enumerates no tautomers",
    "from_dictionary": "the reference drawing of this molecule in the PDB's chemical "
                       "dictionary, which says nothing of its state in solution"}

#: where a state came from, as its candidate records it, by the way that gives it
PROVENANCE = {"from_dictionary": "reference_drawing", "from_record": "supplied_state",
              "add_at_ph": "method_generated"}

#: which way realises a state several ways give: it orders the ways, never the states
_REALISED_FIRST = ("from_record", "add_at_ph", "from_dictionary")

#: the elements of a small organic molecule, as a label names the atom a hydrogen sits on
ELEMENT_WORDS = {"B": "boron", "C": "carbon", "N": "nitrogen", "O": "oxygen", "F": "fluorine",
                 "SI": "silicon", "P": "phosphorus", "S": "sulfur", "CL": "chlorine",
                 "SE": "selenium", "BR": "bromine", "I": "iodine"}

_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}


def hill_formula(counts: dict[str, int]) -> str:
    """A formula in Hill order (carbon, hydrogen, then the rest by symbol) from element
    counts keyed by upper-case symbol: ``C7H9N2``."""
    order = [el for el in ("C", "H") if counts.get(el)] if counts.get("C") else []
    order += sorted(el for el in counts if counts[el] and el not in order)
    return "".join(f"{el.capitalize()}{counts[el] if counts[el] != 1 else ''}" for el in order)


def signed(charge: int) -> str:
    """A net charge as it is written: ``0``, ``+1``, ``-2``."""
    return "0" if charge == 0 else f"{charge:+d}"


def _places(atoms: list[str], elements: dict[str, str]) -> str:
    return " and ".join(f"{ELEMENT_WORDS.get(elements.get(a, '').upper(), 'atom')} {a}"
                        for a in atoms)


def state_key(formula: str, charge: int, changed: dict[str, int]) -> str:
    """A state's key from computed facts: its formula, its net charge and, where its
    hydrogens differ from the reference state's (``candidate_states``), the heavy atoms that
    carry more (``H on``) or fewer (``H off``): ``C7H9N2 charge +1, H on N2``."""
    def named(atoms: list[str]) -> str:
        return ", ".join(a if abs(changed[a]) == 1 else f"{a} ({abs(changed[a])})"
                         for a in atoms)

    more = named(sorted(a for a, d in changed.items() if d > 0))
    fewer = named(sorted(a for a, d in changed.items() if d < 0))
    return (f"{formula} charge {signed(charge)}"
            + (f", H on {more}" if more else "") + (f", H off {fewer}" if fewer else ""))


def state_label(formula: str, charge: int, changed: dict[str, int],
                elements: dict[str, str]) -> str:
    """A state as a biochemist reads it, from the same facts as its key and no more:
    ``neutral`` only of net charge 0, the hydrogens it has beyond or short of the
    reference state (``candidate_states``) with the atom each sits on (its element and its
    name in the file), then formula and net charge. No compound and no functional group is
    named."""
    said = ["neutral"] if charge == 0 else []
    more = sorted(a for a, d in changed.items() if d > 0)
    fewer = sorted(a for a, d in changed.items() if d < 0)
    if more:
        n = sum(changed[a] for a in more)
        said.append(f"{_COUNT_WORDS.get(n, n)} more hydrogen{'' if n == 1 else 's'}, on "
                    + _places(more, elements))
    if fewer:
        n = -sum(changed[a] for a in fewer)
        said.append(f"{_COUNT_WORDS.get(n, n)} hydrogen{'' if n == 1 else 's'} fewer, on "
                    + _places(fewer, elements))
    return ("; ".join(said) + ": " if said else "") + f"{formula}, net charge {signed(charge)}"


def ligand_state_delegated(choice: ModelingChoice, protocol: str) -> Candidate | Precondition:
    """The state a delegated protocol takes for a ligand: identity first, then protonation.
    The one candidate ``protocol`` generated, started from the compound record (the compound
    PubChem registers, independent of the deposit), realised the protocol's own way; else
    back to the researcher: the protocol's states are not all laid on the deposit (or it
    gave none), it gave several (a group's pKa is near the pH), or it had no compound record
    to start from. The record and the protocol's state are never compared."""
    made = [c for c in choice.candidates if c.protocol == protocol]

    def back(why: str) -> Precondition:
        return Precondition(
            id="LIGAND_STATE_NEEDS_RESEARCHER", message=f"{choice.subject}: {why}",
            suggestion="put the question to the researcher and take the state they name "
            "(state, by='researcher', said)", needs=["state", "by", "said"],
            details={"protocol": protocol, "states": [c.key for c in made]})

    if not choice.complete or not made:
        return back("Dimorphite-DL's states are not all laid on the deposit, or it gave "
                    "none: the question's facts say why")
    if len(made) > 1:
        return back(f"at pH {PROBE_PH:g} Dimorphite-DL gives {len(made)} states: "
                    + "; ".join(c.label for c in made) + "; a group's pKa is near this pH")
    if made[0].started_from != "compound_record":
        return back("Dimorphite-DL had no independent compound record to start from")
    own = next(w for w in made[0].ways if w.get("hydrogens") == "add_at_ph")
    return made[0].model_copy(update={"realised_by": own})


declare_choice_kind(ChoiceKind(
    name="ligand_state", group="the system's chemistry",
    asks=lambda subject: f"Which state of {subject} do I simulate?", label=state_label,
    protocols=("dimorphite_dl",),
    offers=f"Name one of these states, or say that Dimorphite-DL at pH {PROBE_PH:g} decides.",
    delegated=ligand_state_delegated))


def candidate_states(heavy: dict[str, str], forms: dict) -> dict:
    """The distinct physical states of a molecule among the ways its selection laid state
    graphs on its deposited heavy atoms (``heavy``: atom name -> element), by the value of
    ``hydrogens`` that realises each: ``from_dictionary`` (the dictionary's drawing),
    ``from_record`` (the compound record's) and ``add_at_ph`` (``states``: every state
    Dimorphite-DL gave at ``ph``, from the graph ``started_from`` names). A form states
    ``hydrogens``, ``charge``, ``attached`` (heavy atom -> hydrogens on it) and ``smiles``;
    one that was not computed states its ``reason``.

    Two ways that give the same hydrogens on every heavy atom are one state, one candidate
    carrying every provenance and every way. A state's key and label say where its
    hydrogens differ from the reference state: the compound record's, else the
    dictionary's, else the first. No state is preferred and none is a default.
    ``not_computed``: a sentence for each way left out, with why; ``complete``: whether
    Dimorphite-DL ran and every state it gave was laid on the deposit."""
    ph_form = forms.get("add_at_ph") or {}
    ph = ph_form.get("ph", PROBE_PH)
    found: list[tuple[str, dict]] = []
    not_computed: list[str] = []
    for mode, what in (("from_record", "The compound record's state"),
                       ("from_dictionary", "The dictionary's drawing")):
        form = forms.get(mode) or {"reason": "not computed"}
        if form.get("attached") is None:
            not_computed.append(f"{what} is not laid on the deposit: {form['reason']}.")
        else:
            found.append((mode, form))
    states_at_ph = ph_form.get("states") or []
    found += [("add_at_ph", form) for form in states_at_ph]
    for reason in ph_form.get("unread") or ([] if ph_form else ["not computed"]):
        not_computed.append(f"Dimorphite-DL at pH {ph:g}: {reason}.")
    several = len(states_at_ph) > 1
    states: list[dict] = []
    for mode, form in found:
        same = next((s for s in states if s["attached"] == form["attached"]), None)
        if same is None:
            states.append(same := {**form, "modes": []})
        same["modes"].append((mode, form))
    base = next((f["attached"] for m in ("from_record", "from_dictionary")
                 for mode, f in found if mode == m), found[0][1]["attached"] if found else {})

    def way(mode: str, form: dict) -> dict:
        """The parametrisation's own parameters that give a state one way: one state of
        several at a pH is given by its SMILES."""
        if mode == "add_at_ph" and several:
            return {"hydrogens": "from_smiles", "smiles": form["smiles"],
                    "net_charge": form["charge"]}
        return {"hydrogens": mode, "net_charge": form["charge"],
                **({"ph": ph} if mode == "add_at_ph" else {})}

    def note(mode: str, form: dict) -> str:
        said = FORM_NOTES[mode].format(ph=ph, cid=form.get("cid"),
                                       started=form.get("started_from", "").replace("_", " "))
        if form.get("tautomer_atoms"):
            said += f"; it chose which of {form['tautomer_atoms']} carries a hydrogen"
        return said

    counts: dict[str, int] = {}
    for el in heavy.values():
        counts[el.upper()] = counts.get(el.upper(), 0) + 1
    candidates = []
    for state in states:
        changed = {a: n - base.get(a, 0) for a, n in state["attached"].items()
                   if n != base.get(a, 0)}
        formula = hill_formula({**counts, "H": state["hydrogens"]})
        modes = [m for m, _ in state["modes"]]
        first = next(m for m in _REALISED_FIRST if m in modes)
        by_mode = dict(reversed(state["modes"]))
        candidates.append(Candidate(
            key=state_key(formula, state["charge"], changed),
            label=CHOICE_KINDS["ligand_state"].label(formula, state["charge"], changed, heavy),
            obtained_by=tuple(note(m, f) for m, f in state["modes"]),
            realised_by=way(first, by_mode[first]),
            ways=tuple(way(m, f) for m, f in state["modes"]),
            provenance=tuple(dict.fromkeys(PROVENANCE[m] for m in modes)),
            protocol="dimorphite_dl" if "add_at_ph" in modes else None,
            started_from=by_mode["add_at_ph"].get("started_from") if "add_at_ph" in modes
            else None))
    return {"candidates": tuple(candidates), "not_computed": not_computed,
            "complete": bool(states_at_ph) and not ph_form.get("unread")}


def formula_counts(formula: str) -> dict[str, int]:
    """Element (upper case) -> count of a dictionary formula such as ``C9 H12 O``."""
    out: dict[str, int] = {}
    for symbol, n in re.findall(r"([A-Za-z]+)(\d*)", formula or ""):
        out[symbol.upper()] = out.get(symbol.upper(), 0) + int(n or 1)
    return out

_PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

_PROPS = "MolecularFormula,MolecularWeight,Charge,SMILES,IUPACName"

#: what a compound record holds: PubChem's ``SMILES`` carries the compound's stereo
_RECORD_PROPS = "MolecularFormula,Charge,SMILES,InChIKey,IUPACName"


def _pubchem_properties(query_type: str, query: str, props: str, timeout: float = 30
                        ) -> tuple[str, list[dict]]:
    """(the URL asked, PubChem's property rows for a compound query); raises httpx's errors,
    and KeyError or ValueError for an answer without a property table."""
    url = f"{_PUG}/compound/{query_type}/{query}/property/{props}/JSON"
    resp = httpx.get(url, timeout=timeout)
    resp.raise_for_status()
    return url, resp.json()["PropertyTable"]["Properties"]


def compound_record(entry: dict, timeout: float = 30) -> Reading[dict | None]:
    """The compound a dictionary entry draws, as PubChem registers it, independent of the
    deposit and of the dictionary's drawing of its charge: looked up by the entry's InChIKey
    with its protonation flag (the last character) set to ``N``, the lowest CID where
    several share the key. ``source`` (the URL), ``cid``, ``smiles`` (with stereo),
    ``formula``, ``charge``, ``name`` (the IUPAC name) and ``inchikey``. None, with the
    reason unread, when the entry states no InChIKey, PubChem holds no such compound or the
    request fails: nothing is assumed in its place."""
    read: Reading[dict | None] = Reading(None)
    key = entry.get("inchikey")
    if not key or len(key) < 2:
        read.skip("compound_record", str(key), "the dictionary entry states no InChIKey")
        return read
    query = key[:-1] + "N"
    try:
        url, rows = _pubchem_properties("inchikey", query, _RECORD_PROPS, timeout)
    except httpx.HTTPStatusError as exc:
        reason = ("PubChem registers no compound with this InChIKey"
                  if exc.response.status_code == 404 else f"PubChem request failed: {exc}")
        read.skip("compound_record", query, reason)
        return read
    except httpx.HTTPError as exc:
        read.skip("compound_record", query, f"PubChem request failed: {exc}")
        return read
    except (KeyError, IndexError, ValueError):
        read.skip("compound_record", query, "PubChem's answer holds no property table")
        return read
    row = min(rows, key=lambda r: r.get("CID", math.inf))
    if not row.get("SMILES"):
        read.skip("compound_record", query, f"PubChem CID {row.get('CID')} states no SMILES")
        return read
    read.value = {"source": url, "cid": row.get("CID"), "smiles": row["SMILES"],
                  "formula": row.get("MolecularFormula"), "charge": row.get("Charge"),
                  "name": row.get("IUPACName"), "inchikey": row.get("InChIKey")}
    return read


class PubchemParams(BaseModel):
    query: str = Field(description="compound name, SMILES, or CID")
    query_type: str = Field(
        default="name", pattern="^(name|smiles|cid)$",
        description="how to interpret the query",
    )


def lookup_pubchem(ctx: ToolContext, params: PubchemParams) -> Observation:
    try:
        _, rows = _pubchem_properties(params.query_type, params.query, _PROPS)
        props = rows[0]
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return failed("PUBCHEM_NOT_FOUND", f"PubChem holds no compound "
                          f"{params.query_type} '{params.query}'",
                          "set query_type to how the query is written: name, smiles or cid")
        return failed("PUBCHEM_REQUEST_FAILED",
                      f"PubChem lookup failed for '{params.query}': {exc}")
    except httpx.HTTPError as exc:
        return failed("PUBCHEM_REQUEST_FAILED",
                      f"PubChem lookup failed for '{params.query}': {exc}")
    except (KeyError, IndexError, ValueError):
        return failed("PUBCHEM_RESPONSE_UNREADABLE",
                      f"PubChem returned no properties for '{params.query}'")
    cid = props.get("CID")
    charge = props.get("Charge")
    formula = props.get("MolecularFormula")
    weight = float(props["MolecularWeight"]) if props.get("MolecularWeight") else None
    return Observation(
        ok=True,
        summary=f"PubChem CID {cid}: {formula}, MW {weight}, net charge {charge} "
        f"(cite as: PubChem CID {cid})",
        cid=cid,
        name=params.query if params.query_type == "name" else None,
        formula=formula,
        molecular_weight=weight,
        charge=charge,
        smiles=props.get("SMILES"),
        iupac_name=props.get("IUPACName"),
    )

_ARXIV = "https://export.arxiv.org/api/query"

_CROSSREF = "https://api.crossref.org/works"

_ATOM = "{http://www.w3.org/2005/Atom}"


class Paper(BaseModel):
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    venue: str | None = None
    abstract_snippet: str | None = None


class LitSearchParams(BaseModel):
    query: str
    max_results: int = Field(default=5, ge=1, le=20)
    source: str = Field(
        default="both", pattern="^(arxiv|crossref|both)$",
    )


def _search_arxiv(query: str, limit: int) -> list[Paper]:
    resp = httpx.get(
        _ARXIV,
        params={"search_query": f"all:{query}", "max_results": limit},
        timeout=30,
        follow_redirects=True,
    )
    resp.raise_for_status()
    papers = []
    root = ET.fromstring(resp.text)
    for entry in root.findall(f"{_ATOM}entry"):
        title = (entry.findtext(f"{_ATOM}title") or "").strip()
        if not title:
            continue
        arxiv_id = (entry.findtext(f"{_ATOM}id") or "").rsplit("/", 1)[-1]
        published = entry.findtext(f"{_ATOM}published") or ""
        summary = re.sub(r"\s+", " ", entry.findtext(f"{_ATOM}summary") or "").strip()
        papers.append(
            Paper(
                title=re.sub(r"\s+", " ", title),
                authors=[
                    a.findtext(f"{_ATOM}name") or ""
                    for a in entry.findall(f"{_ATOM}author")
                ][:8],
                year=int(published[:4]) if published[:4].isdigit() else None,
                arxiv_id=arxiv_id,
                venue="arXiv",
                abstract_snippet=summary[:300] or None,
            )
        )
    return papers


def _search_crossref(query: str, limit: int) -> list[Paper]:
    resp = httpx.get(
        _CROSSREF, params={"query": query, "rows": limit}, timeout=30
    )
    resp.raise_for_status()
    papers = []
    for item in resp.json().get("message", {}).get("items", []):
        title_list = item.get("title") or []
        if not title_list:
            continue
        year = None
        issued = item.get("issued", {}).get("date-parts", [[None]])
        if issued and issued[0] and issued[0][0]:
            year = issued[0][0]
        papers.append(
            Paper(
                title=title_list[0],
                authors=[
                    f"{a.get('given', '')} {a.get('family', '')}".strip()
                    for a in item.get("author", [])
                ][:8],
                year=year,
                doi=item.get("DOI"),
                venue=(item.get("container-title") or [None])[0],
            )
        )
    return papers


def search_literature(ctx: ToolContext, params: LitSearchParams) -> Observation:
    papers: list[Paper] = []
    errors: list[str] = []
    if params.source in ("arxiv", "both"):
        try:
            papers += _search_arxiv(params.query, params.max_results)
        except (httpx.HTTPError, ET.ParseError) as exc:
            errors.append(f"arxiv: {exc}")
    if params.source in ("crossref", "both"):
        try:
            papers += _search_crossref(params.query, params.max_results)
        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"crossref: {exc}")
    if not papers and errors:
        other = {"arxiv": "crossref", "crossref": "arxiv"}.get(params.source)
        return failed("LITERATURE_SEARCH_FAILED",
                      "literature search failed: " + "; ".join(errors),
                      f"set literature_source={other}" if other else "")
    return Observation(
        ok=True,
        summary=f"{len(papers)} paper(s) found for '{params.query}'"
        + (f" (partial: {'; '.join(errors)})" if errors else ""),
        papers=papers[: 2 * params.max_results],
    )
