"""RCSB PDB text search and the chemical component dictionary (fetch_pdb lives in
tools/structure.py; this finds entries, and says what a deposited ligand's code is)."""

from __future__ import annotations

import math
import re

import httpx
from pydantic import BaseModel, Field

from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import CHOICE_KINDS, Candidate, ChoiceKind, declare_choice_kind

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
    (``BOND_ORDERS``); a charge or an order the entry does not state is None, never 0 or a
    single bond. Empty when the text holds no atom table."""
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
    return {"atoms": atoms, "bonds": bonds,
            "ideal_coordinates_complete": len(atoms) == len(rows)} if atoms else {}


def protonation_charges(entry: dict) -> list[str]:
    """The atoms whose formal charge in the dictionary's reference form sets its protonation:
    a cation that carries a hydrogen (an ammonium's N+), or whose double (or aromatic) bond
    leads, one bond further, to a heteroatom that carries one, as the dictionary draws its
    bonds (the charge drawn on a substituted N of an amidinium, a guanidinium, an
    imidazolium); an anion bonded to no cation (a carboxylate's, a phosphate's O-). A cation
    with neither (a quaternary or N-alkylated aromatic N+, a thiazolium, a sulfonium) and a
    charge bonded to its opposite (a nitro group, an N-oxide, an azide) belong to the bonding
    at any protonation. A charge the entry does not state is none of them."""
    charge = {a[0]: int(a[2]) for a in entry.get("atoms", []) if a[2]}
    element = {a[0]: a[1] for a in entry.get("atoms", [])}
    bonded: dict[str, dict[str, int | None]] = {}
    for x, y, order in entry.get("bonds", []):
        bonded.setdefault(x, {})[y] = order
        bonded.setdefault(y, {})[x] = order

    def hydrogen_on(name: str) -> bool:
        return any(element.get(n) in ("H", "D") for n in bonded.get(name, {}))

    def conjugated_proton(name: str) -> bool:
        # one bond away: a double (or aromatic) bond to an atom whose single (or aromatic)
        # bond leads to a heteroatom carrying a hydrogen
        return any(order in (2, 4) and any(
            element.get(m) in ("N", "O", "S") and o in (1, 4) and hydrogen_on(m)
            for m, o in bonded.get(n, {}).items()) for n, order in bonded.get(name, {}).items())

    out = []
    for name, q in charge.items():
        near = bonded.get(name, {})
        protonated = q > 0 and (hydrogen_on(name) or conjugated_proton(name))
        deprotonated = q < 0 and not any(charge.get(n, 0) > 0 for n in near)
        if protonated or deprotonated:
            out.append(name)
    return out


def atom_charges_account(entry: dict) -> str:
    """Whether the formal charges of an entry's atoms add up to its reference charge:
    ``"yes"``, ``"no"``, or ``"not stated"`` when the entry states no reference charge, no
    atoms, or a charge of one of them."""
    atoms = entry.get("atoms") or []
    if entry.get("reference_charge") is None or not atoms or any(a[2] is None for a in atoms):
        return "not stated"
    return "yes" if sum(a[2] for a in atoms) == int(entry["reference_charge"]) else "no"


def reference_charge_is_protons(entry: dict) -> bool:
    """Whether the reference form's net charge is all protonation: its atoms' charges account
    for it, and those that belong to the bonding (``protonation_charges`` names the others)
    add up to zero. Only then does another net charge mean as many protons more or fewer."""
    if atom_charges_account(entry) != "yes":
        return False
    protons = set(protonation_charges(entry))
    return sum(a[2] for a in entry["atoms"] if a[0] not in protons) == 0


def reference_form(entry: dict) -> dict | None:
    """The dictionary's reference form as facts: its formula, reference charge, hydrogens,
    the hydrogens on each heavy atom (``dictionary_attached``), whether its atom charges
    account for that charge (``atom_charges_account``), and the
    source read; None when the selection holds no entry. A value the entry does not state
    is None."""
    if not entry.get("formula") and entry.get("reference_charge") is None:
        return None
    counts = formula_counts(entry.get("formula") or "")
    return {"formula": entry.get("formula"), "reference_charge": entry.get("reference_charge"),
            "hydrogens": (counts.get("H", 0) + counts.get("D", 0)) if counts else None,
            "attached": dictionary_attached(entry),
            "atom_charges": atom_charges_account(entry), "source": entry.get("source")}


#: the pH at which a selection asks Open Babel's pH model for a ligand's form: a reference
#: value (physiological pH), since the study's own pH is not known when a structure is
#: selected; ``ligand_parametrize`` takes any pH
PROBE_PH = 7.4

#: how a way of placing hydrogens is said beside the state it gives, in plain words, in the
#: order shown; the key is the value of the parametrisation's own parameter that realises it
FORM_NOTES = {
    "from_dictionary": "the reference drawing of this molecule in the PDB's chemical "
                       "dictionary, which says nothing of its state in solution",
    "add_by_valence": "filling every valence",
    "add_at_ph": "a pH model at pH {ph:g}"}
#: which way realises a state several ways give: the ones computed on the file itself first
_REALISED_FIRST = ("add_by_valence", "add_at_ph", "from_dictionary")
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
    hydrogens differ from the valence-filled form's, the heavy atoms that carry more
    (``H on``) or fewer (``H off``): ``C7H9N2 charge +1, H on N2``."""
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
    valence-filled form with the atom each sits on (its element and its name in the
    file), then formula and net charge. No compound and no functional group is named."""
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


declare_choice_kind(ChoiceKind(
    name="ligand_state", group="the system's chemistry",
    asks=lambda subject: f"Which state of {subject} do I simulate?", label=state_label))


def dictionary_attached(entry: dict) -> dict[str, int] | None:
    """The hydrogens bonded to each heavy atom of a dictionary entry, by atom name; None
    when the entry states no atoms or no bonds."""
    atoms, bonds = entry.get("atoms") or [], entry.get("bonds") or []
    if not atoms or not bonds:
        return None
    element = {a[0]: a[1] for a in atoms}
    out = {name: 0 for name, el in element.items() if el not in ("H", "D")}
    for first, second, _ in bonds:
        for heavy, other in ((first, second), (second, first)):
            if heavy in out and element.get(other) in ("H", "D"):
                out[heavy] += 1
    return out


def candidate_states(heavy: dict[str, str], reference: dict | None, valence: dict | None,
                     at_ph: dict | None = None) -> dict:
    """The distinct physical states of a molecule among the ways its selection placed
    hydrogens on its deposited heavy atoms (``heavy``: atom name -> element): the
    dictionary's reference form (compared only when it holds those heavy atoms), every
    valence filled, and a pH model at a reference pH. A form states ``hydrogens``, its
    charge and, where known, ``attached`` (heavy atom -> hydrogens on it).

    Two ways that give one state (the same hydrogens and net charge, on the same atoms
    where both say where) are one candidate with both notes. ``candidates``: each state
    with its key and label (``state_key``, ``state_label``: relative to the valence-filled
    form, whose attachments decide where hydrogens differ; without them a state is its
    formula and charge), how it was obtained, the parameters that realise it and those of
    every way that gives it;
    ``not_computed``: a sentence for each way left out, with why; ``complete``: whether
    both ways computed on the file itself (every valence filled, the pH model) gave a form,
    without which one state is not known to be the only one. The dictionary's drawing is a
    reference form and its absence leaves nothing uncomputed."""
    ph = (at_ph or {}).get("ph")
    forms: dict[str, dict] = {}
    not_computed: list[str] = []
    if reference is None or reference.get("hydrogens") is None \
            or reference.get("reference_charge") is None:
        not_computed.append("The dictionary's reference form of this molecule is not known.")
    else:
        n = sum(n for el, n in formula_counts(reference["formula"]).items()
                if el not in ("H", "D"))
        if n != len(heavy):
            not_computed.append(f"The dictionary's molecule has {n} heavy atoms and the "
                                f"deposit {len(heavy)}: its reference form is not compared.")
        else:
            forms["from_dictionary"] = {"hydrogens": reference["hydrogens"],
                                        "charge": int(reference["reference_charge"]),
                                        "attached": reference.get("attached")}
    for mode, form, what in (("add_by_valence", valence, "The form with every valence filled"),
                             ("add_at_ph", at_ph, "The form a pH model gives")):
        if form is None or form.get("hydrogens") is None or form.get("charge") is None:
            not_computed.append(f"{what} was not computed: "
                                f"{(form or {}).get('reason') or 'not computed'}.")
        else:
            forms[mode] = {"hydrogens": form["hydrogens"], "charge": int(form["charge"]),
                           "attached": form.get("attached")}
    def placed(form: dict | None) -> dict[str, int] | None:
        """Where a form's hydrogens sit, when it says so of exactly the deposited atoms."""
        attached = (form or {}).get("attached")
        return attached if attached is not None and set(attached) == set(heavy) else None

    base = placed(forms.get("add_by_valence"))
    states: list[dict] = []
    for mode, form in forms.items():
        where = placed(form) if base is not None else None
        same = next((s for s in states if (s["hydrogens"], s["charge"])
                     == (form["hydrogens"], form["charge"])
                     and (s["attached"] is None or where is None or s["attached"] == where)),
                    None)
        if same is None:
            states.append({"hydrogens": form["hydrogens"], "charge": form["charge"],
                           "attached": where, "modes": [mode]})
        else:
            same["modes"].append(mode)
            same["attached"] = same["attached"] if same["attached"] is not None else where
    def way(mode: str, charge: int) -> dict:
        """The parametrisation's own parameters that place a state's hydrogens one way."""
        return {"hydrogens": mode, "net_charge": charge,
                **({"ph": ph} if mode == "add_at_ph" else {})}

    counts: dict[str, int] = {}
    for el in heavy.values():
        counts[el.upper()] = counts.get(el.upper(), 0) + 1
    candidates = []
    for state in states:
        changed = {a: n - base.get(a, 0) for a, n in (state["attached"] or {}).items()
                   if base is not None and n != base.get(a, 0)}
        formula = hill_formula({**counts, "H": state["hydrogens"]})
        mode = next(m for m in _REALISED_FIRST if m in state["modes"])
        candidates.append(Candidate(
            key=state_key(formula, state["charge"], changed),
            label=CHOICE_KINDS["ligand_state"].label(formula, state["charge"], changed, heavy),
            obtained_by=tuple(FORM_NOTES[m].format(ph=ph) if m == "add_at_ph" else FORM_NOTES[m]
                              for m in FORM_NOTES if m in state["modes"]),
            realised_by=way(mode, state["charge"]),
            ways=tuple(way(m, state["charge"]) for m in state["modes"])))
    return {"candidates": tuple(candidates), "not_computed": not_computed,
            "complete": "add_by_valence" in forms and "add_at_ph" in forms}


def formula_counts(formula: str) -> dict[str, int]:
    """Element (upper case) -> count of a dictionary formula such as ``C9 H12 O``."""
    out: dict[str, int] = {}
    for symbol, n in re.findall(r"([A-Za-z]+)(\d*)", formula or ""):
        out[symbol.upper()] = out.get(symbol.upper(), 0) + int(n or 1)
    return out
