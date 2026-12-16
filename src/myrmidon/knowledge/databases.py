"""The outside databases a value is grounded in.

RCSB PDB text search and the chemical component dictionary (fetch_pdb lives in
tools/structure.py; this finds entries, and says what a deposited ligand's
code is).

PubChem lookup: ground molecular facts (formula, charge, SMILES) in a
citable database instead of the model's memory.

Literature search: arXiv + Crossref, returning citable records.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import TYPE_CHECKING, Literal

import httpx
from pydantic import BaseModel, Field

from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext, recorded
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


def search_pdb(query: str, max_results: int = 10) -> Observation:
    payload = {
        "query": {
            "type": "terminal",
            "service": "full_text",
            "parameters": {"value": query},
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": max_results}},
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
        f"'{query}'"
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


def hill_formula(counts: dict[str, int]) -> str:
    """A formula in Hill order (carbon, hydrogen, then the rest by symbol) from element
    counts keyed by upper-case symbol: ``C7H9N2``."""
    order = [el for el in ("C", "H") if counts.get(el)] if counts.get("C") else []
    order += sorted(el for el in counts if counts[el] and el not in order)
    return "".join(f"{el.capitalize()}{counts[el] if counts[el] != 1 else ''}" for el in order)


def formula_counts(formula: str) -> dict[str, int]:
    """Element (upper case) -> count of a dictionary formula such as ``C9 H12 O``."""
    out: dict[str, int] = {}
    for symbol, n in re.findall(r"([A-Za-z]+)(\d*)", formula or ""):
        out[symbol.upper()] = out.get(symbol.upper(), 0) + int(n or 1)
    return out

_PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

_PROPS = "MolecularFormula,MolecularWeight,Charge,SMILES,IUPACName"

def _pubchem_properties(query_type: str, query: str, props: str, timeout: float = 30
                        ) -> tuple[str, list[dict]]:
    """(the URL asked, PubChem's property rows for a compound query); raises httpx's errors,
    and KeyError or ValueError for an answer without a property table."""
    url = f"{_PUG}/compound/{query_type}/{query}/property/{props}/JSON"
    resp = httpx.get(url, timeout=timeout)
    resp.raise_for_status()
    return url, resp.json()["PropertyTable"]["Properties"]


def lookup_pubchem(query: str, query_type: str = "name") -> Observation:
    """A compound's PubChem properties; ``query_type`` is name, smiles or cid."""
    try:
        _, rows = _pubchem_properties(query_type, query, _PROPS)
        props = rows[0]
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return failed("PUBCHEM_NOT_FOUND", f"PubChem holds no compound "
                          f"{query_type} '{query}'",
                          "set query_type to how the query is written: name, smiles or cid")
        return failed("PUBCHEM_REQUEST_FAILED",
                      f"PubChem lookup failed for '{query}': {exc}")
    except httpx.HTTPError as exc:
        return failed("PUBCHEM_REQUEST_FAILED",
                      f"PubChem lookup failed for '{query}': {exc}")
    except (KeyError, IndexError, ValueError):
        return failed("PUBCHEM_RESPONSE_UNREADABLE",
                      f"PubChem returned no properties for '{query}'")
    cid = props.get("CID")
    charge = props.get("Charge")
    formula = props.get("MolecularFormula")
    weight = float(props["MolecularWeight"]) if props.get("MolecularWeight") else None
    return Observation(
        ok=True,
        summary=f"PubChem CID {cid}: {formula}, MW {weight}, net charge {charge} "
        f"(cite as: PubChem CID {cid})",
        cid=cid,
        name=query if query_type == "name" else None,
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


def search_literature(query: str, max_results: int = 5, source: str = "both") -> Observation:
    """Citable records from arXiv, Crossref or both."""
    papers: list[Paper] = []
    errors: list[str] = []
    if source in ("arxiv", "both"):
        try:
            papers += _search_arxiv(query, max_results)
        except (httpx.HTTPError, ET.ParseError) as exc:
            errors.append(f"arxiv: {exc}")
    if source in ("crossref", "both"):
        try:
            papers += _search_crossref(query, max_results)
        except (httpx.HTTPError, ValueError) as exc:
            errors.append(f"crossref: {exc}")
    if not papers and errors:
        other = {"arxiv": "crossref", "crossref": "arxiv"}.get(source)
        return failed("LITERATURE_SEARCH_FAILED",
                      "literature search failed: " + "; ".join(errors),
                      f"set literature_source={other}" if other else "")
    return Observation(
        ok=True,
        summary=f"{len(papers)} paper(s) found for '{query}'"
        + (f" (partial: {'; '.join(errors)})" if errors else ""),
        papers=papers[: 2 * max_results],
    )


# --- one look-up across the outside fact sources ---------------------------------------


class LookupRequest(BaseModel):
    source: Literal["pdb", "ligand", "pubchem", "literature"] = Field(
        description="pdb: full-text search of the RCSB PDB (entry ids for fetch_pdb); "
        "ligand: what a deposited residue code (LIG) is — name, formula, SMILES and "
        "the charge of the dictionary's reference form, not its protonation at the study's "
        "pH — from the PDB's chemical component dictionary; "
        "pubchem: a compound's formula, weight, net charge, SMILES and IUPAC name; "
        "literature: citable records from arXiv and Crossref"
    )
    query: str = Field(description="free text; for ligand a residue code; for pubchem a "
                       "name, SMILES or CID")
    max_results: int = Field(default=10, ge=1, le=50)
    query_type: str = Field(default="name", pattern="^(name|smiles|cid)$",
                            description="pubchem only: how to read the query")
    literature_source: str = Field(default="both", pattern="^(arxiv|crossref|both)$",
                                   description="literature only: which index")


@recorded("lookup", navigation=True, needs_workspace=False, external=True)
def lookup_external(ctx: ToolContext, params: LookupRequest) -> Observation:
    """A fact looked up outside the study, citably: a PDB entry by full-text search, a
    deposited residue code's chemical component, a PubChem compound, or literature."""
    if params.source == "pdb":
        found = search_pdb(params.query, params.max_results)
        return Observation(ok=found.ok, summary=found.summary, error=found.error,
                           source="rcsb-pdb", hits=found.hits)
    if params.source == "ligand":
        return chem_component(params.query)
    if params.source == "pubchem":
        found = lookup_pubchem(params.query, params.query_type)
        fields = ("cid", "name", "formula", "molecular_weight", "charge", "smiles", "iupac_name")
        return Observation(ok=found.ok, summary=found.summary, error=found.error,
                           source="pubchem", **{k: getattr(found, k) for k in fields})
    found = search_literature(params.query, min(params.max_results, 20),
                              params.literature_source)
    return Observation(ok=found.ok, summary=found.summary, error=found.error,
                       source="literature", papers=found.papers)
