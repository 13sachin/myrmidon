"""RCSB PDB text search and the chemical component dictionary (fetch_pdb lives in
tools/structure.py; this finds entries, and says what a deposited ligand's code is)."""

from __future__ import annotations

import re

import httpx
from pydantic import BaseModel, Field

from myrmidon.core.observation import Observation, failed
from myrmidon.core.tool import ToolContext

_RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
_RCSB_CHEMCOMP = "https://data.rcsb.org/rest/v1/core/chemcomp/{code}"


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
    """The dictionary's name, formula, reference charge and SMILES of a residue code; empty
    when they cannot be looked up (offline, or a code the dictionary does not hold)."""
    found = chem_component(code, timeout=10)
    return {key: getattr(found, key, None) for key in CCD_FACTS} if found.ok else {}


def formula_counts(formula: str) -> dict[str, int]:
    """Element (upper case) -> count of a dictionary formula such as ``C9 H12 O``."""
    out: dict[str, int] = {}
    for symbol, n in re.findall(r"([A-Za-z]+)(\d*)", formula or ""):
        out[symbol.upper()] = out.get(symbol.upper(), 0) + int(n or 1)
    return out
