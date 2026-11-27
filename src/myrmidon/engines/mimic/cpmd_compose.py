"""A coupled stage's CPMD input composed from the system input prepqm wrote once: the stage's
purpose and method on it, and the region's charge and spin."""

from __future__ import annotations

import re

from myrmidon.engines.mimic.cpmd_deck import (
    Block,
    blocks,
    keyword_identity,
    split_atoms,
)
from myrmidon.knowledge.catalog import Catalog

#: the keywords mimicpy's prepqm writes from the system and the researcher's charge: the QM
#: cell, the MiMiC paths, box and overlaps, the charge, multiplicity and spin. A stage input
#: takes these from the system input prepqm wrote, never from its template or method; a key
#: the caller set itself is the caller's
PREPQM_KEYWORDS = frozenset({
    "SYSTEM/CELL", "SYSTEM/ANGSTROM", "MIMIC/OVERLAPS", "MIMIC/PATHS", "MIMIC/BOX",
    "SYSTEM/CHARGE", "SYSTEM/MULTIPLICITY", "CPMD/LSD"})


#: the sections prepqm writes keywords of: kept whether the stage's deck has them or not
_PREPQM_SECTIONS = frozenset(key.split("/")[0] for key in PREPQM_KEYWORDS)


def _lines(found: list[Block]) -> list[str]:
    return [line for block in found for line in block.lines]


def _merged(section: str, system: list[Block], stage: list[Block], catalog: Catalog,
            user: frozenset[str]) -> list[str]:
    """The stage's blocks with the system's prepqm keywords in place of any the stage states,
    a keyword the caller set winning over prepqm's."""
    def owned(block: Block) -> bool:
        name = keyword_identity(section, block.lines[0], catalog) if block.keyword else ""
        return name not in user and any(name == k or name.startswith(k + " ")
                                        for k in PREPQM_KEYWORDS)

    kept = [b for b in stage if not owned(b)]
    taken = {keyword_identity(section, b.lines[0], catalog) for b in kept if b.keyword}
    return _lines(kept) + _lines([b for b in system if owned(b) and keyword_identity(
        section, b.lines[0], catalog) not in taken])


def _atoms(system: list[str], stage: list[str], catalog: Catalog) -> list[str]:
    """prepqm's species and coordinates, and the &ATOMS sub-blocks of both inputs: one the
    stage states replaces the system's of the same keyword."""
    species, own = split_atoms(system, catalog)
    stated = blocks("ATOMS", split_atoms(stage, catalog)[1], catalog)
    names = {keyword_identity("ATOMS", b.lines[0], catalog) for b in stated if b.keyword}
    held = [b for b in blocks("ATOMS", own, catalog)
            if not b.keyword or keyword_identity("ATOMS", b.lines[0], catalog) not in names]
    return species + _lines(held) + _lines(stated)


def apply_method(system: dict[str, list[str]], method: dict[str, list[str]],
                 catalog: Catalog | None = None, user: frozenset[str] = frozenset()
                 ) -> dict[str, list[str]]:
    """A stage's run input: the stage's purpose and method, on the system prepqm wrote once.

    A staged MiMiC run (anneal, NVE test, heat, produce) changes the purpose between stages
    and never the system, so the system input is made once from the QM selection and each
    stage takes from it ``&ATOMS``'s species and every keyword prepqm writes
    (``PREPQM_KEYWORDS``) except those in ``user``, the identities the caller set itself
    (``keyword_identity``); every other section, keyword and &ATOMS sub-block is the stage's
    own, and a section prepqm writes keywords of is kept for them whether the stage's deck
    has it or not. Sections keep the system input's order.
    """
    from myrmidon.knowledge.catalog import load

    catalog = catalog or load("cpmd")
    out: dict[str, list[str]] = {}
    for name in [*system, *[n for n in method if n not in system]]:
        if name == "ATOMS":
            out[name] = _atoms(system.get(name, []), method.get(name, []), catalog)
        elif name in method or name in _PREPQM_SECTIONS:  # prepqm's are the system's
            out[name] = _merged(name, blocks(name, system.get(name, []), catalog),
                                blocks(name, method.get(name, []), catalog), catalog, user)
    return out


def caller_keywords(values: dict[str, object], origin: dict[str, str]
                    ) -> tuple[frozenset[str], bool]:
    """(the keywords the caller set itself, origin ``user``, by ``keyword_identity``: theirs
    over what prepqm wrote; whether the caller or the researcher's seed deck turns LSD on:
    theirs over the spin's default)."""
    def named(how: str) -> dict[str, str]:
        return {key: keyword_identity(*key[1:].split("/", 1)) for key, made in origin.items()
                if made.startswith(how) and key.startswith("&") and "/" in key}

    user, theirs = named("user"), {**named("user"), **named("seed:")}
    lsd = any(name == "CPMD/LSD" and values.get(key) not in (None, False)
              for key, name in theirs.items())
    return frozenset(user.values()), lsd


def set_spin(sections: dict[str, list[str]], charge: int, multiplicity: int, *,
             lsd: bool = False) -> dict[str, list[str]]:
    """The QM region's charge and spin written into its input. CPMD accepts MULTIPLICITY only
    in a spin-polarized (LSD) run and aborts in sysin otherwise, so a closed-shell singlet
    carries neither keyword (CPMD 4.3); ``lsd``, the caller's own LSD (a broken-symmetry
    singlet), keeps LSD with the singlet's MULTIPLICITY stated."""
    out = dict(sections)
    out["SYSTEM"] = set_keyword(out.get("SYSTEM", []), "CHARGE", str(charge))
    cpmd = out.get("CPMD", [])
    if multiplicity > 1 or lsd:
        out["SYSTEM"] = set_keyword(out["SYSTEM"], "MULTIPLICITY", str(multiplicity))
        out["CPMD"] = cpmd if has_lsd(cpmd) else ["LSD", *cpmd]
    else:
        out["SYSTEM"] = drop_keyword(out["SYSTEM"], "MULTIPLICITY")
        out["CPMD"] = [line for line in cpmd if line.strip().upper() != "LSD"]
    return out


def has_lsd(lines: list[str]) -> bool:
    return any(line.strip().upper().startswith("LSD") for line in lines)


def set_keyword(lines: list[str], keyword: str, value: str) -> list[str]:
    """Replace (or append) a keyword + value-line pair."""
    out = list(lines)
    for i, line in enumerate(out):
        if line.strip().upper().startswith(keyword.upper()):
            if i + 1 < len(out):
                out[i + 1] = f"  {value}"
            else:
                out.append(f"  {value}")
            return out
    out.append(keyword.upper())
    out.append(f"  {value}")
    return out


def drop_keyword(lines: list[str], keyword: str) -> list[str]:
    """Remove a keyword line and its value line (if the next line is a value)."""
    out: list[str] = []
    skip_value = False
    for line in lines:
        if skip_value:
            skip_value = False
            if re.match(r"^\s*[-+\d.]", line):
                continue
        if line.strip().upper().startswith(keyword.upper()):
            skip_value = True
            continue
        out.append(line)
    return out
