"""What CPMD does not stop on but a run's physics depends on: a potential generated with
another exchange-correlation functional than the one the stage computes (CPMD prints a
WARNING and runs, ``recpnew_utils.mod.F90:215-240``), and a potential hard enough that its
cutoff needs calibrating (semicore valence, or a Goedecker form)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.pp_library import PPRecord
from myrmidon.engines.qm import QMChoices, SpeciesRow, XCAck
from myrmidon.knowledge.catalog import load

Hard = Literal["semicore", "goedecker"]
_SOURCE = "https://gitlab.com/mimic-project/cpmd/-/blob/72922c3/src/recpnew_utils.mod.F90"


def pseudo_code(functional: str | None) -> int:
    """The code CPMD's XC driver compares a potential's with, for a FUNCTIONAL line's names
    (``cp_xc_env_get_pseudo_code``): 10 * exchange + correlation."""
    table = load("cpmd").decomposition["xc_pseudo_codes"]
    exchange = correlation = 0
    for name in (functional or "").split():
        x = table["exchange"].get(name)
        c = table["correlation"].get(name)
        if name in table["both"]:
            x, c = table["both"][name]
        if x is not None:
            if exchange:
                exchange = -1 if c is None else 0
                break
            exchange = x
        if c is not None:
            if correlation:
                correlation = 0
                break
            correlation = c
    return 10 * exchange + correlation


def hardness(record: PPRecord) -> Hard | None:
    """``goedecker`` for a Goedecker potential; ``semicore`` when its valence exceeds the
    element's outer electrons (RDKit's periodic table); else None."""
    from rdkit import Chem

    if record["potential"]["format"] == "goedecker":
        return "goedecker"
    outer = Chem.GetPeriodicTable().GetNOuterElecs(record["atomic_number"])
    return "semicore" if record["valence"] > outer else None


def xc_check(rows: tuple[SpeciesRow, ...], choices: QMChoices
             ) -> tuple[list[Finding], list[Finding]]:
    """(refusals, findings): each read potential whose XC code or Slater alpha disagrees with
    the functional, refused unless the study acknowledged that functional for that file's
    bytes; an acknowledged one is said."""
    table = load("cpmd").decomposition["xc_pseudo_codes"]
    expected = pseudo_code(choices.functional)
    acknowledged = {(a.functional, a.pseudopotential, a.sha256)
                    for a in choices.acknowledgements}
    refusals: list[Finding] = []
    findings: list[Finding] = []
    for row in rows:
        if row.xc_code is None or row.sha256 is None:
            continue
        alpha_off = (row.xc_alpha is None
                     or abs(row.xc_alpha - table["salpha"]) > table["salpha_tolerance"])
        if row.xc_code == expected and not alpha_off:
            continue
        details = {"element": row.element, "file": row.name, "sha256": row.sha256,
                   "functional": choices.functional, "functional_code": expected,
                   "pp_code": row.xc_code, "pp_alpha": row.xc_alpha}
        said = (f"{row.name} ({row.element}) was generated with XC code {row.xc_code} "
                f"(alpha {row.xc_alpha}); {choices.functional} is code {expected}")
        if (choices.functional, row.name, row.sha256) in acknowledged:
            findings.append(Finding(id="QM_PP_XC_ACKNOWLEDGED", message=said + "; the study "
                                    "acknowledged this file for this functional",
                                    sources=[table["source"]], details=details))
            continue
        refusals.append(Precondition(
            id="QM_PP_XC_MISMATCH", message=said + "; CPMD only warns and runs",
            suggestion="choose a potential generated with this functional, or record the "
                       "choice in hamiltonian.qm.xc_acknowledgements with this functional, "
                       "file and sha256",
            needs=["hamiltonian.qm"], sources=[table["source"]], details=details))
    return refusals, findings


def _channel_line(line: str) -> tuple[int | None, int | None]:
    """(LMAX, LOC) of a species' second line as CPMD's ``lread`` reads it: with ``LMAX``, the
    one letter right after each word's ``=`` (``LMAX = P`` reads a space, no channel); else
    leading integers. A letter CPMD does not know is None."""
    from myrmidon.engines.mimic.pp_library import lval

    upper = line.upper()
    if "LMAX" in upper:
        def letter(word: str) -> int | None:
            at = upper.find(word)
            if at < 0:
                return None
            equals = upper.find("=", at)
            return lval(upper[equals + 1:equals + 2]) if equals >= 0 else None
        return letter("LMAX"), letter("LOC")
    numbers = [int(t) for t in line.split()[:2] if t.lstrip("-").isdigit()]
    return (numbers[0] if numbers else None,
            numbers[1] if len(numbers) > 1 and numbers[1] >= 0 else None)


def deck_channel_findings(sections: dict[str, list[str]], run_dir: Path | None,
                          library: Path | None) -> list[Finding]:
    """A species line whose LMAX needs more columns than its numeric file holds: CPMD stops
    reading it after the job starts (``recpnew_utils.mod.F90:360-363``). A LOC above LMAX is
    one CPMD ignores (``ratom_utils.mod.F90``), so only LMAX decides."""
    from myrmidon.engines.mimic.cpmd_deck import atoms_species
    from myrmidon.engines.mimic.pp_library import L_LETTERS, read_potential
    from myrmidon.engines.mimic.pseudopotentials import pseudopotential_metadata

    lines = [line for line in atoms_species(sections) if line.split("#", 1)[0].strip()]
    out: list[Finding] = []
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("*") or i + 1 >= len(lines):
            continue
        name = line.strip()[1:].split()[0] if line.strip()[1:].split() else ""
        found = pseudopotential_metadata(name, run_dir, library=library, environ={})
        record = read_potential(Path(found.value["path"])).value if found.value else None
        if record is None or record["potential"]["format"] != "numeric":
            continue
        channels = record["potential"]["channels"]
        lmax, _ = _channel_line(lines[i + 1])
        if lmax is not None and lmax >= len(channels):
            out.append(Precondition(
                id="QM_PP_LMAX_EXCEEDS_CHANNELS",
                message=f"&ATOMS {name}: LMAX={L_LETTERS[lmax] if lmax < 6 else lmax} needs "
                        f"more channels than the file offers ({','.join(channels)}); CPMD "
                        "stops reading it after the job starts",
                suggestion="lower the species' LMAX or choose another file", sources=[_SOURCE],
                details={"file": name, "channels": channels, "lmax": lmax}))
    return out


def deck_xc_findings(sections: dict[str, list[str]], run_dir: Path | None, library: Path | None,
                     acknowledgements: tuple[XCAck, ...]) -> list[Finding]:
    """A deck's species generated with another XC than its own &DFT FUNCTIONAL, unless the
    mandate acknowledges that functional for that file's bytes. Only a deck that names its
    functional through the XC driver is compared: that is the comparison this table holds."""
    from myrmidon.engines.mimic.cpmd_deck import atoms_species
    from myrmidon.engines.mimic.cpmd_values import has_keyword, keyword_value
    from myrmidon.engines.mimic.pp_library import read_potential
    from myrmidon.engines.mimic.pseudopotentials import pseudopotential_metadata

    functional = keyword_value(sections, "&DFT/FUNCTIONAL")
    if not functional or not has_keyword(sections, "DFT", "XC_DRIVER"):
        return []
    rows = []
    for line in atoms_species(sections):
        tokens = line.strip()[1:].split() if line.lstrip().startswith("*") else []
        if not tokens:
            continue
        found = pseudopotential_metadata(tokens[0], run_dir, library=library, environ={})
        record = read_potential(Path(found.value["path"])).value if found.value else None
        if record is not None:
            rows.append(SpeciesRow(element=str(record["atomic_number"]), role="core",
                                   name=tokens[0], source="deck", sha256=record["sha256"],
                                   xc_code=record["xc_code"], xc_alpha=record["xc_alpha"]))
    refusals, _ = xc_check(tuple(rows), QMChoices(" ".join(functional.split()), None,
                                                  acknowledgements=acknowledgements))
    return refusals
