"""Exact CPMD potential-file evidence and valence sums, without inferred elemental cores."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

from myrmidon.core.validation import Precondition
from myrmidon.engines.mimic.pp_library import read_potential
from myrmidon.engines.reading import Reading


class PPMetadata(TypedDict):
    name: str
    path: str
    sha256: str
    atomic_number: int
    valence: int
    xc: str
    type: str
    library: str | None
    resolution: str


class Species(TypedDict):
    name: str
    count: int
    metadata: PPMetadata | None


class SpeciesCounts(TypedDict):
    species: list[Species]
    valence_sum: int | None
    atomic_number_sum: int | None


class PPFacts(TypedDict):
    pseudopotentials: list[Species]
    pseudopotential_library: str | None
    electrons: int | None


def pp_library(environ: Mapping[str, str] = os.environ) -> Path | None:
    """Where CPMD looks for pseudopotentials: CPMD_PP_LIBRARY_PATH, else PP_LIBRARY_PATH
    (the engine environment sets them); None when neither is set."""
    for var in ("CPMD_PP_LIBRARY_PATH", "PP_LIBRARY_PATH"):
        if environ.get(var):
            return Path(environ[var])
    return None


def pseudopotential_metadata(name: str, run_dir: Path | None = None, *,
                             library: Path | str | None = None,
                             environ: Mapping[str, str] = os.environ) -> Reading[PPMetadata | None]:
    """Read the exact library-first CPMD species file's ATOM header and hash (``pp_library``).

    CPMD stores its species filename in 40 bytes. One selected library is searched, then
    the literal filename in the actual run directory; lower-priority libraries are not tried.
    This is a freshness observation of an external file, not an immutable input pin.
    """
    reading: Reading[PPMetadata | None] = Reading(None)
    selected = Path(library) if library is not None else pp_library(environ)
    if selected is not None and not selected.is_absolute():
        if run_dir is None:
            reading.skip("pseudopotential library", str(selected),
                         "relative library needs the actual run directory")
            return reading
        selected = run_dir / selected
    # CPMD concatenates its library prefix; an absolute species token does not reset it.
    library_file = Path(str(selected) + "/" + name) if selected is not None else None
    candidates = [library_file] if library_file is not None else []
    if run_dir is not None:
        candidates.append(run_dir / name)
    if len(name.encode()) > 40 or "\x00" in name:
        reading.skip("pseudopotential", name, "CPMD species filename exceeds its 40-byte field")
        return reading
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        reading.skip("pseudopotential", name, "file absent from selected library and run directory",
                     file=", ".join(map(str, candidates)) or name)
        return reading
    record = read_potential(path)
    reading.unread.extend(record.unread)
    if record.value is not None:
        found = record.value
        reading.value = {"name": name, "path": found["path"], "sha256": found["sha256"],
            "atomic_number": found["atomic_number"], "valence": found["valence"],
            "xc": found["xc"], "type": found["type"],
            "library": str(selected.resolve()) if selected is not None else None,
            "resolution": "library" if library_file is not None and path == library_file
                          else "local"}
    return reading


def pseudopotential_species(sections: dict[str, list[str]], run_dir: Path | None = None, *,
                            library: Path | str | None = None,
                            environ: Mapping[str, str] = os.environ) -> Reading[SpeciesCounts]:
    """Each actual ATOMS species and count, retaining ordinary and capped atoms separately."""
    from myrmidon.engines.mimic.cpmd_deck import atoms_species
    from myrmidon.engines.mimic.cpmd_input import _coordinates

    lines = [line for line in atoms_species(sections) if line.split("#", 1)[0].strip()]
    coordinates = _coordinates(lines, None)
    reading: Reading[SpeciesCounts] = Reading(
        {"species": [], "valence_sum": None, "atomic_number_sum": None},
        list(coordinates.unread))
    if coordinates.unread or not lines:
        if not lines:
            reading.skip("ATOMS species", "", "no atoms were declared")
        return reading
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("*"):
            continue
        # The existing coordinate reader validated header, LMAX, count and coordinate rows.
        tokens = line.strip()[1:].split()
        if not tokens:
            reading.skip("ATOMS species", line, "missing pseudopotential filename")
            continue
        name = tokens[0]
        count = int(lines[i + 2].split("#", 1)[0])
        metadata = pseudopotential_metadata(name, run_dir, library=library, environ=environ)
        reading.unread.extend(metadata.unread)
        reading.value["species"].append({"name": name, "count": count,
                                          "metadata": metadata.value})
    if not reading.unread:
        valence, nuclear = 0, 0
        for row in reading.value["species"]:
            species_metadata = row["metadata"]
            if species_metadata is not None:
                valence += row["count"] * species_metadata["valence"]
                nuclear += row["count"] * species_metadata["atomic_number"]
        reading.value["valence_sum"] = valence
        reading.value["atomic_number_sum"] = nuclear
    return reading


def valence_electrons(sections: dict[str, list[str]], charge: int, run_dir: Path | None = None,
                      *, library: Path | str | None = None) -> int | None:
    """Actual species PP valences minus charge; unread or missing files leave it unknown."""
    total = pseudopotential_species(sections, run_dir, library=library).value["valence_sum"]
    return total - charge if total is not None else None


def pp_facts(counts: SpeciesCounts, charge: int | None) -> PPFacts:
    """The observed potential identities and electron count a partition records."""
    libraries = {metadata["library"] for row in counts["species"]
                 if (metadata := row["metadata"]) is not None}
    library = next(iter(libraries)) if len(libraries) == 1 else None
    total = counts["valence_sum"]
    return {"pseudopotentials": counts["species"],
            "pseudopotential_library": library,
            "electrons": total - charge if total is not None and charge is not None else None}


def pp_table(qm: dict) -> str:
    """The pseudopotential table prepqm reads (``-pp``: element, file, boundary file, the
    nonlocal type, LMAX, LOC), from a QM method's pseudopotential family and each element's
    channels; empty when the method names neither."""
    family, lmax = qm.get("pseudopotentials"), qm.get("pseudopotential_lmax") or {}
    if not family or not lmax:
        return ""
    boundaries = qm.get("pseudopotential_boundaries") or {}
    return "".join(f"{el} {el}_{family} {boundaries.get(el, '-')} "
                   f"KLEINMAN-BYLANDER {channel} -\n"
                   for el, channel in lmax.items())




def pp_requirements(reading: Reading[SpeciesCounts]) -> list[Precondition]:
    """Generated inputs require readable actual species valences before being accepted."""
    if not reading.unread:
        return []
    return [Precondition(
        id="QM_PSEUDOPOTENTIAL_UNREAD",
        message="The generated QM input has unavailable or unsupported potential metadata: "
                + "; ".join(f"{u.file or u.first_row}: {u.reason}" for u in reading.unread),
        needs=["pp_info"],
        suggestion="supply the exact supported potential files and prepare the region again; "
                   "electron counts are not inferred from element names")]


def missing_pp_findings(reading: Reading[SpeciesCounts]) -> list[Precondition]:
    """Preserve missing-species diagnostics from the exact lookup already performed."""
    return [Precondition(
        id="QM_ELEMENT_NOT_COVERED",
        message=f"The QM species {u.first_row} has no potential file at {u.file}; "
                "CPMD would stop with ECPFILE NOT FOUND after the job starts",
        suggestion="supply the exact method potential in the selected library and prepare again",
        details={"species": u.first_row, "searched": u.file})
        for u in reading.unread if u.section == "pseudopotential"
        and u.reason == "file absent from selected library and run directory"]
