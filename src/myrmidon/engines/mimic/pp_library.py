"""CPMD potential files read as ``recpnew_utils.mod.F90`` reads them, and the species an
input's &ATOMS names found as CPMD finds them (one library, then the run directory). The first
line of &POTENTIAL picks the reader: ``GOEDECK`` reads a header ``h``, the LMAX CPMD runs
whatever &ATOMS says; anything but ``BHS``/``CAR`` is a numeric table whose columns after
``r`` are the channels a file offers, of which a run reads LMAX + 1."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypedDict

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.reading import Reading

#: CPMD's angular-momentum letters, in ``lval`` order (``ratom_utils.mod.F90``)
L_LETTERS = "SPDFGH"
#: the atomic numbers of the noble gases: an element's core below its valence shell
NOBLE_GAS_CORES = (0, 2, 10, 18, 36, 54, 86, 118)


class Potential(TypedDict):
    format: Literal["numeric", "goedecker"]
    channels: list[str]  # numeric: one letter per column, S first
    lmax: str | None  # goedecker: the LMAX its header makes CPMD run


class PPRecord(TypedDict):
    name: str
    path: str
    sha256: str
    atomic_number: int
    valence: int
    xc: str  # the &ATOM XC line as written
    xc_code: int  # what CPMD compares: the XC code modulo 100
    xc_alpha: float | None
    type: str
    potential: Potential
    info_lmax: str | None  # the LMAX the file's &INFO says to use it with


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


class LibraryEntry(TypedDict):
    element: str | None
    filename: str
    format: str
    z: int
    zv: int
    xc_code: int
    functional: list[str]  # the FUNCTIONAL names CPMD runs with this file's XC code
    channels: list[str]
    recommended_lmax: str | None  # a Goedecker header's, or an LMAX its &INFO states
    semicore: bool  # valence electrons below the element's outer shell
    sha256: str


class Library(TypedDict):
    library_path: str | None
    entries: list[LibraryEntry]
    unread: list[dict]


class Species(TypedDict):
    name: str
    count: int
    metadata: PPMetadata | None


class SpeciesCounts(TypedDict):
    species: list[Species]
    valence_sum: int | None
    atomic_number_sum: int | None


def lval(letter: str) -> int | None:
    """CPMD's angular momentum of an LMAX/LOC letter, compared as ``lval`` compares it, case
    and all; None for a letter CPMD does not know."""
    index = L_LETTERS.find(letter) if len(letter) == 1 else -1
    return index if index >= 0 else None


def _potential(rows: list[str]) -> Potential:
    first = rows[0].upper()
    if "BHS" in first or "CAR" in first:
        raise ValueError(f"unsupported analytic potential {first.strip()}")
    lines = [row for row in rows if row.strip()]
    if "GOEDECK" in first:
        header = int(lines[1].split()[0])
        if not 0 <= header < len(L_LETTERS):
            raise ValueError(f"Goedecker LMAX header {header}")
        return {"format": "goedecker", "channels": [], "lmax": L_LETTERS[header]}
    at = 1 if "LOGSCALE" in first or ("ECHELLE" in first and "LOG" in first) else 0
    mesh = int(lines[at].split()[0])
    table = lines[at + 1:at + 1 + mesh]
    widths = {len([float(x.replace("D", "E")) for x in row.upper().split()]) for row in table}
    if len(table) < mesh or len(widths) != 1 or min(widths) < 2:
        raise ValueError(f"mesh states {mesh} rows; {len(table)} rows of {sorted(widths)} columns")
    return {"format": "numeric", "channels": list(L_LETTERS[:widths.pop() - 1]), "lmax": None}


def read_potential(path: Path) -> Reading[PPRecord | None]:
    """One file's record, or the reason CPMD could not read it as a supported potential."""
    reading: Reading[PPRecord | None] = Reading(None)
    text = ""
    try:
        content = path.read_bytes()
        text = content.decode()
        blocks = parse_cpmd(text)
        fields = {m[1].upper(): m[2] for line in blocks.get("ATOM", [])
                  if (m := re.match(r"\s*(ZV|Z|XC|TYPE)\s*=?\s+(.+?)\s*$", line, re.I))}
        if not blocks.get("POTENTIAL") or len(fields) != 4:
            raise ValueError("no &ATOM Z, ZV, XC and TYPE and &POTENTIAL")
        z, zv, xc = float(fields["Z"]), float(fields["ZV"]), fields["XC"].split()
        if not z.is_integer() or not zv.is_integer() or not 0 < zv <= z <= 118:
            raise ValueError("unsupported atomic number or noninteger valence")
        reading.value = {
            "name": path.name, "path": str(path.resolve()), "sha256": sha256(content).hexdigest(),
            "atomic_number": int(z), "valence": int(zv), "xc": fields["XC"],
            "xc_code": int(float(xc[0])) % 100, "xc_alpha": float(xc[1]) if len(xc) > 1 else None,
            "type": " ".join(fields["TYPE"].upper().split()),
            "potential": _potential(blocks["POTENTIAL"]),
            "info_lmax": next((m[1] for line in blocks.get("INFO", [])
                               if (m := re.search(r"\bLMAX\s*=\s*([SPDFGH])\b", line))), None)}
    except (OSError, UnicodeError, ValueError, KeyError, IndexError) as exc:
        reading.skip("pseudopotential", text.splitlines()[0] if text else str(path), str(exc),
                     file=str(path.resolve()))
    return reading


def pp_library(environ: Mapping[str, str] = os.environ) -> Path | None:
    """Where CPMD looks for pseudopotentials: CPMD_PP_LIBRARY_PATH, else PP_LIBRARY_PATH
    (the engine environment sets them); None when neither is set."""
    for var in ("CPMD_PP_LIBRARY_PATH", "PP_LIBRARY_PATH"):
        if environ.get(var):
            return Path(environ[var])
    return None


def describe_library(library: Path | None) -> Library:
    """Every potential installed in ``library`` as CPMD reads it, with its element, valence,
    the functionals its XC code matches and the LMAX it runs or recommends; each file CPMD
    could not read as a supported potential is listed unread, never dropped or fixed."""
    from myrmidon.engines.mimic.pseudopotentials import pseudo_code
    from myrmidon.knowledge.catalog import load
    from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS

    out: Library = {"library_path": str(library) if library else None, "entries": [],
                    "unread": []}
    if library is None or not library.is_dir():
        return out
    symbols = {z: element for element, z in ATOMIC_NUMBERS.items()}
    codes = {name: pseudo_code(name) for name in load("cpmd").decomposition["xc_pseudo_codes"]
             ["both"]}
    for path in sorted(p for p in library.iterdir() if p.is_file()):
        reading = read_potential(path)
        out["unread"].extend({"file": path.name, "reason": u.reason} for u in reading.unread)
        record = reading.value
        if record is None:
            continue
        z, zv, potential = record["atomic_number"], record["valence"], record["potential"]
        out["entries"].append({
            "element": symbols.get(z), "filename": path.name, "format": potential["format"],
            "z": z, "zv": zv, "xc_code": record["xc_code"],
            "functional": [n for n, code in codes.items() if code == record["xc_code"]],
            "channels": potential["channels"],
            "recommended_lmax": potential["lmax"] or record["info_lmax"],
            "semicore": zv > z - max(c for c in NOBLE_GAS_CORES if c < z),
            "sha256": record["sha256"]})
    return out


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
