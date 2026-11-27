"""CPMD potential files read as ``recpnew_utils.mod.F90`` reads them, a library directory
indexed by them, and the species an input's &ATOMS names found as CPMD finds them. The first
line of &POTENTIAL picks the reader: ``GOEDECK`` reads a header ``h`` (LMAX, whatever &ATOMS
says) and ``h`` projector lines; anything but ``BHS``/``CAR`` is a numeric table whose columns
after ``r`` are the channels a file offers, of which a run reads LMAX + 1."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypedDict

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.reading import Reading

#: CPMD's angular-momentum letters, in ``lval`` order (``ratom_utils.mod.F90``)
L_LETTERS = "SPDFGH"
_INFO_LMAX = re.compile(r"\bLMAX\s*=\s*([SPDFGH])\b", re.I)


class NumericPotential(TypedDict):
    format: Literal["numeric"]
    mesh: int
    channels: list[str]  # one letter per potential column, S first
    logscale: bool


class Projector(TypedDict):
    channel: str
    rcnl: float
    npro: int


class GoedeckerPotential(TypedDict):
    format: Literal["goedecker"]
    lmax: str  # the LMAX CPMD runs it with, from the header, whatever &ATOMS states
    projectors: list[Projector]  # the lines CPMD reads
    lines_unread: int  # further nonblank lines before &END that CPMD does not read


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
    info_lmax: str | None  # an LMAX the &INFO text recommends
    potential: NumericPotential | GoedeckerPotential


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


class PPIndex(TypedDict):
    directory: str
    records: dict[str, PPRecord]  # by file name, sorted
    unread: dict[str, str]  # file name -> why it is no potential CPMD reads


def lval(letter: str) -> int | None:
    """CPMD's angular momentum of an LMAX/LOC letter; None for a letter CPMD does not know."""
    index = L_LETTERS.find(letter.strip().upper()[:1]) if letter.strip() else -1
    return index if index >= 0 else None


def _header(rows: list[str]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for line in rows:
        match = re.match(r"\s*(ZV|Z|XC|TYPE)\s*(?:=)?\s+(.+?)\s*$", line, re.I)
        if match:
            key = match[1].upper()
            if key in fields:
                raise ValueError(f"duplicate header field {key}")
            fields[key] = match[2]
    return fields


def _numeric(rows: list[str]) -> NumericPotential:
    first = rows[0].upper()
    logscale = "LOGSCALE" in first or ("ECHELLE" in first and "LOG" in first)
    at = 1 if logscale else 0
    if at >= len(rows):
        raise ValueError("numeric potential without a mesh count")
    mesh = int(rows[at].split()[0])
    table = [row for row in rows[at + 1:] if row.strip()]
    if len(table) < mesh:
        raise ValueError(f"mesh states {mesh} rows, {len(table)} present")
    widths = {len([float(x.replace('D', 'E')) for x in row.upper().split()])
              for row in table[:mesh]}
    if len(widths) != 1 or min(widths) < 2:
        raise ValueError("mesh rows hold different or too few columns")
    return {"format": "numeric", "mesh": mesh, "logscale": logscale,
            "channels": list(L_LETTERS[:widths.pop() - 1])}


def _goedecker(rows: list[str]) -> GoedeckerPotential:
    lines = [row for row in rows[1:] if row.strip()]
    header = int(lines[0].split()[0])
    if not 0 <= header < len(L_LETTERS):
        raise ValueError(f"Goedecker LMAX header {header}")
    projectors: list[Projector] = []
    for at, line in enumerate(lines[3:3 + header]):  # after the header, RC and local lines
        tokens = line.split()
        projectors.append({"channel": L_LETTERS[at], "rcnl": float(tokens[0]),
                           "npro": int(tokens[1])})
    if len(projectors) != header:
        raise ValueError(f"Goedecker header states {header} projector lines, "
                         f"{len(projectors)} present")
    return {"format": "goedecker", "lmax": L_LETTERS[header], "projectors": projectors,
            "lines_unread": max(0, len(lines) - 3 - header)}


def read_potential(path: Path) -> Reading[PPRecord | None]:
    """One file's record, or the reason CPMD could not read it as a supported potential."""
    stat = path.stat()
    return deepcopy(_read(str(path.resolve()), stat.st_mtime_ns, stat.st_size))


@lru_cache(maxsize=512)
def _read(path: str, _mtime: int, _size: int) -> Reading[PPRecord | None]:
    reading: Reading[PPRecord | None] = Reading(None)
    text = ""
    try:
        content = Path(path).read_bytes()
        text = content.decode()
        blocks = parse_cpmd(text)
        if "ATOM" not in blocks or "POTENTIAL" not in blocks or not blocks["POTENTIAL"]:
            raise ValueError("no &ATOM and &POTENTIAL blocks")
        fields = _header(blocks["ATOM"])
        z, zv = float(fields["Z"]), float(fields["ZV"])
        if not z.is_integer() or not zv.is_integer() or not 0 < zv <= z <= 118:
            raise ValueError("unsupported atomic number or noninteger valence")
        xc = fields["XC"].split()
        if not xc or not float(xc[0]).is_integer():
            raise ValueError("unread XC generation code")
        kind = " ".join(fields["TYPE"].upper().split())
        first = blocks["POTENTIAL"][0].upper()
        if "BHS" in first or "CAR" in first:
            raise ValueError(f"unsupported analytic potential {first.strip()}")
        potential = (_goedecker(blocks["POTENTIAL"]) if "GOEDECK" in first
                     else _numeric(blocks["POTENTIAL"]))
        hint = next((m[1].upper() for line in blocks.get("INFO", [])
                     if (m := _INFO_LMAX.search(line))), None)
        reading.value = {
            "name": Path(path).name, "path": path, "sha256": sha256(content).hexdigest(),
            "atomic_number": int(z), "valence": int(zv), "xc": fields["XC"],
            "xc_code": int(float(xc[0])) % 100,
            "xc_alpha": float(xc[1]) if len(xc) > 1 else None, "type": kind,
            "info_lmax": hint, "potential": potential}
    except (OSError, UnicodeError, ValueError, KeyError, IndexError) as exc:
        reading.skip("pseudopotential", text.splitlines()[0] if text else path, str(exc),
                     file=path)
    return reading


def index_library(directory: Path) -> Reading[PPIndex]:
    """Every regular file of one library directory, by name; a file that is no supported
    potential is listed with its reason, never guessed. Unreadable directory: unread."""
    reading: Reading[PPIndex] = Reading({"directory": str(directory), "records": {},
                                         "unread": {}})
    try:
        files = sorted(p for p in directory.iterdir() if p.is_file())
    except OSError as exc:
        reading.skip("pseudopotential library", str(directory), str(exc), file=str(directory))
        return reading
    for path in files:
        record = read_potential(path)
        if record.value is not None:
            reading.value["records"][path.name] = record.value
        else:
            reading.value["unread"][path.name] = record.unread[0].reason
    return reading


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
