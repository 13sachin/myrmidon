"""The potential files of one CPMD library directory, read the way CPMD reads them.

CPMD (``recpnew_utils.mod.F90``) reads ``&ATOM`` as Z, ZV, the XC code with its Slater
alpha, and TYPE; it picks the potential's reader from the first line of ``&POTENTIAL``:
``GOEDECK`` reads a header integer ``h`` (``lmax = h + 1``, overriding the ``&ATOMS`` LMAX)
and then ``h`` nonlocal projector lines; anything other than ``BHS`` or ``CAR`` is a numeric
table, a mesh count and then per row ``r`` and one column per angular channel, of which a run
reads LMAX + 1. A file's columns are the channels it offers, not the LMAX it is used with.
"""

from __future__ import annotations

import re
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal, TypedDict

from myrmidon.engines.reading import Reading

#: CPMD's angular-momentum letters, in ``lval`` order (``ratom_utils.mod.F90``)
L_LETTERS = "SPDFGH"
_TYPES = {"NORMCONSERVING NUMERIC", "NORMCONSERVING NUMERICAL MT", "NORMCONSERVING GOEDECKER"}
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


class PPIndex(TypedDict):
    directory: str
    records: dict[str, PPRecord]  # by file name, sorted
    unread: dict[str, str]  # file name -> why it is no potential CPMD reads


def lval(letter: str) -> int | None:
    """CPMD's angular momentum of an LMAX/LOC letter; None for a letter CPMD does not know."""
    index = L_LETTERS.find(letter.strip().upper()[:1]) if letter.strip() else -1
    return index if index >= 0 else None


def _blocks(lines: list[str]) -> dict[str, list[str]]:
    """Each ``&NAME`` block's lines up to its ``&END``; a repeated or open block is refused."""
    out: dict[str, list[str]] = {}
    name: str | None = None
    for line in lines:
        head = line.strip().upper()
        if name is None and head.startswith("&") and not head.startswith("&END"):
            name = head.split()[0][1:]
            if name in out:
                raise ValueError(f"repeated &{name} block")
            out[name] = []
        elif name is not None and head.startswith("&END"):
            name = None
        elif name is not None:
            out[name].append(line)
    if name is not None:
        raise ValueError(f"unterminated &{name} block")
    return out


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


def _numbers(line: str) -> list[float]:
    return [float(token.replace("D", "E").replace("d", "e")) for token in line.split()]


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
    widths = {len(_numbers(row)) for row in table[:mesh]}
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
        blocks = _blocks(text.splitlines())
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
        if kind not in _TYPES:
            raise ValueError(f"unsupported pseudopotential type {kind}")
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


def name_variants(index: PPIndex, stem: str) -> list[str]:
    """The installed spellings CPMD would open for one species stem: bare first, then .psp."""
    names = [stem, f"{stem}.psp"]
    return [n for n in names if n in index["records"] or n in index["unread"]]
