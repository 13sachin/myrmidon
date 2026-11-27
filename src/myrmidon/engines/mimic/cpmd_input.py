"""CPMD input parsing and patching.

CPMD inputs are &SECTION ... &END blocks with keyword lines whose values sit on the
following line(s)."""

from __future__ import annotations

import math
import re

from myrmidon.core.contracts import declare_alias, declare_identity, define_kind
from myrmidon.core.validation import Check, Finding
from myrmidon.engines.mimic.fm import REFERENCE_OUTPUT
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import Catalog, catalog_findings

_SECTION_RE = re.compile(r"^\s*&(\w+)", re.IGNORECASE)
_END_RE = re.compile(r"^\s*&END", re.IGNORECASE)


def parse_cpmd(text: str, *, unique: bool = False) -> dict[str, list[str]]:
    """Split native sections; unique mode refuses ambiguous sections for state derivation."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        if _END_RE.match(line):
            if unique and current is None:
                raise ValueError("source has an unmatched section end")
            current = None
            continue
        m = _SECTION_RE.match(line)
        if unique and m and (current is not None or m.group(1).upper() in sections):
            raise ValueError(f"source has a repeated or nested section: {m.group(1)}")
        if m and current is None:
            current = m.group(1).upper()
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line.rstrip())
    if unique and current is not None:
        raise ValueError(f"source has an unclosed section: {current}")
    return sections


def keyword_value(sections: dict[str, list[str]], key: str) -> str | None:
    """What a CPMD input sets for ``&SECTION/KEYWORD``, as written: the value line after a
    line that is the keyword (``CUTOFF`` then ``70.``), else the words after it on a line
    no value line follows (``FUNCTIONAL BLYP``), else ``True`` for a keyword that stands
    alone; None when the section has no such keyword. A line with more words and a value
    line after it is a longer keyword (``TEMPERATURE RAMP``), not this one."""
    if not key.startswith("&") or "/" not in key:
        return None
    section, keyword = key[1:].split("/", 1)
    keyword = keyword.strip().upper()
    lines = sections.get(section.upper(), [])
    for i, line in enumerate(lines):
        text = line.strip().upper()
        if text != keyword and not text.startswith(keyword + " "):
            continue
        rest = line.strip()[len(keyword):].strip()
        valued = i + 1 < len(lines) and re.match(r"^\s*[-+\d.]", lines[i + 1])
        if rest:
            if valued:
                continue
            return rest
        return lines[i + 1].strip() if valued else "True"
    return None


def sections_from_values(values: dict[str, object]) -> dict[str, list[str]]:
    """Build CPMD sections from inputset keys of the form ``&SECTION/KEYWORD LINE``.

    CPMD keywords carry their arguments in two places: inline, as part of the keyword
    line (``FUNCTIONAL BLYP``, ``POISSON SOLVER TUCKERMAN``), and on the following line
    for numeric parameters (``CUTOFF`` then ``70.``). An input set expresses both by
    putting the whole keyword line in the key and whatever follows it in the value:
    ``True`` means the keyword stands alone, anything else becomes the next line.
    """
    sections: dict[str, list[str]] = {}
    for key, value in values.items():
        if value is None or value is False:
            continue
        if "/" not in key or not key.startswith("&"):
            raise ValueError(
                f"{key!r} is not a CPMD parameter — use '&SECTION/KEYWORD', e.g. "
                "'&SYSTEM/CUTOFF'"
            )
        section, keyword = key[1:].split("/", 1)
        lines = sections.setdefault(section.upper(), [])
        lines.append(f" {keyword.strip()}")
        if value is not True:
            lines.append(f"  {value}")
    return sections


def render_cpmd_from_values(
    values: dict[str, object],
    header: list[str] | None = None,
) -> str:
    """Render a CPMD input from inputset parameters.

    Provenance goes in an ``&INFO`` section rather than in comments: CPMD echoes
    &INFO into the run output, so the input set that produced the input is printed
    next to the results it produced. The per-key origin map lives in the sidecar.
    """
    sections: dict[str, list[str]] = {}
    if header:
        sections["INFO"] = [f" {line}" for line in header]
    for name, lines in sections_from_values(values).items():
        sections.setdefault(name, []).extend(lines)
    return render_cpmd(sections)


def render_cpmd(sections: dict[str, list[str]]) -> str:
    out: list[str] = []
    for name, lines in sections.items():
        out.append(f"&{name}")
        out.extend(lines)
        out.append("&END")
        out.append("")
    return "\n".join(out)


def cpmd_values(text: str) -> dict[str, str]:
    """A CPMD input back as ``&SECTION/KEYWORD -> value`` — the inverse of the render.

    CPMD carries a keyword's argument either on the keyword line or on the line after
    it, and only the writer knows which; an indented line following a keyword is taken
    as that keyword's value, which is how ``sections_from_values`` writes them.
    """
    values: dict[str, str] = {}
    for section, lines in parse_cpmd(text).items():
        if section == "INFO":  # provenance the renderer wrote, not a parameter
            continue
        pending: str | None = None
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if pending is not None and not line[0].isalpha():
                values[f"&{section}/{pending}"] = line
                pending = None
                continue
            if pending is not None:
                values[f"&{section}/{pending}"] = "True"
            pending = line
        if pending is not None:
            values[f"&{section}/{pending}"] = "True"
    return values


def key_form(key: str) -> str:
    """A keyword as CPMD reads it: case-insensitive and whitespace-separated."""
    return " ".join(key.upper().split())


def get_keyword(lines: list[str], keyword: str) -> str | None:
    """Value on the line following `keyword` (CPMD convention)."""
    for i, line in enumerate(lines):
        if line.strip().upper().startswith(keyword.upper()):
            if i + 1 < len(lines):
                return lines[i + 1].strip()
            return ""
    return None


def has_keyword(lines: list[str], keyword: str) -> bool:
    return any(line.strip().upper().startswith(keyword.upper()) for line in lines)


# An input set's flat values are read as the sections they render. Consumers declare
# the properties of those sections they require.
declare_alias("cpmd_inp", "cpmd_input")
define_kind(
    "cpmd_input", lambda path: parse_cpmd(path.read_text()),
    REFERENCE_OUTPUT,
    normalize=lambda d: d if all(isinstance(v, list) for v in d.values())
    else sections_from_values(d),
    lookup=keyword_value,
)
#: the CPMD half of a coupled system: the wavefunction and the coordinates a stage
#: restarts from
declare_identity("restart", "geometry")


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


_BOHR_PER_ANGSTROM = 1.8897259886
def _coordinates(lines: list[str], source: str | None) -> Reading[list[tuple[float, ...]]]:
    """Read each pseudopotential's declared coordinate rows without guessing missing atoms."""
    reading = Reading([])
    lines = [line for line in lines if line.split("#", 1)[0].strip()]
    i = 0
    while i < len(lines):
        header = lines[i]
        if not header.lstrip().startswith("*"):
            reading.skip("&ATOMS", header, "unsupported atom-section row", file=source)
            i += 1
            continue
        end = next((j for j in range(i + 1, len(lines))
                    if lines[j].lstrip().startswith("*")), len(lines))
        block = lines[i + 1:end]
        i = end
        if not block or not re.match(r"\s*LMAX\s*=", block[0], re.IGNORECASE):
            reading.skip("&ATOMS", header, "pseudopotential LMAX line missing or unsupported",
                         file=source)
            continue
        count_row = block[1] if len(block) > 1 else ""
        try:
            count = int(count_row.split("#", 1)[0])
            if count < 0:
                raise ValueError("negative count")
        except ValueError:
            reading.skip("&ATOMS", count_row, "expected nonnegative atom count", file=source)
            continue
        rows = block[2:]
        if len(rows) != count:
            reading.skip("&ATOMS", rows[count] if len(rows) > count else header,
                         f"declared {count} atoms but found {len(rows)} coordinate rows",
                         file=source)
        for row in rows:
            try:
                coords = tuple(float(v) for v in row.split("#", 1)[0].split())
                if len(coords) != 3 or not all(map(math.isfinite, coords)):
                    raise ValueError("invalid coordinate")
            except ValueError:
                reading.skip("&ATOMS", row, "expected three finite coordinates", file=source)
                continue
            reading.value.append(coords)
    return reading


def qm_geometry(sections: dict[str, list[str]], *, source: str | None = None, exact: bool = False
                ) -> Reading[dict | None]:
    """QM cell (bohr) and QM-atom extent (bohr) parsed from &SYSTEM/&ATOMS.

    Reads {cell_bohr, extent_bohr, min_vacuum_bohr, n_atoms}, or None when the
    input has no CELL or no coordinates. Handles ``CELL`` (a, b/a, c/a, cosines),
    ``CELL ABSOLUTE`` (a, b, c) and the ``ANGSTROM`` unit switch. Exact extraction
    requires unique CELL/SYMMETRY declarations and explicit SYMMETRY 0.
    """
    reading: Reading[dict | None] = Reading(None)
    system = sections.get("SYSTEM", [])
    if exact:
        keys = [" ".join(line.upper().split()) for line in system]
        cells = [key for key in keys if key.startswith("CELL")]
        symmetries = [key for key in keys if key.startswith("SYMMETRY")]
        if len(cells) != 1 or symmetries != ["SYMMETRY"]:
            reading.skip("&SYSTEM", "CELL/SYMMETRY",
                         "exact conversion requires one CELL and one SYMMETRY declaration",
                         file=source)
            return reading
        if get_keyword(system, "SYMMETRY") != "0":
            reading.skip("&SYSTEM/SYMMETRY", get_keyword(system, "SYMMETRY") or "",
                         "exact conversion supports only explicit SYMMETRY 0", file=source)
            return reading
    cell_line = None
    cell_key = ""
    absolute = False
    for i, line in enumerate(system):
        up = line.strip().upper()
        if up.startswith("CELL"):
            cell_key = up
            absolute = "ABSOLUTE" in up
            if i + 1 < len(system):
                cell_line = system[i + 1]
            break
    coord_read = _coordinates(sections.get("ATOMS", []), source)
    reading.unread.extend(coord_read.unread)
    coords = coord_read.value
    if cell_line is None:
        if any(line.strip().upper().startswith("CELL") for line in system):
            reading.skip("&SYSTEM/CELL", "CELL", "cell values missing", file=source)
        return reading
    try:
        all_nums = [float(v) for v in cell_line.split()]
        if exact and (cell_key not in ("CELL", "CELL ABSOLUTE")
                      or len(all_nums) not in (3, 6) or any(all_nums[3:])):
            raise ValueError("exact conversion requires a fixed orthorhombic CELL")
        nums = all_nums[:3]
        if len(nums) < 3 or not all(math.isfinite(v) for v in nums):
            raise ValueError("invalid cell dimensions")
    except ValueError as exc:
        reading.skip("&SYSTEM/CELL", cell_line, str(exc),
                     file=source)
        return reading
    if not coords or coord_read.unread:
        return reading
    a, b, c = nums
    cell = [a, b, c] if absolute else [a, a * b, a * c]
    scale = ((1 / 0.529177210859 if exact else _BOHR_PER_ANGSTROM)
             if has_keyword(system, "ANGSTROM") else 1.0)
    cell = [v * scale for v in cell]
    extent = [
        (max(p[k] for p in coords) - min(p[k] for p in coords)) * scale for k in range(3)
    ]
    vacuum = min((cell[k] - extent[k]) / 2.0 for k in range(3))
    reading.value = {
        "cell_bohr": cell if exact else [round(v, 3) for v in cell],
        "extent_bohr": [round(v, 3) for v in extent],
        "min_vacuum_bohr": round(vacuum, 3),
        "n_atoms": len(coords),
    }

    return reading


def set_paths(sections: dict[str, list[str]], run_dir: str) -> dict[str, list[str]]:
    """Point &MIMIC PATHS at ``run_dir`` (single-path layout: count line + path line)."""
    mimic = list(sections.get("MIMIC", []))
    for i, line in enumerate(mimic):
        if line.strip().upper().startswith("PATHS") and i + 2 < len(mimic):
            mimic[i + 1] = "        1"
            mimic[i + 2] = run_dir
            break
    out = dict(sections)
    out["MIMIC"] = mimic
    return out


def paths_dir(sections: dict[str, list[str]]) -> str | None:
    """The single directory &MIMIC PATHS names, or None when it says something else.

    The value is not a parameter: it is where the two coupled programs find each
    other, so it has to be the directory the job actually runs in.
    """
    mimic = sections.get("MIMIC", [])
    for i, line in enumerate(mimic):
        if line.strip().upper().startswith("PATHS") and i + 2 < len(mimic):
            if mimic[i + 1].strip() != "1":
                return None  # several paths: not ours to rewrite
            return mimic[i + 2].strip()
    return None


_KEYWORD_LINE = re.compile(r"^\s*[A-Z][A-Z_-]")


def keyword_blocks(lines: list[str]) -> list[tuple[str, list[str]]]:
    """A section's lines as (first word of the keyword, the keyword line and the value lines
    under it). Lines before the first keyword come back under ""."""
    blocks: list[tuple[str, list[str]]] = []
    for line in lines:
        if _KEYWORD_LINE.match(line):
            blocks.append((line.split()[0].upper(), [line]))
        elif blocks:
            blocks[-1][1].append(line)
        else:
            blocks.append(("", [line]))
    return blocks


#: the sections whose lines are no keywords: &ATOMS's species and coordinates are read by
#: their own readers, &INFO is free text
UNCHECKED_SECTIONS = ("ATOMS", "INFO")


def keyword_status(sections: dict[str, list[str]], catalog: Catalog) -> list[dict]:
    """Each keyword of each section as the CPMD version's catalog sees it — unknown (a parsed
    section's parser reads no such keyword), unverified (a section whose parser the catalog
    has not read: CPMD validates it), decided by nothing the harness reasons about
    (out_of_scope), or known — what ``catalog_findings`` reads. The lines a keyword holds
    (its value lines, a block's body) are its own, never keywords."""
    from myrmidon.engines.mimic.cpmd_deck import blocks

    out = []
    for section, lines in sections.items():
        if section in UNCHECKED_SECTIONS:
            continue
        for block in blocks(section, lines, catalog):
            line = block.lines[0].strip()
            if not block.keyword or "/" in line:
                continue
            key = catalog.keyword(section, line)
            status = ("known" if _decided(key) else "out_of_scope") if key is not None \
                else catalog.reads(f"&{section}/{line}")
            out.append({"section": section, "line": line, "version": catalog.version,
                        "label": f"&{section} {line}",
                        "name": key.name if key is not None else "", "status": status})
    return out


def _decided(key) -> bool:
    """A keyword the harness reasons about: one a stage template sets, or one prepqm writes
    from the system."""
    from myrmidon.knowledge.methods import decided_keys

    name = f"{key.section}/{key.name}"
    return name in PREPQM_KEYWORDS or name in decided_keys("cpmd")


_MANUAL = "https://gitlab.com/mimic-project/cpmd/-/tree/72922c3/doc/manual/manual.tex"
#: a keyword's status in the version's catalog, as the finding it raises
KEY_CHECKS = {
    "unknown": Check(id="CPMD_KEYWORD_UNKNOWN", sources=(_MANUAL,)),
    "unverified": Check(id="CPMD_KEYWORD_UNVERIFIED", sources=(_MANUAL,)),
    "out_of_scope": Check(id="CPMD_KEYWORD_OUT_OF_SCOPE", sources=(_MANUAL,)),
}
MIMIC_BOX_MISSING = Check(id="MIMIC_BOX_MISSING", sources=(
    "https://manual.gromacs.org/2021.6/reference-manual/special/mimic-qmmm.html",))
# a coupled run whose QM cell was the QM atoms' bounding box, segfaulting in the short-range
# potential with nothing that names the cause
QM_CELL_NO_VACUUM = Check(
    id="QM_CELL_NO_VACUUM", sources=("tests/fixtures/cpmd/segfault_tight_cell.err",),
    sha256="036585f9a7d207fd68797a274712f1272efc8fd2b1a206bcb6b4dc0ff5228283", stops=True)
QM_CELL_TIGHT = Check(id="QM_CELL_TIGHT", sources=(f"{_MANUAL}#system-poisson-solver",))
RESTART_FILE_UNUSED = Check(id="CPMD_RESTART_FILE_UNUSED", sources=(f"{_MANUAL}#cpmd-restart",))
RESTRAINTS_UNDER_MIMIC = Check(id="CPMD_RESTRAINTS_UNDER_MIMIC", sources=(_MANUAL,))
MAXSTEP_UNSET = Check(id="CPMD_MAXSTEP_UNSET", sources=(f"{_MANUAL}#cpmd-maxstep",))
SCF_LIMIT_TOO_LOW = Check(id="CPMD_SCF_LIMIT_TOO_LOW", sources=(f"{_MANUAL}#cpmd-maxstep",))
CHECKS = (*KEY_CHECKS.values(), MIMIC_BOX_MISSING, QM_CELL_NO_VACUUM, QM_CELL_TIGHT,
          RESTART_FILE_UNUSED, RESTRAINTS_UNDER_MIMIC, MAXSTEP_UNSET, SCF_LIMIT_TOO_LOW)


def cpmd_findings(sections: dict[str, list[str]], catalog: Catalog,
                  restart_from: str | None = None, *, source: str = "CPMD input") -> list[Finding]:
    """What CPMD does silently with this input as it is (the restart a call names among it),
    and its keywords as the version's catalog reads them."""
    cpmd = sections.get("CPMD", [])
    geometry = qm_geometry(sections, source=source)
    geom = geometry.value or {}
    vacuum, cell = geom.get("min_vacuum_bohr"), "x".join(str(v) for v in geom.get("cell_bohr", []))
    maxstep = (get_keyword(cpmd, "MAXSTEP") or "").strip()
    optimising = has_keyword(cpmd, "WAVEFUNCTION OPTIMIZATION")
    out: list[Finding] = geometry.findings(source)
    if "MIMIC" in sections and get_keyword(sections["MIMIC"], "BOX") is None:
        out.append(MIMIC_BOX_MISSING.finding(
            "&MIMIC has no BOX line",
            means="the whole system's box is how MiMiC places the QM cell in the MM box",
            suggestion="let stage_prepare merge &MIMIC from the system qm_region wrote"))
    if vacuum is not None and vacuum < 1.0:
        out.append(QM_CELL_NO_VACUUM.finding(
            f"QM cell {cell} bohr leaves {vacuum} bohr around the QM atoms",
            means="with no vacuum around the QM region CPMD/MiMiC segfaults in the short-range "
            "potential, and says nothing that names the cause",
            suggestion="qm_region with padding_nm >= 0.3"))
    elif vacuum is not None and vacuum < 5.0:
        out.append(QM_CELL_TIGHT.finding(
            f"only {vacuum} bohr between the QM atoms and the cell wall (cell {cell} bohr)",
            means="the electron density touches the wall; the isolated-molecule Poisson solver "
            "needs several bohr of vacuum", suggestion="padding_nm >= 0.3 in qm_region"))
    if restart_from and not any(line.strip().upper().startswith("RESTART") for line in cpmd):
        out.append(RESTART_FILE_UNUSED.finding(
            f"restart_from names {restart_from}, and the input has no RESTART line",
            means="CPMD starts from scratch and ignores the file: the run is not the "
            "continuation it looks like",
            suggestion="render the input with RESTART (the continuation stages carry it), or "
            "drop restart_from"))
    if has_keyword(sections.get("ATOMS", []), "RESTRAINTS"):
        out.append(RESTRAINTS_UNDER_MIMIC.finding(
            "&ATOMS carries a CONSTRAINTS/RESTRAINTS block",
            means="in MiMiC coupled runs CPMD's native restraints have segfaulted when the "
            "restraint force is first applied, in builds without PLUMED hooks (a candidate: "
            "not yet seen again on a run here)",
            suggestion="displaced single points for geometries at chosen distances, unless the "
            "build is known to support restraints under MiMiC"))
    if not maxstep and not optimising:
        out.append(MAXSTEP_UNSET.finding(
            "&CPMD has no MAXSTEP, and the run is dynamics",
            means="CPMD runs its compiled default number of MD steps: the stage's length is not "
            "on record", assumption="CPMD's compiled default number of MD steps",
            suggestion="state the stage's steps or duration_ps in the mandate, and "
            "stage_prepare it again"))
    limit = (_first_number(maxstep) if optimising and has_keyword(cpmd, "MAXSTEP")
             else Reading(None))
    out.extend(limit.findings(source))
    if limit.value is not None and limit.value < 20:
        out.append(SCF_LIMIT_TOO_LOW.finding(
            f"a WAVEFUNCTION OPTIMIZATION run with MAXSTEP {maxstep}",
            means="MAXSTEP bounds SCF iterations here; an unconverged single point still exits "
            "0, and its forces are unusable as reference data",
            suggestion="leave maxsteps unset so CPMD uses its own SCF limit"))
    return [*out, *catalog_findings(
        keyword_status(sections, catalog), catalog, KEY_CHECKS, noun="keyword",
        unknown_means="CPMD lists it among the unknown keywords and runs without it")]


def _first_number(text: str) -> Reading[float | None]:
    reading: Reading[float | None] = Reading(None)
    try:
        value = float(text.split()[0])
        if not math.isfinite(value):
            raise ValueError("non-finite value")
        reading.value = value
    except (ValueError, IndexError):
        reading.skip("&CPMD/MAXSTEP", text, "expected a finite number")
    return reading


#: the keywords mimicpy's prepqm writes from the system and the researcher's charge: the QM
#: cell, the MiMiC paths, box and overlaps, the charge, multiplicity and spin. A stage input
#: takes these from the system input prepqm wrote, never from its method
PREPQM_KEYWORDS = frozenset({
    "SYSTEM/CELL", "SYSTEM/ANGSTROM", "MIMIC/OVERLAPS", "MIMIC/PATHS", "MIMIC/BOX",
    "SYSTEM/CHARGE", "SYSTEM/MULTIPLICITY", "CPMD/LSD"})


def apply_method(system: dict[str, list[str]], method: dict[str, list[str]],
                 catalog: Catalog | None = None) -> dict[str, list[str]]:
    """A stage's run input: the stage's purpose and method, on the system prepqm wrote once.

    A staged MiMiC run (anneal, NVE test, heat, produce) changes the purpose between stages
    and never the system, so the system input is made once from the QM selection and each
    stage takes from it ``&ATOMS`` and every keyword prepqm writes (``PREPQM_KEYWORDS``);
    every other section and keyword is the stage's own. Sections keep the system input's
    order.
    """
    from myrmidon.knowledge.catalog import load

    catalog = catalog or load("cpmd")

    def owned(section: str, line: str) -> bool:
        key = catalog.keyword(section, line) if _KEYWORD_LINE.match(line) else None
        return key is not None and f"{key.section}/{key.name}" in PREPQM_KEYWORDS

    out: dict[str, list[str]] = {}
    for name in [*system, *[n for n in method if n not in system]]:
        if name == "ATOMS":
            out[name] = list(system.get(name, []))
        elif name not in method:
            continue  # a section the stage's method does not have is not part of it
        else:
            lines = [line for _, block in keyword_blocks(method[name])
                     if not owned(name, block[0]) for line in block]
            lines += [line for _, block in keyword_blocks(system.get(name, []))
                      if owned(name, block[0]) for line in block]
            out[name] = lines
    return out


def set_spin(sections: dict[str, list[str]], charge: int, multiplicity: int
             ) -> dict[str, list[str]]:
    """The QM region's charge and spin written into its input. CPMD accepts MULTIPLICITY only
    in a spin-polarized (LSD) run and aborts in sysin otherwise, so a closed-shell singlet
    carries neither keyword (CPMD 4.3)."""
    out = dict(sections)
    out["SYSTEM"] = set_keyword(out.get("SYSTEM", []), "CHARGE", str(charge))
    cpmd = out.get("CPMD", [])
    if multiplicity > 1:
        out["SYSTEM"] = set_keyword(out["SYSTEM"], "MULTIPLICITY", str(multiplicity))
        out["CPMD"] = cpmd if has_keyword(cpmd, "LSD") else ["LSD", *cpmd]
    else:
        out["SYSTEM"] = drop_keyword(out["SYSTEM"], "MULTIPLICITY")
        out["CPMD"] = [line for line in cpmd if line.strip().upper() != "LSD"]
    return out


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
