"""CPMD input parsing and patching, and a coupled stage's input composed on the system input
prepqm wrote.

CPMD inputs are &SECTION ... &END blocks with keyword lines whose values sit on the
following line(s)."""

from __future__ import annotations

import math
import re

from myrmidon.core.contracts import Property, declare_alias, declare_identity, define_kind
from myrmidon.core.validation import Check, Finding
from myrmidon.engines.mimic.cpmd_deck import (
    Block,
    atoms_species,
    blocks,
    deck_values,
    drop_keyword,
    find_block,
    has_keyword,
    keyword_identity,
    keyword_value,
    replace_block,
    scan_sections,
    section_blocks,
    sections_from_values,
    set_keyword,
    split_atoms,
    value_line,
)
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import Catalog, catalog_findings


def parse_cpmd(text: str, *, unique: bool = False) -> dict[str, list[str]]:
    """Split native sections (``cpmd_deck.scan_sections``); unique mode refuses ambiguous
    sections for state derivation."""
    lines = text.splitlines()
    scan = scan_sections(lines)
    names = [section.name for section in scan.sections]
    if unique:
        if scan.stray_ends:
            raise ValueError("source has an unmatched section end")
        if scan.nested or len(set(names)) != len(names):
            raise ValueError("source has a repeated or nested section")
        if scan.sections and scan.sections[-1].end is None:
            raise ValueError(f"source has an unclosed section: {names[-1]}")
    sections: dict[str, list[str]] = {}
    for section in scan.sections:
        sections.setdefault(section.name, []).extend(
            line.rstrip() for line in lines[section.start:section.end])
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
    """A CPMD input back as ``&SECTION/KEYWORD -> value``: the inverse of the render
    (``cpmd_deck.deck_values``)."""
    return deck_values(parse_cpmd(text))


def reference_output(sections: dict) -> tuple[bool, list[Finding]]:
    """Whether the CPMD input asks for QM/MM reference forces (&CPMD FORCE_MATCHING)."""
    return has_keyword(sections, "CPMD", "FORCE_MATCHING"), []


#: a CPMD input that writes reference forces for each frame it computes
REFERENCE_OUTPUT = Property("fm_reference", reference_output)


def reference_pace(sections: dict) -> int | None:
    """The steps between the reference forces a CPMD input writes: the line under
    &CPMD FORCE_MATCHING, which CPMD reads as one integer (control_utils.mod.F90); None for an
    input that writes none or states no integer."""
    from myrmidon.engines.mimic.cpmd_deck import value_line

    line = value_line(sections, "CPMD", "FORCE_MATCHING")
    word = (line or "").split()[:1]
    return int(word[0]) if word and word[0].isdigit() else None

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
    found = section_blocks(sections, "SYSTEM")
    cells = [b for b in found if b.keyword.startswith("CELL")]
    if exact:
        symmetries = [b.keyword for b in found if b.keyword.startswith("SYMMETRY")]
        if len(cells) != 1 or symmetries != ["SYMMETRY"]:
            reading.skip("&SYSTEM", "CELL/SYMMETRY",
                         "exact conversion requires one CELL and one SYMMETRY declaration",
                         file=source)
            return reading
        if value_line(sections, "SYSTEM", "SYMMETRY") != "0":
            reading.skip("&SYSTEM/SYMMETRY", value_line(sections, "SYSTEM", "SYMMETRY") or "",
                         "exact conversion supports only explicit SYMMETRY 0", file=source)
            return reading
    cell_key = cells[0].keyword if cells else ""
    absolute = "ABSOLUTE" in cell_key.split()
    cell_line = next((line for line in cells[0].value_lines if line.strip()), None) \
        if cells else None
    coord_read = _coordinates(atoms_species(sections), source)
    reading.unread.extend(coord_read.unread)
    coords = coord_read.value
    if cell_line is None:
        if cells:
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
             if has_keyword(sections, "SYSTEM", "ANGSTROM") else 1.0)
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
    block = find_block(sections, "MIMIC", "PATHS")
    if block is None:
        return dict(sections)
    # CPMD reads the path row whole (mimic_wrapper.mod.F90 read(fmt='(a)')) and MiMiC hands it
    # on trimmed only on the right: the row is the path, from its first column
    return replace_block(sections, "MIMIC", "PATHS", [block.lines[0], "  1", run_dir])


def paths_dir(sections: dict[str, list[str]]) -> str | None:
    """The single directory &MIMIC PATHS names, or None when it says something else.

    The value is not a parameter: it is where the two coupled programs find each
    other, so it has to be the directory the job actually runs in.
    """
    block = find_block(sections, "MIMIC", "PATHS")
    rows = [line.strip() for line in block.value_lines if line.strip()] if block else []
    if len(rows) < 2 or rows[0] != "1":
        return None  # several paths, or none: not ours to rewrite
    return rows[1]


#: the sections whose lines are no keywords: &ATOMS's species and coordinates are read by
#: their own readers, &INFO is free text
UNCHECKED_SECTIONS = ("ATOMS", "INFO")


def keyword_status(sections: dict[str, list[str]], catalog: Catalog) -> list[dict]:
    """Each keyword of each section as the CPMD version's catalog sees it — unknown (a parsed
    section's parser reads no such keyword), unverified (a section whose parser the catalog
    has not read: CPMD validates it), decided by nothing the harness reasons about
    (out_of_scope), or known — what ``catalog_findings`` reads. The lines a keyword holds
    (its value lines, a block's body) are its own, never keywords."""
    out = []
    for section, lines in sections.items():
        if section in UNCHECKED_SECTIONS:
            continue
        for block in blocks(section, lines, catalog):
            line = block.lines[0].strip()
            if not block.keyword or "/" in line:
                continue
            key = catalog.keyword(section, line)
            status = ("known" if _decided(catalog, section, line) else "out_of_scope") \
                if key is not None \
                else catalog.reads(f"&{section}/{line}")
            out.append({"section": section, "line": line, "version": catalog.version,
                        "label": f"&{section} {line}",
                        "name": key.name if key is not None else "", "status": status})
    return out


def _decided(catalog: Catalog, section: str, line: str) -> bool:
    """A keyword the harness reasons about: one a stage template sets, or one prepqm writes
    from the system, by its identity (``Catalog.identity``)."""
    from myrmidon.knowledge.methods import decided_keys

    name = catalog.identity(f"&{section}/{line}")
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
#: bohr between the QM atoms and the QM cell's wall under which each of the two is raised:
#: the vacuum of the recorded crash, and the manual's for the isolated cell's Poisson solver
NO_VACUUM_BOHR, TIGHT_VACUUM_BOHR = 1.0, 5.0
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
    geometry = qm_geometry(sections, source=source)
    geom = geometry.value or {}
    vacuum, cell = geom.get("min_vacuum_bohr"), "x".join(str(v) for v in geom.get("cell_bohr", []))
    maxstep = (value_line(sections, "CPMD", "MAXSTEP") or "").strip()
    # a keyword by its identity, however the input spells it: OPTIMIZE WAVEFUNCTION and
    # WAVEFUNCTION OPTIMIZATION are one, as PROPERTIES and PROPERTY are
    identities = {catalog.identity(f"&CPMD/{block.keyword}")
                  for block in section_blocks(sections, "CPMD", catalog) if block.keyword}
    optimising = "CPMD/OPTIMIZE WAVEFUNCTION" in identities
    properties = "CPMD/PROPERTIES" in identities
    out: list[Finding] = geometry.findings(source)
    if "MIMIC" in sections and value_line(sections, "MIMIC", "BOX") is None:
        out.append(MIMIC_BOX_MISSING.finding(
            "&MIMIC has no BOX line",
            means="the whole system's box is how MiMiC places the QM cell in the MM box",
            suggestion="stage_prepare the stage"))
    if vacuum is not None and vacuum < NO_VACUUM_BOHR:
        out.append(QM_CELL_NO_VACUUM.finding(
            f"QM cell {cell} bohr leaves {vacuum} bohr around the QM atoms",
            means="with no vacuum around the QM region CPMD/MiMiC segfaults in the short-range "
            "potential, and says nothing that names the cause",
            suggestion="qm_region with a larger padding_nm"))
    elif vacuum is not None and vacuum < TIGHT_VACUUM_BOHR:
        out.append(QM_CELL_TIGHT.finding(
            f"only {vacuum} bohr between the QM atoms and the cell wall (cell {cell} bohr)",
            suggestion="qm_region with a larger padding_nm"))
    if restart_from and not has_keyword(sections, "CPMD", "RESTART"):
        out.append(RESTART_FILE_UNUSED.finding(
            f"restart_from names {restart_from}, and the input has no RESTART line",
            means="CPMD starts from scratch and ignores the file: the run is not the "
            "continuation it looks like",
            suggestion="a continuation stage, which carries RESTART, or no restart_from"))
    if any(block.keyword.startswith("CONSTRAINTS") and any(
            line.split()[:1] == ["RESTRAINTS"] for line in map(str.upper, block.lines))
           for block in section_blocks(sections, "ATOMS")):
        out.append(RESTRAINTS_UNDER_MIMIC.finding(
            "&ATOMS carries a CONSTRAINTS/RESTRAINTS block",
            means="in MiMiC coupled runs CPMD's native restraints have segfaulted when the "
            "restraint force is first applied, in builds without PLUMED hooks (a candidate: "
            "not yet seen again on a run here)",
            suggestion="displaced single points at the chosen distances"))
    if not maxstep and not optimising and not properties:
        out.append(MAXSTEP_UNSET.finding(
            "&CPMD has no MAXSTEP, and the run is dynamics",
            assumption="CPMD's compiled default number of MD steps",
            suggestion="the stage's steps or duration_ps in the mandate"))
    limit = (_first_number(maxstep) if optimising and has_keyword(sections, "CPMD", "MAXSTEP")
             else Reading(None))
    out.extend(limit.findings(source))
    if limit.value is not None and limit.value < 20:
        out.append(SCF_LIMIT_TOO_LOW.finding(
            f"a WAVEFUNCTION OPTIMIZATION run with MAXSTEP {maxstep}",
            means="MAXSTEP bounds SCF iterations here; an unconverged single point still exits "
            "0, and its forces are unusable as reference data",
            suggestion="maxsteps unset: CPMD's own SCF limit"))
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


# A coupled stage's CPMD input composed from the system input prepqm wrote once: the stage's
# purpose and method on it, and the region's charge and spin.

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
    out = set_keyword(sections, "SYSTEM", "CHARGE", str(charge))
    if multiplicity > 1 or lsd:
        out = set_keyword(out, "SYSTEM", "MULTIPLICITY", str(multiplicity))
        if not has_keyword(out, "CPMD", "LSD"):
            out["CPMD"] = [" LSD", *out.get("CPMD", [])]
        return out
    return drop_keyword(drop_keyword(out, "SYSTEM", "MULTIPLICITY"), "CPMD", "LSD")
