"""Facts read from a MiMiC system's own files: the system input prepqm wrote, the elements
of the QM region, the pseudopotential each one is given, and whether CPMD will find that file.

prepqm names a pseudopotential for every element, guessing `<El>_MT_BLYP.psp` for one its
table lacks, and CPMD stops with ECPFILE NOT FOUND only after the job is scheduled; the
file is checked here, before anything is submitted.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from myrmidon.core.artifacts import sha256_file
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.mimic.cpmd_deck import atoms_species, keyword_value, section_blocks
from myrmidon.engines.mimic.cpmd_input import PREPQM_KEYWORDS, parse_cpmd, qm_geometry
from myrmidon.engines.mimic.pp_library import pp_library
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import SystemFact
from myrmidon.knowledge.chemistry import ATOMIC_NUMBERS, ELEMENTS

_ELEMENT = re.compile(r"[A-Z][a-z]?")
_COORD = re.compile(r"^[-+]?\d*\.\d+([eE][-+]?\d+)?\s+[-+]?\d*\.\d+")


def system_facts(cpmd_input: Path | None, rules: set[str] | None = None
                 ) -> Reading[dict[str, SystemFact]]:
    """What a system's CPMD input holds, by the key each fact decides: its ``&ATOMS`` block
    (rule ``qm_atoms``), every keyword prepqm writes from the system (rule ``qm_system``) and
    the QM region's size and grid (rule ``qm_size``: ``qm_atoms``, ``cell_bohr``,
    ``cutoff_ry``). ``rules`` keeps only the ones named; none without an input."""
    if cpmd_input is None:
        return Reading({})
    sections = parse_cpmd(cpmd_input.read_text())
    digest, read = sha256_file(cpmd_input), [str(cpmd_input)]
    facts: list[SystemFact] = []

    def fact(key: str, value: object, rule: str) -> None:
        if value is not None and (rules is None or rule in rules):
            facts.append(SystemFact(key=key, value=str(value), rule=rule, read=read,
                                    sha256=digest))

    fact("&ATOMS", "\n".join(sections["ATOMS"]) if "ATOMS" in sections else None, "qm_atoms")
    for keyword in sorted(PREPQM_KEYWORDS):
        fact(f"&{keyword}", keyword_value(sections, f"&{keyword}"), "qm_system")
    geometry_reading = qm_geometry(sections, source=str(cpmd_input))
    geometry = geometry_reading.value or {}
    fact("qm_atoms", geometry.get("n_atoms"), "qm_size")
    cell = geometry.get("cell_bohr")
    fact("cell_bohr", " ".join(str(v) for v in cell) if cell else None, "qm_size")
    cutoff = keyword_value(sections, "&SYSTEM/CUTOFF")
    fact("cutoff_ry", cutoff.split()[0] if cutoff else None, "qm_size")
    return Reading({f.key: f for f in facts},
                   geometry_reading.unread if rules is None or "qm_size" in rules else [])


def temperature_target(
    sections: dict[str, list[str]], *, subsystem: Literal["qm", "ions"], step: int | None,
) -> tuple[float | None, str | None]:
    """The submitted CPMD thermostat target in kelvin, or the reason it is unavailable.

    A scheduled target needs the sample's step relative to the start of the submitted
    schedule. In a coupled run a global ionic thermostat has no separate QM target.
    """
    blocks = section_blocks(sections, "CPMD")
    keys = [b.keyword for b in blocks]
    controls = {"TEMPERATURE RAMP", "NOSE IONS", "NOSE IONS LOCAL", "BERENDSEN IONS"}
    settings = {b.keyword: b.value or "" for b in blocks if b.keyword in controls}
    if sum(key in controls for key in keys) != len(settings):
        return None, "the submitted input repeats a temperature control"
    if not settings:
        return None, "the submitted input has no explicit temperature target"
    coupled = ("MIMIC" in keys or "MIMIC" in sections or "QMMM" in sections)
    if subsystem == "qm" and coupled and "NOSE IONS LOCAL" not in settings:
        return None, "the submitted input only controls the whole-system ionic temperature"
    try:
        if "NOSE IONS LOCAL" in settings:
            if len(settings) != 1:
                return None, "the submitted input mixes local and global temperature controls"
            if subsystem == "ions" and coupled:
                return None, "local thermostats do not define a whole-system ionic target"
            return _local_qm_target(sections, settings["NOSE IONS LOCAL"]), None
        if "TEMPERATURE RAMP" in settings:
            if set(settings) - {"TEMPERATURE RAMP", "BERENDSEN IONS"}:
                return None, "the submitted temperature ramp has conflicting controls"
            if step is None or step < 0:
                return None, "the sample's step within the submitted temperature ramp is unknown"
            start, end, rate = _positive_numbers(settings["TEMPERATURE RAMP"])
            if keys.count("TIMESTEP") != 1:
                return None, "the submitted temperature ramp needs one explicit timestep"
            timestep, = _positive_numbers(keyword_value(sections, "&CPMD/TIMESTEP") or "")
            change = min(abs(end - start), rate * timestep * step)
            return start + math.copysign(change, end - start), None
        if len(settings) == 1:
            target, _ = _positive_numbers(next(iter(settings.values())))
            return target, None
    except (ValueError, OverflowError) as exc:
        # No data lost: the caller records the unavailable target and its cause with the sample.
        return None, f"the submitted thermostat target or atom ranges are unreadable: {exc}"
    return None, "the submitted input has conflicting ionic temperature controls"


def _positive_numbers(text: str) -> list[float]:
    numbers = [float(word.replace("D", "E").replace("d", "e")) for word in text.split()]
    if any(not math.isfinite(number) or number <= 0 for number in numbers):
        raise ValueError("expected positive finite values")
    return numbers


def _local_qm_target(sections: dict[str, list[str]], value: str) -> float:
    elements = qm_elements(sections)
    n_qm = sum(elements.values()) if elements else 0
    rows = value.splitlines()
    if not n_qm or not rows:
        raise ValueError("missing QM atoms or local thermostat ranges")
    chain_count = int(rows[0])
    if not 0 < chain_count < len(rows) - 1:
        raise ValueError("missing local thermostat chains")
    chains = [_positive_numbers(row) for row in rows[1:chain_count + 1]]
    ranges = []
    for row in rows[chain_count + 2:]:
        chain, first, last = map(int, row.split())
        ranges.append((first, last, chain))
    if any(len(chain) != 2 for chain in chains) or int(rows[chain_count + 1]) != len(ranges):
        raise ValueError("incomplete local thermostat")
    covered = 0
    targets = set()
    qm_chains = set()
    for first, last, chain in sorted(ranges):
        if not (1 <= chain <= chain_count and 1 <= first <= last):
            raise ValueError("invalid local thermostat range")
        if first <= n_qm:
            if first != covered + 1 or last > n_qm:
                raise ValueError("local thermostat ranges do not isolate the QM atoms")
            covered = last
            qm_chains.add(chain)
            targets.add(chains[chain - 1][0])
        elif chain in qm_chains:
            raise ValueError("one thermostat chain covers both QM and MM atoms")
    if covered != n_qm or len(targets) != 1:
        raise ValueError("no single target for the QM subsystem")
    return targets.pop()


def qm_pseudopotentials(sections: dict[str, list[str]]) -> dict[str, str]:
    """pseudopotential file -> element, for each species line (`*FILE …`) of &ATOMS."""
    out: dict[str, str] = {}
    for line in atoms_species(sections):
        s = line.strip()
        if s.startswith("*") and len(s) > 1:
            name = s[1:].split()[0]
            m = _ELEMENT.match(name)
            out[name] = m.group(0) if m else name
    return out


#: the transition metals and lanthanides with open d or f shells (group 12, d10, is closed):
#: a region holding one has no spin state its electron count decides
OPEN_SHELL = ({*ELEMENTS[20:29], *ELEMENTS[38:47], *ELEMENTS[56:79]}
              - {"Zn", "Cd", "Hg"})


def qm_elements(sections: dict[str, list[str]]) -> dict[str, int] | None:
    """element -> number of QM atoms, read from &ATOMS: each species line (`*FILE …`, the
    element the file name's first part), its LMAX line, then the count of the coordinates
    that follow. None when any line cannot be read so — an element not named, a count not
    given, counts that do not add up to the coordinate lines: a count read wrongly is a
    spin state guessed."""
    out: dict[str, int] = {}
    element, coords, counted = None, 0, 0
    for line in atoms_species(sections):
        s = line.strip()
        if s.startswith("*") and len(s) > 1:
            if element is not None:
                return None  # a species whose count never came
            name = s[1:].split()[0].split("_")[0].split(".")[0].capitalize()
            if name not in ELEMENTS:
                return None
            element = name
        elif element is not None and not s.upper().startswith(("LMAX", "LOC", "SKIP")):
            first = s.split()[0] if s.split() else ""
            if not first.isdigit():
                return None
            out[element] = out.get(element, 0) + int(first)
            counted += int(first)
            element = None
        elif element is None and _COORD.match(s):
            coords += 1
    if element is not None or not out or counted != coords:
        return None
    return out


def electron_count(sections: dict[str, list[str]], charge: int) -> int | None:
    """The QM region's all-electron count at this charge; None when &ATOMS cannot be read
    atom by atom."""
    counts = qm_elements(sections)
    if counts is None:
        return None
    return sum(ATOMIC_NUMBERS[e] * n for e, n in counts.items()) - charge


def spin_state(sections: dict[str, list[str]], charge: int) -> tuple[int | None, str]:
    """(the multiplicity the QM region's electrons decide, why) — 1 for an even count with
    no open-shell metal — or (None, what leaves it open): an odd count, an open-shell metal,
    or atoms this input does not list readably. The count is all-electron: its parity is the
    valence electrons' for pseudopotentials with closed-shell cores."""
    counts = qm_elements(sections)
    if counts is None:
        return None, "the input's &ATOMS cannot be read atom by atom"
    metals = sorted(set(counts) & OPEN_SHELL)
    if metals:
        return None, f"the QM region holds {', '.join(metals)}, whose spin state is chemistry"
    electrons = electron_count(sections, charge)
    if electrons % 2:
        return None, (f"{electrons} electrons (all-electron count): an odd count is a "
                      "doublet or a higher state")
    return 1, (f"{electrons} electrons (all-electron count), no open-shell metal: a "
               "closed-shell singlet")


def species_lmax(sections: dict[str, list[str]]) -> dict[str, str]:
    """Element -> the LMAX= its species line gives, read from &ATOMS; several species of one
    element, the highest channel."""
    order = "SPDF"
    out: dict[str, str] = {}
    element = None
    for line in atoms_species(sections):
        s = line.strip()
        if s.startswith("*") and len(s) > 1:
            element = s[1:].split()[0].split("_")[0].split(".")[0].capitalize()
        elif element is not None and s.upper().startswith("LMAX"):
            word = s.split("=", 1)[-1].strip().upper()[:1]
            if element not in out or order.find(word) > order.find(out[element]):
                out[element] = word
            element = None
    return out


def heavy_species_all_s(sections: dict[str, list[str]]) -> list[str]:
    """The non-hydrogen species whose nonlocal pseudopotential stops at LMAX=S."""
    return sorted(e for e, lmax in species_lmax(sections).items()
                  if lmax == "S" and e not in ("H", "He"))


def pp_findings(sections: dict[str, list[str]], run_dir: Path | None,
                environ: Mapping[str, str] = os.environ) -> tuple[list[Finding], bool]:
    """A QM element whose pseudopotential CPMD would not find: in the library, then in the
    run directory, as CPMD looks. Returns the findings and whether the check could run
    (it cannot without a library path)."""
    library = pp_library(environ)
    if library is None:
        return [], False
    out = []
    for name, element in qm_pseudopotentials(sections).items():
        if (library / name).is_file() or (run_dir is not None and (run_dir / name).is_file()):
            continue
        out.append(Precondition(
            id="QM_ELEMENT_NOT_COVERED",
            message=f"{element} in the QM region is given the pseudopotential {name}, which "
            f"neither {library} nor the run directory holds; CPMD would stop with ECPFILE "
            "NOT FOUND after the job starts",
            suggestion=f"qm_region with pp_info naming a {element} potential of the method's "
            "family"))
    return out, True


def system_requirements(regime: str, facts: dict) -> list[Finding]:
    """The coupled engine represents the full periodic cell by three orthogonal lengths."""
    box = facts.get("box_shape")
    if regime != "qmmm" or box is None or box.value in ("cubic", "rectangular"):
        return []
    unknown = box.value == "unknown"
    kind = Finding if unknown else Precondition
    return [kind(
        id="QMMM_BOX_UNKNOWN" if unknown else "QMMM_BOX_NOT_RECTANGULAR",
        message=f"the coupled stage needs a rectangular periodic box; read {box.value}",
        suggestion=("supply a structure with a readable periodic box" if unknown else
                    'system_build with rebox_from=<the equilibrated structure>, box_type="cubic"'),
        sources=["https://gitlab.com/mimic-project/cpmd/-/tree/72922c3/"
                 "doc/manual/manual.tex#mimic-box"],
        needs=["structure"],
    )]
