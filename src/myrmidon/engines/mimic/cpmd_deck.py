"""A CPMD section as CPMD reads it: keyword blocks, each its keyword line and every line that
belongs to it, kept as written.

A keyword's value is the lines under it up to the next keyword line (``CUTOFF`` then
``70.``; ``NOSE IONS LOCAL`` then its count, one row per thermostat, the count of atom ranges
and one row per range). A block keyword's value is every line up to its own END line
(``CONSTRAINTS`` ... ``END CONSTRAINTS``, ``EMPIRICAL CORRECTION`` ... ``END EMPIRICAL
CORRECTION``), whatever those lines hold. In
``&ATOMS`` the species blocks (``*FILE``, its ``LMAX`` line, its count, its coordinate rows)
come first and keyword sub-blocks after them.

On that one block model: a keyword's value read, written and changed; a caller's keys set
in a supplied input as recorded byte splices; and the ``&MIMIC`` OVERLAPS map from QM atom
order to MM atom IDs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from myrmidon.core.artifacts import Splice
from myrmidon.engines.reading import Reading
from myrmidon.knowledge.catalog import Catalog

#: a line that opens a keyword: CPMD keywords are words of capital letters
KEYWORD_LINE = re.compile(r"^\s*[A-Z][A-Z_-]")


#: the keyword that states how many steps a run goes
LENGTH_KEYS = ("&CPMD/MAXSTEP",)


def key_form(key: str) -> str:
    """A keyword as CPMD reads it: case-insensitive and whitespace-separated."""
    return " ".join(key.upper().split())


def key_section(key: str) -> str:
    """The section a ``&SECTION/KEYWORD`` key of a deck's values is in: ``&CPMD`` for
    ``&CPMD/MAXSTEP``."""
    return key.split("/", 1)[0] if key.startswith("&") and "/" in key else ""


_SECTION_RE = re.compile(r"^\s*&(\w+)", re.IGNORECASE)
_END_RE = re.compile(r"^\s*&END", re.IGNORECASE)


@dataclass(frozen=True)
class Section:
    """One section of an input's lines: its name, its body's first line and its &END line
    (None when the input ends first)."""

    name: str
    start: int
    end: int | None


@dataclass(frozen=True)
class SectionScan:
    """An input's sections in order, and what does not nest: a section head inside a
    section (read as a line of it), an &END outside one (ignored)."""

    sections: tuple[Section, ...]
    nested: tuple[int, ...] = ()
    stray_ends: tuple[int, ...] = ()


def scan_sections(lines: list[str]) -> SectionScan:
    """The one reading of where an input's sections are, by line index."""
    found, nested, stray = [], [], []
    current: tuple[str, int] | None = None
    for i, line in enumerate(lines):
        if _END_RE.match(line):
            if current is None:
                stray.append(i)
            else:
                found.append(Section(current[0], current[1], i))
            current = None
            continue
        head = _SECTION_RE.match(line)
        if head and current is None:
            current = (head.group(1).upper(), i + 1)
        elif head:
            nested.append(i)
    if current is not None:
        found.append(Section(current[0], current[1], None))
    return SectionScan(tuple(found), tuple(nested), tuple(stray))

@dataclass(frozen=True)
class Block:
    """One keyword and the lines that belong to it, as written: the keyword line first, then
    its value lines, then (a block keyword's) its END line. ``keyword`` is "" for the lines
    before a section's first keyword."""

    keyword: str
    lines: tuple[str, ...]
    closed: bool = False  # the last line is the keyword's own END line

    @property
    def value_lines(self) -> tuple[str, ...]:
        body = self.lines[1:-1] if self.closed else self.lines[1:]
        return body if self.keyword else self.lines

    @property
    def value(self) -> str | None:
        """The value lines, stripped and joined by newlines; None when there are none."""
        body = [line.strip() for line in self.value_lines]
        while body and not body[-1]:
            body.pop()
        return "\n".join(body) if body else None


def _end_of(lines: list[str], start: int, opener: str) -> int | None:
    """The index of the END line closing the keyword at ``start``: ``END`` and the opening
    words of its keyword (``END EMPIRICAL CORRECTION``, or the catalogued name's words)."""
    words = opener.split()
    for j in range(start + 1, len(lines)):
        text = key_form(lines[j])
        if text.startswith("END ") and any(text == "END " + " ".join(words[:n])
                                           for n in range(len(words), 0, -1)):
            return j
    return None


#: the keywords whose value line the manual allows to be a word (doc/manual/manual.tex:5420,
#: SYMMETRY by its number or its name): such a line under one is its value
WORD_VALUED = frozenset({"SYSTEM/SYMMETRY"})


def _opens(section: str, line: str, last: Block | None, catalog: Catalog) -> bool:
    """Whether a line opens a keyword. A line the catalog reads as a keyword of the section
    does; in a section the catalog indexes, a capitalised line it does not read is a row of
    numbers led by a word (``TYPE1 0. 0. 0.``) or the value of a ``WORD_VALUED`` keyword just
    above it (``SYMMETRY`` then ``ORTHORHOMBIC``), and otherwise a keyword the catalog lacks;
    in a section it does not index, any capitalised line opens one."""
    if not KEYWORD_LINE.match(line):
        return False
    if catalog.keyword(section, line) is not None:
        return True
    if not catalog.indexes(section):
        return True
    follows = (last is not None and last.keyword and not last.closed and len(last.lines) == 1
               and keyword_identity(section, last.lines[0], catalog) in WORD_VALUED)
    numbers = any(re.match(r"^[-+]?\d*\.?\d", word) for word in line.split()[1:])
    return not (follows or numbers) or key_form(line).startswith("END ")


def blocks(section: str, lines: list[str], catalog: Catalog | None = None) -> list[Block]:
    """A section's lines as keyword blocks, in order. A keyword the catalog marks a block, or
    one a later line of the section closes with ``END`` and its words, holds every line to
    that END line; any other keyword holds the lines that do not open a keyword
    (``_opens``)."""
    catalog = catalog_or_default(catalog)
    out: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if section == "ATOMS" and line.lstrip().startswith("*"):  # a species ends a keyword
            out.append(Block("", (line,)))
            i += 1
            continue
        if not _opens(section, line, out[-1] if out else None, catalog):
            if out and out[-1].keyword and not out[-1].closed:
                out[-1] = Block(out[-1].keyword, (*out[-1].lines, line))
            elif out and not out[-1].keyword:
                out[-1] = Block("", (*out[-1].lines, line))
            else:
                out.append(Block("", (line,)))
            i += 1
            continue
        entry = catalog.keyword(section, line)
        opener = key_form(entry.name if entry is not None and entry.block else line)
        end = _end_of(lines, i, opener)
        if end is not None:
            out.append(Block(key_form(line), tuple(lines[i:end + 1]), closed=True))
            i = end + 1
            continue
        out.append(Block(key_form(line), (line,)))
        i += 1
    return out


def catalog_or_default(catalog: Catalog | None) -> Catalog:
    """The catalog given, else the shipped CPMD one."""
    from myrmidon.knowledge.catalog import load

    return catalog or load("cpmd")


def split_atoms(lines: list[str], catalog: Catalog | None = None
                ) -> tuple[list[str], list[str]]:
    """(&ATOMS's species lines, its keyword sub-block lines): a line the catalog reads as an
    &ATOMS keyword (CONSTRAINTS, ISOTOPE, DUMMY ATOMS) opens the sub-blocks, which run to the
    next species line (``*FILE``); an END-closed block runs to its END line whatever it holds."""
    catalog = catalog_or_default(catalog)
    species: list[str] = []
    sub: list[str] = []
    in_sub, i = False, 0
    while i < len(lines):
        line = lines[i]
        if line.lstrip().startswith("*"):
            in_sub = False
            species.append(line)
            i += 1
            continue
        entry = catalog.keyword("ATOMS", line) if KEYWORD_LINE.match(line) else None
        if entry is None:
            (sub if in_sub else species).append(line)
            i += 1
            continue
        in_sub = True
        end = _end_of(lines, i, key_form(entry.name if entry.block else line))
        stop = (end + 1) if end is not None else i + 1
        sub.extend(lines[i:stop])
        i = stop
    return species, sub


def atoms_species(sections: dict[str, list[str]]) -> list[str]:
    """The species lines of an input's &ATOMS, its keyword sub-blocks left out: what every
    reader of pseudopotentials, counts and coordinates reads."""
    return split_atoms(sections.get("ATOMS", []))[0]


def section_blocks(sections: dict[str, list[str]], section: str,
                   catalog: Catalog | None = None) -> list[Block]:
    """A section's keyword blocks; for &ATOMS, its keyword sub-blocks."""
    lines = sections.get(section, [])
    if section == "ATOMS":
        lines = split_atoms(lines, catalog)[1]
    return blocks(section, lines, catalog)


def keyword_identity(section: str, line: str, catalog: Catalog | None = None) -> str:
    """One name for a keyword line however CPMD lets it be spelled
    (``knowledge/catalog.py::Catalog.identity``)."""
    return catalog_or_default(catalog).identity(f"&{section}/{line}")


# A CPMD input's keywords read, written and changed as values, through the one block model
# above.
def keyword_value(sections: dict[str, list[str]], key: str) -> str | None:
    """What a CPMD input sets for ``&SECTION/KEYWORD``, as written: its value lines joined by
    newlines (``CUTOFF`` then ``70.``; a block's body), else the words after the keyword on a
    line that holds no value lines (``FUNCTIONAL BLYP``), else ``True`` for a keyword that
    stands alone; None when the section has no such keyword. A line with more words and value
    lines under it is a longer keyword (``TEMPERATURE RAMP``), not this one."""
    if not key.startswith("&") or "/" not in key:
        return None
    section, keyword = key[1:].split("/", 1)
    keyword = key_form(keyword)
    for block in section_blocks(sections, section.upper()):
        if block.keyword != keyword and not block.keyword.startswith(keyword + " "):
            continue
        rest = block.lines[0].split()[len(keyword.split()):]
        if rest:
            if block.value is not None:
                continue
            return " ".join(rest)
        return block.value if block.value is not None else "True"
    return None


def deck_values(sections: dict[str, list[str]]) -> dict[str, str]:
    """A CPMD input's sections back as ``&SECTION/KEYWORD -> value``, the inverse of
    ``sections_from_values``: each keyword block by its keyword line as written, its value
    lines joined by newlines, ``True`` for a keyword with none. &INFO is provenance the
    renderer wrote, and &ATOMS's species are the system's, never parameters."""
    out: dict[str, str] = {}
    for section in sections:
        if section == "INFO":
            continue
        for block in section_blocks(sections, section):
            if block.keyword:
                out[f"&{section}/{block.lines[0].strip()}"] = block.value or "True"
    return out


def _value_lines(value: object) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value]
    return [line.strip() for line in str(value).strip("\n").split("\n")]


def keyword_lines(section: str, keyword: str, value: object,
                  catalog: Catalog | None = None) -> list[str]:
    """A keyword as written into its section: its line, then its value lines (``True``, or
    the ``"True"`` ``deck_values`` reads a keyword alone as: none;
    a list or a string of several lines: one line each), then for a catalogued block keyword
    its END line when the value does not end with one."""
    lines = [f" {keyword.strip()}"]
    if value is True or value == "True":  # a keyword alone, as written or as read back
        return lines
    body = _value_lines(value)
    lines += [f"  {line}" for line in body]
    entry = catalog_or_default(catalog).keyword(section, keyword)
    if entry is not None and entry.block and not (body and key_form(body[-1]).startswith(
            "END ")):
        lines.append(f" END {entry.name}")
    return lines


def sections_from_values(values: dict[str, object],
                         catalog: Catalog | None = None) -> dict[str, list[str]]:
    """CPMD sections from input-set keys of the form ``&SECTION/KEYWORD LINE``: the whole
    keyword line in the key, whatever follows it in the value (``keyword_lines``); None or
    False leaves the keyword out."""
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
        sections.setdefault(section.upper(), []).extend(
            keyword_lines(section.upper(), keyword, value, catalog))
    return sections


def _named(block: Block, keyword: str) -> bool:
    """Whether a block's keyword is ``keyword`` or begins with its words (``RESTART`` for
    ``RESTART WAVEFUNCTION COORDINATES``)."""
    words = key_form(keyword)
    return bool(block.keyword) and (block.keyword == words
                                    or block.keyword.startswith(words + " "))


def find_block(sections: dict[str, list[str]], section: str, keyword: str) -> Block | None:
    """The first block of ``section`` whose keyword is ``keyword`` or begins with its words."""
    return next((b for b in section_blocks(sections, section) if _named(b, keyword)), None)


def has_keyword(sections: dict[str, list[str]], section: str, keyword: str) -> bool:
    return find_block(sections, section, keyword) is not None


def value_line(sections: dict[str, list[str]], section: str, keyword: str) -> str | None:
    """The first value line of a keyword's block, stripped; "" for a keyword alone, None for
    one the section does not state."""
    block = find_block(sections, section, keyword)
    if block is None:
        return None
    lines = [line.strip() for line in block.value_lines if line.strip()]
    return lines[0] if lines else ""


def replace_block(sections: dict[str, list[str]], section: str, keyword: str,
              new: list[str]) -> dict[str, list[str]]:
    """``sections`` with every block of ``section`` named ``keyword`` replaced by ``new`` at
    the first one's place (appended when there is none)."""
    out = dict(sections)
    found = blocks(section, list(sections.get(section, [])))
    lines: list[str] = []
    placed = False
    for block in found:
        if _named(block, keyword):
            if not placed:
                lines += new
                placed = True
            continue
        lines += block.lines
    out[section] = lines if placed else [*lines, *new]
    return out


def set_keyword(sections: dict[str, list[str]], section: str, keyword: str,
                value: object) -> dict[str, list[str]]:
    """``sections`` with the keyword's block written as ``keyword_lines`` states it."""
    return replace_block(sections, section, keyword, keyword_lines(section, keyword, value))


def drop_keyword(sections: dict[str, list[str]], section: str,
                 keyword: str) -> dict[str, list[str]]:
    """``sections`` without the keyword's blocks."""
    return replace_block(sections, section, keyword, [])


# A supplied CPMD input with a caller's keys set in it as byte splices: every byte outside
# the keyword blocks a key replaces stays as supplied, line endings and comments included, and
# each splice is recorded so the result can be replayed from the approved bytes.

#: the keys the run's execution owns: where the coupled programs meet is the job's directory
EXECUTION_KEYS = frozenset({"MIMIC/PATHS"})


@dataclass
class _Change:
    """The lines replacing ``lines[start:stop]``, and the keys that set them."""

    stop: int
    new: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)


def _sections(lines: list[str]) -> dict[str, list[Section]]:
    """Each section by name, in file order (``scan_sections``); raises ValueError
    for one that does not nest or close."""
    scan = scan_sections([line.rstrip("\r\n") for line in lines])
    if scan.nested:
        raise ValueError(f"a section head inside a section at line {scan.nested[0] + 1}")
    found: dict[str, list[Section]] = {}
    for section in scan.sections:
        if section.end is None:
            raise ValueError(f"&{section.name} has no &END")
        found.setdefault(section.name, []).append(section)
    return found


def _bytes(lines: list[str]) -> bytes:
    return "".join(lines).encode("utf-8", "surrogateescape")


def _ending(lines: list[str], at: int) -> str:
    """The line ending of the line before ``at`` (the file's first line's at its start)."""
    near = lines[max(at - 1, 0)] if lines else "\n"
    return "\r\n" if near.endswith("\r\n") else "\n"


def override_splices(content: bytes, overrides: dict[str, object],
                     catalog: Catalog | None = None) -> list[Splice]:
    """The splices that set ``overrides`` (``&SECTION/KEYWORD -> value``, as an input set
    states them) in a supplied input: the keyword block of the same identity replaced (its
    keyword line kept when spelled the same), removed for None or False, added before its
    section's &END, or a section of its own at the end; a removal of what the input does not
    state changes nothing. Raises ValueError for a key with no single place to go: a repeated
    section or keyword, two keys of one keyword, a section with no &END, a key the job's
    execution owns."""
    lines = content.decode("utf-8", "surrogateescape").splitlines(keepends=True)
    sections = _sections(lines)
    changes: dict[int, _Change] = {}
    added: dict[str, _Change] = {}
    named: set[str] = set()
    for key, value in overrides.items():
        if not key.startswith("&") or "/" not in key:
            raise ValueError(f"{key!r} is no CPMD key: write &SECTION/KEYWORD")
        section, keyword = key[1:].split("/", 1)
        section = section.strip().upper()
        name = keyword_identity(section, keyword, catalog)
        if name.split(" ")[0] in EXECUTION_KEYS:
            raise ValueError(f"{key}: the job's execution writes it")
        if name in named:
            raise ValueError(f"{key}: another key of the call sets the same keyword")
        named.add(name)
        removed = value is None or value is False
        written = [] if removed else keyword_lines(section, keyword, value, catalog)
        spans = sections.get(section, [])
        if len(spans) > 1:
            raise ValueError(f"{key}: the input holds &{section} more than once")
        if not spans:
            if not removed:
                change = added.setdefault(section, _Change(0))
                change.new += written
                change.keys.append(key)
            continue
        hit = _hit(lines, spans[0], section, name, key, catalog)
        if hit is None:
            if not removed:
                change = changes.setdefault(spans[0].end, _Change(spans[0].end))
                change.new += written
                change.keys.append(key)
            continue
        first, stop, block = hit
        changes[first] = _Change(stop, _in_place(block, written, keyword), [key])
    out = [Splice(_offset(lines, start), _bytes(lines[start:c.stop]),
                  _bytes([f"{line}{_ending(lines, start)}" for line in c.new]), tuple(c.keys))
           for start, c in sorted(changes.items())]
    if added:
        out.append(_appended(lines, added))
    return out


def _hit(lines: list[str], span: Section, section: str, name: str, key: str,
         catalog: Catalog | None) -> tuple[int, int, Block] | None:
    """The one block of ``span`` whose keyword is ``name``: its first line, the line after
    it, the block; None when the section states none."""
    body = [line.rstrip("\r\n") for line in lines[span.start:span.end]]
    at, hits = span.start, []
    for block in blocks(section, body, catalog):
        if block.keyword and keyword_identity(section, block.lines[0], catalog) == name:
            hits.append((at, at + len(block.lines), block))
        at += len(block.lines)
    if len(hits) > 1:
        raise ValueError(f"{key}: &{section} states {name} more than once")
    return hits[0] if hits else None


def _appended(lines: list[str], added: dict[str, _Change]) -> Splice:
    """The sections the input does not have, at its end."""
    newline = _ending(lines, len(lines))
    tail = [] if not lines or lines[-1].endswith(("\n", "\r")) else [newline]
    new = tail + [f"&{name}{newline}" + "".join(f"{line}{newline}" for line in change.new)
                  + f"&END{newline}" for name, change in added.items()]
    return Splice(_offset(lines, len(lines)), b"", _bytes(new),
                  tuple(key for change in added.values() for key in change.keys))


def _offset(lines: list[str], i: int) -> int:
    return len(_bytes(lines[:i]))


def _in_place(block: Block, written: list[str], keyword: str) -> list[str]:
    """The lines replacing ``block``: its own keyword line where the key spells it the same,
    its value lines' indentation, and its END line where the new value has none."""
    if not written:
        return []
    head = block.lines[0] if key_form(block.lines[0]) == key_form(keyword) else written[0]
    values = written[1:]
    if block.closed and not (values and key_form(values[-1]).startswith("END ")):
        values = [*values, block.lines[-1]]
    under = [line for line in block.lines[1:] if line.strip()]
    indent = under[0][:len(under[0]) - len(under[0].lstrip())] if under else None
    if indent is not None:
        values = [indent + line.strip() if not key_form(line).startswith("END ") else line
                  for line in values]
    return [head, *values]


# Exact one-client OVERLAPS identity, ordered by explicit QM target IDs.
def qm_atom_order(sections: dict[str, list[str]], n_qm: int,
                  n_mm: int) -> Reading[list[int]]:
    """Read the bijection from flattened ATOMS positions to original global MM IDs."""
    result: Reading[list[int]] = Reading([])
    try:
        mimic = [line.strip() for line in sections.get("MIMIC", []) if line.strip()]
        for key in ("OVERLAPS", "PATHS"):
            if sum(line.upper() == key for line in mimic) != 1:
                raise ValueError(f"source needs one unambiguous {key}")
        if value_line(sections, "MIMIC", "PATHS") != "1":
            raise ValueError("only one MM client has a supported atom mapping")
        start = next(i for i, line in enumerate(mimic) if line.upper() == "OVERLAPS")
        count = int(mimic[start + 1])
        rows = [list(map(int, row.split())) for row in mimic[start + 2:start + 2 + count]]
        if count != n_qm or len(rows) != count or any(
                len(row) != 4 or row[0] != 2 or row[2] != 1 for row in rows):
            raise ValueError("QM atoms and one-client overlaps disagree")
        if start + 2 + count < len(mimic) and mimic[start + 2 + count][0].isdigit():
            raise ValueError("unaccounted overlap rows")
        targets = [row[3] for row in rows]
        qm = [row[1] for row in sorted(rows, key=lambda row: row[3])]
        if sorted(targets) != list(range(1, count + 1)) or len(set(qm)) != count or any(
                not 1 <= i <= n_mm for i in qm):
            raise ValueError("overlaps are not a one-to-one QM identity")
        result.value = qm
    except (ValueError, TypeError, IndexError) as exc:
        result.skip("QM atom mapping", str(exc), "source cannot establish QM identity")
    return result
