"""A CPMD section as CPMD reads it: keyword blocks, each its keyword line and every line that
belongs to it, kept as written.

A keyword's value is the lines under it up to the next keyword line (``CUTOFF`` then
``70.``; ``NOSE IONS LOCAL`` then its count and one row per thermostat). A block keyword's
value is every line up to its own END line (``CONSTRAINTS`` ... ``END CONSTRAINTS``,
``EMPIRICAL CORRECTION`` ... ``END EMPIRICAL CORRECTION``), whatever those lines hold. In
``&ATOMS`` the species blocks (``*FILE``, its ``LMAX`` line, its count, its coordinate rows)
come first and keyword sub-blocks after them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from myrmidon.knowledge.catalog import Catalog

#: a line that opens a keyword: CPMD keywords are words of capital letters
KEYWORD_LINE = re.compile(r"^\s*[A-Z][A-Z_-]")


def key_form(key: str) -> str:
    """A keyword as CPMD reads it: case-insensitive and whitespace-separated."""
    return " ".join(key.upper().split())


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
