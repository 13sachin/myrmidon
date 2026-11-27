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


def blocks(section: str, lines: list[str], catalog: Catalog | None = None) -> list[Block]:
    """A section's lines as keyword blocks, in order. A keyword the catalog marks a block, or
    one a later line of the section closes with ``END`` and its words, holds every line to
    that END line; any other keyword holds the lines that do not open a keyword."""
    out: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not KEYWORD_LINE.match(line):
            if out and out[-1].keyword and not out[-1].closed:
                out[-1] = Block(out[-1].keyword, (*out[-1].lines, line))
            elif out and not out[-1].keyword:
                out[-1] = Block("", (*out[-1].lines, line))
            else:
                out.append(Block("", (line,)))
            i += 1
            continue
        entry = catalog.keyword(section, line) if catalog is not None else None
        opener = key_form(entry.name if entry is not None and entry.block else line)
        end = _end_of(lines, i, opener)
        if end is not None:
            out.append(Block(key_form(line), tuple(lines[i:end + 1]), closed=True))
            i = end + 1
            continue
        out.append(Block(key_form(line), (line,)))
        i += 1
    return out
