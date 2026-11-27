"""A supplied CPMD input with a caller's keys set in it as byte splices: every byte outside
the keyword blocks a key replaces stays as supplied, line endings and comments included, and
each splice is recorded so the result can be replayed from the approved bytes."""

from __future__ import annotations

from dataclasses import dataclass, field

from myrmidon.core.artifacts import Splice
from myrmidon.engines.mimic.cpmd_deck import (
    Block,
    blocks,
    key_form,
    keyword_identity,
    keyword_lines,
)
from myrmidon.knowledge.catalog import Catalog

#: the keys the run's execution owns: where the coupled programs meet is the job's directory
EXECUTION_KEYS = frozenset({"MIMIC/PATHS"})


@dataclass(frozen=True)
class _Section:
    """A section of the supplied text: its body's first line and its &END line."""

    start: int
    end: int


@dataclass
class _Change:
    """The lines replacing ``lines[start:stop]``, and the keys that set them."""

    stop: int
    new: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)


def _sections(lines: list[str]) -> dict[str, list[_Section]]:
    """Each section by name, in file order; raises ValueError for one with no &END."""
    found: dict[str, list[_Section]] = {}
    current, start = None, 0
    for i, line in enumerate(lines):
        word = line.strip().upper()
        if word.startswith("&END"):
            if current is not None:
                found.setdefault(current, []).append(_Section(start, i))
            current = None
        elif word.startswith("&"):
            if current is not None:
                raise ValueError(f"&{current} has no &END before &{word[1:]}")
            current, start = (word[1:].split() or [""])[0], i + 1
    if current is not None:
        raise ValueError(f"&{current} has no &END")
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


def _hit(lines: list[str], span: _Section, section: str, name: str, key: str,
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
