"""A supplied CPMD input with a caller's keys set in it as byte splices: every byte outside
the keyword blocks a key replaces stays as supplied, line endings and comments included, and
each splice is recorded so the result can be replayed from the approved bytes."""

from __future__ import annotations

from myrmidon.engines.mimic.cpmd_deck import (
    blocks,
    key_form,
    keyword_identity,
    keyword_lines,
)
from myrmidon.knowledge.catalog import Catalog

#: the keys the run's execution owns: where the coupled programs meet is the job's directory
EXECUTION_KEYS = frozenset({"MIMIC/PATHS"})


def _sections(lines: list[str]) -> dict[str, list[tuple[int, int]]]:
    """Each section's (first line after its head, its &END line) by name, in file order."""
    found: dict[str, list[tuple[int, int]]] = {}
    current, start = None, 0
    for i, line in enumerate(lines):
        word = line.strip().upper()
        if word.startswith("&END"):
            if current is not None:
                found.setdefault(current, []).append((start, i))
            current = None
        elif word.startswith("&") and current is None:
            current, start = word[1:].split()[0] if word[1:].split() else "", i + 1
    return found


def _offset(lines: list[str], i: int) -> int:
    return sum(len(line.encode("utf-8", "surrogateescape")) for line in lines[:i])


def _encoded(lines: list[str]) -> str:
    return "".join(lines)


def override_splices(content: bytes, overrides: dict[str, object],
                     catalog: Catalog | None = None) -> list[dict]:
    """The splices that set ``overrides`` (``&SECTION/KEYWORD -> value``, as an input set
    states them) in a supplied input: the keyword block of the same identity replaced (its
    keyword line kept when spelled the same), removed for None or False, added before its
    section's &END, or a section of its own at the end. Raises ValueError for a key with no
    single place to go: a repeated section or keyword, a key the job's execution owns."""
    text = content.decode("utf-8", "surrogateescape")
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    sections = _sections(lines)
    changes: dict[int, tuple[int, list[str], list[str]]] = {}  # start -> (stop, new, keys)
    added: dict[str, list[str]] = {}
    for key, value in overrides.items():
        if not key.startswith("&") or "/" not in key:
            raise ValueError(f"{key!r} is no CPMD key: write &SECTION/KEYWORD")
        section, keyword = key[1:].split("/", 1)
        section = section.strip().upper()
        name = keyword_identity(section, keyword, catalog)
        if name.split(" ")[0] in EXECUTION_KEYS:
            raise ValueError(f"{key}: the job's execution writes it")
        spans = sections.get(section, [])
        if len(spans) > 1:
            raise ValueError(f"{key}: the input holds &{section} more than once")
        written = [] if value is None or value is False else keyword_lines(
            section, keyword, value, catalog)
        if not spans:
            added.setdefault(section, []).extend(written)
            continue
        start, end = spans[0]
        body = [line.rstrip("\r\n") for line in lines[start:end]]
        at, hits = start, []
        for block in blocks(section, body, catalog):
            if block.keyword and keyword_identity(section, block.lines[0], catalog) == name:
                hits.append((at, at + len(block.lines), block))
            at += len(block.lines)
        if len(hits) > 1:
            raise ValueError(f"{key}: &{section} states {name} more than once")
        if not hits:
            stop, held, keys = changes.get(end, (end, [], []))
            changes[end] = (stop, held + written, keys + [key])
            continue
        first, stop, block = hits[0]
        if first in changes:
            raise ValueError(f"{key}: another key of the call sets the same keyword")
        changes[first] = (stop, _in_place(block, written, keyword), [key])
    out = []
    for start, (stop, new, keys) in sorted(changes.items()):
        out.append(_splice(lines, start, stop, new, newline, keys))
    if added:
        tail = [] if not lines or lines[-1].endswith(("\n", "\r")) else [newline]
        new = tail + [f"&{name}{newline}" + "".join(f"{line}{newline}" for line in rows)
                      + f"&END{newline}" for name, rows in added.items()]
        out.append({"offset": _offset(lines, len(lines)), "old_hex": "",
                    "new_hex": "".join(new).encode("utf-8", "surrogateescape").hex(),
                    "keys": [f"&{name}" for name in added]})
    return out


def _in_place(block, written: list[str], keyword: str) -> list[str]:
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


def _splice(lines: list[str], start: int, stop: int, new: list[str], newline: str,
            keys: list[str]) -> dict:
    old = _encoded(lines[start:stop])
    return {"offset": _offset(lines, start),
            "old_hex": old.encode("utf-8", "surrogateescape").hex(),
            "new_hex": "".join(f"{line}{newline}" for line in new).encode(
                "utf-8", "surrogateescape").hex(), "keys": keys}
