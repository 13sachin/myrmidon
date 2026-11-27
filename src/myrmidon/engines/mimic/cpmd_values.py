"""A CPMD input's keywords read, written and changed as values: through the block model of
``cpmd_deck``, the one reading of its sections and keyword blocks."""

from __future__ import annotations

from myrmidon.engines.mimic.cpmd_deck import (
    Block,
    blocks,
    catalog_or_default,
    key_form,
    section_blocks,
)
from myrmidon.knowledge.catalog import Catalog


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
