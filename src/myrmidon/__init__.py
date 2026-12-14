"""Myrmidon: an agent harness for MD and QM/MM simulation research."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

__version__ = "0.6.0"


@cache
def installed(group: str) -> tuple[EntryPoint, ...]:
    """What the installed distributions register under an entry-point group, in name order,
    read from their metadata once."""
    from importlib.metadata import entry_points

    return tuple(sorted(entry_points(group=group), key=lambda entry: entry.name))


def registered(group: str, built_in: dict[str, str]) -> dict[str, EntryPoint]:
    """What is registered under an entry-point group, by name: first what ships with
    Myrmidon (``built_in``, each ``name: "module:attribute"``, as an installed package
    states its own under the group in its metadata), found in a source tree that was never
    installed; then what the installed distributions register. A name that ships with
    Myrmidon is its own: a distribution registering it again adds nothing."""
    from importlib.metadata import EntryPoint

    found = {name: EntryPoint(name, value, group) for name, value in built_in.items()}
    for entry in installed(group):
        found.setdefault(entry.name, entry)
    return found
