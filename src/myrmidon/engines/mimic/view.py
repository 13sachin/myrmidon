"""The system as MiMiC's programs read it: one view per approved topology, derived, checked,
recorded and reused, so no MiMiC tool reads the system's raw files or converts them itself.

MiMiCPy reads each ``[ atoms ]`` residue number with ``int()`` (``mimicpy/topology/itp.py``,
the ``[ atoms ]`` reader), and MDAnalysis's topology reader stops on the same column, where
GROMACS keeps a deposit's insertion code (``184A``) and runs on it::

    the approved topology, its structure, the context its manifest was read under
      ──► a view of the same files (the include walk, by bytes) and context recorded ──► reused
      ──► every residue number the include walk reaches is an integer
            ──► no copy: the view is the topology itself, and its record says so
      ──► grompp -pp under that context (engines/gromacs/manifest.py::_preprocess)
            ├─ stops ──► ViewFailed, grompp's own words
            └─ ok ──► the residue column numbered in atom order (residue_numbered)
                      ──► compared with the preprocessed text field by field
                          (changed_beyond_residues): anything else differs ──► ViewFailed
                      ──► system.top
      ──► view.json: the source and view hashes, the context, what changed, the checks

The view lives in ``<study>/.myrmidon/views/mimic/<key>/``, the key the hash of every
file the topology's include walk reaches and the context (:func:`view_key`). Atom order never
changes, so an atom index names the same atom in the system and its view; coordinates are
not in it. A residue number in the view is the view's own: a residue is named to a MiMiC
tool by atoms, or by its deposit label through the manifest, never by that number."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from myrmidon.core.artifacts import sha256_file
from myrmidon.core.workspace import STATE_DIRNAME
from myrmidon.engines.registry import RESIDUE_NUMBERS, VIEW_RECORD, SystemView, ViewFailed

#: the file of a view whose residue column was numbered anew
VIEW_TOPOLOGY = "system.top"

_SECTION = re.compile(r"^\s*\[\s*(\w+)\s*\]")
# an [ atoms ] row up to its residue number: nr, type, the space before resnr, resnr, the rest
_RESIDUE_FIELD = re.compile(r"^(\s*\S+\s+\S+)(\s+)(\S+)(.*)$", re.S)


@dataclass(frozen=True)
class MimicView(SystemView):
    """The system as MiMiCPy, grompp and MDAnalysis read it for a coupled stage."""


def view_key(source: Path, data_dir: str | None, context) -> tuple[str, list]:
    """(the view's name, the files it is derived from): the hash of every file the topology's
    include walk reaches, by name and bytes, and of the context it is read under, so a view
    is reused only for the same system, an included file regenerated or changed included."""
    from myrmidon.engines.gromacs.manifest import Closure

    closure = Closure(source, [Path(data_dir)] if data_dir else [], list(context.defines))
    files = [[source.name, sha256_file(source)],
             *([path.name, sha256_file(path) if found else None]
               for path, found in closure.files)]
    held = json.dumps({"files": files, "context": context.model_dump(mode="json")},
                      sort_keys=True)
    return hashlib.sha256(held.encode()).hexdigest(), files


def view_dir(ws, key: str) -> Path:
    """Where the view named ``key`` (:func:`view_key`) lives."""
    return Path(ws.root) / STATE_DIRNAME / "views" / "mimic" / key


def system_view(ctx, files: Mapping[str, Path]) -> MimicView:
    """The MiMiC view of the system whose topology and structure ``files`` name: reused while
    its record holds for the same files and context, else derived and recorded.
    Raises ViewFailed with the cause when grompp cannot preprocess the topology or the
    numbered copy differs beyond its residue column."""
    from myrmidon.core.manifest import Context, manifest_location, read_manifest

    source, structure = Path(files["topology"]), files.get("structure")
    ws = ctx.workspace
    held = read_manifest(location) if (location := manifest_location(ws, source)).is_file() \
        else None
    context = held.context if held is not None else Context()
    gmx = ctx.engines.get("gromacs") if ctx.engines else None
    data_dir = gmx.data_dir if gmx else None
    key, derived_from = view_key(source, data_dir, context)
    where = view_dir(ws, key)
    reused = _recorded(where, source, derived_from)
    if reused is not None:
        return reused
    where.mkdir(parents=True, exist_ok=True)
    record = {"source": {"path": ws.relpath(source), "sha256": sha256_file(source)},
              "derived_from": derived_from, "context": context.model_dump(mode="json")}
    if not needs_numbering(source, data_dir):
        return _written(where, source, {**record, "view": None, "changed": [], "checks": {}},
                        source, ())
    if structure is None or not Path(structure).is_file():
        raise ViewFailed("grompp preprocesses a topology with its structure, and the system "
                         "names none")
    from myrmidon.engines.gromacs.manifest import _preprocess

    with tempfile.TemporaryDirectory(dir=where, prefix=".pp-") as scratch:
        text, stopped, _ = _preprocess(ctx, source, Path(structure), context, Path(scratch),
                                       "system")
    if text is None:
        raise ViewFailed("grompp could not preprocess the topology: " + "; ".join(stopped))
    derived = residue_numbered(text)
    if derived is None:  # the include walk reached a branch grompp did not take
        return _written(where, source, {**record, "view": None, "changed": [], "checks": {}},
                        source, ())
    differs = changed_beyond_residues(text, derived)
    if differs:
        raise ViewFailed(f"the topology numbered for MiMiC differs from the system's beyond "
                         f"the residue column at line(s) {differs[:5]}")
    topology = where / VIEW_TOPOLOGY
    topology.write_text(derived)
    rows = sum(len(section) for section in _atom_rows(text.split("\n")))
    return _written(where, source, {
        **record, "view": {"path": VIEW_TOPOLOGY, "sha256": sha256_file(topology)},
        "changed": [RESIDUE_NUMBERS],
        "checks": {"atom_rows": rows, "lines": len(text.split("\n")),
                   "differs_beyond_residue_column": []}}, topology, (topology,))


def _written(where: Path, source: Path, record: dict, topology: Path,
             wrote: tuple[Path, ...]) -> MimicView:
    path = where / VIEW_RECORD
    path.write_text(json.dumps(record, indent=1))
    return MimicView(source=source, topology=topology, record=path,
                     changed=tuple(record["changed"]), written=(*wrote, path))


def _recorded(where: Path, source: Path, derived_from: list) -> MimicView | None:
    """The view ``where`` records for these files, by name and bytes, while its own files
    hold what the record says; None when there is none to reuse."""
    try:
        held = json.loads((where / VIEW_RECORD).read_text())
    except (OSError, ValueError):  # No data lost: an unreadable record is made again
        return None
    if held.get("derived_from") != derived_from:
        return None
    view = held.get("view")
    if view is None:
        return MimicView(source=source, topology=source, record=where / VIEW_RECORD)
    topology = where / view["path"]
    if not topology.is_file() or sha256_file(topology) != view["sha256"]:
        return None
    return MimicView(source=source, topology=topology, record=where / VIEW_RECORD,
                     changed=tuple(held.get("changed") or ()))


def _is_integer(token: str) -> bool:
    try:
        int(token)
    except ValueError:  # No data lost: that int() cannot read it is the answer asked for
        return False
    return True


def _atom_rows(lines: list[str]) -> list[list[int]]:
    """The indices of the data rows of each ``[ atoms ]`` section, in order: a row with at
    least a number, type, residue number and residue name."""
    sections: list[list[int]] = []
    current: list[int] | None = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            continue
        body = line.split(";", 1)[0]
        section = _SECTION.match(body)
        if section:
            current = [] if section.group(1) == "atoms" else None
            if current is not None:
                sections.append(current)
        elif current is not None and len(body.split()) >= 4:
            current.append(i)
    return sections


def _renumbered(line: str, number: int) -> str:
    """``line`` with its residue number ``number``, right-aligned where the old one ended."""
    head, gap, old, rest = _RESIDUE_FIELD.match(line).groups()
    new = str(number)
    return head + " " * max(1, len(gap) + len(old) - len(new)) + new + rest


def residue_numbered(text: str) -> str | None:
    """``text`` with the residue column of each ``[ atoms ]`` section that holds a residue
    number MiMiCPy cannot read as an integer numbered 1, 2, … in atom order, a new number
    wherever the (residue number, residue name) label changes, as grompp tells residues
    apart; every other section, row, field and comment as given. None when every residue
    number is an integer: the topology is read as it is."""
    lines = text.split("\n")
    changed = False
    for rows in _atom_rows(lines):
        labels = [tuple(lines[i].split(";", 1)[0].split()[2:4]) for i in rows]
        if all(_is_integer(resnr) for resnr, _ in labels):
            continue
        changed = True
        number, last = 0, None
        for i, label in zip(rows, labels, strict=True):
            if label != last:
                number, last = number + 1, label
            lines[i] = _renumbered(lines[i], number)
    return "\n".join(lines) if changed else None


def changed_beyond_residues(source: str, derived: str) -> list[int]:
    """The 1-based lines at which ``derived`` differs from ``source`` in anything but an
    ``[ atoms ]`` row's residue number: atom count and order, names, types, charges, masses,
    comments and every other line are the copy's to keep. Empty when it kept them."""
    a, b = source.split("\n"), derived.split("\n")
    if len(a) != len(b) or _atom_rows(a) != _atom_rows(b):
        return [min(len(a), len(b)) + 1]
    rows = {i for section in _atom_rows(a) for i in section}
    out = []
    for i, (was, now) in enumerate(zip(a, b, strict=True)):
        if was == now:
            continue
        was_body, _, was_note = was.partition(";")
        now_body, _, now_note = now.partition(";")
        kept = was_body.split(), now_body.split()
        if i not in rows or was_note != now_note or kept[0][:2] + kept[0][3:] != (
                kept[1][:2] + kept[1][3:]) or not _is_integer(kept[1][2]):
            out.append(i + 1)
    return out


def needs_numbering(topology: Path, data_dir: str | None) -> bool:
    """Whether any ``[ atoms ]`` row the topology reaches through its includes (every
    branch) holds a residue number MiMiCPy cannot read as an integer."""
    from myrmidon.engines.gromacs.manifest import Closure

    closure = Closure(topology, [Path(data_dir)] if data_dir else [], [])
    return residue_numbered("\n".join(closure.raw)) is not None
