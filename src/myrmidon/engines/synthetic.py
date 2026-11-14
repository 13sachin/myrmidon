"""What a simulated run wrote is said beside each file: its ``<file>.myrmidon.json`` sidecar
holds ``synthetic: true`` and the facts the run's readers take from it in place of the
engine's own tools (an energy file's series, a checkpoint's step and outputs)."""

from __future__ import annotations

import json
from pathlib import Path

SYNTHETIC = {"synthetic": True, "written_by": "simulated run"}


def sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".myrmidon.json")


def mark(path: Path, **facts) -> None:
    """Say beside ``path`` that a simulated run wrote it, with ``facts`` its readers take."""
    sidecar(path).write_text(json.dumps({**SYNTHETIC, **facts}, indent=1))


def written(path: Path) -> dict | None:
    """What a simulated run said beside the file it wrote; None for a file a run wrote."""
    try:
        held = json.loads(sidecar(Path(path)).read_text())
    except (OSError, ValueError):
        # No data lost: Marker probe distinguishes synthetic files from engine files; no scientific
        # parser.
        return None
    return held if isinstance(held, dict) and held.get("synthetic") else None
