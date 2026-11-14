"""How fast runs go on this machine, measured: what a stage is priced at.

A completed GROMACS run's log states its atoms and its ns/day. The study's own runs are
the first measure (the same system, the same booking); every run collected anywhere on the
machine is kept in ``studies_root/.pace.json``, the measure for a study that has run
nothing yet, scaled by atoms. Nothing here is a benchmark typed into the repository.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from myrmidon.core.pace import Pace
from myrmidon.core.validation import Finding

PACE_FILE = ".pace.json"
#: the most recent measurements kept per engine and booking
KEEP = 20


def _path(studies_root) -> Path:
    return Path(studies_root).expanduser() / PACE_FILE


def read_paces(studies_root) -> list[Pace]:
    """The machine's measurements, most recent first; none when the cache is unreadable."""
    try:
        rows = json.loads(_path(studies_root).read_text())
        return [Pace.model_validate(r) for r in reversed(rows)]
    except (OSError, ValueError):
        return []


def record_pace(studies_root, pace: Pace) -> None:
    """Add one measurement to the machine's cache, keeping the latest per booking."""
    path = _path(studies_root)
    try:
        rows = json.loads(path.read_text()) if path.is_file() else []
    except (OSError, ValueError):
        rows = []
    # a run collected again is measured once
    rows = [r for r in rows if not (pace.where and r.get("where") == pace.where)]
    rows.append(pace.model_dump(exclude_none=True))
    same = [r for r in rows if (r.get("engine"), r.get("cores"), r.get("partition"))
            == (pace.engine, pace.cores, pace.partition)]
    drop = same[:-KEEP] if len(same) > KEEP else []
    rows = [r for r in rows if r not in drop]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rows, indent=1))
        tmp.replace(path)
    except OSError:
        pass  # a cache that cannot be written prices the next study cold, nothing worse


def study_paces(ws) -> tuple[list[Pace], list[Finding]]:
    """The rates this study's jobs measured, read by their owning adapters."""
    from myrmidon.engines.registry import adapters
    from myrmidon.execution.collect import kind_of
    from myrmidon.execution.jobs import existing_jobstore

    readers = {kind: read for owner in adapters() for kind, read in owner.pace_readers.items()}
    store = existing_jobstore(ws)
    out, findings = [], []
    for rec in reversed(store.list() if store is not None else []):
        read = readers.get(kind_of(rec))
        if read is None:
            continue
        pace, read_findings = read(rec, f"{ws.root.name} {rec.label or rec.job_id}")
        findings.extend(read_findings)
        if pace is not None:
            out.append(pace)
    return out, findings
