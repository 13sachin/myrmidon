"""What an engine's files state, for code that names no engine: a system's files by kind and
a run's log, each read by the adapter of the engine that wrote them
(``engines/registry.py``)."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from pydantic import Field

from myrmidon.core.observable import Extracted, Quantity
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import (
    ObservableReader,
    adapter_of_file,
    adapter_of_log,
    adapters,
    adapters_reading,
)


def engine_environment(engines) -> Reading[dict]:
    """Discovered engine addresses and the data available at those addresses."""
    reading = Reading({})
    for name, info in sorted((engines or {}).items()):
        data = getattr(info, "data_dir", None)
        row = {"available": info.available, "executable": info.path or "not found",
               "version": info.version, "data_dir": data or "not discovered",
               "data_dir_status": "known" if data else "unknown"}
        if info.hint:
            row["hint"] = info.hint
        if name == "gromacs":
            row.update(force_fields=[], force_fields_status="not checked: no data directory")
            if data:
                try:
                    row["force_fields"] = sorted(p.name for p in Path(data).iterdir()
                                                  if p.name.endswith(".ff") and p.is_dir())
                    row["force_fields_status"] = "checked"
                except OSError as exc:
                    row["force_fields_status"] = "unreadable"
                    reading.skip("force-field directories", str(data), str(exc), file=str(data))
        reading.value[name] = row
    return reading


def data_dir_of(engines) -> Path | None:
    """The data directory (a force-field library, say) of the engines discovered here: where
    a system's files include their libraries from. None when no engine holds one."""
    infos = (engines or {}).values()
    found = next((info.data_dir for info in infos if getattr(info, "data_dir", None)), None)
    return Path(found) if found else None


def run_facts(text: str, *, source: str | None = None) -> Reading[dict]:
    """What a run's log states, by fact key, parsed by the parser of the engine that wrote
    it (told apart by the log itself), never typed. A log no engine claims states nothing."""
    engine = adapter_of_log(text)
    reading = engine.run_facts(text) if engine is not None else Reading({})
    if source is not None:
        reading.unread = [replace(u, file=u.file or source) for u in reading.unread]
    return reading


def run_values(text: str, *, source: str | None = None) -> Reading[list]:
    """The run's facts as a report states them: (label, value, unit), in the engine's
    fact order."""
    engine = adapter_of_log(text)
    if engine is None:
        return Reading([])
    reading = run_facts(text, source=source)
    return Reading([(label, reading.value[key], unit)
                    for key, (label, unit) in (engine.fact_labels or {}).items()
                    if key in reading.value], reading.unread)


def headline_values(text: str, kind: str, ensemble: str = "", *,
                    source: str | None = None) -> Reading[list]:
    """What a report states first of a run of a stage of this kind and ensemble, as
    (label, value, unit): the facts the engine that wrote the log names for it."""
    engine = adapter_of_log(text)
    if engine is None or not engine.headline:
        return Reading([])
    keys = engine.headline.get(f"{kind} {ensemble}".strip()) or engine.headline.get(kind, ())
    reading = run_facts(text, source=source)
    facts = reading.value
    out = []
    for key in keys:
        if key in facts:
            label, unit = (engine.fact_labels or {}).get(key, (key, ""))
            out.append((label, facts[key], unit))
    return Reading(out, reading.unread)


def run_reached(texts: list[str], unit: str, *, sources: list[str] | None = None
                ) -> Reading[float | None]:
    """How far a run got over the logs of its segments, in ``unit`` ("ps" or "steps"), as
    the engines that wrote them state it: each log's progress, summed. None when no log
    states it."""
    found = []
    unread = []
    for i, text in enumerate(texts):
        engine = adapter_of_log(text)
        if engine is None or not engine.progress:
            continue
        reading = run_facts(text, source=sources[i] if sources else None)
        unread.extend(reading.unread)
        facts = reading.value
        found += [next((facts[k] for k in engine.progress.get(unit, ()) if facts.get(k)
                        is not None), None)]
    found = [v for v in found if v is not None]
    return Reading(sum(found) if found else None, unread)


def dipole_values(log: Path) -> tuple[Reading[list[tuple[str, object, str]]], Path | None]:
    """The dipole report values and unread evidence, with their source beside the log.
    An absent DIPOLE file yields an empty reading and no source."""
    from myrmidon.engines.mimic.diagnostics import DIPOLE_FACTS, dipole_facts

    dipole = log.parent / "DIPOLE"
    if not dipole.is_file():
        return Reading([]), None
    reading = dipole_facts(log.read_text(errors="replace"), dipole.read_text(errors="replace"),
                           source=str(dipole), log_source=str(log))
    facts = reading.value
    return Reading([(label, facts[key], unit) for key, (label, unit) in DIPOLE_FACTS.items()
                    if key in facts], reading.unread), dipole


class LogStatement(Extracted):
    """What a run's log states, as the engine that wrote it reads it."""

    facts: dict = Field(default_factory=dict)


def log_statement(ctx, log: Path, name: str, reader: ObservableReader | None
                  ) -> LogStatement:
    """What the log of a run states of the property ``name``: the quantity ``reader`` names
    from the facts its engine reads, and those facts alone, held to the run being one its
    engine calls clean. With no reader, the facts the engine reads from any log of its own."""
    engine = adapter_of_file(log) if log.is_file() else None
    rel = ctx.workspace.relpath(log)
    if engine is None or engine.diagnose is None:
        return LogStatement(ok=False, summary=f"{rel} is no log an engine here wrote: nothing "
                            "could be read from it")
    diagnosed = engine.diagnose(ctx, log)
    out = LogStatement(ok=diagnosed.ok, summary=diagnosed.summary, notes=diagnosed.findings,
                       log_tail=diagnosed.log_tail, series_file=rel)
    if reader is not None and reader.facts is not None:
        reading = reader.facts(log)
        facts = reading.value
        out.notes += [f for f in reading.findings(str(log)) if f not in out.notes]
    else:
        reading = run_facts(log.read_text(errors="replace"))
        facts = reading.value
        out.notes += [f for f in reading.findings(str(log)) if f not in out.notes]
    if reader is None or not reader.fields:
        out.facts = {k: v for k, v in facts.items() if v is not None}
        return out
    # the facts the property is read from alone: the log may be several segments' joined,
    # of which its other facts (steps, time) state one segment's
    out.facts = {key: facts[key] for key in reader.fields.values()
                 if facts.get(key) is not None}
    counted = facts.get(reader.count) if reader.count else None
    out.frames = int(counted) if counted is not None else None
    out.quantities = Quantity.of(reader.quantity, reader.unit,
                                 **{stat: facts.get(key) for stat, key in reader.fields.items()})
    if out.ok and not out.quantities:
        out.ok = False
        out.summary = f"{name} is not in what this run's log states: {out.summary}"
    elif out.ok:
        out.summary = "; ".join(q.words() for q in out.quantities)
    return out


def engine_log(rec) -> Path:
    """The file a run's engine wrote its account into, the one the facts are parsed from:
    the first any engine claims, else the run's stdout."""
    for engine in adapters():
        found = engine.run_log(rec) if engine.run_log else None
        if found is not None:
            return found
    return Path(rec.spec.cwd) / (rec.spec.stdout or "")


def is_run_log(path: Path) -> bool:
    """Whether a file is a log some engine wrote."""
    return path.is_file() and any(a.is_log(path) for a in adapters() if a.is_log)


def system_facts(files: dict, data_dir: Path | None = None,
                 rules: set[str] | None = None) -> Reading[dict]:
    """The facts a system's files hold (``files``: kind -> path), by the engine key each
    decides: the union of what the reader of each engine whose files are among them reads.
    ``rules`` keeps only the ones named."""
    facts: Reading[dict] = Reading({})
    for engine in adapters_reading(files):
        if engine.system_facts is not None:
            reading = engine.system_facts(files, data_dir, rules)
            facts.value.update(reading.value)
            facts.unread.extend(reading.unread)
    return facts


def manifest_location(ws, top: Path) -> Path:
    """Where a topology's manifest lives: beside it (``<topology>.system.json``) when it is
    a file of the study, else in the study's ``system/``, named apart by its directory, so
    a read-only source is never written to."""
    import hashlib

    name = top.name + ".system.json"
    try:
        top.resolve().relative_to(Path(ws.root).resolve())
        inside = True
    except ValueError:
        # No data lost: Path containment fallback; no file data is parsed or discarded.
        inside = False
    if inside and os.access(top.parent, os.W_OK):
        return top.with_name(name)
    where = hashlib.sha256(str(top.parent.resolve()).encode()).hexdigest()[:8]
    return Path(ws.root) / "system" / f"{top.stem}-{where}{top.suffix}.system.json"


def system_manifest(ctx, files: dict, context=None):
    """The manifest of the system ``files`` (kind -> path) holds, published by the engine
    that reads them, under ``context`` (core/manifest.Context; None adopts the recorded
    one); None when no engine here publishes one for these files."""
    from myrmidon.engines.structure import RESIDUE_MAP_FILE, load_residue_map

    ws = ctx.workspace
    top = files.get("topology")
    if top is None or ws is None:
        return None
    residue_map = None
    if (Path(ws.root) / RESIDUE_MAP_FILE).is_file():
        residue_map = (Path(ws.root) / RESIDUE_MAP_FILE, load_residue_map(Path(ws.root)))
    for engine in adapters_reading(files):
        if engine.system_manifest is not None:
            return engine.system_manifest(ctx, files, data_dir_of(ctx.engines), context,
                                          manifest_location(ws, top), residue_map)
    return None


def system_requirements(regime: str, facts: dict) -> list:
    """The requirements each adapter states for running this regime on these facts."""
    return [finding for engine in adapters() if engine.system_requirements
            for finding in engine.system_requirements(regime, facts)]
