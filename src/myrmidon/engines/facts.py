"""What an engine's files state, for code that names no engine: a system's files by kind and
a run's log, each read by the adapter of the engine that wrote them
(``engines/registry.py``)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from myrmidon.core.manifest import manifest_location as manifest_location
from myrmidon.core.observable import Extracted
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import (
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
                    source: str | None = None, log: Path | None = None) -> Reading[list]:
    """What a report states first of a run of a stage of this kind and ensemble, as
    (label, value, unit): the facts the engine that wrote the log names for it, with what
    it reads beside ``log``, the file the text is, where given."""
    engine = adapter_of_log(text)
    if engine is None or not engine.headline:
        return Reading([])
    keys = engine.headline.get(f"{kind} {ensemble}".strip()) or engine.headline.get(kind, ())
    if log is not None and engine.log_facts is not None:
        reading = engine.log_facts(log)
        reading.unread = [replace(u, file=u.file or source) for u in reading.unread]
    else:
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


def companion_values(log: Path) -> tuple[Reading[list], Path | None]:
    """What the engine that wrote ``log`` reads from the files beside it, as report values
    with what was not read, and the file they came from; an empty reading and no file when
    its engine reads nothing beside its logs, or the log is absent or no engine claims it."""
    engine = adapter_of_file(log) if log.is_file() else None
    if engine is None or engine.companion_values is None:
        return Reading([]), None
    return engine.companion_values(log)


class LogStatement(Extracted):
    """What a run's log states of a quantity, as the engine that wrote it reads it."""


def log_statement(ctx, log: Path, read: Callable[[Path], Reading]) -> LogStatement:
    """What the log of a run states of a quantity: the series ``read`` reads of it
    (``read`` is the engine's), held to the run being one its engine calls clean."""
    engine = adapter_of_file(log) if log.is_file() else None
    rel = ctx.workspace.relpath(log)
    if engine is None or engine.diagnose is None:
        return LogStatement(ok=False, summary=f"{rel} is no log an engine here wrote: nothing "
                            "could be read from it")
    diagnosed = engine.diagnose(ctx, log)
    out = LogStatement(ok=diagnosed.ok, summary=diagnosed.summary, notes=diagnosed.findings,
                       log_tail=diagnosed.log_tail, series_file=rel)
    reading = read(log)
    out.notes += [f for f in reading.findings(str(log)) if f not in out.notes]
    if reading.value is not None:
        out.series = {"": reading.value}
        out.frames = len(reading.value.values)
    elif out.ok:
        out.ok = False
        out.summary = f"the quantity is not in what this run's log states: {out.summary}"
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


def system_manifest(ctx, files: dict, context=None, *, cached_only: bool = False):
    """The manifest of the system ``files`` (kind -> path) holds, published by the engine
    that reads them, under ``context`` (core/manifest.Context; None adopts the recorded
    one); None when no engine here publishes one for these files."""
    from myrmidon.engines.structure.prepare import load_residue_map, residue_map_file

    ws = ctx.workspace
    top = files.get("topology")
    if top is None or ws is None:
        return None
    # the labels of the selection this system was built from, else the study's last
    held = residue_map_file(Path(ws.root), Path(top))
    residue_map = (held, load_residue_map(Path(ws.root), Path(top))) if held else None
    for engine in adapters_reading(files):
        if engine.system_manifest is not None:
            return engine.system_manifest(ctx, files, data_dir_of(ctx.engines), context,
                                          manifest_location(ws, top), residue_map,
                                          **({"cached_only": True} if cached_only else {}))
    return None


def system_requirements(regime: str, facts: dict) -> list:
    """The requirements each adapter states for running this regime on these facts."""
    return [finding for engine in adapters() if engine.system_requirements
            for finding in engine.system_requirements(regime, facts)]
