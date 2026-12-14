"""The harness's side of a script that reads a study (the ``myrmidon_study`` package,
installed beside the harness, ``sdk/myrmidon_study`` in its repository): before the run,
everything the script may use is resolved here into one context file beside it, and every
file the context names is returned as an input of the call, so the ledger hashes what the
script was handed before it ran.

A confined script cannot import the harness, so what needs the harness's own readers is read
here: the subsystems as MDAnalysis selections of the atom indices the protocol pins, the
residues, the study's decisions, each stage's settings with their sources, each
energy file's terms, and the series only an engine's tool or reader reads (an energy file's
terms, a coupled log's per-step table), and where each measured deliverable's data lies in
the file its measurement wrote, and the frozen force-field candidate's scored evaluation as the
arrays a calibration figure draws. The engines are reached through their adapters, so a
script runs no engine of its own. ``script_run`` writes the context only for a Python script
that imports ``myrmidon_study``."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from myrmidon.analysis.inspection import run_input_record, run_manifest, run_provenance
from myrmidon.analysis.measure import AnalysisTopology, analysis_topology
from myrmidon.analysis.segments import continued, engine_reading, joined
from myrmidon.analysis.selection import (
    FILTERS,
    index_selection,
    protocol_manifest,
    protocol_selection,
)
from myrmidon.analysis.selection import resolve as resolve_reference
from myrmidon.analysis.viz.scene import read_atom_vectors
from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.evidence import EvidenceAvailability
from myrmidon.core.lineage import stage_files
from myrmidon.core.manifest import ResolvedSelection, read_manifest
from myrmidon.core.observable import Measurement, MeasurementContext, measurement_records
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext
from myrmidon.engines.file_origin import file_origin, read_sidecar
from myrmidon.engines.registry import adapter_of_file, topology_format
from myrmidon_study import READS, VECTORS

#: the files a script's directory is given, beside the script
CONTEXT = "_myrmidon_study.json"
SERIES = "_myrmidon_series"
#: the unit of an axis an extractor writes, by the key it writes it under; "" an index
_AXIS_UNIT = {"time_ps": "ps", "r_angstrom": "Å"}
#: the figures of a calibration drawn from its frozen candidate's evaluation, by the plot
#: their evidence states (``measured_calibration``)
CALIBRATION_PLOTS = ("parameter_shifts", "final_force_residuals")
#: the figures of a pose screen: every candidate's map support beside its released contacts,
#: its released displacement over time, and the poses laid over the map in its frame
POSE_PLOTS = ("pose_map_support", "released_persistence", "pose_overlay")


def _ref(root: Path, path: Path, role: str) -> ArtifactRef:
    """A file handed to the script, hashed once per process while its bytes stand."""
    try:
        rel = str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        rel = str(path)
    return ArtifactRef(path=rel, role=role, sha256=sha256_cached(path),
                       size_bytes=path.stat().st_size)


def _selections(ctx: ToolContext, spec
                ) -> tuple[dict[str, dict[str, str]], list[Path], str]:
    """Each subsystem the study names (the protocol's pinned references, its selections, the
    manifest's components and groups) as an MDAnalysis selection of its atoms per filter;
    the files they were read from; the digest of the manifest they were resolved in."""
    manifest = protocol_manifest(ctx, spec) if spec is not None else None
    if manifest is None:
        return {}, [], ""
    names = [*spec.system.resolved, *spec.system.selections,
             *(c.id for c in manifest.components), *manifest.groups, *manifest.index_groups]
    out: dict[str, dict[str, str]] = {}
    for name in dict.fromkeys(names):
        held = (protocol_selection(ctx, spec, name, manifest)
                if name in spec.system.resolved
                else resolve_reference(manifest, name, spec.system.selections,
                                       ctx.workspace))
        if isinstance(held, ResolvedSelection):
            out[name] = {f: index_selection(held.spans, f) for f in FILTERS}
    pinned = [ctx.workspace.root / pin.path for pin in spec.system.pins()]
    return out, [p for p in pinned if p.is_file()], manifest.digest


def _run_selections(ctx: ToolContext, digest: str) -> dict[str, dict[str, str]] | None:
    """The components and groups of the manifest a run was compiled against, as
    MDAnalysis selections per filter; None when the study holds no such manifest."""
    manifest = read_manifest(ctx.workspace.root / "system" / f"{digest}.system.json")
    if manifest is None:
        return None
    out: dict[str, dict[str, str]] = {}
    for name in dict.fromkeys([*(c.id for c in manifest.components), *manifest.groups,
                               *manifest.index_groups]):
        held = resolve_reference(manifest, name, {}, ctx.workspace)
        if isinstance(held, ResolvedSelection):
            out[name] = {f: index_selection(held.spans, f) for f in FILTERS}
    return out


def _residues(root: Path) -> dict[str, dict]:
    """Each deposited residue label and its place in the system (0-based residue index),
    as the context states it to the script."""
    from myrmidon.engines.structure.prepare import load_residue_map

    return {label: {"residue_index": index - 1}
            for index, label in load_residue_map(root).value.items()}


def _decisions(ws) -> dict:
    """The study's decisions as its ledger records them, each with its event."""
    from myrmidon.core.evidence import study_decisions

    recorded = [{"event": event, **d.model_dump(mode="json", exclude={"result_type"})}
                for event, d in study_decisions(ws.ledger.events())]
    return {"recorded": recorded}


def _settings(ctx: ToolContext, stage: str) -> tuple[dict[str, dict], list[Path]]:
    """Each key the stage's rendered files set: its value, owner, source and status; the
    files and sidecars read."""
    root = ctx.workspace.root
    out: dict[str, dict] = {}
    read: list[Path] = []
    for rel in stage_files(ctx.workspace, stage).values():
        sidecar = read_sidecar(root, rel).value
        if sidecar is None:
            continue
        owners = sidecar.get("owner") or {}
        for key in file_origin(ctx, rel).keys:
            out[key.key] = {"value": key.value, "owner": owners.get(key.key, ""),
                            "source": key.origin, "status": key.status, "file": rel}
        read += [root / rel, root / (rel + ".myrmidon.json")]
    return out, [p for p in read if p.is_file()]


def _segment_topologies(ws, run: StageRun) -> EvidenceAvailability | None:
    """Whether a run's segments ran on one system, by the manifest each segment's run
    input record names: None when they did; partial when a segment's record names none;
    unavailable when they differ, and a series is then read segment by segment."""
    named = [run_input_record(ws, segment.file("run_input")).get("manifest")
             for segment in run.segments]
    sources = [r for segment in run.segments if (r := segment.file("run_input"))]
    if len(run.segments) < 2 or (all(named) and len(set(named)) == 1):
        return None
    if all(named):
        return EvidenceAvailability(state="unavailable", reason_code="SEGMENT_TOPOLOGY_DIFFERS",
                                    reason="the run's segments ran on systems of different "
                                    "manifests", sources=sources)
    return EvidenceAvailability(state="partial", reason_code="SEGMENT_TOPOLOGY_NOT_RECORDED",
                                reason="a segment's run input records no manifest: the "
                                "segments are joined as if they ran on one system",
                                sources=sources)


def _joined(arrays: dict, coverage: dict, stream: str, name: str,
            parts: list[tuple[np.ndarray, ArtifactRef]], unit: str, apart: bool,
            of: int) -> None:
    """One series over the run's segments, into ``arrays`` as ``<stream>:<name>:...``
    (each segment's as ``<stream>:<name>:<n>:...`` where they are kept apart), with what
    the join covers into ``coverage``."""
    merged = continued([p for p, _ in parts], [s for _, s in parts])
    held = merged.availability
    if apart:
        held = EvidenceAvailability(
            state="partial", reason_code="SEGMENT_TOPOLOGY_DIFFERS", sources=held.sources,
            coverage=held.coverage, reason="the run's segments ran on systems of different "
            "manifests: each segment's series is kept apart")
    elif len(parts) < of and held.state == "available":
        held = EvidenceAvailability(
            state="partial", reason_code="TERM_MISSING_IN_SEGMENT", sources=held.sources,
            coverage=held.coverage, reason=f"{name} is in {len(parts)} of the run's {of} "
            "segments")
    if apart or merged.series is None:
        for n, part in enumerate(merged.parts):
            arrays[f"{stream}:{name}:{n}:time_ps"] = part[:, 0]
            arrays[f"{stream}:{name}:{n}:values"] = part[:, 1]
    else:
        arrays[f"{stream}:{name}:time_ps"] = merged.series[:, 0]
        arrays[f"{stream}:{name}:values"] = merged.series[:, 1]
    arrays[f"{stream}:{name}:unit"] = np.asarray(unit)
    coverage[f"{stream}:{name}"] = held.model_dump(mode="json")


def _series(ctx: ToolContext, run: StageRun, terms: list[str], out: Path
            ) -> tuple[Path | None, dict]:
    """What a run's files state that only an engine's reader reads, as arrays a script
    loads: every term of its energy files and the per-step series of its logs, over every
    segment, joined as a measurement joins them; and, per series, what the join covers.
    (None, ...) when there is none."""
    arrays: dict[str, np.ndarray] = {}
    coverage: dict[str, dict] = {}
    topology = _segment_topologies(ctx.workspace, run)
    apart = topology is not None and topology.state == "unavailable"
    if topology is not None:
        coverage["segments"] = topology.model_dump(mode="json")
    held = run.files("energy")
    engine = (engine_reading(ctx, run.stage, Path(held[-1].path), "energy_series")[0]
              if held else None)
    parts: dict[str, list] = {}
    units: set[str] = set()
    energies = run.files("energy") if terms and engine is not None else []
    for energy in energies:
        out.parent.mkdir(parents=True, exist_ok=True)
        read = engine.energy_series(ctx, ctx.workspace.resolve(energy.path), terms, out.parent)
        if read.path is not None:
            # the value axis states one unit only where every term asked has it
            units.add(read.unit)
            for name, series in read.series.items():
                parts.setdefault(name, []).append(
                    (np.column_stack([series.time_ps, series.values]), energy))
    unit = units.pop() if len(units) == 1 else ""
    for name, held in parts.items():
        _joined(arrays, coverage, "energy", name, held, unit, apart, len(energies))
    logs = run.files("qm_log") or run.files("log")
    found: dict[str, list] = {}
    units_of: dict[str, str] = {}
    for log in logs:
        path = ctx.workspace.resolve(log.path)
        reader = adapter_of_file(path) if path.is_file() else None
        if reader is None or reader.log_series is None:
            continue
        for name, (series, unit) in reader.log_series(path).items():
            found.setdefault(name, []).append(
                (np.column_stack([series.time_ps, series.values]), log))
            units_of[name] = unit
    for name, held in found.items():
        _joined(arrays, coverage, "log", name, held, units_of[name], apart, len(logs))
    if not arrays:
        return None, coverage
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return out, coverage


def _read_once(ctx: ToolContext, run: StageRun, present: dict, out: Path
               ) -> tuple[list[str] | None, Path | None, dict]:
    """(the run's energy terms, its series as ``out``, what each covers), read by the engines'
    readers at most once for a collected run: kept under the study's ``.myrmidon/series/`` by
    the run and the hashes its ledger records of the files read, and copied beside the
    script — never linked, for a confined script cannot read the study's state directory."""
    read = [*run.files("energy"), *run.files("qm_log"), *run.files("log")]
    key = hashlib.sha256(json.dumps([run.run_id, [a.sha256 for a in read]]).encode()
                         ).hexdigest()[:32]
    held = ctx.workspace.state_dir / "series"
    record, arrays = held / f"{key}.json", held / f"{key}.npz"
    try:
        kept = json.loads(record.read_text())
        if kept["series"]:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(arrays, out)
        return kept["terms"], out if kept["series"] else None, kept["coverage"]
    except (OSError, ValueError, KeyError):
        pass
    root = ctx.workspace.root
    reader = (engine_reading(ctx, run.stage, Path(present["energy"][-1]), "energy_terms")[0]
              if "energy" in present else None)
    terms = (reader.energy_terms(ctx, root / present["energy"][-1]).value or []
             if reader is not None else None)
    series, coverage = _series(ctx, run, terms or [], out)
    held.mkdir(parents=True, exist_ok=True)
    if series is not None:
        shutil.copyfile(series, arrays)
    record.write_text(json.dumps({"terms": terms, "series": series is not None,
                                  "coverage": coverage}))
    return terms, series, coverage


def _run_files(ctx: ToolContext, run: StageRun, analysed: dict[str, AnalysisTopology]
               ) -> dict:
    """The files a run left that are on disk, by role, oldest segment first, with the run
    input and topology it read; where the run is analysed with another file than its run
    input (measure.py's ``analysis_topology``, held in ``analysed`` by run), that file as
    ``analysis_topology`` with the format MDAnalysis reads it in; and where that file is
    refused, why, which the SDK's ``universe`` refuses with rather than open the run input."""
    root = ctx.workspace.root
    files: dict[str, list[str]] = {}
    for segment in run.segments:
        for artifact in segment.outputs:
            held = files.setdefault(artifact.role, [])
            if artifact.path not in held:
                held.append(artifact.path)
    for role in ("run_input", "topology"):  # what the run read that a script reads too
        found = run.file(role)
        if found is not None and role not in files:
            files[role] = [found.path]
    if run.run_id not in analysed:
        analysed[run.run_id] = analysis_topology(ctx, run)
    topology = analysed[run.run_id]
    entry: dict = {}
    if topology.refused:
        entry["analysis_topology_refused"] = topology.refused
    elif topology.path and topology.path not in files.get("run_input", []):
        files["analysis_topology"] = [topology.path]
        if (named := topology_format(Path(topology.path))) is not None:
            entry["topology_format"] = named
    trajectories = files.get("trajectory", [])
    clock = (engine_reading(ctx, run.stage, Path(trajectories[-1]), "frame_times")[0]
             if trajectories else None)
    if clock is not None:  # frames stamped otherwise than with the run's time: re-timed
        retimed = joined(ctx, run, "trajectory")
        files["trajectory"] = [retimed.path] if not retimed.error else []
        if retimed.error:
            entry["trajectory_unread"] = retimed.error
    present = {role: [p for p in paths if (root / p).is_file()]
               for role, paths in files.items()}
    return {"files": {role: paths for role, paths in present.items() if paths}, **entry}


def _runs(ctx: ToolContext, analysed: dict[str, AnalysisTopology]) -> dict[str, dict]:
    """Every collected run of the study's stages by its run_id: its stage, status, manifest
    and files, so a script reaches a replica as it reaches the latest run."""
    ws = ctx.workspace
    return {run.run_id: {"stage": run.stage, "status": run.status,
                         "manifest": run_manifest(ws, run), **_run_files(ctx, run, analysed)}
            for run in StageRun.all(ws)}


def _measurements(ws) -> list[dict]:
    """The measurements the ledger records: each its event, stage, quantity and context."""
    recorded = [(f"{ev.event_id}:{n}" if len(held) > 1 else ev.event_id, m)
                for ev in ws.ledger.events() if ev.ok
                for held in [measurement_records(ev.measured or {})]
                for n, m in enumerate(held)]
    return [{"event": e, "stage": m.get("stage", ""),
             "measured": m.get("deliverable") or m.get("property", ""),
             "context": MeasurementContext.of_measured(m).model_dump(mode="json")}
            for e, m in recorded]


def _layout(root: Path, ev, m: Measurement) -> dict | None:
    """How the data file a measurement wrote is laid out, read from the file itself and the
    measurement's record (its extractor's ``axis`` and ``metric``, its quantities' names and
    units): the axis by its key; each quantity on that axis by its key, and by its column
    under the file's label array where the values hold a column per label; every other
    numeric array as a table column off the axis. None where the file is not the bytes the
    measuring call recorded, or holds no such axis."""
    recorded = next((a for a in ev.outputs if a.path == m.file), None)
    path = root / m.file
    axis, metric = m.data.get("axis"), m.data.get("metric")
    if (recorded is None or not axis or not path.is_file()
            or sha256_cached(path) != recorded.sha256):
        return None
    try:
        with np.load(path) as held:
            arrays = {k: held[k] for k in held.files}
    except (OSError, ValueError):
        return None
    if axis not in arrays:
        return None
    units = {q.name: q.unit for q in m.quantities}
    values = arrays.get(metric)
    if values is None or values.ndim not in (1, 2) or len(values) != len(arrays[axis]):
        quantities, labels = {}, ""  # a table: no array of the metric stands on the axis
    elif values.ndim == 1:
        named = m.quantities[0].name if m.quantities else metric
        quantities, labels = {named: {"key": metric, "unit": units.get(named, "")}}, ""
    else:
        labels = next((k for k, a in arrays.items() if a.dtype.kind in "US"
                       and a.shape == values.shape[1:]), "")
        if not labels:
            return None
        quantities = {str(label): {"key": metric, "column": n,
                                   "unit": units.get(str(label), "")}
                      for n, label in enumerate(arrays[labels])}
    columns = {k: {"key": k, "unit": ""} for k, a in arrays.items()
               if k not in (axis, labels) and k not in {q["key"] for q in quantities.values()}
               and a.ndim == 1 and a.dtype.kind not in "US"}
    return {"file": m.file, "sha256": recorded.sha256,
            "axis": {"key": axis, "unit": _AXIS_UNIT.get(axis, "")},
            "quantities": quantities, **({"labels": labels} if labels else {}),
            "columns": columns}


def measured_deliverables(ws, spec) -> dict[str, dict]:
    """Each property the protocol names as a deliverable, as its data stands: resolved to the
    latest successful measuring event of its definition as it stands (``observable_digest``)
    over its stage's collected run as it stands (``StageRun.read_by``), with that event,
    run, data file and hash, the file's
    layout (:func:`_layout`), the frames and the window it covers. A time series has the
    axis ``time_ps``, a profile over atoms ``atom_index``, and what is tabulated off the
    axis (a coordinator's occupancy) is a column. One with no such measurement, or whose
    data cannot be read as recorded, is ``available`` False with its ``reason_code``."""
    ledger = list(ws.ledger.events())
    order = {ev.event_id: n for n, ev in enumerate(ledger)}
    events = [ev for ev in ledger if ev.ok and ev.kind == "call"
              and isinstance(ev.result, Measurement)
              and "DELIVERABLE_STAGE_MISMATCH" not in ev.knowledge_refs]
    runs: dict[str, StageRun | None] = {}
    out: dict[str, dict] = {}
    for name, d in (spec.observables if spec is not None else {}).items():
        if not d.property:
            continue
        if d.over not in runs:
            try:
                runs[d.over] = StageRun.of(ws, d.over)
            except StageRunError:
                runs[d.over] = None
        run, digest = runs[d.over], d.digest()
        said = {"property": d.property, "stage": d.over, "run": run.run_id if run else "",
                "observable_digest": digest}
        found = [ev for ev in events if ev.result.deliverable in ("", name)
                 and ev.result.observable_digest == digest and ev.result.observable.over == d.over
                 and run is not None and ev.result.context is not None
                 and run.read_by(ev.result.context.run_id, ev.event_id, order)]
        if not found:
            out[name] = {"available": False, **said, "reason_code": "DELIVERABLE_NOT_MEASURED",
                         "reason": f"no successful measurement of {name} as the protocol "
                         f"states it over the collected run of stage {d.over}"}
            continue
        ev, m = found[-1], found[-1].result
        layout = _layout(ws.root, ev, m)
        if layout is None:
            out[name] = {"available": False, **said, "event": ev.event_id,
                         "reason_code": "DELIVERABLE_DATA_UNREAD",
                         "reason": f"the data {name} was measured into ({m.file or 'no file'}"
                         f", event {ev.event_id}) is not on disk as that call recorded it"}
            continue
        cover = m.context.coverage
        out[name] = {"available": True, **said, "event": ev.event_id, **layout,
                     "frames": m.frames,
                     "coverage": cover.model_dump(mode="json", exclude_none=True)
                     if cover is not None else {}}
    return out


def measured_calibration(ws) -> dict | None:
    """The latest evaluation of a frozen candidate scored on its final groups, as a figure
    draws it: its ``event``, the revision frozen, its bundled ``topology`` and that file's
    SHA-256 as frozen, and per plot of ``CALIBRATION_PLOTS`` its arrays by name, each a
    ``label`` per row: ``parameter_shifts``, each parameter the revisions it was fitted
    through moved, its ``parent`` value and its ``fitted`` one (the first revision's parent,
    the last's fitted); ``final_force_residuals``, each final group's force error over all
    QM atoms and each QM atom group, the ``parent``'s and the ``candidate``'s, in
    kJ mol^-1 nm^-1. None before a candidate is scored."""
    from pathlib import PurePosixPath

    from myrmidon.core.fitting import FitSummary, FrozenEvaluationSummary
    from myrmidon.core.lineage import fit_chain

    found = next((ev for ev in reversed(list(ws.ledger.events())) if ev.ok
                  and isinstance(ev.result, FrozenEvaluationSummary) and ev.result.final),
                 None)
    if found is None:
        return None
    frozen = found.result
    moved: dict[tuple, list[float]] = {}
    for fit in reversed([f for f in fit_chain(ws, frozen.topology)
                         if isinstance(f, FitSummary)]):
        for shift in fit.shifts:
            key = (shift.term, "-".join(shift.atoms), shift.quantity)
            moved.setdefault(key, [shift.parent, shift.fitted])[1] = shift.fitted
    residuals = [(f"{c.group}/{name}", p.force_rmse, q.force_rmse) for c in frozen.final
                 for name, p, q in [("all", c.parent, c.candidate), *(
                     (p.group, p, q) for p, q in zip(c.parent.groups, c.candidate.groups,
                                                     strict=True))]]
    inside = str(PurePosixPath(frozen.topology).relative_to(frozen.bundle))
    return {"event": found.event_id, "selected_fit": frozen.selected_fit,
            "topology": frozen.topology, "sha256": frozen.bundle_files.get(inside, ""),
            "unit": frozen.unit, "arrays": {
                "parameter_shifts": {"label": [" ".join(k) for k in moved],
                                     "parent": [v[0] for v in moved.values()],
                                     "fitted": [v[1] for v in moved.values()]},
                "final_force_residuals": {"label": [r[0] for r in residuals],
                                          "parent": [r[1] for r in residuals],
                                          "candidate": [r[2] for r in residuals]}}}


#: where the stage walk records what it has done under the mandate it holds
#: (``orchestration/continuation.py::RECOVERY_FILE``)
RECOVERY = "recovery.json"


def pose_states(ws, design) -> dict[str, str | None]:
    """The state of each candidate stage's latest run, as ``CryoEMPoseDesign.terminal``
    reads it: ``live`` while a job of the stage is pending or its failed run may still be
    recovered, ``failed`` once the walk recorded that run as the stage's end (as it last
    recorded, under the mandate it held), else ``collected``; None for a stage never
    run."""
    from myrmidon.execution.jobs import existing_jobstore

    store = existing_jobstore(ws)
    live = {label.split(":")[1] for r in (store.list(pending_only=True) if store else [])
            if (label := r.label or "").startswith("stage:")}
    try:
        recorded = json.loads((ws.state_dir / RECOVERY).read_text())
    except (OSError, ValueError):
        recorded = {}
    progress = recorded.get("progress") or {}
    states = {}
    for stage in design.stages():
        runs = StageRun.all(ws, stage, include_failed=True)
        run = runs[-1] if runs else None
        states[stage] = (None if run is None else "live" if stage in live
                         else run.status if run.status == "collected"
                         or (progress.get(stage) or {}).get("ended") == run.segments[-1].submission
                         else "live")
    return states


def _ligand_placement(ws, spec) -> tuple[dict | None, list[ArtifactRef]]:
    """The protocol's candidate placements as a script reads it, with the maps it is
    handed: the work map, and the reserved half-map, named and handed, only once every
    candidate has a terminal status (``CryoEMPoseDesign.terminal``: each stage completed,
    failed, or missing after a failure before it, none running or waiting;
    ``reserved_sealed`` until then), so no candidate is scored on it while one can
    change."""
    design = spec.design_of("ligand_placement") if spec is not None else None
    if design is None:
        return None, []
    settled = all(c["status"] != "running"
                  for c in design.terminal(pose_states(ws, design)).values())
    root = Path(ws.root)
    maps = [path for path in (design.work_map, design.reserved_map if settled else "")
            if path and (root / path).is_file()]
    stated = design.model_dump(mode="json")
    return ({**stated, "reserved_map": stated["reserved_map"] if settled else "",
             "reserved_sealed": not settled},
            [_ref(root, root / path, "density_map") for path in maps])


def _siblings(ctx: ToolContext, studies: dict[str, Path]) -> tuple[dict, list[ArtifactRef]]:
    """Each other study a script compares against, by name: each stage's latest run and the
    files it left, every one of them hashed as an input of the call."""
    from myrmidon.core.workspace import Workspace

    held: dict[str, dict] = {}
    refs: list[ArtifactRef] = []
    for name, root in studies.items():
        other = Workspace.open(root)
        latest = {r.stage: r for r in StageRun.all(other)}
        stages = {}
        for stage, run in latest.items():
            files: dict[str, list[str]] = {}
            for segment in run.segments:
                for artifact in segment.outputs:
                    path = root / artifact.path
                    if path.is_file() and str(path) not in files.get(artifact.role, []):
                        files.setdefault(artifact.role, []).append(str(path))
                        refs.append(_ref(ctx.workspace.root, path, f"study:{name}"))
            stages[stage] = {"run_id": run.run_id, "files": files}
        held[name] = {"root": str(root), "stages": stages}
    return held, refs


def write_study_context(ctx: ToolContext, cwd: Path, sdk: Path,
                        studies: dict[str, Path] | None = None) -> list[ArtifactRef]:
    """The study as a script in ``cwd`` reads it: the context file and the series extracted
    for it written there (data only: the script imports the SDK where it is installed), and
    the ArtifactRef of every file the context names and of ``sdk``, the SDK's source the
    script imports, for the call to hash as its inputs before the run; ``studies``, other
    studies of the project by name, with each stage's latest run and its files. The study's
    question is its protocol's and its decisions its ledger's. The files written in ``cwd``
    are the call's own outputs too."""
    ws = ctx.workspace
    root = ws.root
    spec = read_protocol(ws)
    handed: list[ArtifactRef] = []
    cwd.mkdir(parents=True, exist_ok=True)
    selections, pinned, resolved_in = _selections(ctx, spec)
    run_selections: dict[str, dict] = {}
    residues = _residues(root)
    stages: dict[str, dict] = {}
    settings: dict[str, dict] = {}
    names = [s.name for s in spec.stages] if spec is not None else []
    analysed: dict[str, AnalysisTopology] = {}  # each run's topology checked once
    for name in names:
        rendered, read = _settings(ctx, name)
        if rendered:
            settings[name] = rendered
            handed += [_ref(root, p, "stage_setting") for p in read]
        try:
            run = StageRun.of(ws, name)
        except StageRunError:
            continue
        left = _run_files(ctx, run, analysed)
        present = left["files"]
        manifest = run_manifest(ws, run)
        entry: dict = {**left, "run_id": run.run_id, "manifest": manifest,
                       "system": run_provenance(ws, run).model_dump(mode="json")}
        if manifest and manifest != resolved_in and manifest not in run_selections:
            held = _run_selections(ctx, manifest)
            if held is not None:
                run_selections[manifest] = held
                handed.append(_ref(root, root / "system" / f"{manifest}.system.json",
                                   "system"))
        handed += [_ref(root, root / p, role) for role, paths in present.items()
                   for p in paths]
        terms, series, entry["coverage"] = _read_once(ctx, run, present,
                                                     cwd / SERIES / f"{name}.npz")
        if terms is not None:
            entry["energy_terms"] = terms
        if series is not None:
            entry["series"] = str(series.relative_to(cwd))
            handed.append(_ref(root, series, "study_series"))
        stages[name] = entry
    context = {
        "root": str(root), "study": root.name,
        "question": spec.question if spec is not None else "",
        "stages": stages, "selections": selections, "selections_manifest": resolved_in,
        "run_selections": run_selections, "residues": residues,
        "runs": (runs := _runs(ctx, analysed)),
        "decisions": _decisions(ws),
        "settings": settings,
    }
    handed += [_ref(root, sdk, "study_sdk"), *(_ref(root, p, "system") for p in pinned)]
    # what the script was handed, as its call hashes it: what a measurement or a figure
    # it records may cite
    seen = {a.path for a in handed}
    handed += [_ref(root, root / p, role) for held in runs.values()
               for role, paths in held["files"].items() for p in paths if p not in seen]
    context["measurements"] = _measurements(ws)
    # each measured deliverable's data, read by its recorded layout, never by a key's place
    context["deliverables"] = measured_deliverables(ws, spec)
    handed += [_ref(root, root / d["file"], "measurement_data")
               for d in context["deliverables"].values() if d["available"]]
    context["calibration"] = measured_calibration(ws)
    if context["calibration"] and (root / context["calibration"]["topology"]).is_file():
        handed.append(_ref(root, root / context["calibration"]["topology"], "topology"))
    context["cryoem_pose"], maps = _ligand_placement(ws, spec)
    handed += maps
    context["studies"], others = _siblings(ctx, studies or {})
    handed += others
    context["handed"] = {a.path: a.sha256 for a in handed}
    (cwd / CONTEXT).write_text(json.dumps(context, indent=1))
    handed.append(_ref(root, cwd / CONTEXT, "study_context"))
    return list({a.path: a for a in handed}.values())


def opened(cwd: Path, root: Path) -> list[str]:
    """The files the script's study view says it opened, as the study names them: what it
    used of what it was handed, the script's own word."""
    try:
        held = json.loads((cwd / READS).read_text())
    except (OSError, ValueError):
        return []
    out = []
    for path in held if isinstance(held, list) else []:
        try:
            out.append(str(Path(path).resolve().relative_to(root.resolve())))
        except ValueError:
            out.append(str(path))
    return out


def atom_vectors(cwd: Path, root: Path) -> tuple[list[ArtifactRef], dict[str, str]]:
    """The atom-vector files the script saved through its study view (``save_atom_vectors``):
    (each that reads as one and cites files still the bytes the script was handed, as an
    artifact of the call; why each other is not kept, by its name)."""
    try:
        listed = json.loads((cwd / VECTORS).read_text())
    except (OSError, ValueError):
        return [], {}
    kept, refused = [], {}
    for path in map(Path, listed if isinstance(listed, list) else []):
        if not path.resolve().is_relative_to(cwd.resolve()):
            continue
        try:
            read_atom_vectors(root, path)
        except ValueError as exc:
            refused[path.name] = str(exc)
            continue
        kept.append(_ref(root, path, "atom_vectors"))
    return kept, refused
