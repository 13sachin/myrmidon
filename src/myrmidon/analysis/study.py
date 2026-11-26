"""The harness's side of a script that reads a study (the ``myrmidon_study`` package,
installed beside the harness, ``sdk/myrmidon_study`` in its repository): before the run,
everything the script may use is resolved here into one context file beside it, and every
file the context names is returned as an input of the call, so the ledger hashes what the
script was handed before it ran.

A confined script cannot import the harness, so what needs the harness's own readers is read
here: the subsystems as MDAnalysis selections of the atom indices the mandate pins, the
residues, the settled choices and decisions, each stage's settings with their sources, each
energy file's terms, and the series only an engine's tool or reader reads (an energy file's
terms, a coupled log's per-step table). The engines are reached through their adapters, so a
script runs no engine of its own."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from myrmidon.analysis.comparison import compare_measured, compare_runs
from myrmidon.analysis.energy import parse_xvg_unit, term_series
from myrmidon.analysis.measure import AnalysisTopology, analysis_topology
from myrmidon.analysis.segments import continued, engine_reading, joined
from myrmidon.analysis.selection import (
    FILTERS,
    index_selection,
    mandate_manifest,
    mandate_selection,
)
from myrmidon.analysis.selection import resolve as resolve_reference
from myrmidon.analysis.system_view import run_input_record, run_manifest, system_view
from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.evidence import EvidenceAvailability
from myrmidon.core.lineage import stage_files, study_choices
from myrmidon.core.mandate import read_mandate
from myrmidon.core.manifest import ResolvedSelection, read_manifest
from myrmidon.core.observable import MeasurementContext, measurement_records
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext
from myrmidon.engines.file_origin import file_origin, read_sidecar
from myrmidon.engines.registry import adapter_of_file, topology_format
from myrmidon_study import READS

#: the files a script's directory is given, beside the script
CONTEXT = "_myrmidon_study.json"
SERIES = "_myrmidon_series"


def _ref(root: Path, path: Path, role: str) -> ArtifactRef:
    """A file handed to the script, hashed once per process while its bytes stand."""
    try:
        rel = str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        rel = str(path)
    return ArtifactRef(path=rel, role=role, sha256=sha256_cached(path),
                       size_bytes=path.stat().st_size)


def _selections(ctx: ToolContext, mandate
                ) -> tuple[dict[str, dict[str, str]], list[Path], str]:
    """Each subsystem the study names (the mandate's pinned references, its selections, the
    manifest's components and groups) as an MDAnalysis selection of its atoms per filter;
    the files they were read from; the digest of the manifest they were resolved in."""
    manifest = mandate_manifest(ctx, mandate) if mandate is not None else None
    if manifest is None:
        return {}, [], ""
    names = [*mandate.system.resolved, *mandate.system.selections,
             *(c.id for c in manifest.components), *manifest.groups, *manifest.index_groups]
    out: dict[str, dict[str, str]] = {}
    for name in dict.fromkeys(names):
        held = (mandate_selection(ctx, mandate, name, manifest)
                if name in mandate.system.resolved
                else resolve_reference(manifest, name, mandate.system.selections,
                                       ctx.workspace))
        if isinstance(held, ResolvedSelection):
            out[name] = {f: index_selection(held.spans, f) for f in FILTERS}
    pinned = [ctx.workspace.root / pin.path for pin in mandate.system.pins()]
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


def _decisions(ws, mandate) -> dict:
    """The study's modeling choices, each with how it was settled, and the mandate's
    decisions, the researcher's and the proposed."""
    choices = [{"choice": choice.model_dump(mode="json"), "event": event,
                "settled": settled.model_dump(mode="json") if settled is not None else None}
               for choice, settled, event in study_choices(ws)]
    decided = mandate.decisions.model_dump(mode="json") if mandate is not None else {}
    return {"choices": choices, **decided}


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


def as_asked(found: dict, terms: list[str]) -> dict:
    """The series an energy file holds, by the names they were asked by: the engine's menu
    labels (``Proper-Dih.``) where its file's legends spell them with spaces (``Proper
    Dih.``), else, the series being written in the order asked, by position; as the file
    names them where it holds another number of them."""
    asked = set(terms)
    named = {(n.replace(" ", "-") if n not in asked and n.replace(" ", "-") in asked else n): v
             for n, v in found.items()}
    if set(named) <= asked or len(found) != len(terms):
        return named
    return dict(zip(terms, found.values(), strict=True))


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
        xvg, _ = engine.energy_series(ctx, ctx.workspace.resolve(energy.path), terms,
                                      out.parent)
        if xvg.is_file():
            text = xvg.read_text()
            # the value axis states one unit only where every term asked has it
            units.add(parse_xvg_unit(text))
            for name, series in as_asked(term_series(text, terms), terms).items():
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


def _comparisons(ctx: ToolContext) -> tuple[list[dict], dict[str, dict]]:
    """The measurements the ledger records (each its event, stage, quantity and context),
    and the comparison of each two of one quantity and of each two runs of one stage, keyed
    ``<first>|<second>``."""
    from itertools import combinations

    ws = ctx.workspace
    recorded = [(f"{ev.event_id}:{n}" if len(held) > 1 else ev.event_id, m)
                for ev in ws.ledger.events() if ev.ok
                for held in [measurement_records(ev.measured or {})]
                for n, m in enumerate(held)]
    measurements = [{"event": e, "stage": m.get("stage", ""),
                     "measured": m.get("deliverable") or m.get("property", ""),
                     "context": MeasurementContext.of_measured(m).model_dump(mode="json")}
                    for e, m in recorded]
    out: dict[str, dict] = {}
    for (ea, a), (eb, b) in combinations(recorded, 2):
        if (a.get("deliverable") or a.get("property")) == (b.get("deliverable")
                                                         or b.get("property")):
            out[f"{ea}|{eb}"] = compare_measured(a, b).model_dump(mode="json")
    runs = StageRun.all(ws)
    for first, second in combinations(runs, 2):
        if first.stage == second.stage:
            out[f"{first.run_id}|{second.run_id}"] = compare_runs(
                ctx, [first.run_id, second.run_id]).model_dump(mode="json")
    return measurements, out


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
    studies of the project by name, with each stage's latest run and its files. The files written in
    ``cwd`` are the call's own outputs too."""
    ws = ctx.workspace
    root = ws.root
    mandate = read_mandate(ws)
    handed: list[ArtifactRef] = []
    cwd.mkdir(parents=True, exist_ok=True)
    selections, pinned, resolved_in = _selections(ctx, mandate)
    run_selections: dict[str, dict] = {}
    residues = _residues(root)
    stages: dict[str, dict] = {}
    settings: dict[str, dict] = {}
    names = [s.name for s in mandate.method.stages] if mandate is not None else []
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
                       "system": system_view(ws, run).model_dump(mode="json")}
        if manifest and manifest != resolved_in and manifest not in run_selections:
            held = _run_selections(ctx, manifest)
            if held is not None:
                run_selections[manifest] = held
                handed.append(_ref(root, root / "system" / f"{manifest}.system.json",
                                   "system"))
        handed += [_ref(root, root / p, role) for role, paths in present.items()
                   for p in paths]
        energy_reader = (engine_reading(ctx, name, Path(present["energy"][-1]), "energy_terms")[0]
                         if "energy" in present else None)
        if energy_reader is not None:
            entry["energy_terms"] = energy_reader.energy_terms(
                ctx, root / present["energy"][-1]).value or []
        series, entry["coverage"] = _series(ctx, run, entry.get("energy_terms", []),
                                            cwd / SERIES / f"{name}.npz")
        if series is not None:
            entry["series"] = str(series.relative_to(cwd))
            handed.append(_ref(root, series, "study_series"))
        stages[name] = entry
    context = {
        "root": str(root), "study": root.name,
        "question": mandate.question if mandate is not None else "",
        "mandate": mandate.digest if mandate is not None else "",
        "stages": stages, "selections": selections, "selections_manifest": resolved_in,
        "run_selections": run_selections, "residues": residues,
        "runs": (runs := _runs(ctx, analysed)),
        "decisions": _decisions(ws, mandate), "settings": settings,
    }
    mandate_file = root / "mandate.yaml"
    handed += [_ref(root, sdk, "study_sdk"), *(_ref(root, p, "system") for p in pinned),
               *([_ref(root, mandate_file, "mandate")] if mandate_file.is_file() else [])]
    # what the script was handed, as its call hashes it: what a measurement or a figure
    # it records may cite
    seen = {a.path for a in handed}
    handed += [_ref(root, root / p, role) for held in runs.values()
               for role, paths in held["files"].items() for p in paths if p not in seen]
    context["measurements"], context["comparisons"] = _comparisons(ctx)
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
