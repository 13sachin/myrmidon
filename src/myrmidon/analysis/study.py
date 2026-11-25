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

from myrmidon.analysis.energy import parse_xvg_unit, term_series
from myrmidon.analysis.segments import merged_series
from myrmidon.analysis.selection import (
    FILTERS,
    index_selection,
    mandate_manifest,
    mandate_selection,
)
from myrmidon.analysis.selection import resolve as resolve_reference
from myrmidon.analysis.system_view import run_manifest, system_view
from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.lineage import stage_files, study_choices
from myrmidon.core.mandate import read_mandate
from myrmidon.core.manifest import ResolvedSelection, read_manifest
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext
from myrmidon.engines.file_origin import file_origin, read_sidecar
from myrmidon.engines.registry import adapter_of_file, adapter_with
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


def _series(ctx: ToolContext, run: StageRun, terms: list[str], out: Path) -> Path | None:
    """What a run's files state that only an engine's reader reads, as arrays a script
    loads: every term of its energy files over every segment, joined as a measurement joins
    them, and the per-step series of its last segment's log. None when there is none."""
    arrays: dict[str, np.ndarray] = {}
    engine = adapter_with("energy_series")
    parts: dict[str, list[np.ndarray]] = {}
    units: set[str] = set()
    for energy in run.files("energy") if terms and engine is not None else ():
        out.parent.mkdir(parents=True, exist_ok=True)
        xvg, _ = engine.energy_series(ctx, ctx.workspace.resolve(energy.path), terms,
                                      out.parent)
        if xvg.is_file():
            text = xvg.read_text()
            # the value axis states one unit only where every term asked has it
            units.add(parse_xvg_unit(text))
            for name, series in term_series(text, terms).items():
                parts.setdefault(name, []).append(
                    np.column_stack([series.time_ps, series.values]))
    unit = units.pop() if len(units) == 1 else ""
    for name, segments in parts.items():
        joined = merged_series(segments)
        arrays[f"energy:{name}:time_ps"] = joined[:, 0]
        arrays[f"energy:{name}:values"] = joined[:, 1]
        arrays[f"energy:{name}:unit"] = np.asarray(unit)
    log = run.file("qm_log") or run.file("log")
    path = ctx.workspace.resolve(log.path) if log is not None else None
    engine = adapter_of_file(path) if path is not None and path.is_file() else None
    if engine is not None and engine.log_series is not None:
        for name, (series, unit) in engine.log_series(path).items():
            arrays[f"log:{name}:time_ps"] = np.asarray(series.time_ps)
            arrays[f"log:{name}:values"] = np.asarray(series.values)
            arrays[f"log:{name}:unit"] = np.asarray(unit)
    if not arrays:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)
    return out


def write_study_context(ctx: ToolContext, cwd: Path, sdk: Path) -> list[ArtifactRef]:
    """The study as a script in ``cwd`` reads it: the context file and the series extracted
    for it written there (data only: the script imports the SDK where it is installed), and
    the ArtifactRef of every file the context names and of ``sdk``, the SDK's source the
    script imports, for the call to hash as its inputs before the run. The files written in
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
    energy_reader = adapter_with("energy_terms")
    for name in names:
        rendered, read = _settings(ctx, name)
        if rendered:
            settings[name] = rendered
            handed += [_ref(root, p, "stage_setting") for p in read]
        try:
            run = StageRun.of(ws, name)
        except StageRunError:
            continue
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
        present = {role: [p for p in paths if (root / p).is_file()]
                   for role, paths in files.items()}
        present = {role: paths for role, paths in present.items() if paths}
        manifest = run_manifest(ws, run)
        entry: dict = {"files": present, "run_id": run.run_id, "manifest": manifest,
                       "system": system_view(ws, run).model_dump(mode="json")}
        if manifest and manifest != resolved_in and manifest not in run_selections:
            held = _run_selections(ctx, manifest)
            if held is not None:
                run_selections[manifest] = held
                handed.append(_ref(root, root / "system" / f"{manifest}.system.json",
                                   "system"))
        handed += [_ref(root, root / p, role) for role, paths in present.items()
                   for p in paths]
        if "energy" in present and energy_reader is not None:
            entry["energy_terms"] = energy_reader.energy_terms(
                ctx, root / present["energy"][-1]).value or []
        series = _series(ctx, run, entry.get("energy_terms", []),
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
        "decisions": _decisions(ws, mandate), "settings": settings,
    }
    (cwd / CONTEXT).write_text(json.dumps(context, indent=1))
    mandate_file = root / "mandate.yaml"
    handed += [_ref(root, sdk, "study_sdk"), _ref(root, cwd / CONTEXT, "study_context"),
               *(_ref(root, p, "system") for p in pinned),
               *([_ref(root, mandate_file, "mandate")] if mandate_file.is_file() else [])]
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
