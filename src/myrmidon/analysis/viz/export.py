"""The coordinates a scene is drawn from, written for a viewer that is told everything:

    source: a stage's run (+ a second run to compare) | structure files
      ├─ selections ──► the protocol's own atoms (analysis/selection.py): 1-based spans
      ├─ topology with bonds ──► each frame's molecules made whole, the box wrapped around
      │   the group the frames are superposed on, the covalent bonds written as a table
      └─ align_on ──► each frame fitted on it to the first (Kabsch, MDAnalysis)
      ──► one coordinate file a frame, in the system's atom order

A viewer's own residue numbers and its bonds guessed from distances never enter: atoms are
named by ordinal, and bonds are the topology's.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.errors import MyrmidonError

Ensemble = Literal["primary", "compare"]
#: the suffix of a file written here: Protein Data Bank format under the wwPDB's own suffix,
#: which MDAnalysis, the engines and the viewers each read as that format
COORDINATES = ".ent"


class SceneExportError(MyrmidonError):
    """Why a scene's coordinates could not be written: ``finding`` is the refusal."""

    def __init__(self, code: str, message: str, suggestion: str = "", **details):
        super().__init__(message)
        self.finding = Finding(id=code, message=message, suggestion=suggestion or None,
                               details=details)


class ExportedFrame(BaseModel):
    path: str
    ensemble: Ensemble = "primary"
    #: the run the frame is of (``<stage>@<event>``), or the structure file it is
    source: str
    frame: int | None = None
    time_ps: float | None = None
    #: after the fit on ``align_on``, over its atoms; None where nothing was fitted
    fit_rmsd_angstrom: float | None = None


class ExportedSceneInputs(BaseModel):
    frames: list[ExportedFrame]
    n_atoms: int
    spans: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)
    #: the bond table (1-based ordinal pairs) of the topology, "" where it holds no bonds
    bonds: str = ""
    alignment: Literal["kabsch", "none"] = "none"
    transformations: list[str] = Field(default_factory=list)
    #: the files of the runs read, and the files written here
    read: list[ArtifactRef] = Field(default_factory=list)
    written: list[ArtifactRef] = Field(default_factory=list)


def sampled_frames(n: int, frames: list[int], sample: str) -> list[int]:
    """The frames asked for of ``n``: indices (negative from the end), ``uniform:<k>`` evenly
    spaced ones, or the first and last. StageRunError for an index outside the run."""
    from myrmidon.analysis.snapshots import evenly_spaced

    if sample.startswith("uniform:"):
        return evenly_spaced(n, int(sample.partition(":")[2]))
    asked = list(frames) or [0, -1]
    past = [f for f in asked if not -n <= f < n]
    if past:
        raise StageRunError(f"frame index out of range {past}: the run has {n} frames")
    return list(dict.fromkeys(f % n for f in asked))


def selection_spans(ctx: ToolContext, selections: dict[str, str], n_atoms: int
                    ) -> dict[str, list[tuple[int, int]]]:
    """Each role's selection (a reference the protocol names) as 1-based atom spans of a
    system of ``n_atoms``; an unset role is left out. SceneExportError for one that names no
    atoms of it."""
    from myrmidon.analysis.selection import (
        SelectionFinding,
        protocol_manifest,
        protocol_selection,
        resolve,
    )
    from myrmidon.core.simulation import read_protocol

    out: dict[str, list[tuple[int, int]]] = {}
    spec = read_protocol(ctx.workspace)
    system = protocol_manifest(ctx, spec) if spec is not None and any(
        selections.values()) else None
    for role, reference in selections.items():
        if not reference:
            continue
        if system is not None and system.n_atoms != n_atoms:
            # an ordinal of the protocol's system names another atom of any other file
            raise SceneExportError(
                "VIZ_SELECTION_UNRESOLVED", f"{role}={reference}: the protocol's system has "
                f"{system.n_atoms} atoms and what is opened has {n_atoms}",
                "open a structure or a run of the protocol's system")
        found = (protocol_selection(ctx, spec, reference) if spec is not None else
                 SelectionFinding("SELECTION_NO_PROTOCOL", "the study states no protocol whose "
                                  "system the selection is read against"))
        if (isinstance(found, SelectionFinding) and found.code == "SELECTION_NOT_PINNED"
                and system is not None):
            # one the protocol's stages never use: read against the manifest it pins
            found = resolve(system, reference, spec.system.selections, ctx.workspace)
        if not isinstance(found, SelectionFinding) and found.spans[-1][1] > n_atoms:
            found = SelectionFinding("SELECTION_OTHER_SYSTEM", f"it names atom "
                                     f"{found.spans[-1][1]} of a system of {n_atoms}")
        if isinstance(found, SelectionFinding):
            raise SceneExportError(
                "VIZ_SELECTION_UNRESOLVED", f"{role}={reference}: {found.message}",
                f"set {role} to a selection the protocol names", why=found.code,
                candidates=found.candidates)
        out[role] = [tuple(span) for span in found.spans]
    return out


def _run_universe(ctx: ToolContext, stage: str, run: str):
    """(the universe of a stage's run with the bonds of its topology where one holds them,
    the run, the files read)."""
    from myrmidon.analysis.measure import analysis_topology
    from myrmidon.analysis.trajectory import has_bonds, universe
    from myrmidon.engines.registry import adapter_owning

    ws = ctx.workspace
    found = StageRun.resolve(ws, stage=stage, run=run)
    trajectories = [found.verified(a) for a in found.files("trajectory")]
    if not trajectories:
        raise StageRunError(f"the run of stage {found.stage} left no trajectory")
    structure = found.file("structure")
    read = [*([found.verified(structure)] if structure else []), *trajectories]
    paths = [ws.root / a.path for a in trajectories]
    topology, u = analysis_topology(ctx, found).path, None
    if topology:
        with contextlib.suppress(Exception):  # a run input the reader cannot take
            u = universe(ws.resolve(topology), *paths)
    run_input = found.file("run_input")
    if (u is None or not has_bonds(u)) and run_input is not None:
        # the engine that reads the run input writes its atoms with their bonds
        engine = adapter_owning(Path(run_input.path))
        written = engine.bonded_structure(
            ctx, ws.resolve(run_input.path), ws.root / read[0].path,
            fresh_path(ws.stage("viz") / f"{found.stage}_bonded{COORDINATES}")
        ).value if engine is not None and engine.bonded_structure is not None else None
        if written is not None:
            u = universe(written, *paths)
    if u is None and structure is None:
        raise StageRunError(f"the run of stage {found.stage} left no structure, and its run "
                            "input cannot be read for its atoms")
    return u or universe(ws.root / structure.path, *paths), found, read


def _spans_atoms(u, spans: list[tuple[int, int]]):
    return u.atoms[np.concatenate([np.arange(a - 1, b) for a, b in spans])]


def export_scene_frames(ctx: ToolContext, *, stage: str = "", run: str = "",
                        frames: list[int] | None = None, sample: str = "",
                        compare_stage: str = "", compare_run: str = "",
                        structures: list[Path] | None = None,
                        selections: dict[str, str] | None = None) -> ExportedSceneInputs:
    """The frames of a stage's run (and of a run compared with it), or ``structures``, as
    coordinate files in the study's viewer directory; ``selections`` (a role such as
    ``focus`` or ``align_on`` -> a selection the protocol names) as atom spans. With
    ``align_on``, every frame is fitted on it to the first. SceneExportError when the run
    cannot be read or a selection names no atoms of it."""
    from MDAnalysis.analysis import align

    from myrmidon.analysis.trajectory import has_bonds, universe

    ws = ctx.workspace
    out_dir = ws.stage("viz")
    sources: list[tuple] = []  # (universe, ensemble, source name, frame indices, written stem)
    out = ExportedSceneInputs(frames=[], n_atoms=0)
    try:
        for ensemble, of_stage, of_run in (("primary", stage, run),
                                           ("compare", compare_stage, compare_run)):
            if of_stage or of_run:
                u, found, read = _run_universe(ctx, of_stage, of_run)
                out.read += read
                sources.append((u, ensemble, found.run_id, sampled_frames(
                    len(u.trajectory), frames or [], sample), found.stage))
    except StageRunError as exc:
        raise SceneExportError("VIZ_STAGE_FRAMES_UNREAD", str(exc), "run and collect the "
                               "stage, or set frames within its run") from exc
    for path in structures or []:
        out.read.append(ArtifactRef.from_path(path, "structure", root=ws.root))
        sources.append((universe(path), "primary", ws.relpath(path), [0], path.stem))
    first = sources[0][0]
    out.n_atoms = len(first.atoms)
    out.spans = selection_spans(ctx, selections or {}, out.n_atoms)
    others = sorted({len(s[0].atoms) for s in sources} - {out.n_atoms})
    if others and (out.spans or stage or run):
        raise SceneExportError("VIZ_STAGE_FRAMES_UNREAD", f"the first source is a system of "
                               f"{out.n_atoms} atoms; another holds {others}",
                               "compare runs of one system")
    if not (stage or run or out.spans):  # files as they are: nothing to place or name
        out.frames = [ExportedFrame(path=s[2], source=s[2]) for s in sources]
        return out

    fit_spans = out.spans.get("align_on")
    centre_spans = fit_spans or out.spans.get("focus")
    reference = None
    for u, ensemble, source, indices, stem in sources:
        bonded = has_bonds(u)
        whole = bonded and u.dimensions is not None and centre_spans is not None
        centre = _spans_atoms(u, centre_spans) if centre_spans else None
        fit = _spans_atoms(u, fit_spans) if fit_spans else None
        for index in indices:
            ts = u.trajectory[index]
            if whole:  # molecules whole, then the box wrapped around the group in view
                u.atoms.unwrap(compound="fragments")
                middle = ts.triclinic_dimensions.sum(axis=0) / 2
                # around its first molecule first: the group's other molecules then stand
                # as that one's nearest images, and the group has a centre to wrap around
                for anchor in (centre.fragments[0], centre):
                    u.atoms.translate(middle - anchor.center_of_geometry())
                    u.atoms.wrap(compound="fragments")
            rmsd = None
            if fit is not None:
                if reference is None:
                    reference = fit.positions.copy()
                at, to = fit.center_of_geometry(), reference.mean(axis=0)
                rotation, rmsd = align.rotation_matrix(fit.positions - at, reference - to)
                if not np.isfinite(rotation).all():  # two atoms, or atoms on one line
                    raise SceneExportError(
                        "VIZ_SELECTION_UNRESOLVED", f"align_on names {len(fit)} atom(s) that "
                        "fix no orientation", "set align_on to three or more atoms off one line")
                u.atoms.translate(-at).rotate(rotation).translate(to)
            written = fresh_path(out_dir / f"{stem}_frame{index}{COORDINATES}")
            u.atoms.write(str(written), bonds=None)
            out.written.append(ArtifactRef.from_path(written, "structure", root=ws.root))
            out.frames.append(ExportedFrame(
                path=ws.relpath(written), ensemble=ensemble, source=source, frame=index,
                time_ps=float(ts.time), fit_rmsd_angstrom=None if rmsd is None else float(rmsd)))
        if u is first and bonded:
            table = fresh_path(out_dir / f"{stem}.bonds.json")
            table.write_text(json.dumps((u.bonds.indices + 1).tolist()))
            out.written.append(ArtifactRef.from_path(table, "bonds", root=ws.root))
            out.bonds = ws.relpath(table)
        out.transformations.append(
            f"{source}: " + ("molecules made whole, the box wrapped around "
                             f"{'align_on' if fit_spans else 'focus'}" if whole else
                             "atoms where the file places them")
            + ("; fitted on align_on to the first frame" if fit is not None else ""))
    out.alignment = "kabsch" if fit_spans else "none"
    return out
