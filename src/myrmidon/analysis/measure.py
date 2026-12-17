"""A measurement bound to a study: the Observable a call states or a deliverable approves,
resolved by the one resolver (analysis/resolve.py) to atoms and to the files the stage's
latest collected run wrote, over every segment of it; then measured by the extractor or the
engine's reader that states the property, its quantities built from the declaration
(analysis/observables.py). The tool that offers it is observable_measure."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from myrmidon.analysis.observables import (
    OBSERVABLES,
    build_quantities,
    offered,
    property_named,
    reads_of,
    schema_words,
)
from myrmidon.analysis.resolve import resolve, resolve_deliverable, side_names, sides_of
from myrmidon.analysis.segments import joined
from myrmidon.analysis.selection import protocol_manifest
from myrmidon.analysis.series import DEFAULT_STATISTICS
from myrmidon.analysis.trajectory import TrajectoryRequest, measure_trajectory
from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract
from myrmidon.core.evidence import CoverageSpan
from myrmidon.core.lineage import lineage
from myrmidon.core.observable import (
    Align,
    AtomFilter,
    AtomPair,
    AtomQuad,
    AtomTriple,
    Measurement,
    MeasurementContext,
    Observable,
    StateRef,
    Statistic,
    Window,
)
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, recorded
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import ObservableReader, observable_reader


class MeasurementSpec(BaseModel):
    """One measurement in physical terms: a deliverable the protocol names, or a property of
    the subsystems named over a stage's run or over the files named; once resolved
    (:func:`resolve_measurement`), the Observable it is and the files it reads. A field it
    does not have is refused, never measured without: a superposition or a second subsystem
    left out is another number."""

    model_config = ConfigDict(extra="forbid")

    deliverable: str | None = Field(
        default=None, description="a deliverable the protocol names: measured as approved — "
        "its subsystems, superposition and statistics from the protocol, over the files its "
        "stage's run wrote, found in the ledger")
    stage: str = Field(default="", description="the stage whose run is measured (with property); "
                       "a deliverable's is its own")
    property: str = Field(default="", description="what to measure: " + schema_words())
    target: str = Field(default="", description="the subsystem measured: a component, group or "
                        "selection of the system's manifest, resolved as a deliverable's is")
    reference_subsystem: str = Field(default="", description="the second subsystem of a "
                                     "relation between two (min_distance, contacts, rdf; "
                                     "hydrogen_bonds, within the target alone unset)")
    atoms: AtomFilter | None = Field(default=None, description="the atoms of every subsystem "
                                     "measured: heavy (default), backbone, ca, all")
    align_to: Align | None = Field(default=None, description="rmsd, rmsf: the subsystem and "
                                   "atoms every frame is superposed on")
    reference_state: str = Field(default="", description="rmsd, rmsf: the state superposed "
                                 "to: stage_start, a stage's name, minimised, or a structure "
                                 "file")
    pairs: dict[str, AtomPair] = Field(
        default_factory=dict, description="pair_distance: label -> (atom, atom), each atom "
        "named in the system's manifest ('protein A:219 O', 'ligand N1', or {of, residue, "
        "name}) or a 1-based serial as in the structure file, e.g. {'OG-C7': ['protein "
        "A:195 OG', 'ligand C7']}")
    angles: dict[str, AtomTriple] = Field(
        default_factory=dict, description="bond_angle: label -> (atom, atom, atom), the angle "
        "at the middle atom, each atom as a pair's")
    dihedrals: dict[str, AtomQuad] = Field(
        default_factory=dict, description="dihedral: label -> (atom, atom, atom, atom), the "
        "torsion about the middle two, each atom as a pair's")
    cutoff_angstrom: float | None = Field(
        default=None, gt=0.0, description="contacts: the atom-pair distance cutoff in Å (4 "
        "unset); hydrogen_bonds: the donor–acceptor distance cutoff in Å (3.5 unset)")
    angle_cutoff_deg: float | None = Field(
        default=None, gt=0.0, le=180.0, description="hydrogen_bonds: the smallest D–H···A "
        "angle in degrees (150 unset)")
    statistics: list[Statistic] = Field(default_factory=list, description="how its series "
                                        "is summarised, as a deliverable's are; unset: "
                                        + ", ".join(DEFAULT_STATISTICS))
    window: Window | None = Field(default=None, description="the part of the stage's run "
                                  "summarised: {last_ps} or {from_ps}; unset: the whole run")
    selection: str = Field(default="", description="a file with no manifest of its own: the "
                           "MDAnalysis selection measured (e.g. 'resname LIG and not name "
                           "H*'); a system's subsystems are named by target")
    structure: str | None = Field(default=None, description="topology-bearing file "
                                  "(.tpr/.gro/.pdb); a stage's is its run's .tpr")
    trajectory: str | None = Field(default=None, description="trajectory file (.xtc/.trr); "
                                   "a stage's is what its run wrote")
    reference_structure: str | None = Field(
        default=None, description="rmsd, rmsf over files named: a structure of the same atoms "
        "the frames are superposed to and measured from")
    reference: str | None = Field(
        default=None, description="pair_distance: a second trajectory of the same atoms (a "
        "reference ensemble); each pair's mean there, the difference, and the mean absolute "
        "difference over the pairs are reported beside this trajectory's")
    energy_file: str | None = Field(default=None, description="a quantity a run's energy "
                                    "file states: that file; a stage's is what its run wrote")
    topology: str | None = Field(default=None, description="with no protocol: the topology "
                                 "whose manifest a target is read in")
    log_file: str | None = Field(default=None, description="a quantity a coupled run's QM "
                                 "log states: that log; a stage's is what its run wrote")

    #: what was set aside, the statistics asked for, the files found, or why it cannot be
    _said: list = PrivateAttr(default_factory=list)
    _statistics: list = PrivateAttr(default_factory=list)
    #: the part of the stage's run the statistics summarise, the Observable's
    _window: Window | None = PrivateAttr(default=None)
    _read: list = PrivateAttr(default_factory=list)
    #: what the call joined of a stage's segments to read it: the file it wrote, how its
    #: event names the segments, and an energy file's term joined as one series
    _wrote: list = PrivateAttr(default_factory=list)
    _refs: list = PrivateAttr(default_factory=list)
    _series: str = PrivateAttr(default="")
    #: the Observable the call resolved to
    _observable: Observable | None = PrivateAttr(default=None)
    #: why the call cannot be measured as made, when it cannot
    _refusal: ToolError | None = PrivateAttr(default=None)
    #: what of the run the property is measured from, and the stage measured
    _reads: str = PrivateAttr(default="")
    _over: str = PrivateAttr(default="")
    #: how the engine that ran the stage states the property, where it states it itself
    _reader: ObservableReader | None = PrivateAttr(default=None)
    #: each side's reference -> the SHA-256 of the atoms it resolved to, and their manifest
    _selections: dict = PrivateAttr(default_factory=dict)
    #: what the extractor is asked beside the files: the selections the subsystems resolved
    #: to, the superposition, the reference frame (analysis/trajectory.py)
    _request: dict = PrivateAttr(default_factory=dict)
    #: whether :func:`resolve_measurement` made this call what it measures
    _sized: bool = PrivateAttr(default=False)

    def sized(self, ctx: ToolContext) -> MeasurementSpec:
        """The call as what it measures is measured, so the ledger records that: resolved
        once, a call already resolved as it stands."""
        return self if self._sized else resolve_measurement(ctx, self)



#: an Observable's field -> the call's own parameters it would contradict
_STATED_TWICE = {"target": ("selection",), "reference_state": ("reference_structure",)}
#: the named atoms a call states, measured as their manifest resolves them
_NAMED_ATOMS = ("pairs", "angles", "dihedrals")
#: the cutoffs that define a number
_CUTOFFS = ("cutoff_angstrom", "angle_cutoff_deg")
#: what a deliverable's Observable alone decides of the call
_GOVERNED = (*(own for owns in _STATED_TWICE.values() for own in owns), *_NAMED_ATOMS,
             *_CUTOFFS)


def resolve_measurement(ctx: ToolContext, params: MeasurementSpec) -> MeasurementSpec:
    """The call as what it measures is measured, so the ledger records that: the property
    it means, the atoms its subsystems resolved to, and for a stage the files that
    stage's run wrote."""
    named = property_named(params.property)
    out = params.model_copy(update={"property": named}) if named != params.property else params
    if out.deliverable or out.property in offered():
        out = _resolved(ctx, out)
    out = out.model_copy() if out is params else out
    out._sized = True
    return out


def _refused(params: MeasurementSpec, code: str, why: str, hint: str = "") -> MeasurementSpec:
    out = params.model_copy()
    out._refusal = ToolError(code=code, message=why, hint=hint)
    return out


def _resolved(ctx: ToolContext, params: MeasurementSpec) -> MeasurementSpec:
    """The call as its Observable resolves: a deliverable's as the protocol states it, with
    what the call set aside; the call's own otherwise, each field it states where it left
    the parameter unset. On what the stage's latest collected run wrote, when it names one."""
    spec = read_protocol(ctx.workspace)
    if params.deliverable:
        found = (spec.observables if spec else {}).get(params.deliverable)
        if found is None:
            names = ", ".join(spec.observables) if spec else ""
            return _refused(params, "MEASURE_DELIVERABLE_UNKNOWN",
                            f"the protocol names no deliverable {params.deliverable!r}"
                            + (f"; it names: {names}" if names else ""),
                            "set deliverable to one the protocol names")
        if not found.property:
            return _refused(params, "MEASURE_DELIVERABLE_IS_A_CALL",
                            f"{params.deliverable} is stated as a call of its own: make it")
        observable = found
    else:
        twice = [(field, own) for field, owns in _STATED_TWICE.items()
                 for own in owns if getattr(params, field) and own in params.model_fields_set]
        if twice:
            return _refused(params, "MEASURE_ATOMS_NAMED_TWICE", "name the atoms once: "
                            + "; ".join(f"{field} and {own}" for field, own in twice),
                            "unset " + ", ".join(own for _, own in twice))
        try:
            state = (StateRef.parse(params.reference_state, spec, params.stage)
                     if params.reference_state else None)
        except ValueError as exc:
            return _refused(params, "MEASURE_REFERENCE_STATE_UNKNOWN", str(exc),
                            "set reference_state to stage_start, a stage's name, minimised, "
                            "or a structure file")
        observable = Observable(
            property=params.property, target=params.target,
            reference=params.reference_subsystem, atoms=params.atoms,
            align_to=params.align_to, reference_state=state, over=params.stage,
            statistics=list(params.statistics), window=params.window, pairs=params.pairs,
            angles=params.angles, dihedrals=params.dihedrals,
            cutoff_angstrom=params.cutoff_angstrom, angle_cutoff_deg=params.angle_cutoff_deg)
    stated = side_names(observable) or (observable.reference_state is not None
                                        and observable.reference_state.kind == "structure")
    manifest = _manifest(ctx, spec, params, observable) if stated else None
    sides = sides_of(ctx, spec, manifest, observable)
    ws = ctx.workspace
    resolved = (resolve_deliverable(spec, params.deliverable, found, sides, manifest, ws=ws)
                if params.deliverable
                else resolve(observable, spec, manifest, sides, ws=ws))
    if resolved.problems:
        return _refused(params, "MEASURE_OBSERVABLE_UNRESOLVED", "; ".join(resolved.problems))
    what = params.deliverable or params.property
    # what the call's schema states, and what only the extractor is asked
    fields = type(params).model_fields
    stated = {k: v for k, v in resolved.params.items() if k in fields}
    request = {k: v for k, v in resolved.params.items() if k not in fields}
    if params.deliverable:
        # the atoms and the reference are the approved Observable's alone
        approved = {**{k: fields[k].get_default(call_default_factory=True) for k in _GOVERNED},
                    **stated}
        said = [Finding(id="DELIVERABLE_MEASURED_AS_APPROVED",
                        message=f"{key} {getattr(params, key)!r} set aside: "
                        f"{params.deliverable} is measured with {key} {value!r}, as the "
                        "protocol states")
                for key, value in approved.items()
                if key in params.model_fields_set and getattr(params, key) != value]
        out = params.model_copy(update=approved)
        said += [Finding(id="DELIVERABLE_MEASURED_AS_APPROVED",
                         message=f"{field} {getattr(params, field)!r} set aside: "
                         f"{params.deliverable} is measured on the subsystems the protocol "
                         "states")
                 for field in (*_STATED_TWICE, "reference_subsystem", "align_to", "atoms")
                 if getattr(params, field)]
    else:
        said = []
        # what is measured is the property's own; the call's choices stand where it made them
        out = params.model_copy(update={k: v for k, v in stated.items()
                                        if k in ("property", *_NAMED_ATOMS)
                                        or k not in params.model_fields_set})
    out._request = request
    said += [Finding(id="OBSERVABLE_NOTE", message=m) for m in resolved.notes]
    if not observable.over and resolved.reader is not None:
        # files named without a stage: the reader of the file named
        named = next((r for r, f in _NAMED_FILE.items() if getattr(params, f)), None)
        if named and named != resolved.reader.reads:
            resolved.reader = observable_reader(params.property, None, named)
            resolved.reads = named
    if observable.over:
        out._reader = resolved.reader
        out = _on_run(ctx, out, resolved.reads, observable.over, what)
    out._said = [*said, *out._said]
    out._statistics = list(resolved.statistics)
    out._window = observable.window
    out._reads, out._over, out._reader = resolved.reads, observable.over, resolved.reader
    out._observable = observable.model_copy(update={"statistics": list(resolved.statistics)})
    out._selections = {n: {"sha256": s.digest, "manifest": s.manifest}
                       for n, s in sides.items()}
    if out._selections and not out._refusal:
        # a stage read with another topology is held to by the run input it was matched to
        held_by = next((a.path for a in out._read if a.role == "run_input"), out.structure)
        held, unread = _held_to(ctx, held_by, manifest)
        out._said += unread
        if unread:
            return _refused(out, "MEASURE_STRUCTURE_UNREAD",
                            f"{what}: the structure atom count could not be verified")
        if held:
            return _refused(out, "MEASURE_STRUCTURE_NOT_THE_SYSTEMS", f"{what}: {held}")
    return out


def _manifest(ctx: ToolContext, spec, params: MeasurementSpec,
              observable: Observable | None = None):
    """The manifest an Observable's subsystems are read in: the verified study manifest of
    the stage or run input targeted when the study holds more than one system, else the
    protocol's; with no protocol, the one the system files the call names publish."""
    from myrmidon.engines.facts import system_manifest

    if spec is None or (params.topology and not params.deliverable):
        files = {kind: resolve_in_ws(ctx, path) for kind, path in
                 (("topology", params.topology), ("structure", params.structure)) if path}
        return system_manifest(ctx, files)
    found = _target_manifest(ctx, spec, params, observable)
    return found if found is not None else protocol_manifest(ctx, spec)


def _study_manifests(ctx: ToolContext, spec) -> tuple[dict[str, object], dict[str, object]]:
    """(by_digest, by_topology_sha256) for every resolved system manifest recorded in this
    study: the protocol's pinned manifest, manifests pinned under ``system/``, and manifests
    cached or derivable from topologies recorded in the study's ledger or system files."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.simulation import PINNED_DIR, read_manifest
    from myrmidon.engines.facts import manifest_location, system_manifest

    ws = ctx.workspace
    by_digest: dict[str, object] = {}
    by_top: dict[str, object] = {}

    def keep(m) -> None:
        if m is not None and getattr(m, "status", None) == "resolved":
            by_digest[m.digest] = m
            if getattr(m, "topology", None) is not None:
                by_top[m.topology.sha256] = m

    keep(protocol_manifest(ctx, spec))
    pinned_dir = ws.root / PINNED_DIR
    if pinned_dir.is_dir():
        for path in sorted(pinned_dir.glob("*.system.json")):
            keep(read_manifest(path))
    candidates: list[dict[str, Path]] = []
    if spec is not None:
        by_dir: dict[Path, dict[str, Path]] = {}
        for f in spec.system.files:
            resolved = ws.resolve(f.path)
            if resolved.is_file() and f.kind in ("topology", "structure", "index"):
                by_dir.setdefault(resolved.parent, {}).setdefault(f.kind, resolved)
        candidates.extend(d for d in by_dir.values() if "topology" in d)
    for ev in ws.ledger.events():
        if not ev.ok:
            continue
        files: dict[str, Path] = {}
        for art in (*ev.outputs, *ev.inputs):
            if art.role in ("topology", "structure", "index"):
                resolved = ws.resolve(art.path)
                if resolved.is_file() and sha256_cached(resolved) == art.sha256:
                    files.setdefault(art.role, resolved)
        if "topology" in files:
            candidates.append(files)
    for files in candidates:
        top = files["topology"]
        top_sha = sha256_cached(top)
        if top_sha in by_top:
            continue
        cached = read_manifest(manifest_location(ws, top))
        if cached is not None and getattr(cached, "topology", None) is not None \
                and cached.topology.sha256 == top_sha:
            keep(cached)
        elif "structure" in files:
            keep(system_manifest(ctx, files))
    return by_digest, by_top


def _tpr_manifest_ref(ws, path: Path, _seen: set[str] | None = None
                      ) -> tuple[str | None, str]:
    """(manifest digest or ``top:<sha256>``, why not) for a ``.tpr`` run input: read from its
    compile sidecar when its recorded hash still matches the file on disk, else traced
    through the ledger to a parent ``.tpr`` (continuation) or the topology that compiled it."""
    import json

    from myrmidon.core.artifacts import sha256_cached

    if not path.is_file():
        return None, ""
    sha = sha256_cached(path)
    rel = ws.relpath(path) if path.resolve().is_relative_to(ws.root.resolve()) else str(path)
    record = path.with_name(path.name + ".myrmidon.json")
    try:
        held = json.loads(record.read_text())
    except (OSError, ValueError):
        held = None
    if isinstance(held, dict):
        run_info = held.get("run_input")
        if isinstance(run_info, dict) and run_info.get("sha256") and run_info["sha256"] != sha:
            return None, f"{rel} changed since its compile record was written"
        if "layout" in held:
            if held.get("layout") != "verified" or not held.get("manifest"):
                return None, (f"{rel} was not compiled on the system the selections were "
                              "resolved in: its atoms are not known to be theirs")
            return str(held["manifest"]), ""
        if held.get("manifest"):
            return str(held["manifest"]), ""
    seen = (_seen or set()) | {sha}
    writers = lineage(ws).writers.get(sha)
    writer = writers[-1] if writers else None
    if writer is None:
        return None, (f"{rel} carries no verified system record for this study: its atoms "
                      "are not known to be the system's")
    for inp in writer.inputs:
        if inp.role in ("tpr", "run_input") and inp.sha256 not in seen:
            parent = ws.resolve(inp.path)
            if parent.is_file() and sha256_cached(parent) == inp.sha256:
                return _tpr_manifest_ref(ws, parent, seen)
    for inp in writer.inputs:
        if inp.role == "topology":
            return f"top:{inp.sha256}", ""
    return None, (f"{rel} carries no verified system record for this study: its atoms "
                  "are not known to be the system's")


def _target_manifest(ctx: ToolContext, spec, params: MeasurementSpec,
                     observable: Observable | None):
    """The study manifest belonging to the stage or structure file this measurement reads;
    None when none is established or the file is foreign to the study."""
    from myrmidon.analysis.selection import structure_layout
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.lineage import stage_files, written_with

    ws = ctx.workspace
    over = observable.over if observable is not None else params.stage
    target: Path | None = None
    if params.structure and not params.deliverable:
        target = resolve_in_ws(ctx, params.structure)
    elif over:
        try:
            run = StageRun.of(ws, over)
            art = run.file("run_input") or run.file("structure")
            target = ws.resolve(art.path) if art is not None else None
        except StageRunError:
            prepared = stage_files(ws, over).get("run_input")
            if prepared:
                target = ws.resolve(prepared)
    if target is None and params.structure:
        target = resolve_in_ws(ctx, params.structure)
    by_digest, by_top = _study_manifests(ctx, spec)
    if target is not None and target.is_file():
        if target.suffix.lower() == ".tpr":
            ref, _ = _tpr_manifest_ref(ws, target)
            if ref is None:
                return None
            return by_top.get(ref[4:]) if ref.startswith("top:") else by_digest.get(ref)
        sha = sha256_cached(target)
        writers = lineage(ws).writers.get(sha)
        writer = writers[-1] if writers else None
        if writer is not None:
            for art in (*writer.outputs, *writer.inputs):
                if art.role in ("tpr", "run_input"):
                    tpr_path = ws.resolve(art.path)
                    ref, _ = _tpr_manifest_ref(ws, tpr_path)
                    found = (by_top.get(ref[4:]) if ref and ref.startswith("top:")
                             else by_digest.get(ref or ""))
                    if found is not None and not structure_layout(target, found):
                        return found
                if art.role == "topology" and art.sha256 in by_top:
                    found = by_top[art.sha256]
                    if not structure_layout(target, found):
                        return found
        paired_top = written_with(ws, target, "topology")
        if paired_top:
            top_path = ws.resolve(paired_top)
            if top_path.is_file():
                found = by_top.get(sha256_cached(top_path))
                if found is not None and not structure_layout(target, found):
                    return found
    if over and spec is not None:
        stage = spec.stage(over)
        if stage is not None and stage.parameters_from:
            top_path = ws.resolve(stage.parameters_from)
            if top_path.is_file():
                return by_top.get(sha256_cached(top_path))
    return None


def _held_to(ctx: ToolContext, run_input: str | None, manifest) -> tuple[str, list[Finding]]:
    """Why the atoms of a run input are not the manifest's a deliverable's sides resolved
    in; "" when the record its compile wrote beside it says they are, or none was written
    and the counts agree."""
    import json

    if not run_input or manifest is None:
        return "", []
    path = ctx.workspace.resolve(run_input)
    if path.suffix.lower() == ".tpr":
        ref, why = _tpr_manifest_ref(ctx.workspace, path)
        if not ref:
            return why or (f"{run_input} was not compiled on the system the selections "
                           "were resolved in: its atoms are not known to be theirs"), []
        if ref.startswith("top:"):
            top_sha = getattr(getattr(manifest, "topology", None), "sha256", None)
            if top_sha == ref[4:]:
                return "", []
            return (f"{run_input} was not compiled on the system the selections were "
                    "resolved in: its atoms are not known to be theirs"), []
        if ref != getattr(manifest, "digest", None):
            return (f"{run_input} was not compiled on the system the protocol's selections "
                    "were resolved in: its atoms are not known to be theirs"), []
        return "", []
    record = path.with_name(path.name + ".myrmidon.json")
    try:
        held = json.loads(record.read_text())
    except (OSError, ValueError):
        held = None
    if held is not None and "layout" in held:
        if held.get("layout") != "verified" or held.get("manifest") != getattr(
                manifest, "digest", None):
            return (f"{run_input} was not compiled on the system the protocol's selections "
                    "were resolved in: its atoms are not known to be theirs"), []
        return "", []
    from myrmidon.engines.structure.prepare import atom_count

    reading = atom_count(path)
    if reading.unread:
        return "", reading.findings(str(path))
    n = reading.value
    if n is not None and n != manifest.n_atoms:
        return f"{run_input} holds {n} atoms, the system {manifest.n_atoms}", []
    return "", []


def _on_run(ctx: ToolContext, params: MeasurementSpec, reads: str, over: str, what: str
            ) -> MeasurementSpec:
    """The call with what its property reads of the stage's latest collected run, over every
    segment of it: the trajectory and the .tpr it ran on, its energy file, its QM log. A
    trajectory it names stands, said when no run of that stage wrote it."""
    if not over:
        return params
    if reads == "trajectory" and params.trajectory:
        given = ArtifactRef.from_path(resolve_in_ws(ctx, params.trajectory), "trajectory",
                                      root=ctx.workspace.root)
        stages = lineage(ctx.workspace).stages_behind(given.sha256)
        if over in stages:
            return params
        out = params.model_copy()
        out._said = [Finding(
            id="DELIVERABLE_STAGE_MISMATCH",
            message=f"{what} is measured over stage {over}, and {params.trajectory} was written "
            "by " + (f"the run of stage {', '.join(sorted(stages))}" if stages
                     else "no run of a stage the protocol names"))]
        return out
    try:
        run = StageRun.of(ctx.workspace, over)
    except StageRunError as exc:
        return _refused(params, "MEASURE_STAGE_NOT_COLLECTED",
                        f"{what} is measured over stage {over}: {exc}",
                        "run the stage and collect its run with job_status first")
    update: dict = {}
    out = params.model_copy()
    said: list[Finding] = []

    def over_segments(role: str, terms: tuple[str, ...] = ()):
        """The run's file of ``role`` over every segment, its segments' files read into the
        call's record; the refusal set when there is none."""
        found = joined(ctx, run, role, terms)
        if found.error:
            out._refusal = ToolError(code="MEASURE_RUN_FILE_MISSING",
                                     message=f"{what} is measured over stage {over}: "
                                     f"{found.error}")
            return found
        out._read = [*out._read, *found.parts]
        if found.joined:
            said.append(Finding(id="DELIVERABLE_OVER_SEGMENTS", message=f"{what} is measured "
                                f"over stage {over}'s {len(found.parts)} segments, joined in "
                                f"{found.path}"))
            if found.fresh:
                out._wrote, out._refs = [found.artifact], found.refs
        return found

    if reads == "trajectory":
        tpr = run.file("run_input")
        # the topology is settled before the segments are joined: a refusal writes nothing
        topology = analysis_topology(ctx, run) if tpr and not params.structure else None
        if topology is not None and topology.refused:
            return _refused(params, "ANALYSIS_TOPOLOGY_MISMATCH",
                            f"{what} is measured over stage {over}: {topology.refused}",
                            "name the structure to measure with; a stage prepared again "
                            "records the topology its compile read, for its next run")
        update["trajectory"] = over_segments("trajectory").path
        if topology is not None:
            update["structure"] = topology.path
            said += topology.said
            if topology.path != tpr.path:  # read, and the run input its atoms were held to
                out._read = [*out._read, ArtifactRef.from_path(
                    ctx.workspace.resolve(topology.path), "analysis_topology",
                    root=ctx.workspace.root), tpr.model_copy(update={"role": "run_input"})]
            elif not _reads_as_topology(ctx.workspace.resolve(tpr.path)):
                started = _prepared_on(ctx, over)
                if started:
                    bonded = _with_bonds(ctx, tpr.path, started, over)
                    said += bonded.findings(started)
                    bonded = bonded.value
                    update["structure"] = bonded or started
                    said.append(Finding(id="DELIVERABLE_STRUCTURE_FOR_TPR", message=(
                        f"{tpr.path} cannot be read as a topology here (a run input newer than "
                        f"the reader knows, say), so {what} is measured with the atoms of "
                        f"{started}, the structure stage {over} was prepared on"
                        + (f", written with the run input's bonds as {bonded}" if bonded
                           else ": no bonds, so no molecule is made whole across the box"))))
    elif reads == "energy":  # an engine's quantity: its reader names the term
        energy = over_segments("energy", (out._reader.term,))
        if energy.joined:  # several segments' term as one series, the file the call states
            out._series, out._wrote = energy.path, []
        else:
            update["energy_file"] = energy.path
    elif reads == "run_log":
        if out._reader.over_segments:
            update["log_file"] = over_segments("qm_log").path
        else:  # what one log states and several joined do not: the last segment's
            try:
                log = run.artifact("qm_log")
            except StageRunError as exc:
                return _refused(params, "MEASURE_RUN_FILE_MISSING",
                                f"{what} is measured over stage {over}: {exc}")
            update["log_file"], out._read = log.path, [log]
            if len(run.files("qm_log")) > 1:
                said.append(Finding(id="DELIVERABLE_LAST_SEGMENT", message=(
                    f"{what} is read from the log of the last of stage {over}'s "
                    f"{len(run.files('qm_log'))} segments: each segment's log counts its "
                    "steps afresh, so it is not stated over them joined")))
    if out._refusal:
        return out
    held = out.model_copy(update=update)
    if run.runs > 1:
        said.append(Finding(
            id="DELIVERABLE_LATEST_RUN",
            message=f"stage {over} has {run.runs} collected runs; {what} is measured on the "
            "latest. Measure another by naming its files"))
    held._said = said
    return held


@dataclass(frozen=True)
class AnalysisTopology:
    """What a stage's run is analysed with: the file its atoms, bonds and charges are read
    from (as the study names it) and what is said of it; the reason none is, when refused."""

    path: str | None = None
    said: tuple[Finding, ...] = ()
    refused: str = ""


def analysis_topology(ctx: ToolContext, run: StageRun) -> AnalysisTopology:
    """The file a stage's run is analysed with: the analysis topology of the engine that
    runs the stage (``EngineAdapter.analysis_topology``), its run input where none names
    another. Another file is used only when its atoms are the run input's, count and names
    in order; otherwise, or when the engine names none, it is refused and the run input is
    not used in its place."""
    from myrmidon.knowledge.methods import running_adapter

    run_input = run.file("run_input")
    if run_input is None:
        return AnalysisTopology()
    spec = read_protocol(ctx.workspace)
    stage = next((s for s in (spec.stages if spec else []) if s.name == run.stage),
                 None)
    engine = running_adapter(stage) if stage is not None else None
    if engine is None or engine.analysis_topology is None:
        return AnalysisTopology(run_input.path)
    read = engine.analysis_topology(ctx, run)
    if read.value is None:
        return AnalysisTopology(refused="; ".join(f"{u.first_row}: {u.reason}"
                                                  for u in read.unread)
                                or "its engine names no topology to analyse it with")
    topology = ctx.workspace.relpath(read.value)
    if topology == run_input.path:
        return AnalysisTopology(run_input.path)
    # the atoms are held to the run input's; to the structure the stage was prepared on where
    # the reader cannot take the run input (one newer than it knows)
    held_to = run_input.path
    if not _reads_as_topology(ctx.workspace.resolve(held_to)):
        held_to = _prepared_on(ctx, run.stage)
        if held_to is None:
            return AnalysisTopology(refused=f"{run_input.path} cannot be read here, and no "
                                    "structure the stage was prepared on is recorded to hold "
                                    f"{topology}'s atoms to")
    differs = _atoms_differ(read.value, ctx.workspace.resolve(held_to))
    if differs:
        return AnalysisTopology(refused=f"{topology} does not hold the atoms of {held_to}: "
                                f"{differs}")
    return AnalysisTopology(topology, (Finding(
        id="ANALYSIS_TOPOLOGY_CLASSICAL",
        message=f"stage {run.stage} is read with {topology}, the system's classical "
        f"topology, in place of its run input {run_input.path} (its atoms are those of "
        f"{held_to}): bonds, masses, names and the MM atoms' charges are the system's; the QM "
        "atoms' charges are the force field's, which the coupled run did not use"),))


def _atoms_differ(topology: Path, other: Path) -> str:
    """Why the atoms of ``topology`` are not those of ``other``: another count, or the first
    atom whose name differs; "" when they are the same atoms in the same order."""
    import warnings

    from myrmidon.analysis.trajectory import universe

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # a topology read alone has no coordinates
            names = [universe(path).atoms.names for path in (topology, other)]
    except Exception as exc:  # noqa: BLE001 — any reader failure is a file it cannot take
        return f"its atoms cannot be read ({type(exc).__name__}: {exc})"
    if len(names[0]) != len(names[1]):
        return f"it holds {len(names[0])} atoms, the other {len(names[1])}"
    first = next((i for i, (a, b) in enumerate(zip(*names, strict=True)) if a != b), None)
    return "" if first is None else (f"atom {first + 1} is {names[0][first]}, "
                                     f"{names[1][first]} in the other")


def _reads_as_topology(path) -> bool:
    """Whether MDAnalysis reads this run input as a topology."""
    import MDAnalysis as mda

    try:
        mda.Universe(str(path))
    except Exception:  # noqa: BLE001 — any reader failure is a file it cannot take
        return False
    return True


def _with_bonds(ctx: ToolContext, run_input: str, structure: str, stage: str):
    """The structure with the bonds its run input holds, written by the engine that reads
    that input, with unread evidence when none can."""
    from myrmidon.engines.reading import Reading
    from myrmidon.engines.registry import adapter_owning

    engine = adapter_owning(Path(run_input))  # the run input's own engine writes its bonds
    if engine is None or engine.bonded_structure is None:
        read = Reading(None)
        read.skip("bonded_structure", run_input,
                  f"no engine here writes the bonds of {Path(run_input).name}")
        return read
    out = fresh_path(ctx.workspace.stage("analysis") / f"{stage}_bonded.pdb")
    written = engine.bonded_structure(ctx, ctx.workspace.resolve(run_input),
                                      ctx.workspace.resolve(structure), out)
    return Reading(ctx.workspace.relpath(written.value) if written.value else None, written.unread)


def _prepared_on(ctx: ToolContext, stage: str) -> str | None:
    """The structure the latest preparation of ``stage`` compiled its run input against."""
    for ev in reversed(list(ctx.workspace.ledger.events())):
        if (ev.tool == "stage_prepare" and ev.ok and ev.kind == "call"
                and f"stage:{stage}" in ev.knowledge_refs):
            return next((i.path for i in ev.inputs if i.role == "structure"), None)
    return None


#: the file a call names for what of a run it reads, where no stage names it
_NAMED_FILE = {"energy": "energy_file", "run_log": "log_file"}
#: what a property read from each part of a run needs named, where no stage names it
_NEEDS = {
    "trajectory": (("structure", "trajectory"), "name the deliverable, or the structure and "
                   "the trajectory, or the stage whose run wrote them"),
    "energy": (("energy_file",), "name the energy file, or the stage whose run wrote it"),
    "run_log": (("log_file",), "name the run's log, or the stage whose run wrote it"),
}
#: an extractor or a reader that could read nothing, by the part of a run it reads: the
#: code, and the one move that changes the outcome where there is one
_FAILED = {
    "trajectory": ("MEASURE_TRAJECTORY_FAILED", ""),
    "energy": ("MEASURE_ENERGY_FAILED", "measure over a stage whose engine states the "
               "quantity in its energy file"),
    "run_log": ("MEASURE_RUN_LOG_FAILED", ""),
}


@recorded("observable_measure", contract=Contract(consumes={
    "structure": ("structure", "tpr"), "trajectory": "trajectory",
    "reference_structure": "structure", "reference": "trajectory", "energy_file": "energy",
    "topology": "topology", "log_file": "qm_log"}))
def execute_measurement(ctx: ToolContext, params: MeasurementSpec) -> Observation:
    """The measurement a resolved call states: its quantities on the files it was bound
    to, every file read an input; the refusal its resolution set, when it set one."""
    if params._refusal:
        why = params._refusal
        return failed(why.code, why.message, why.hint, findings=params._said)
    if params.property not in offered():
        return failed("MEASURE_PROPERTY_UNKNOWN", "name the deliverable, or the property and "
                      "the stage or files it is measured over; properties: "
                      + ", ".join(offered()),
                      "set deliverable, or property to one of those listed")
    definition = OBSERVABLES[params.property]
    reads = params._reads or reads_of(params.property)
    needed, why = _NEEDS.get(reads, ((), ""))
    missing = [k for k in needed if not getattr(params, k)]
    if missing and not (reads == "energy" and params._series):
        return failed("MEASURE_FILES_UNNAMED", why, f"set {' and '.join(missing)}"
                      + ("" if params._over else ", or stage"))
    reader = params._reader if definition.stated_by == "engine" else None
    if definition.stated_by == "engine" and reader is None:
        return failed("MEASURE_NO_READER", f"no engine here states {params.property} of the "
                      "files named", "measure it over a stage, whose engine states it")
    request = _trajectory_request(params, definition) if reader is None else None
    found = (measure_trajectory(ctx, request) if request is not None
             else reader.series(ctx, params))
    code, hint = _FAILED[reads]
    code = found.code or code
    obs = Observation(ok=found.ok, summary=found.summary,
                      error=None if found.ok else ToolError(code=code, message=found.summary,
                                                            hint=hint),
                      command=found.command,
                      log_tail=found.log_tail, findings=[*params._said, *found.notes],
                      inputs=list(params._read), artifacts=[*found.artifacts, *params._wrote],
                      refs=list(params._refs))
    if not found.ok:
        return obs
    observable = params._observable or Observable(property=params.property, over=params.stage)
    quantities, notes = build_quantities(definition, reader, found, params._statistics,
                                         params._window)
    obs.findings = [*obs.findings, *notes]
    obs.result = Measurement.of(
        observable, deliverable=params.deliverable or "", quantities=quantities,
        file=found.series_file, inputs=list(params._read), frames=found.frames,
        data=found.data(),
        selections={name: s["sha256"] for name, s in params._selections.items()},
        manifest=next((s["manifest"] for s in params._selections.values()), ""),
        context=measurement_context(ctx, params, request, found))
    if params.deliverable and quantities:
        obs.summary = (f"{params.deliverable}: " + "; ".join(q.words() for q in quantities)
                       + ". " + obs.summary)
    return obs


def measurement_context(ctx: ToolContext, params: MeasurementSpec,
                        request: TrajectoryRequest | None, found) -> MeasurementContext:
    """How the measurement ``found`` was taken: the run of the stage it is over, the
    manifest its sides resolved in, the reference the frames were superposed to (a
    structure's bytes, or the trajectory's frame and its time), the transformations asked
    and applied, and the window it covers."""
    run_id = ""
    if params._over:
        try:
            run_id = StageRun.of(ctx.workspace, params._over).run_id
        except StageRunError:
            run_id = ""
    reference, frame, at = None, None, None
    if request is not None and getattr(found, "reference", None):
        named = request.reference_structure or request.trajectory
        path = resolve_in_ws(ctx, named) if named else None
        if path is not None and path.is_file():
            reference = ArtifactRef.from_path(
                path, "reference_structure" if request.reference_structure else "trajectory",
                root=ctx.workspace.root)
        if not request.reference_structure:
            frame, at = request.reference_frame, getattr(found, "reference_time_ps", None)
    window = getattr(found, "time_window_ps", None) or []
    asked = ([*(["unwrap"] if request.unwrap else []),
              *(["superposition"] if getattr(found, "reference", None) else [])]
             if request is not None else [])
    return MeasurementContext(
        run_id=run_id,
        manifest_digest=next((s["manifest"] for s in params._selections.values()), ""),
        reference_artifact=reference, reference_frame=frame, reference_time_ps=at,
        requested_transforms=asked, applied_transforms=list(getattr(found, "transformations",
                                                                    None) or []),
        coverage=CoverageSpan(observed_start_ps=window[0] if window else None,
                              observed_end_ps=window[-1] if window else None,
                              frames=found.frames)).resolved()


def _trajectory_request(params: MeasurementSpec, definition) -> TrajectoryRequest:
    """What the extractor is asked of the call: its files, its pairs, the selection it
    names, and what its subsystems and superposition resolved to."""
    return TrajectoryRequest(**{
        "metric": definition.extractor,
        **params.model_dump(include={"structure", "trajectory", "reference_structure",
                                     "reference", *_NAMED_ATOMS, *_CUTOFFS},
                            exclude_none=True),
        **({"selection": params.selection} if params.selection else {}),
        **params._request})
