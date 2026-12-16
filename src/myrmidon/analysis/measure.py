"""A measurement bound to a study: the Observable a call states or a deliverable approves,
resolved by the one resolver (analysis/resolve.py) to atoms and to the files the stage's
latest collected run wrote, over every segment of it; then measured by the extractor or the
engine's reader that states the property, its quantities built from the declaration
(analysis/observables.py). The tool that offers it is observable_measure."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from myrmidon.analysis.live import live_observation, stage_selection
from myrmidon.analysis.observables import (
    OBSERVABLES,
    build_quantities,
    offered,
    property_named,
    reads_of,
    schema_words,
)
from myrmidon.analysis.resolve import (
    MEASURE_TOOL,
    resolve,
    resolve_deliverable,
    side_names,
    sides_of,
)
from myrmidon.analysis.segments import joined
from myrmidon.analysis.selection import protocol_manifest
from myrmidon.analysis.series import DEFAULT_STATISTICS, MAX_BLOCKS, MOST_BLOCKS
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

    job_id: str | None = Field(default=None, min_length=1,
                               description="the explicit job ID in this study for live evidence")
    run: str = Field(default="", description="an exact collected run ID; unset: latest collected")
    before_byte: int | None = Field(default=None, ge=0,
                                    description="the older_before_byte cursor for this property")
    deliverable: str | None = Field(
        default=None, description="a deliverable the protocol names: measured as approved — "
        "its subsystems, superposition and statistics from the protocol, over the files its "
        "stage's run wrote, found in the ledger")
    deliverables: list[str] = Field(
        default_factory=list, description="several deliverables in one call, each measured "
        "and recorded as deliverable=<name> is: their names, or ['*'] for every one the "
        "protocol states as a property over a stage whose run is collected and that holds "
        "no current result; nothing else is set beside it")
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
        "unset); hydrogen_bonds: the donor–acceptor distance cutoff in Å (3.5 unset); "
        "coordination_number, donor_occupancy: the shell's radius in Å (required)")
    angle_cutoff_deg: float | None = Field(
        default=None, gt=0.0, le=180.0, description="hydrogen_bonds: the smallest D–H···A "
        "angle in degrees (150 unset)")
    element: str | None = Field(
        default=None, min_length=1, description="donor_occupancy: the element of the "
        "reference's candidate donor atoms (e.g. 'O'); unset, its polar atoms (N, O, S, F)")
    identity: Literal["atom", "residue"] | None = Field(
        default=None, description="donor_occupancy: each candidate atom one donor (atom, "
        "unset), or each residue copy one donor of all its candidate atoms (residue)")
    statistics: list[Statistic] = Field(default_factory=list, description="how its series "
                                        "is summarised, as a deliverable's are; unset: "
                                        + ", ".join(DEFAULT_STATISTICS))
    window: Window | None = Field(default=None, description="the part of the stage's run "
                                  "summarised: {last_ps} or {from_ps}, in ps; unset: "
                                  "bounded recent samples "
                                  "for job_id, or the whole collected run")
    blocks: int = Field(default=MAX_BLOCKS, ge=1, le=MOST_BLOCKS, description="the "
                        "contiguous blocks of the window each series is told in: per block "
                        "its start and end time, mean and spread; a view of the "
                        "measurement, no part of what a deliverable is defined as")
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

    _selection_observation: Observation | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _mode(self):
        if self.job_id:
            allowed = {"job_id", "stage", "run", "property", "pairs", "window", "before_byte"}
            conflicting = sorted(self.model_fields_set - allowed)
            if conflicting:
                raise ValueError(f"{', '.join(conflicting)} conflicts with job_id")
        elif self.before_byte is not None:
            raise ValueError("before_byte requires job_id")
        elif self.run and (self.deliverable or self.deliverables):
            raise ValueError("run conflicts with deliverable or deliverables")
        return self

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
#: what a donor occupancy's donors are
_DONORS = ("element", "identity")
#: what a deliverable's Observable alone decides of the call
_GOVERNED = (*(own for owns in _STATED_TWICE.values() for own in owns), *_NAMED_ATOMS,
             *_CUTOFFS, *_DONORS)


def resolve_measurement(ctx: ToolContext, params: MeasurementSpec) -> MeasurementSpec:
    """The call as what it measures is measured, so the ledger records that: the property
    it means, the atoms its subsystems resolved to, and for a stage the files that
    stage's run wrote."""
    named = property_named(params.property)
    out = params.model_copy(update={"property": named}) if named != params.property else params
    if out.job_id:
        out = out.model_copy()
        out._sized = True
        return out
    if out.run:
        try:
            chosen = StageRun.resolve(ctx.workspace, stage=out.stage, run=out.run)
            if out.stage and out.stage != chosen.stage:
                raise StageRunError(f"run {out.run} does not belong to stage {out.stage}")
        except StageRunError as exc:
            refused = _refused(out, "MEASURE_RUN_UNKNOWN", str(exc), "select a collected run")
            refused._sized = True
            return refused
        out = out.model_copy(update={"stage": chosen.stage, "run": chosen.run_id})
    # a batch names measurements, each resolved as its own call
    if not out.deliverables and (out.deliverable or out.property in offered()):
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
            cutoff_angstrom=params.cutoff_angstrom, angle_cutoff_deg=params.angle_cutoff_deg,
            element=params.element, identity=params.identity)
    if observable.over and not params.run and not params.trajectory and (choice :=
            stage_selection(ctx, observable.over, tool=MEASURE_TOOL,
                            property_name=observable.property)):
        out = params.model_copy()
        out._selection_observation = choice
        return out
    stated = side_names(observable) or (observable.reference_state is not None
                                        and observable.reference_state.kind == "structure")
    manifest = _manifest(ctx, spec, params, observable.over) if stated else None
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
    pinned = spec.system.manifest if spec is not None else None
    if manifest is not None and pinned is not None and manifest.digest != pinned.digest:
        said.append(Finding(
            id="OBSERVABLE_NOTE", message=f"{params.deliverable or params.property}: its "
            "subsystems are the atoms of the system its run input was compiled on (manifest "
            f"{manifest.digest[:12]}), another system of the study than the protocol's "
            f"({pinned.digest[:12]})"))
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


def _manifest(ctx: ToolContext, spec, params: MeasurementSpec, over: str = ""):
    """The manifest an Observable's subsystems are read in: the one the run input measured
    (the structure named, else the one the latest collected run of stage ``over`` ran on) was
    compiled on, where its compile verified its atoms against a manifest the study holds, so
    a study of several systems measures each run in its own; else the protocol's; with no
    protocol, the one the system files the call names publish."""
    from myrmidon.core.manifest import read_manifest
    from myrmidon.engines.facts import system_manifest

    if spec is None:
        files = {kind: resolve_in_ws(ctx, path) for kind, path in
                 (("topology", params.topology), ("structure", params.structure)) if path}
        return system_manifest(ctx, files)
    run_input = params.structure
    if not run_input and over:
        try:
            ran_on = StageRun.resolve(ctx.workspace, stage=over, run=params.run).file("run_input")
        except StageRunError:
            ran_on = None
        run_input = ran_on.path if ran_on is not None else None
    record = _compile_record(ctx, run_input)
    if record.get("layout") == "verified" and record.get("manifest"):
        own = read_manifest(Path(ctx.workspace.root) / "system"
                            / f"{record['manifest']}.system.json")
        if own is not None and own.digest == record["manifest"]:
            return own
    return protocol_manifest(ctx, spec)


def _compile_record(ctx: ToolContext, run_input: str | None) -> dict:
    """What the compile of a run input wrote beside it (``<run input>.myrmidon.json``) of
    the manifest its atoms were held to; empty when it wrote none."""
    import json

    if not run_input:
        return {}
    path = ctx.workspace.resolve(run_input)
    try:
        held = json.loads(path.with_name(path.name + ".myrmidon.json").read_text())
    except (OSError, ValueError):
        return {}
    return held if isinstance(held, dict) and "layout" in held else {}


def _held_to(ctx: ToolContext, run_input: str | None, manifest) -> tuple[str, list[Finding]]:
    """Why the atoms of a run input are not the manifest's a deliverable's sides resolved
    in; "" when the record its compile wrote beside it says they are, or none was written
    and the counts agree."""
    if not run_input or manifest is None:
        return "", []
    held = _compile_record(ctx, run_input)
    if held:
        if held.get("layout") != "verified" or held.get("manifest") != manifest.digest:
            return (f"{run_input} was not compiled on the system the protocol's selections "
                    "were resolved in, nor on another whose manifest the study holds: its "
                    "atoms are not known to be theirs"), []
        return "", []
    from myrmidon.engines.structure.prepare import atom_count

    path = ctx.workspace.resolve(run_input)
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
        run = StageRun.resolve(ctx.workspace, stage=over, run=params.run)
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
            out._refusal = ToolError(code=found.error_code or "MEASURE_RUN_FILE_MISSING",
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
    if run.runs > 1 and not params.run:
        said.append(Finding(
            id="DELIVERABLE_LATEST_RUN",
            message=f"stage {over} has {run.runs} collected runs; {what} is measured on the "
            "latest. Measure another by giving its run ID"))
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
def execute_measurement(ctx: ToolContext, params: MeasurementSpec, *,
                        approved_digests: Collection[str] | None = None,
                        approved_since: datetime | None = None) -> Observation:
    """The measurement a resolved call states: its quantities on the files it was bound
    to, every file read an input; the refusal its resolution set, when it set one. A call
    naming ``deliverables`` is each of them measured as a call of its own
    (:func:`_measure_batch`); the approval scope is read only there."""
    if params.job_id:
        return live_observation(ctx, params, measurement=True)
    if params._selection_observation:
        return params._selection_observation
    if params.deliverables:
        return _measure_batch(ctx, params, approved_digests, approved_since)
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
    if (not found.ok and request is not None and request.metric == "pair_distance"
            and not request.pairs):
        hint = ('name the atoms: pairs={"OG-C7": ["protein A:195 OG", "ligand C7"]}, a label '
                "for two atoms each")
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
                                         params._window, params.blocks)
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


def _measure_batch(ctx: ToolContext, params: MeasurementSpec,
                   approved_digests: Collection[str] | None,
                   approved_since: datetime | None) -> Observation:
    """Each deliverable named (``["*"]``: every one the protocol states) measured as a
    recorded call of its own, in the protocol's order: those stated as a property over a
    stage whose latest run is collected and that hold no current result. A result is current
    when a successful call named the deliverable, measured its definition as the protocol
    states it now, over its stage's latest collected run as it stands (``StageRun.read_by``:
    after its last segment was collected), and counts under the approval scope given: made
    under a mandate, under one of ``approved_digests``; under none, from ``approved_since``
    on. With no scope (``approved_digests`` None) none is known to
    count, and every eligible deliverable is measured again. What it returns lists each
    deliverable once and carries no measurement: the numbers are the calls' own."""
    spec = read_protocol(ctx.workspace)
    declared = spec.observables if spec else {}
    beside = sorted(set(params.model_dump(exclude_defaults=True)) - {"deliverables"})
    if beside or ("*" in params.deliverables and len(params.deliverables) > 1):
        return failed("MEASURE_BATCH_MIXED", "deliverables is stated alone, as names or as "
                      "['*']: " + (f"the call also sets {', '.join(beside)}" if beside
                                   else "'*' stands beside names"),
                      "set deliverables alone; a property, a stage or files are a call of "
                      "their own")
    unknown = [n for n in params.deliverables if n != "*" and n not in declared]
    if unknown:
        return failed("MEASURE_DELIVERABLE_UNKNOWN", "the protocol names no deliverable "
                      + ", ".join(map(repr, unknown))
                      + (f"; it names: {', '.join(declared)}" if declared else ""),
                      "set deliverables to names the protocol states, or to ['*']")
    wanted = set(declared if params.deliverables == ["*"] else params.deliverables)
    ledger = list(ctx.workspace.ledger.events())
    order = {ev.event_id: n for n, ev in enumerate(ledger)}
    events = [ev for ev in ledger
              if ev.tool == MEASURE_TOOL and ev.ok and ev.kind == "call"
              and ev.measured.get("deliverable") in wanted
              and "DELIVERABLE_STAGE_MISMATCH" not in ev.knowledge_refs
              and approved_digests is not None
              and (ev.mandate in approved_digests if ev.mandate
                   else approved_since is None or ev.timestamp >= approved_since)]
    listed: dict[str, list[dict]] = {key: [] for key in (
        "measured", "current", "failed", "scripted", "uncollected")}
    for name, observable in declared.items():  # the protocol's order
        if name not in wanted:
            continue
        if not observable.property:
            listed["scripted"].append({"deliverable": name, "tool": observable.tool})
            continue
        try:
            run = StageRun.of(ctx.workspace, observable.over)
        except StageRunError:
            listed["uncollected"].append({"deliverable": name, "stage": observable.over})
            continue
        own = {"deliverable": name, "stage": observable.over, "run": run.run_id}
        held = next((ev for ev in reversed(events) if ev.measured.get("deliverable") == name
                     and ev.measured.get("observable_digest") == observable.digest()
                     and ev.measured.get("stage") == observable.over
                     and run.read_by((ev.measured.get("context") or {}).get("run_id"),
                                     ev.event_id, order)), None)
        if held is not None:
            listed["current"].append({**own, "event": held.event_id})
            continue
        # a call of its own: resolved, measured and recorded as deliverable=<name> is
        obs = execute_measurement(ctx, MeasurementSpec(deliverable=name))
        own["event"] = obs.provenance_id
        listed["measured" if obs.ok else "failed"].append(
            own if obs.ok else {**own, "code": obs.error.code if obs.error else ""})
    counts = ", ".join(f"{len(rows)} {key}" for key, rows in listed.items() if rows)
    out = Observation(ok=True, summary=f"deliverables: {counts}", **listed)
    if listed["failed"]:
        out.ok = False
        out.error = ToolError(
            code="MEASURE_BATCH_INCOMPLETE", message=f"deliverables: {counts}",
            hint="each failed measurement states its own reason on its event; the same call "
            "again measures those and keeps the current ones")
    elif not (listed["measured"] or listed["current"]):
        out.ok = False
        out.error = ToolError(
            code="MEASURE_BATCH_EMPTY", message="none of the deliverables named is stated "
            f"as a property over a stage whose run is collected ({counts or 'none stated'})",
            hint="collect the stage's run with job_status first; a deliverable stated as a "
            "call of its own is made as that call")
    return out


def measurement_context(ctx: ToolContext, params: MeasurementSpec,
                        request: TrajectoryRequest | None, found) -> MeasurementContext:
    """How the measurement ``found`` was taken: the run of the stage it is over, the
    manifest its sides resolved in, the reference the frames were superposed to (a
    structure's bytes, or the trajectory's frame and its time), the transformations asked
    and applied, and the window it covers."""
    run_id = params.run
    if params._over and not run_id:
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
                                     "reference", *_NAMED_ATOMS, *_CUTOFFS, *_DONORS},
                            exclude_none=True),
        **({"selection": params.selection} if params.selection else {}),
        **params._request})
