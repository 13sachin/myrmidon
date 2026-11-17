"""Every observable through one verb: a deliverable as the mandate states it, or an
Observable the call states (a property, its subsystems, the stage), resolved by the one
resolver (observables/resolve.py) and measured on the files that stage's run wrote."""

from __future__ import annotations

from pydantic import Field, PrivateAttr

from myrmidon.analysis.metrics import TrajParams, measure_trajectory
from myrmidon.analysis.reduce import DEFAULT_STATISTICS
from myrmidon.analysis.segments import joined
from myrmidon.analysis.selection import mandate_manifest
from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract
from myrmidon.core.lineage import latest_dataset, lineage
from myrmidon.core.mandate import read_mandate
from myrmidon.core.observable import (
    Align,
    AtomFilter,
    Measurement,
    Observable,
    StateRef,
    Statistic,
    Window,
)
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import ObservableReader, adapter_with, observable_reader
from myrmidon.observables.registry import (
    OBSERVABLES,
    measured,
    measured_property,
    offered,
    reads_of,
    schema_words,
)
from myrmidon.observables.resolve import resolve, resolve_deliverable, side_names, sides_of
from myrmidon.tools.inputsets import system_file

#: an Observable's field -> the call's own parameters it would contradict
_STATED_TWICE = {"target": ("selection",), "reference_subsystem": ("selection2",),
                 "align_to": ("fit_selection",),
                 "reference_state": ("reference_frame", "reference_structure")}
#: what a deliverable's Observable alone decides of the call
_GOVERNED = tuple(own for owns in _STATED_TWICE.values() for own in owns)


class MeasureParams(TrajParams):
    stage: str = Field(default="", description="the stage whose run is measured (with property); "
                       "a deliverable's is its own")
    property: str = Field(default="", description="what to measure: " + schema_words())
    target: str = Field(default="", description="the subsystem measured: a component, group or "
                        "selection of the system's manifest, resolved as a deliverable's is; "
                        "instead of `selection`")
    reference_subsystem: str = Field(default="", description="the second subsystem of a "
                                     "relation between two (min_distance, contacts, rdf); "
                                     "instead of `selection2`")
    atoms: AtomFilter | None = Field(default=None, description="the atoms of every subsystem "
                                     "measured: heavy (default), backbone, ca, all")
    align_to: Align | None = Field(default=None, description="rmsd, rmsf: the subsystem and "
                                   "atoms every frame is superposed on; instead of "
                                   "`fit_selection`")
    reference_state: str = Field(default="", description="rmsd, rmsf: the state superposed "
                                 "to: stage_start, a stage's name, minimised, or a structure "
                                 "file; instead of `reference_frame`")
    statistics: list[Statistic] = Field(default_factory=list, description="how its series "
                                        "is reduced, as a deliverable's are; unset: "
                                        + ", ".join(DEFAULT_STATISTICS))
    window: Window | None = Field(default=None, description="the part of the stage's run "
                                  "reduced: {last_ps} or {from_ps}; unset: the whole run")
    energy_file: str | None = Field(default=None, description="a quantity a run's energy "
                                    "file states: that file; a stage's is what its run wrote")
    topology: str | None = Field(default=None, description="force_rmse: the topology whose "
                                 "forces are compared; a stage's is what it ran on")
    forces: str | None = Field(default=None, description="force_rmse: the rerun trajectory "
                               "carrying those forces; a stage's is what its run wrote")
    fmdata: str | None = Field(default=None, description="force_rmse: the reference dataset; "
                               "default: the latest collected")
    qm_selection: str | None = Field(default=None, description="force_rmse: the QM selection "
                                     "file; default: the system's")
    frames: list[int] = Field(default_factory=list, description="force_rmse: the dataset "
                              "configuration each rerun frame is; empty: frame k is k")
    label: str = Field(default="", description="force_rmse: the topology's name in tables")
    log_file: str | None = Field(default=None, description="a quantity a coupled run's QM "
                                 "log states: that log; a stage's is what its run wrote")
    #: what was set aside, the statistics asked for, the files found, or why it cannot be
    _said: list = PrivateAttr(default_factory=list)
    _statistics: list = PrivateAttr(default_factory=list)
    #: the part of the stage's run the statistics reduce, the Observable's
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

    def sized(self, ctx: ToolContext) -> MeasureParams:
        """The call as what it measures is measured, so the ledger records that: the property
        it means, the atoms its subsystems resolved to, and for a stage the files that
        stage's run wrote."""
        named = measured_property(self.model_dump())
        out = self.model_copy(update={"property": named}) if named != self.property else self
        if out.deliverable or out.property in offered():
            return _resolved(ctx, out)
        return out


def _refused(params: MeasureParams, code: str, why: str, hint: str = "") -> MeasureParams:
    out = params.model_copy()
    out._refusal = ToolError(code=code, message=why, hint=hint)
    return out


def _resolved(ctx: ToolContext, params: MeasureParams) -> MeasureParams:
    """The call as its Observable resolves: a deliverable's as the mandate states it, with
    what the call set aside; the call's own otherwise, each field it states where it left
    the parameter unset. On what the stage's latest collected run wrote, when it names one."""
    mandate = read_mandate(ctx.workspace)
    if params.deliverable:
        found = next((d for d in (mandate.deliverables if mandate else [])
                      if d.name == params.deliverable), None)
        if found is None:
            names = ", ".join(d.name for d in mandate.deliverables) if mandate else ""
            return _refused(params, "MEASURE_DELIVERABLE_UNKNOWN",
                            f"the mandate names no deliverable {params.deliverable!r}"
                            + (f"; it names: {names}" if names else ""),
                            "set deliverable to one the mandate names")
        if not found.property:
            return _refused(params, "MEASURE_DELIVERABLE_IS_A_CALL",
                            f"{found.name} is stated as a call of its own: make it")
        try:
            observable = found.observable(mandate)
        except ValueError as exc:
            return _refused(params, "MEASURE_DELIVERABLE_UNRESOLVED", f"{found.name}: {exc}")
    else:
        twice = [(field, own) for field, owns in _STATED_TWICE.items()
                 for own in owns if getattr(params, field) and own in params.model_fields_set]
        if twice:
            return _refused(params, "MEASURE_ATOMS_NAMED_TWICE", "name the atoms once: "
                            + "; ".join(f"{field} and {own}" for field, own in twice),
                            "unset " + ", ".join(own for _, own in twice))
        try:
            state = (StateRef.parse(params.reference_state, mandate, params.stage)
                     if params.reference_state else None)
        except ValueError as exc:
            return _refused(params, "MEASURE_REFERENCE_STATE_UNKNOWN", str(exc),
                            "set reference_state to stage_start, a stage's name, minimised, "
                            "or a structure file")
        observable = Observable(
            property=params.property, target=params.target,
            reference=params.reference_subsystem, atoms=params.atoms,
            align_to=params.align_to, reference_state=state, over=params.stage,
            statistics=list(params.statistics), window=params.window)
    stated = side_names(observable) or (observable.reference_state is not None
                                        and observable.reference_state.kind == "structure")
    manifest = _manifest(ctx, mandate, params) if stated else None
    sides = sides_of(ctx, mandate, manifest, observable)
    ws = ctx.workspace
    resolved = (resolve_deliverable(mandate, found, sides, manifest, ws=ws) if params.deliverable
                else resolve(observable, mandate, manifest, sides, ws=ws))
    if resolved.problems:
        return _refused(params, "MEASURE_OBSERVABLE_UNRESOLVED", "; ".join(resolved.problems))
    what = params.deliverable or params.property
    if params.deliverable:
        # the atoms and the reference are the approved Observable's alone
        approved = {**{k: MeasureParams.model_fields[k].default for k in _GOVERNED},
                    **resolved.params}
        said = [Finding(id="DELIVERABLE_MEASURED_AS_APPROVED",
                        message=f"{key} {getattr(params, key)!r} set aside: {found.name} is "
                        f"measured with {key} {value!r}, as the mandate states")
                for key, value in approved.items()
                if key in params.model_fields_set and getattr(params, key) != value]
        out = params.model_copy(update=approved)
        said += [Finding(id="DELIVERABLE_MEASURED_AS_APPROVED",
                         message=f"{field} {getattr(params, field)!r} set aside: {found.name} "
                         "is measured on the subsystems the mandate states")
                 for field in (*_STATED_TWICE, "atoms") if getattr(params, field)]
    else:
        said = []
        # what is measured is the property's own; the call's choices stand where it made them
        out = params.model_copy(update={k: v for k, v in resolved.params.items()
                                        if k in ("property", "metric")
                                        or k not in params.model_fields_set})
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
        held, unread = _held_to(ctx, out.structure, manifest)
        out._said += unread
        if unread:
            return _refused(out, "MEASURE_STRUCTURE_UNREAD",
                            f"{what}: the structure atom count could not be verified")
        if held:
            return _refused(out, "MEASURE_STRUCTURE_NOT_THE_SYSTEMS", f"{what}: {held}")
    return out


def _manifest(ctx: ToolContext, mandate, params: MeasureParams):
    """The manifest an Observable's subsystems are read in: the mandate's; with no mandate,
    the one the system files the call names publish."""
    from myrmidon.engines.facts import system_manifest

    if mandate is not None:
        return mandate_manifest(ctx, mandate)
    files = {kind: resolve_in_ws(ctx, path) for kind, path in
             (("topology", params.topology), ("structure", params.structure)) if path}
    return system_manifest(ctx, files)


def _held_to(ctx: ToolContext, run_input: str | None, manifest) -> tuple[str, list[Finding]]:
    """Why the atoms of a run input are not the manifest's a deliverable's sides resolved
    in; "" when the record its compile wrote beside it says they are, or none was written
    and the counts agree."""
    import json

    if not run_input or manifest is None:
        return "", []
    path = ctx.workspace.resolve(run_input)
    record = path.with_name(path.name + ".myrmidon.json")
    try:
        held = json.loads(record.read_text())
    except (OSError, ValueError):
        held = None
    if held is not None and "layout" in held:
        if held.get("layout") != "verified" or held.get("manifest") != manifest.digest:
            return (f"{run_input} was not compiled on the system the mandate's selections "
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


def _on_run(ctx: ToolContext, params: MeasureParams, reads: str, over: str, what: str
            ) -> MeasureParams:
    """The call with what its property reads of the stage's latest collected run, over every
    segment of it: the trajectory and the .tpr it ran on, its energy file, its QM log, its
    forces. A trajectory it names stands, said when no run of that stage wrote it."""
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
                     else "no run of a stage the mandate names"))]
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
        update["trajectory"] = over_segments("trajectory").path
        tpr = run.file("run_input")
        if tpr is not None and not params.structure:
            update["structure"] = tpr.path
            if not _reads_as_topology(ctx.workspace.resolve(tpr.path)):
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
    elif reads == "forces":
        try:
            forces = run.artifact("forces")
        except StageRunError as exc:
            return _refused(params, "MEASURE_RUN_FILE_MISSING",
                            f"{what} is measured over stage {over}: {exc}")
        out._read = [forces]
        mandate = read_mandate(ctx.workspace)
        ran_on = run.file("topology")
        update["forces"] = forces.path
        update["topology"] = (params.topology or (ran_on.path if ran_on else None)
                              or system_file(ctx, mandate, "topology", over))
        update["structure"] = params.structure or system_file(ctx, mandate, "structure", over)
        update["fmdata"] = params.fmdata or latest_dataset(ctx.workspace)
        update["qm_selection"] = (params.qm_selection
                                  or system_file(ctx, mandate, "qm_selection", over))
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

    engine = adapter_with("bonded_structure")
    if engine is None:
        read = Reading(None)
        read.skip("bonded_structure", run_input, "no engine supports bonded structures")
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
_NAMED_FILE = {"energy": "energy_file", "run_log": "log_file", "forces": "forces"}
#: what a property read from each part of a run needs named, where no stage names it
_NEEDS = {
    "trajectory": (("structure", "trajectory"), "name the deliverable, or the structure and "
                   "the trajectory, or the stage whose run wrote them"),
    "energy": (("energy_file",), "name the energy file, or the stage whose run wrote it"),
    "run_log": (("log_file",), "name the run's log, or the stage whose run wrote it"),
    "forces": (("topology", "structure", "forces", "fmdata", "qm_selection"),
               "a force comparison needs the topology, structure, forces, reference dataset "
               "and QM selection: name them, or the stage whose rerun wrote the forces"),
}
#: an extractor or a reader that could read nothing, by the part of a run it reads: the
#: code, and the one move that changes the outcome where there is one
_FAILED = {
    "trajectory": ("MEASURE_TRAJECTORY_FAILED", ""),
    "energy": ("MEASURE_ENERGY_FAILED", "measure over a stage whose engine states the "
               "quantity in its energy file"),
    "run_log": ("MEASURE_RUN_LOG_FAILED", ""),
    "forces": ("MEASURE_FORCES_FAILED", ""),
}


@tool(
    "observable_measure",
    report_params=('deliverable',
     'property',
     'stage',
     'selection',
     'pairs',
     'topology'),
    description="Measure any observable: deliverable=<name> as the mandate states it, or "
    "stage=<name> property=<name> on that stage's latest run, its subsystems named as a "
    "deliverable's (target, ...), or over files you name. Harness-computed statistics, kept on "
    "the ledger with the file read: the report states them.",
    tags={"analysis"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "trajectory": "trajectory",
                                "reference_structure": "structure",
                                "reference": "trajectory", "energy_file": "energy",
                                "topology": "topology",
                                "forces": "trajectory", "fmdata": "reference_dataset",
                                "qm_selection": "qm_selection", "log_file": "qm_log"}),
)
def observable_measure(ctx: ToolContext, params: MeasureParams) -> Observation:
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
    found = (measure_trajectory(ctx, params) if reader is None
             else reader.series(ctx, params))
    code, hint = _FAILED[reads]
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
    quantities, notes = measured(definition, reader, found, params._statistics, params._window)
    obs.findings = [*obs.findings, *notes]
    obs.result = Measurement.of(
        observable, deliverable=params.deliverable or "", quantities=quantities,
        file=found.series_file, inputs=list(params._read), frames=found.frames,
        data=found.data(),
        selections={name: s["sha256"] for name, s in params._selections.items()},
        manifest=next((s["manifest"] for s in params._selections.values()), ""))
    if params.deliverable and quantities:
        obs.summary = (f"{params.deliverable}: " + "; ".join(q.words() for q in quantities)
                       + ". " + obs.summary)
    return obs
