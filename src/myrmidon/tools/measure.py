"""Every observable through one verb: a deliverable as the mandate states it, or an
Observable the call states (a property, its subsystems, the stage), resolved by the one
resolver (observables/resolve.py) and measured on the files that stage's run wrote."""

from __future__ import annotations

from pydantic import Field, PrivateAttr

from myrmidon.analysis.convergence import series_settling
from myrmidon.analysis.energy import energy_statistics
from myrmidon.analysis.metrics import TrajParams, measure_trajectory
from myrmidon.analysis.selection import mandate_manifest
from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract
from myrmidon.core.lineage import latest_dataset, lineage, stage_run, stage_segments
from myrmidon.core.mandate import read_mandate
from myrmidon.core.observable import Align, AtomFilter, Observable, StateRef
from myrmidon.core.observation import Observation
from myrmidon.core.tool import REGISTRY, ToolContext, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import ObservableReader, adapter_with, fit_adapter
from myrmidon.observables.registry import OBSERVABLES, measured_property, reads_of
from myrmidon.observables.resolve import resolve, resolve_deliverable, side_names, sides_of
from myrmidon.tools.diagnose import RunDiagnoseParams, run_diagnose
from myrmidon.tools.inputsets import system_file
from myrmidon.tools.join import segment_trajectory

#: an Observable's field -> the call's own parameters it would contradict
_STATED_TWICE = {"target": ("selection",), "reference_subsystem": ("selection2",),
                 "align_to": ("fit_selection",),
                 "reference_state": ("reference_frame", "reference_structure")}
#: what a deliverable's Observable alone decides of the call
_GOVERNED = tuple(own for owns in _STATED_TWICE.values() for own in owns)


class MeasureParams(TrajParams):
    stage: str = Field(default="", description="the stage whose run is measured (with property); "
                       "a deliverable's is its own")
    property: str = Field(default="", description="what to measure: " + ", ".join(OBSERVABLES))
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
    edr: str | None = Field(default=None, description="energy_terms: an energy file (.edr)")
    terms: list[str] = Field(default_factory=list, description="energy_terms: terms as GROMACS "
                             "labels them: 'Potential', 'Total-Energy' (not 'Total Energy')")
    data: str | None = Field(default=None, description="settling: a time series, an .xvg or an "
                             ".npz a measurement wrote, or an .edr whose `series` are read")
    series: list[str] = Field(default_factory=list, description="settling: which series of the "
                              "file (legend names); empty = all; required for an .edr")
    max_drift_per_ns: float | None = Field(default=None, gt=0, description="settling: the "
                                           "researcher's criterion on the drift; unset, no verdict")
    max_halves_sigma: float | None = Field(default=None, gt=0, description="settling: the "
                                           "researcher's criterion on its half-means, in errors")
    min_settled_fraction: float = Field(default=0.5, gt=0, le=1, description="settling: no "
                                        "verdict when less than this fraction has settled")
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
    log_file: str | None = Field(default=None, description="dipole, step_timing, a coupled "
                                 "stage's thermodynamics: the run's QM log")
    #: what was set aside, the statistics asked for, the files found, or why it cannot be
    _said: list = PrivateAttr(default_factory=list)
    _statistics: list = PrivateAttr(default_factory=list)
    _read: list = PrivateAttr(default_factory=list)
    _refusal: str = PrivateAttr(default="")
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
        if out.deliverable or out.property in OBSERVABLES:
            return _resolved(ctx, out)
        return out


def _refused(params: MeasureParams, why: str) -> MeasureParams:
    out = params.model_copy()
    out._refusal = why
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
            return _refused(params, f"the mandate names no deliverable {params.deliverable!r}"
                            + (f"; it names: {names}" if names else ""))
        if not found.property:
            return _refused(params, f"{found.name} is stated as a call of its own: make it")
        try:
            observable = found.observable(mandate)
        except ValueError as exc:
            return _refused(params, f"{found.name}: {exc}")
    else:
        twice = [f"{field} and {own}" for field, owns in _STATED_TWICE.items()
                 for own in owns if getattr(params, field) and own in params.model_fields_set]
        if twice:
            return _refused(params, "name the atoms once: " + "; ".join(twice))
        try:
            state = (StateRef.parse(params.reference_state, mandate, params.stage)
                     if params.reference_state else None)
        except ValueError as exc:
            return _refused(params, str(exc))
        observable = Observable(
            property=params.property, target=params.target,
            reference=params.reference_subsystem, atoms=params.atoms,
            align_to=params.align_to, reference_state=state, over=params.stage)
    stated = side_names(observable) or (observable.reference_state is not None
                                        and observable.reference_state.kind == "structure")
    manifest = _manifest(ctx, mandate, params) if stated else None
    sides = sides_of(ctx, mandate, manifest, observable)
    ws = ctx.workspace
    resolved = (resolve_deliverable(mandate, found, sides, manifest, ws=ws) if params.deliverable
                else resolve(observable, mandate, manifest, sides, ws=ws))
    if resolved.problems:
        return _refused(params, "; ".join(resolved.problems))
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
    if observable.over:
        out = _on_run(ctx, out, resolved.reads, observable.over, what)
    out._said = [*said, *out._said]
    out._statistics = list(resolved.statistics)
    out._reads, out._over, out._reader = resolved.reads, observable.over, resolved.reader
    out._selections = {n: {"sha256": s.digest, "manifest": s.manifest}
                       for n, s in sides.items()}
    if out._selections and not out._refusal:
        held = _held_to(ctx, out.structure, manifest)
        if held:
            return _refused(out, f"{what}: {held}")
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


def _held_to(ctx: ToolContext, run_input: str | None, manifest) -> str:
    """Why the atoms of a run input are not the manifest's a deliverable's sides resolved
    in; "" when the record its compile wrote beside it says they are, or none was written
    and the counts agree."""
    import json

    if not run_input or manifest is None:
        return ""
    path = ctx.workspace.resolve(run_input)
    record = path.with_name(path.name + ".myrmidon.json")
    try:
        held = json.loads(record.read_text())
    except (OSError, ValueError):
        held = None
    if held is not None and "layout" in held:
        if held.get("layout") != "verified" or held.get("manifest") != manifest.digest:
            return (f"{run_input} was not compiled on the system the mandate's selections "
                    "were resolved in: its atoms are not known to be theirs")
        return ""
    from myrmidon.engines.structure import atom_count

    n = atom_count(path)
    if n is not None and n != manifest.n_atoms:
        return f"{run_input} holds {n} atoms, the system {manifest.n_atoms}"
    return ""


def _on_run(ctx: ToolContext, params: MeasureParams, reads: str, over: str, what: str
            ) -> MeasureParams:
    """The call with what its property reads of the stage's latest collected run: the
    trajectory and the .tpr it ran on, its energy file, its QM log, its forces. A trajectory it
    names stands, said when no run of that stage wrote it."""
    if reads == "region" or not over:
        return params
    run = stage_run(ctx.workspace, over)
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
    if run is None:
        return _refused(params, f"{what} is measured over stage {over}, and no run of it has "
                        f"been collected: stage_prepare stage={over}, stage_run it, collect it")
    outputs, inputs, runs = run
    segments = stage_segments(ctx.workspace, over)
    if segments:  # the run measured is the last segment of the chain it is joined over
        _, outputs, inputs = segments[-1]
    roles = {}
    for a in outputs:
        roles.setdefault(a.role, []).append(a)
    update: dict = {}
    read: list[ArtifactRef] = []
    said: list[Finding] = []
    if reads == "run_log" and len(segments) > 1:
        said.append(Finding(id="DELIVERABLE_LAST_SEGMENT", message=(
            f"{what} is read from the log of the last of stage {over}'s {len(segments)} "
            "segments; each segment wrote a log of its own: run_diagnose stage="
            f"{over} states the steps over all of them")))
    if reads == "trajectory" and len(
            {segment_trajectory(written) for _, written, _ in segments} - {None}) > 1:
        joined = REGISTRY.call("trajectory_join", ctx, {"stage": over})
        if not joined.ok:
            return _refused(params, f"{what} is measured over stage {over}'s "
                            f"{len(segments)} segments, and they could not be joined: "
                            + joined.summary)
        roles["trajectory"] = [a for a in joined.artifacts if a.role == "trajectory"]
        said.append(Finding(id="DELIVERABLE_OVER_SEGMENTS", message=f"{what} is measured over "
                            f"stage {over}'s {len(segments)} segments, joined in "
                            f"{joined.trajectory}"))

    def take(role: str, field: str) -> bool:
        found = roles.get(role)
        if not found:
            return False
        path = segment_trajectory(found) if role == "trajectory" else None
        art = next((a for a in found if a.path == path), found[0])
        now = ArtifactRef.from_path(ctx.workspace.root / art.path, role, root=ctx.workspace.root)
        if now.sha256 != art.sha256:
            return False
        update[field] = art.path
        read.append(now)
        return True

    if reads == "trajectory":
        if not take("trajectory", "trajectory"):
            return _refused(params, f"the run of stage {over} wrote no trajectory, or it changed "
                            "since: measure the run that wrote it, or run the stage again")
        tpr = next((a for a in inputs if a.role.split(".")[-1] == "tpr"), None)
        if tpr is not None and not params.structure:
            update["structure"] = tpr.path
            if not _reads_as_topology(ctx.workspace.resolve(tpr.path)):
                started = _prepared_on(ctx, over)
                if started:
                    bonded = _with_bonds(ctx, tpr.path, started, over)
                    update["structure"] = bonded or started
                    said.append(Finding(id="DELIVERABLE_STRUCTURE_FOR_TPR", message=(
                        f"{tpr.path} cannot be read as a topology here (a run input newer than "
                        f"the reader knows, say), so {what} is measured with the atoms of "
                        f"{started}, the structure stage {over} was prepared on"
                        + (f", written with the run input's bonds as {bonded}" if bonded
                           else ": no bonds, so no molecule is made whole across the box"))))
    elif reads == "energy":
        if not take("energy", "edr"):
            return _refused(params, f"the run of stage {over} wrote no energy file")
    elif reads == "run_log":
        if not take("qm_log", "log_file"):
            return _refused(params, f"{params.property} is what a QM log states, and the run of "
                            f"stage {over} wrote none")
    elif reads == "forces":
        if not take("trajectory", "forces"):
            return _refused(params, f"the run of stage {over} wrote no forces to compare")
        mandate = read_mandate(ctx.workspace)
        ran_on = next((a.path for a in inputs if a.role.split(".")[-1] == "topology"), None)
        update["topology"] = (params.topology or ran_on
                              or system_file(ctx, mandate, "topology", over))
        update["structure"] = params.structure or system_file(ctx, mandate, "structure", over)
        update["fmdata"] = params.fmdata or latest_dataset(ctx.workspace)
        update["qm_selection"] = (params.qm_selection
                                  or system_file(ctx, mandate, "qm_selection", over))
    out = params.model_copy(update=update)
    out._read = read
    if runs > 1:
        said.append(Finding(
            id="DELIVERABLE_LATEST_RUN",
            message=f"stage {over} has {runs} collected runs; {what} is measured on the latest. "
            "Measure another by naming its files"))
    out._said = said
    return out


def _reads_as_topology(path) -> bool:
    """Whether MDAnalysis reads this run input as a topology."""
    import MDAnalysis as mda

    try:
        mda.Universe(str(path))
    except Exception:  # noqa: BLE001 — any reader failure is a file it cannot take
        return False
    return True


def _with_bonds(ctx: ToolContext, run_input: str, structure: str, stage: str) -> str | None:
    """The structure with the bonds its run input holds, written by the engine that reads
    that input; None where none can."""
    engine = adapter_with("bonded_structure")
    if engine is None:
        return None
    out = fresh_path(ctx.workspace.stage("analysis") / f"{stage}_bonded.pdb")
    written = engine.bonded_structure(ctx, ctx.workspace.resolve(run_input),
                                      ctx.workspace.resolve(structure), out)
    return ctx.workspace.relpath(written) if written else None


def _prepared_on(ctx: ToolContext, stage: str) -> str | None:
    """The structure the latest preparation of ``stage`` compiled its run input against."""
    for ev in reversed(list(ctx.workspace.ledger.events())):
        if (ev.tool == "stage_prepare" and ev.ok and ev.kind == "call"
                and f"stage:{stage}" in ev.knowledge_refs):
            return next((i.path for i in ev.inputs if i.role == "structure"), None)
    return None


def _measure_forces(ctx: ToolContext, params: MeasureParams) -> Observation:
    missing = [k for k in ("topology", "structure", "forces", "fmdata", "qm_selection")
               if not getattr(params, k)]
    if missing:
        return Observation(ok=False, summary=f"a force comparison needs {', '.join(missing)}: "
                           "name them, or the stage whose rerun wrote the forces")
    return fit_adapter().force_comparison(
        ctx, resolve_in_ws(ctx, params.topology), resolve_in_ws(ctx, params.structure),
        resolve_in_ws(ctx, params.forces), resolve_in_ws(ctx, params.fmdata),
        resolve_in_ws(ctx, params.qm_selection), list(params.frames), params.label)


def _measure_log(ctx: ToolContext, params: MeasureParams) -> Observation:
    obs = run_diagnose(ctx, RunDiagnoseParams(log=params.log_file or "", stage=params.stage))
    fields = params._reader.fields if params._reader is not None else {}
    if fields and obs.ok and all(getattr(obs, f) is None for f in fields.values()):
        obs.ok = False
        obs.summary = (f"{params.property} is not in what this run's log states: "
                       + obs.summary)
    return obs


def _measure_region(ctx: ToolContext, params: MeasureParams) -> Observation:
    """How many boundary selections the latest QM selection made: what the region cuts."""
    found = [ev for ev in ctx.workspace.ledger.events() if ev.tool == "qm_region" and ev.ok
             and ev.kind == "call"]
    if not found:
        return Observation(ok=False, summary="no QM region has been selected in this study")
    bound = [c for c in found[-1].params.get("selections", [])
             if c.strip().lower().startswith("add-bound")]
    return Observation(ok=True, summary=f"{len(bound)} boundary selection(s): "
                       + ("; ".join(bound) or "the region cuts no bond"),
                       boundary_selections=len(bound))


_EXTRACTORS = {
    "trajectory": measure_trajectory,
    "energy": lambda ctx, p: energy_statistics(ctx, p.edr, p.terms),
    "series": series_settling,
    "run_log": _measure_log,
    "forces": _measure_forces,
    "region": _measure_region,
}


@tool(
    "observable_measure",
    description="Measure any observable: deliverable=<name> as the mandate states it, or "
    "stage=<name> property=<name> on that stage's latest run, its subsystems named as a "
    "deliverable's (target, ...), or over files you name. Harness-computed statistics, kept on "
    "the ledger with the file read: the report states them.",
    tags={"analysis"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "trajectory": "trajectory",
                                "reference_structure": "structure",
                                "reference": "trajectory", "edr": "energy",
                                "data": ("data", "energy"), "topology": "topology",
                                "forces": "trajectory", "fmdata": "reference_dataset",
                                "qm_selection": "qm_selection", "log_file": "qm_log"}),
)
def observable_measure(ctx: ToolContext, params: MeasureParams) -> Observation:
    if params._refusal:
        return Observation(ok=False, summary=params._refusal)
    if params.property not in OBSERVABLES:
        return Observation(ok=False, summary="name the deliverable, or the property and the "
                           "stage or files it is measured over; properties: "
                           + ", ".join(OBSERVABLES))
    over = params._over or params.stage
    reads = params._reads or reads_of(params.property)
    if reads == "trajectory" and not (params.structure and params.trajectory):
        return Observation(ok=False, summary="name the deliverable, or the structure and the "
                           "trajectory, or the stage whose run wrote them")
    if reads == "energy" and not params.edr:
        return Observation(ok=False, summary="name the energy file, or the stage whose run "
                           "wrote it")
    if reads == "series" and not params.data:
        return Observation(ok=False, summary="name the series file settling is read from")
    obs = _EXTRACTORS[reads](ctx, params)
    obs.findings = [*params._said, *obs.findings]
    obs.inputs = [*params._read, *obs.inputs]
    if not obs.ok:
        return obs
    quantities = _asked(_quantities(reads, params, obs), params._statistics)
    if quantities:
        read = params.log_file if reads == "run_log" else next(
            (a.path for a in obs.artifacts), "")
        obs.measured = {"deliverable": params.deliverable or "", "stage": over,
                        "property": params.property, "file": read or "",
                        "quantities": quantities,
                        **({"selections": params._selections} if params._selections else {})}
    if params.deliverable:
        obs.deliverable = params.deliverable
        if quantities:
            obs.summary = f"{params.deliverable}: {quantity_words(quantities)}. " + obs.summary
    return obs


def quantity_words(quantities: list[dict]) -> str:
    """What a measurement states, as a line: each quantity's statistics and unit."""
    return "; ".join(
        f"{q['name']} " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                    for k, v in q["statistics"].items())
        + (f" {q['unit']}" if q["unit"] else "") for q in quantities)


def _quantities(reads: str, params: MeasureParams, obs: Observation) -> list[dict]:
    """What a measurement of each kind states, as quantities each with its unit and the
    statistics its extractor computed: a series' mean, sd, min, max and final; an energy
    term's mean, sd and drift; what a run's log states of the property; a single number as
    its value."""
    def quantity(name: str, unit: str | None, **stats) -> list[dict]:
        stats = {k: v for k, v in stats.items() if v is not None}
        return [{"name": name, "unit": unit or "", "statistics": stats}] if stats else []

    def plain(item) -> dict:
        return item.model_dump() if hasattr(item, "model_dump") else dict(item)

    if reads == "trajectory":
        if obs.pairs:
            return [*(x for label, st in obs.pairs.items()
                      for x in quantity(label, obs.unit, mean=st.get("mean"), sd=st.get("std"))),
                    *quantity("mean absolute difference from the reference", obs.unit,
                              value=obs.mae)]
        if obs.contacts is not None:
            return quantity("contacting residues", "", value=len(obs.contacts))
        return quantity(obs.metric, obs.unit, mean=obs.mean, sd=obs.sd, min=obs.minimum,
                        max=obs.largest, final=obs.final)
    if reads == "energy":
        out: list[dict] = []
        for name, st in (obs.terms or {}).items():
            st = plain(st)
            out += quantity(name, st["unit"], mean=st["mean"], sd=st["std"])
            out += quantity(f"{name} drift", f"{st['unit']}/ns", value=st.get("drift_per_ns"))
        return out
    if reads == "series":
        out = []
        for st in map(plain, obs.series or []):
            unit = st.get("unit") or ""
            out += quantity(f"{st['name']}, settled part", unit, mean=st["mean"],
                            standard_error=st["standard_error"])
            out += quantity(f"{st['name']}, settled drift", f"{unit}/ns" if unit else "/ns",
                            value=st.get("drift_per_ns"))
        return out
    if reads == "run_log" and params._reader is not None:
        log = params._reader
        return quantity(log.quantity, log.unit,
                        **{k: getattr(obs, f) for k, f in log.fields.items()})
    if reads == "forces":
        return [*quantity("force RMSE", obs.units, value=obs.rmse),
                *quantity("reference force RMS", obs.units, value=obs.ref_rms)]
    if reads == "region":
        return quantity("boundary selections", "", value=obs.boundary_selections)
    return []


def _asked(quantities: list[dict], wanted: list[str]) -> list[dict]:
    """The statistics a deliverable asks for, of each quantity that states any of them;
    every quantity whole when none does, or when it asks for none."""
    held = [{**q, "statistics": {k: v for k, v in q["statistics"].items() if k in wanted}}
            for q in quantities]
    held = [q for q in held if q["statistics"]]
    return held if wanted and held else quantities
