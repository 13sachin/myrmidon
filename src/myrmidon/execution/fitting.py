"""Force matching as recorded steps: a reference dataset assembled from coupled runs, and
candidate parameter revisions fitted against it, each call one ledger event in the study's
force-matching directory. Which program fits, and in what files, is the force matcher's
(``engines/fitting.py::ForceMatcher``); a stage named as a source, of this study or of another
of its project, is read from its collected run by role, never by its files' names, and held
to the system the dataset is assembled on before anything is pooled. A dataset is assembled
under the protocol's calibration design (``SimulationSpec.force_matching``) where one is
stated; under its grouped split, one selected revision is frozen and scored once on the sealed
final groups, which no other candidate may then open.
"""

from __future__ import annotations

import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, Field

from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.contracts import Contract, Produces, canonical
from myrmidon.core.fitting import DatasetSummary, FitSummary, FrozenEvaluationSummary, digest
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.stage_run import ROLES, Segment, StageRun, StageRunError
from myrmidon.core.tool import PREVIEW_HELP, Refused, ToolContext, precheck, recorded
from myrmidon.core.validation import Precondition
from myrmidon.core.workspace import META_FILENAME, Workspace, sibling_file
from myrmidon.engines.fitting import READS, DatasetRequest, DatasetSource, FitRequest
from myrmidon.engines.registry import force_matcher
from myrmidon.execution.backend import Resources
from myrmidon.execution.gate import submission_gate

#: the study stage directory datasets and fits are written in
STAGE = "force_matching"
#: the force-matching method whose rerun costs size a fit
METHOD = "mimic_force_matching"
#: the classical reruns of every frame a fit of each stage takes: the verification rerun,
#: and for a bonded fit the reference rerun and the closure rerun fm makes (a Lennard-Jones
#: fit's are its sigma evaluations and the verification, ``FitCall.reruns``)
RERUNS = {"charges": 1, "bonded": 3}
_FIT_ID = re.compile(r"^fit_(\d+)\.r(\d+)$")


def _requires() -> frozenset[str]:
    engine = force_matcher()
    return engine.requires if engine is not None else frozenset()


def _submitted(segment: Segment, kind: str) -> str | None:
    """The file of ``kind`` a segment's submission named as an input, under that kind or a
    role read as it."""
    return next((a.path for a in segment.inputs
                 if canonical(a.role.split(".")[-1]) == canonical(kind)), None)


def _written(segment: Segment, role: str) -> list[str]:
    """Every file of a run role (core/stage_run.py::ROLES) a segment wrote, in path order."""
    _, recorded_as, suffix = ROLES[role]
    return sorted(a.path for a in segment.outputs
                  if a.role in recorded_as and a.path.endswith(suffix))


def _source_study(ctx: ToolContext, source: DatasetSource) -> tuple[Workspace, str]:
    """(the study whose ledger holds the source's stage, the prefix its paths are named by
    from this one): this study, or another of its project beside it
    (core/workspace.py::sibling_file)."""
    ws = ctx.workspace
    if not source.study:
        return ws, ""
    held = sibling_file(ws.root, ws.origin, Path(source.study) / META_FILENAME)
    if held is None:
        raise StageRunError(f"{source.study} is no other study of this study's project")
    return Workspace(held.parent), f"{source.study}/"


def stage_source(ctx: ToolContext, source: DatasetSource) -> tuple[DatasetSource, dict]:
    """(the source as its stage's collected runs state it, the files its first submission ran
    on by kind): each reference a run wrote paired with the trajectory and the log written in
    the same run directory, the pieces in path order (runs, segments, frames). Every
    collected run counts: a scan's probe and its batch are two runs of one stage. A run that
    wrote trajectories but no reference forces is refused before anything is pooled
    (``FM_REFERENCE_FORCES_ABSENT``), with the single-point calculation that would write them
    at the frames the source samples, priced."""
    study, prefix = _source_study(ctx, source)
    runs = StageRun.all(study, source.stage)
    if not runs:
        raise StageRunError(f"stage {source.label()} has no collected run")

    def named(path: str) -> str:  # as this study names a file of the source's study
        return path if not path or Path(path).is_absolute() else prefix + path

    first = runs[0].segments[0]
    ran_on = {kind: named(_submitted(first, kind) or "") for kind in
              ("topology", "structure", "qm_selection", "mdp", "cpmd_input")}
    references, trajectories, logs = [], [], []
    segments = [s for run in runs for s in run.segments]
    for segment in segments:
        written = {role: _written(segment, role) for role in ("force_reference", "forces", "log")}
        for reference in written["force_reference"]:
            beside = [{p for p in written[role] if Path(p).parent == Path(reference).parent}
                      for role in ("forces", "log")]
            if len(beside[0]) != 1:
                raise StageRunError(f"{reference} has no one trajectory beside it")
            references.append(named(reference))
            trajectories.append(named(beside[0].pop()))
            logs.append(named(beside[1].pop()) if len(beside[1]) == 1 else "")
    if not references:
        sampled = [named(p) for s in segments for p in _written(s, "forces")]
        if not sampled or not ran_on["structure"]:
            raise StageRunError(f"stage {source.label()}'s run wrote no reference forces")
        frames = _sampled_frames(ctx, source, ran_on["structure"], sampled)
        raise Refused([Precondition(
            id="FM_REFERENCE_FORCES_ABSENT", message=f"stage {source.label()}'s run wrote "
            f"positions without reference forces: its {len(frames)} sampled frames have no "
            "QM/MM forces to fit against",
            suggestion="run the single-point calculation over those frames with force "
            "matching output, then name its stage as the source",
            details={"rerun": _reference_rerun(ctx, study, source, frames)})])
    resolved = source.model_copy(update={
        "references": references, "trajectories": trajectories,
        "logs": logs if all(logs) else [], "cpmd_input": ran_on["cpmd_input"]})
    return resolved, {k: v for k, v in ran_on.items() if v}


def _sampled_frames(ctx: ToolContext, source: DatasetSource, structure: str,
                    trajectories: list[str]) -> list[int]:
    """The frames of a stage's trajectories, numbered over them in order, that the source
    samples: after its burn-in, at its stride, up to its end."""
    import MDAnalysis as mda

    ws = ctx.workspace
    total = sum(len(mda.Universe(str(ws.resolve(structure)), str(ws.resolve(t))).trajectory)
                for t in trajectories)
    return list(range(source.burn_in_frames, min(total, source.end_frame or total),
                      source.stride))


def _reference_rerun(ctx: ToolContext, study: Workspace, source: DatasetSource,
                     frames: list[int]) -> dict:
    """The single-point calculation that writes a stage's reference forces at ``frames``:
    the stage as its study's protocol states it, computed as a frame scan, priced on this
    machine (``core_h`` None where nothing prices it, and ``basis`` says why)."""
    from myrmidon.core.simulation import Scan, read_protocol
    from myrmidon.engines.registry import adapter_with
    from myrmidon.execution.pace import price_stage, read_paces, study_paces
    from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for

    rerun = {"stage": source.label(), "kind": "single_point_calculation", "frames": frames,
             "core_h": None, "walltime_min": None,
             "basis": "unpriced: the study's protocol states no such stage"}
    spec = read_protocol(study)
    stage = spec.stage(source.stage) if spec is not None else None
    if stage is None:
        return rerun
    point = stage.model_copy(update={
        "kind": "single_point_calculation", "ensemble": None, "temperature_k": None,
        "pressure_bar": None, "steps": None, "duration_ps": None,
        "scan": Scan(parameter="frames", values=frames)})
    owner = adapter_with("qm_method")
    price = price_stage(
        spec, point, templates=TemplateStore.default(),
        methods=methods_for(spec, MethodStore.default()), atoms=None,
        paces=[*study_paces(study)[0], *read_paces(ctx.config.studies_root)],
        compute=ctx.config.compute,
        qm=owner.qm_method.pricer(None if source.study else ctx, spec, None)
        if owner is not None and owner.qm_method is not None else None)
    return {**rerun, "core_h": price.core_h, "walltime_min": price.walltime_min,
            "basis": price.basis}


def resolved_dataset(ctx: ToolContext, request: DatasetRequest) -> DatasetRequest:
    """The request with every stage source read from its run, the system files it leaves
    unset taken from the first stage source's submission (its index from the protocol) and
    its targets from the protocol's calibration design. A stage source whose run was
    computed on another topology or QM selection than the dataset's is refused
    (``FM_SOURCE_SYSTEM_MISMATCH``): its atoms, or its QM atoms, are not the dataset's."""
    from myrmidon.core.lineage import system_file
    from myrmidon.core.simulation import read_protocol

    sources, ran_on, read = [], {}, []
    for source in request.sources:
        if source.stage and not source.references:
            source, files = stage_source(ctx, source)
            ran_on = ran_on or files
            read.append((source, files))
        sources.append(source)
    stage = next((s.stage for s in request.sources if s.stage and not s.study), None)
    spec = read_protocol(ctx.workspace)
    index = system_file(ctx.workspace, spec, "index", stage) if spec is not None else None
    design = spec.force_matching if spec is not None else None
    defaults = {"topology": ran_on.get("topology"), "coords": ran_on.get("structure"),
                "selection": ran_on.get("qm_selection"), "parameters": ran_on.get("mdp"),
                "index": index, "target": design.targets if design is not None else None}
    update = {k: v for k, v in defaults.items() if not getattr(request, k) and v}
    resolved = request.model_copy(update={"sources": sources, **update})
    ws = ctx.workspace
    mismatched = [
        f"{source.label()} ran on another {kind} ({files[kind]}) than {mine}"
        for source, files in read for kind, mine in (("topology", resolved.topology),
                                                     ("qm_selection", resolved.selection))
        if files.get(kind) and mine and ws.resolve(files[kind]).is_file()
        and ws.resolve(mine).is_file()
        and sha256_cached(ws.resolve(files[kind])) != sha256_cached(ws.resolve(mine))]
    if mismatched:
        raise Refused([Precondition(
            id="FM_SOURCE_SYSTEM_MISMATCH", message="; ".join(mismatched),
            suggestion="assemble the dataset on the topology and QM selection the "
            "references were computed with")])
    return resolved


class DatasetCall(DatasetRequest):
    """A dataset request as a call states it: the system files a stage source ran on may be
    left unset. Its parent-force-field rerun of every pooled frame, and the two reruns that
    hold each isolated molecule to the parent's forces, run in the session when they fit its
    envelope; a dataset too large for it is refused, never run on the login node."""

    #: the fields this call's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cpus_per_task", "walltime_min")
    SESSION_OK: ClassVar[bool] = True

    topology: str = ""
    coords: str = ""
    selection: str = ""
    index: str = ""
    preview: bool = Field(default=False, description=PREVIEW_HELP)
    cpus_per_task: int = Field(default=1, ge=1)
    walltime_min: int | None = Field(default=None, ge=1, description=(
        "minutes the dataset's reruns may take; unset, sized from its sources' frames"))

    def resources(self) -> Resources:
        return Resources(ntasks=1, cpus_per_task=self.cpus_per_task,
                         walltime_min=self.walltime_min or _rerun_minutes(0, 1))

    def sized(self, ctx: ToolContext) -> DatasetCall:
        """A walltime for a dataset that states none: one rerun of every frame its sources
        hold, two of the structure per fitted molecule."""
        import MDAnalysis as mda

        if self.walltime_min is not None:
            return self
        request = resolved_dataset(ctx, self)
        coords = ctx.workspace.resolve(request.coords)
        frames = sum(len(mda.Universe(str(coords), str(ctx.workspace.resolve(t))).trajectory)
                     for s in request.sources for t in s.trajectories)
        minutes = _rerun_minutes(frames, 1) + _rerun_minutes(1, 2 * max(1, len(self.target)))
        return self.model_copy(update={"walltime_min": minutes})


def dataset_findings(ctx: ToolContext, request: DatasetCall) -> list:
    """What stops a dataset before anything runs: its name taken, or reruns the session
    cannot hold."""
    from myrmidon.execution.backend import place

    if dataset_summary(ctx, request.name) is not None:
        return [Precondition(id="FM_DATASET_EXISTS", message=f"a dataset {request.name} is "
                             "already recorded", suggestion="name the new dataset otherwise")]
    placement = place(request.resources(), ctx.config.session)
    if not placement.in_session:
        return [Precondition(id="FM_DATASET_EXCEEDS_SESSION", message="the dataset's reruns "
                             f"do not fit the session: {placement.reason}",
                             suggestion="pool fewer frames (a stride or a burn-in)")]
    return []


@recorded("force_matching_dataset", requires=_requires, expensive=True, gate=submission_gate,
          contract=Contract(
              consumes={"topology": "topology", "coords": "structure",
                        "selection": "qm_selection", "index": "index", "parameters": "mdp"},
              reads=dict(READS), produces=(Produces("fm_dataset"), Produces("fm_trajectory"))))
def assemble_dataset(ctx: ToolContext, request: DatasetCall) -> Observation:
    """A reference dataset assembled by the engine that fits, in a directory of its own: its
    sources pooled, checked, split and the parent force field's errors on it measured."""
    precheck(ctx, dataset_findings(ctx, request))
    engine = force_matcher()
    if engine is None:
        return failed("FM_UNAVAILABLE", "no engine here fits force-field parameters")
    try:
        request = resolved_dataset(ctx, request)
    except StageRunError as exc:
        return failed("FM_SOURCE_UNREAD", str(exc), "name a coupled stage whose collected run "
                      "wrote reference forces, or the references and trajectories")
    unset = [k for k in ("topology", "coords", "selection", "index", "parameters")
             if not getattr(request, k)]
    if unset:
        return failed("FM_SYSTEM_UNSET", f"the dataset's {', '.join(unset)} are neither given "
                      "nor read from a stage source", "name them, or a stage source")
    from myrmidon.core.simulation import read_protocol

    ws = ctx.workspace
    spec = read_protocol(ws)
    return engine.assemble(ctx, DatasetRequest.model_validate(request.model_dump(
        include=set(DatasetRequest.model_fields))),
                           ws.run_dir(ws.stage(STAGE), request.name),
                           spec.force_matching if spec is not None else None)


def dataset_summary(ctx: ToolContext, name: str) -> DatasetSummary | None:
    """The dataset of this name, as its successful assembly recorded it."""
    return next((ev.result for ev in reversed(list(ctx.workspace.ledger.events()))
                 if ev.ok and isinstance(ev.result, DatasetSummary)
                 and ev.result.name == name), None)


def fit_summary(ctx: ToolContext, fit: str) -> FitSummary | None:
    """The revision of this id as its call kept it; None for one refused or failed, which no
    later revision starts from."""
    return next((ev.result for ev in ctx.workspace.ledger.events()
                 if ev.ok and isinstance(ev.result, FitSummary) and ev.result.fit == fit), None)


def next_fit_id(ctx: ToolContext, parent_fit: str) -> str:
    """A revision's id, never reused: ``fit_<n>.r0`` for a new chain from the parent
    topology, ``fit_<n>.r<k>`` for the next revision of the chain its parent is in. A
    revision is taken once recorded or once its directory exists (a fit still running as a
    job has recorded nothing yet)."""
    ws = ctx.workspace
    stage = next((ws.root / d for d in ws.stages() if d.endswith(f"_{STAGE}")), None)
    named = [ev.result.fit for ev in ws.ledger.events() if isinstance(ev.result, FitSummary)]
    named += [d.name.split("_", 1)[1] for d in (stage.iterdir() if stage else ()) if d.is_dir()]
    taken = [m.groups() for fit in named if (m := _FIT_ID.match(fit))]
    if not parent_fit:
        return f"fit_{1 + max((int(n) for n, _ in taken), default=0):03d}.r0"
    chain = _FIT_ID.match(parent_fit).group(1)
    return f"fit_{chain}.r{1 + max(int(r) for n, r in taken if n == chain)}"


def _rerun_minutes(frames: int, reruns: int) -> int:
    """The minutes ``reruns`` classical reruns of ``frames`` frames take on one core, at the
    method's rerun cost."""
    from myrmidon.knowledge.methods import MethodStore

    cost = MethodStore.builtin().get(METHOD).parameters["rerun_seconds"].value
    return math.ceil(reruns * (cost["per_call"] + frames * cost["per_frame"]) / 60)


class FitCall(FitRequest):
    """A fit as a call books it: in the session when its reruns fit the envelope, else a
    job under the approved mandate."""

    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cpus_per_task", "walltime_min")
    #: a fit whose reruns fit the session envelope runs there and books nothing
    SESSION_OK: ClassVar[bool] = True

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    cpus_per_task: int = Field(default=1, ge=1)
    walltime_min: int | None = Field(default=None, ge=1, description=(
        "minutes the fit may take; unset, sized from its reruns of the dataset's frames"))

    def reruns(self) -> int:
        if self.stage != "lj":
            return RERUNS[self.stage]
        from myrmidon.knowledge.methods import MethodStore

        return 1 + MethodStore.builtin().get(METHOD).parameters["lj_sigma_evaluations"].value

    def resources(self) -> Resources:
        return Resources(ntasks=1, cpus_per_task=self.cpus_per_task,
                         walltime_min=self.walltime_min or _rerun_minutes(0, self.reruns()))

    def sized(self, ctx: ToolContext) -> FitCall:
        """A walltime for a fit that states none: its reruns of every frame of its
        dataset."""
        if self.walltime_min is not None:
            return self
        data = dataset_summary(ctx, self.dataset)
        frames = data.frames if data is not None else 0
        return self.model_copy(update={"walltime_min": _rerun_minutes(frames, self.reruns())})


def fit_findings(ctx: ToolContext, request: FitRequest) -> list:
    """What stops a fit before it runs: no dataset of its name, a parent revision that is
    not recorded or not of the same dataset."""
    if dataset_summary(ctx, request.dataset) is None:
        return [Precondition(id="FM_DATASET_UNKNOWN", message=f"no dataset {request.dataset} "
                             "is recorded", suggestion="force_matching_dataset first")]
    parent = fit_summary(ctx, request.parent_fit) if request.parent_fit else None
    if request.parent_fit and (parent is None or parent.dataset != request.dataset):
        return [Precondition(id="FM_PARENT_UNKNOWN", message=f"no kept revision "
                             f"{request.parent_fit} of dataset {request.dataset} is recorded",
                             suggestion="name a revision a fit of this dataset wrote")]
    return []


@recorded("force_matching_fit", requires=_requires, expensive=True, gate=submission_gate,
          contract=Contract(reads=dict(READS), produces=(Produces("topology"),)))
def fit_revision(ctx: ToolContext, request: FitCall) -> Observation:
    """One candidate revision fitted by the engine that fits, in a directory of its own named
    by its id, against a recorded dataset and from a recorded parent revision or the
    dataset's topology."""
    precheck(ctx, fit_findings(ctx, request))
    from myrmidon.execution.backend import place
    from myrmidon.execution.jobs import submit_job

    data = dataset_summary(ctx, request.dataset)
    parent = fit_summary(ctx, request.parent_fit) if request.parent_fit else None
    fit_id = next_fit_id(ctx, request.parent_fit)
    ws = ctx.workspace
    directory = ws.run_dir(ws.stage(STAGE), fit_id)
    fit = FitRequest.model_validate(request.model_dump(include=set(FitRequest.model_fields)))
    placement = place(request.resources(), ctx.config.session)
    if placement.in_session:
        return force_matcher().fit(ctx, fit, data, parent, fit_id, directory)
    job = force_matcher().fit_job(ctx, fit, data, parent, fit_id, directory,
                                  request.resources())
    submitted = submit_job(ctx, job.spec, kind=job.kind, label=job.label, meta=job.meta)
    return Observation(ok=True, artifacts=job.artifacts, job_id=submitted.job_id,
                       summary=f"{job.summary}: submitted as {submitted.job_id} "
                       f"({placement.reason}); job_status collects it when it ends")


class EvaluationCall(BaseModel):
    """The candidate revision selected on the selection groups, frozen as a portable
    topology bundle and scored once beside the parent topology on its dataset's sealed final
    groups. Its two classical reruns of the final frames run in the session when they fit
    its envelope, else as a job under the approved mandate."""

    #: the fields this call's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cpus_per_task", "walltime_min")
    SESSION_OK: ClassVar[bool] = True

    dataset: str = Field(description="the dataset whose sealed final groups score the "
                         "candidate")
    selected_fit: str = Field(description="the revision selected on the selection groups "
                              "(fit_001.r1), frozen before the final groups are opened")
    prior_access: str = Field(default="", description="any access to the final groups' "
                              "reference files before this evaluation (who read them, and "
                              "how), declared on the evaluation's record")
    preview: bool = Field(default=False, description=PREVIEW_HELP)
    cpus_per_task: int = Field(default=1, ge=1)
    walltime_min: int | None = Field(default=None, ge=1, description=(
        "minutes the evaluation may take; unset, sized from its reruns of the final frames"))

    def resources(self) -> Resources:
        return Resources(ntasks=1, cpus_per_task=self.cpus_per_task,
                         walltime_min=self.walltime_min or _rerun_minutes(0, 2))

    def sized(self, ctx: ToolContext) -> EvaluationCall:
        """A walltime for an evaluation that states none: a rerun of every final frame
        under the parent topology and one under the candidate's."""
        if self.walltime_min is not None:
            return self
        data = dataset_summary(ctx, self.dataset)
        frames = data.final_frames if data is not None else 0
        return self.model_copy(update={"walltime_min": _rerun_minutes(frames, 2)})


def evaluation_findings(ctx: ToolContext, request: EvaluationCall) -> list:
    """What stops an evaluation before anything is frozen: no dataset of its name, one
    without sealed final groups, or a revision not kept on it or not at the bytes its fit
    wrote."""
    from myrmidon.core.lineage import fit_chain

    data = dataset_summary(ctx, request.dataset)
    if data is None:
        return [Precondition(id="FM_DATASET_UNKNOWN", message=f"no dataset {request.dataset} "
                             "is recorded", suggestion="force_matching_dataset first")]
    if not data.sealed:
        return [Precondition(id="FM_SPLIT_INCOMPLETE", message=f"dataset {data.name} holds no "
                             "sealed final groups: it was assembled without a grouped split",
                             suggestion="assemble a dataset under the protocol's "
                             "force_matching.split, its final groups sealed")]
    fit = fit_summary(ctx, request.selected_fit)
    chain = fit_chain(ctx.workspace, fit.topology) if fit is not None else []
    if fit is None or fit.dataset != data.name or not chain or chain[0].fit != fit.fit:
        return [Precondition(id="FM_FIT_UNKNOWN", message=f"no kept revision "
                             f"{request.selected_fit} of dataset {data.name} holds the "
                             "topology its fit wrote", suggestion="name a revision a fit of "
                             "this dataset kept, its topology as written")]
    return []


def recorded_evaluation(ctx: ToolContext, data: DatasetSummary, fit: str,
                        manifest: str) -> ProvenanceEvent | None:
    """The evaluation of this revision, its bundle at ``manifest`` (SHA-256), on this
    dataset's sealed final groups, as last recorded, scored or booked as a job not yet
    collected; None where none is or the last was refused. Final groups read from any
    reference file another candidate was frozen against (another dataset, revision or
    bundle, scored, booked or refused) are refused (``FM_FINAL_SPLIT_EXPOSED``): once
    opened, they hold out nothing."""
    final = set(data.final_sha256())
    frozen = [ev for ev in ctx.workspace.ledger.events()
              if isinstance(ev.result, FrozenEvaluationSummary)
              and final & set(ev.result.final_sha256)]
    other = sorted({ev.result.selected_fit for ev in frozen if (
        ev.result.dataset, ev.result.selected_fit, ev.result.bundle_manifest_sha256) != (
        data.name, fit, manifest)})
    if other:
        raise Refused([Precondition(
            id="FM_FINAL_SPLIT_EXPOSED", message=f"dataset {data.name}'s final groups were "
            f"opened for {', '.join(other)}: they hold nothing out from another candidate",
            suggestion="assemble a dataset whose final groups read references no "
            "candidate has seen",
            details={"frozen": other})])
    return frozen[-1] if frozen and frozen[-1].ok else None


def _verification(chain: list[FitSummary]) -> dict[str, str]:
    """Each revision of a chain -> how its own check left it (``FrozenEvaluationSummary``),
    by the force-matching method's bounds."""
    from myrmidon.engines.fitting import underidentified
    from myrmidon.knowledge.methods import MethodStore

    bound = {k: v.value for k, v in MethodStore.builtin().get(METHOD).parameters.items()}
    limit = bound["max_force_closure_error"]
    return {fit.fit: "failed" if fit.stage == "bonded" and (
        fit.force_closure_error is None or fit.force_closure_error > limit) else
        "underidentified" if underidentified(fit.identifiability,
                                             bound["lj_max_condition_number"]) else "verified"
        for fit in chain}


@recorded("force_matching_evaluate", requires=_requires, expensive=True, gate=submission_gate,
          contract=Contract(reads=dict(READS), produces=(Produces("topology"),)))
def evaluate_frozen(ctx: ToolContext, request: EvaluationCall) -> Observation:
    """The selected revision frozen and scored once on its dataset's sealed final groups:
    its topology staged and hashed as a portable bundle before the sealed frames are
    opened, the evaluation bound to the dataset, its final groups, the calibration design,
    the revision, the parent topology and the bundle. The same candidate again answers with
    its recorded evaluation; another is refused once the final groups are opened."""
    precheck(ctx, evaluation_findings(ctx, request))
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import fit_chain
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.backend import place
    from myrmidon.execution.jobs import submit_job

    ws = ctx.workspace
    engine = force_matcher()
    data = dataset_summary(ctx, request.dataset)
    fit = fit_summary(ctx, request.selected_fit)
    with tempfile.TemporaryDirectory() as held:
        staged = engine.freeze(ctx, ws.resolve(fit.topology), Path(held) / "bundle")
        files = {a.path: a.sha256 for a in staged}
        manifest = digest(files)
        recorded_as = recorded_evaluation(ctx, data, fit.fit, manifest)
        if recorded_as is not None:
            bundle = ws.resolve(recorded_as.result.bundle)
            return Observation(
                ok=True, result=recorded_as.result, summary=f"{fit.fit} was frozen and "
                + ("scored once" if recorded_as.result.final else "booked as a job")
                + f" on dataset {data.name}'s final groups; that evaluation stands"
                + ("" if recorded_as.result.final else ": job_status collects it"),
                artifacts=[a.model_copy(update={"path": ws.relpath(bundle / a.path)})
                           for a in staged])
        directory = ws.run_dir(ws.stage(STAGE), f"final_{fit.fit}")
        shutil.move(Path(held) / "bundle", directory / "bundle")
    bundle = directory / "bundle"
    artifacts = [a.model_copy(update={"path": ws.relpath(bundle / a.path)}) for a in staged]
    spec = read_protocol(ws)
    design = spec.force_matching if spec is not None else None
    chain = [f for f in fit_chain(ws, fit.topology) if isinstance(f, FitSummary)]
    frozen = FrozenEvaluationSummary(
        dataset=data.name, final_sha256=data.final_sha256(),
        design_digest=digest(design.model_dump(mode="json")) if design is not None else "",
        selected_fit=fit.fit, parent_topology_sha256=sha256_file(ws.resolve(data.topology)),
        topology=artifacts[0].path, bundle=ws.relpath(bundle), bundle_files=files,
        bundle_manifest_sha256=manifest, final_frames=data.final_frames,
        verification=_verification(chain),
        unassessed=[s for s in (design.stages if design is not None else ())
                    if s not in {f.stage for f in chain}],
        prior_access=request.prior_access)
    placement = place(request.resources(), ctx.config.session)
    if not placement.in_session:
        job = engine.evaluation_job(ctx, data, frozen, directory, request.resources())
        submitted = submit_job(ctx, job.spec, kind=job.kind, label=job.label, meta=job.meta)
        return Observation(ok=True, result=frozen, artifacts=[*artifacts, *job.artifacts],
                           job_id=submitted.job_id, summary=f"{job.summary}: submitted as "
                           f"{submitted.job_id} ({placement.reason}); job_status collects it "
                           "when it ends")
    try:
        obs = engine.evaluate(ctx, data, frozen, directory)
    except Refused as exc:  # No data lost: frozen, the final groups count as opened
        stop = exc.findings[0]
        return Observation(ok=False, result=frozen, artifacts=artifacts, findings=exc.findings,
                           error=ToolError(code=stop.id, message=stop.message,
                                           hint=stop.suggestion),
                           summary=f"{fit.fit} frozen; its evaluation refused: {stop.message}")
    obs.artifacts = [*artifacts, *obs.artifacts]
    return obs
