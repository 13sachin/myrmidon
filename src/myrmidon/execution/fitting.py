"""Force matching as recorded steps: a reference dataset assembled from coupled runs, and
candidate parameter revisions fitted against it, each call one ledger event in the study's
force-matching directory. Which program fits, and in what files, is the force matcher's
(``engines/fitting.py::ForceMatcher``); a stage named as a source is read from its collected
run by role, never by its files' names.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import ClassVar

from pydantic import Field

from myrmidon.core.contracts import Contract, Produces, canonical
from myrmidon.core.fitting import DatasetSummary, FitSummary
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import ROLES, Segment, StageRun, StageRunError
from myrmidon.core.tool import PREVIEW_HELP, ToolContext, precheck, recorded
from myrmidon.core.validation import Precondition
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


def stage_source(ctx: ToolContext, source: DatasetSource) -> tuple[DatasetSource, dict]:
    """(the source as its stage's collected runs state it, the files its first submission ran
    on by kind): each reference a run wrote paired with the trajectory and the log written in
    the same run directory, the pieces in path order (runs, segments, frames). Every
    collected run counts: a scan's probe and its batch are two runs of one stage."""
    runs = StageRun.all(ctx.workspace, source.stage)
    if not runs:
        raise StageRunError(f"stage {source.stage} has no collected run")
    references, trajectories, logs = [], [], []
    for segment in (s for run in runs for s in run.segments):
        written = {role: _written(segment, role) for role in ("force_reference", "forces", "log")}
        for reference in written["force_reference"]:
            beside = [{p for p in written[role] if Path(p).parent == Path(reference).parent}
                      for role in ("forces", "log")]
            if len(beside[0]) != 1:
                raise StageRunError(f"{reference} has no one trajectory beside it")
            references.append(reference)
            trajectories.append(beside[0].pop())
            logs.append(beside[1].pop() if len(beside[1]) == 1 else "")
    if not references:
        raise StageRunError(f"stage {source.stage}'s run wrote no reference forces")
    first = runs[0].segments[0]
    ran_on = {kind: _submitted(first, kind) for kind in
              ("topology", "structure", "qm_selection", "mdp", "cpmd_input")}
    resolved = source.model_copy(update={
        "stage": "", "references": references, "trajectories": trajectories,
        "logs": logs if all(logs) else [], "cpmd_input": ran_on["cpmd_input"] or ""})
    return resolved, ran_on


def resolved_dataset(ctx: ToolContext, request: DatasetRequest) -> DatasetRequest:
    """The request with every stage source read from its run, and the system files it leaves
    unset taken from the first stage source's submission (its index from the protocol)."""
    from myrmidon.core.lineage import system_file
    from myrmidon.core.simulation import read_protocol

    sources, ran_on = [], {}
    for source in request.sources:
        if source.stage:
            source, files = stage_source(ctx, source)
            ran_on = ran_on or {**files, "stage": source.stage}
        sources.append(source)
    stage = next((s.stage for s in request.sources if s.stage), None)
    spec = read_protocol(ctx.workspace)
    index = system_file(ctx.workspace, spec, "index", stage) if spec is not None else None
    defaults = {"topology": ran_on.get("topology"), "coords": ran_on.get("structure"),
                "selection": ran_on.get("qm_selection"), "parameters": ran_on.get("mdp"),
                "index": index}
    update = {k: v for k, v in defaults.items() if not getattr(request, k) and v}
    return request.model_copy(update={"sources": sources, **update})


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
    ws = ctx.workspace
    return engine.assemble(ctx, DatasetRequest.model_validate(request.model_dump(
        include=set(DatasetRequest.model_fields))),
                           ws.run_dir(ws.stage(STAGE), request.name))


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
