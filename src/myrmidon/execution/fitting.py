"""Force matching as recorded steps: a reference dataset assembled from coupled runs, and
candidate parameter revisions fitted against it, each call one ledger event in the study's
force-matching directory. Which program fits, and in what files, is the force matcher's
(``engines/fitting.py::ForceMatcher``); a stage named as a source is read from its collected
run by role, never by its files' names.
"""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.fitting import DatasetSummary
from myrmidon.core.observation import Observation, failed
from myrmidon.core.stage_run import ROLES, Segment, StageRun, StageRunError
from myrmidon.core.tool import ToolContext, recorded
from myrmidon.engines.fitting import DatasetRequest, DatasetSource
from myrmidon.engines.registry import force_matcher

#: the study stage directory datasets and fits are written in
STAGE = "force_matching"


def _requires() -> frozenset[str]:
    engine = force_matcher()
    return engine.requires if engine is not None else frozenset()


def _submitted(segment: Segment, kind: str) -> str | None:
    """The file of ``kind`` a segment's submission named as an input."""
    return next((a.path for a in segment.inputs if a.role.split(".")[-1] == kind), None)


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
    left unset."""

    topology: str = ""
    coords: str = ""
    selection: str = ""
    index: str = ""


@recorded("force_matching_dataset", requires=_requires, contract=Contract(
    consumes={"topology": "topology", "coords": "structure", "selection": "qm_selection",
              "index": "index", "parameters": "mdp"},
    produces=(Produces("fm_dataset"), Produces("fm_trajectory"))))
def assemble_dataset(ctx: ToolContext, request: DatasetCall) -> Observation:
    """A reference dataset assembled by the engine that fits, in a directory of its own: its
    sources pooled, checked, split and the parent force field's errors on it measured."""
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
    if dataset_summary(ctx, request.name) is not None:
        return failed("FM_DATASET_EXISTS", f"a dataset {request.name} is already recorded",
                      "name the new dataset otherwise")
    ws = ctx.workspace
    return engine.assemble(ctx, DatasetRequest.model_validate(request.model_dump()),
                           ws.run_dir(ws.stage(STAGE), request.name))


def dataset_summary(ctx: ToolContext, name: str) -> DatasetSummary | None:
    """The dataset of this name, as its successful assembly recorded it."""
    return next((ev.result for ev in reversed(list(ctx.workspace.ledger.events()))
                 if ev.ok and isinstance(ev.result, DatasetSummary)
                 and ev.result.name == name), None)
