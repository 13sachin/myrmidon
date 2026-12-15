"""Score the frozen candidate once on the sealed final groups."""

from myrmidon.core.artifacts import sha256_file
from myrmidon.core.fitting import FrozenEvaluationSummary, digest
from myrmidon.core.simulation import SimulationSpec
from myrmidon.core.study_spec import Advance
from myrmidon.core.tool import ToolContext
from myrmidon.execution.fitting import EvaluationCall, evaluate_frozen
from myrmidon.execution.jobs import (
    JobStatusRequest,
    collection_recorded,
    existing_jobstore,
    job_status_of,
)


def finish_study(ctx: ToolContext, spec: SimulationSpec) -> Advance | None:
    """Check the candidate and its bundle before opening or collecting the final groups."""
    design = spec.workflow.design
    ws = ctx.workspace
    events = [ev for ev in ws.ledger.events() if isinstance(ev.result, FrozenEvaluationSummary)]
    identities = {(ev.result.dataset, ev.result.selected_fit, ev.result.bundle_manifest_sha256)
                  for ev in events}
    if len(identities) != 1:
        return Advance("needs_researcher", blocker="the approved design needs one frozen candidate")
    event = events[-1]
    result = event.result
    if result.design_digest and result.design_digest != digest(design.model_dump(mode="json")):
        return Advance("needs_researcher", blocker="the frozen candidate belongs to another design")
    bundle = ws.resolve(result.bundle)
    if any(not (bundle / path).is_file() or sha256_file(bundle / path) != checksum
           for path, checksum in result.bundle_files.items()):
        return Advance("needs_researcher", blocker="the frozen bundle has changed")
    if result.final and event.ok:
        return None
    if result.final_sha256:
        store = existing_jobstore(ws)
        job = next((j for j in store.list() if j.meta.get("event_id") == event.event_id), None
                   ) if store else None
        if not job or not event.ok or collection_recorded(ws, job):
            return Advance("needs_researcher", blocker="the sealed evaluation has no scored result")
        observed = job_status_of(ctx, JobStatusRequest(job_id=job.job_id))
    else:
        observed = evaluate_frozen(ctx, EvaluationCall(dataset=result.dataset,
                                                       selected_fit=result.selected_fit))
    if not observed.ok:
        return Advance("needs_researcher", blocker=observed.summary)
    return None if getattr(observed.result, "final", None) else Advance("running")
