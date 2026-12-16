"""Score the frozen candidate once on the sealed final groups."""

from myrmidon.core.artifacts import sha256_cached, sha256_file
from myrmidon.core.fitting import FrozenEvaluationSummary, digest
from myrmidon.core.lineage import fit_chain, fitted_parent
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


def derived_files(ws, approved: dict) -> tuple[str, set[str]] | None:
    """Trace the one frozen bundle to the topology its first revision read.
    The selected revision, approved design and every bundled file must still match."""
    frozen = {ev.result.bundle_manifest_sha256: ev.result for ev in ws.ledger.events()
              if ev.ok and isinstance(ev.result, FrozenEvaluationSummary)}
    if len(frozen) != 1:
        return None
    (candidate,) = frozen.values()
    bundle = ws.resolve(candidate.bundle)
    chain = fit_chain(ws, candidate.topology)
    if (not chain or chain[0].fit != candidate.selected_fit
            or candidate.design_digest != digest(approved)
            or not all((bundle / p).is_file() and sha256_cached(bundle / p) == sha
                       for p, sha in candidate.bundle_files.items())):
        return None
    return fitted_parent(ws, chain), set(candidate.bundle_files.values())


def finish_study(ctx: ToolContext, spec: SimulationSpec) -> Advance | None:
    """Check the candidate and its bundle before opening or collecting the final groups."""
    ws = ctx.workspace
    events = [ev for ev in ws.ledger.events() if isinstance(ev.result, FrozenEvaluationSummary)]
    identities = {(ev.result.dataset, ev.result.selected_fit, ev.result.bundle_manifest_sha256)
                  for ev in events}
    if len(identities) != 1:
        return Advance("needs_researcher", blocker="the approved design needs one frozen candidate")
    event = events[-1]
    result = event.result
    if result.design_digest and result.design_digest != digest(spec.guided_design()):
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
