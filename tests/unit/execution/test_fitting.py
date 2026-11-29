"""Force-matching revisions as recorded steps (execution/fitting.py): their ids and what a fit
books."""

from pathlib import Path

import pytest


def _recorded(ws, *fits, frames=0):
    from myrmidon.core.fitting import DatasetSummary, FitSummary
    from myrmidon.core.provenance import ProvenanceEvent

    data = DatasetSummary(name="d", reference="r", trajectory="t", topology="p", coords="c",
                          selection="s", index="i", parameters="m", frames=frames,
                          training_frames=list(range(frames)), held_out_frames=[])
    ws.ledger.append(ProvenanceEvent(tool="force_matching_dataset", result=data))
    for fit in fits:
        ws.ledger.append(ProvenanceEvent(tool="force_matching_fit", result=FitSummary(
            fit=fit, dataset="d", stage="charges", topology=f"{fit}.top")))


# (the revisions recorded, the parent named) -> the next revision's id
@pytest.mark.parametrize("fits,parent,expected", [
    ((), "", "fit_001.r0"),
    (("fit_001.r0",), "", "fit_002.r0"),
    (("fit_001.r0",), "fit_001.r0", "fit_001.r1"),
    (("fit_001.r0", "fit_001.r1", "fit_002.r0"), "fit_001.r0", "fit_001.r2"),
])
def test_a_revision_id_is_never_reused(ws_ctx, fits, parent, expected):
    from myrmidon.execution.fitting import next_fit_id

    _recorded(ws_ctx.workspace, *fits)
    assert next_fit_id(ws_ctx, parent) == expected


# (the dataset's frames, the stage) -> the minutes its reruns are booked for
@pytest.mark.parametrize("frames,stage,minutes", [(3, "charges", 1), (3, "bonded", 1),
                                                   (4000, "charges", 4), (4000, "bonded", 11)])
def test_a_fit_is_booked_for_its_reruns_of_the_datasets_frames(ws_ctx, frames, stage, minutes):
    from myrmidon.execution.fitting import FitCall

    _recorded(ws_ctx.workspace, frames=frames)
    sized = FitCall(dataset="d", stage=stage).sized(ws_ctx)
    assert sized.resources().walltime_min == minutes


def test_a_fit_above_the_session_envelope_is_a_job_its_collector_reads(ws_ctx):
    """A fit whose reruns exceed the session is booked as a job; when it ends, the
    observation the job wrote is what its collection records."""
    from myrmidon.core.fitting import FitSummary
    from myrmidon.core.observation import Observation
    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import SimulatedBackend

    fit = FitSummary(fit="fit_001.r0", dataset="d", stage="bonded", topology="t.top")

    def wrote_its_record(spec, outcome) -> int:  # what the fit job leaves when it ends
        (Path(spec.cwd) / "fit.json").write_text(
            Observation(ok=True, summary="fitted", result=fit).model_dump_json())
        return 0

    ws_ctx.backend = SimulatedBackend(writers=[wrote_its_record])
    _recorded(ws_ctx.workspace, frames=3)
    obs = REGISTRY.call("force_matching_fit", ws_ctx, {"dataset": "d", "stage": "bonded",
                                                       "walltime_min": 600})
    assert obs.ok and obs.job_id, obs.summary
    record = open_jobstore(ws_ctx.workspace).get(obs.job_id)
    assert (record.meta.get("kind"), record.spec.argv[1:3]) == (
        "force_matching_fit", ["-m", "myrmidon.engines.mimic.force_matching"])
    collected = REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id, "wait_seconds": 5})
    assert collected.result == fit, collected.summary
