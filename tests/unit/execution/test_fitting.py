"""Force-matching revisions as recorded steps (execution/fitting.py): their ids and what a fit
books."""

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
