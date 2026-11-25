import pytest

from myrmidon.analysis.comparison import compare_measured
from myrmidon.core.observable import MeasurementContext

EM = {"path": "05_em/em.gro", "role": "reference_structure", "sha256": "e" * 64,
      "size_bytes": 1}
PROD = {"path": "08_prod/prod.xtc", "role": "trajectory", "sha256": "p" * 64, "size_bytes": 1}


def _record(digest="rmsd", run="prod@ev-1", reference=EM, frame=None, context=True):
    """A ledger record of one RMSD measurement, with its resolved context or without."""
    held = MeasurementContext(run_id=run, manifest_digest="m", reference_artifact=reference,
                              reference_frame=frame, applied_transforms=["superposition"],
                              coverage={"observed_start_ps": 0.0, "observed_end_ps": 100.0,
                                        "frames": 11}).resolved()
    return {"observable_digest": digest, "frames": 11,
            "quantities": [{"name": "rmsd", "unit": "Å"}],
            **({"context": held.model_dump(mode="json")} if context else {})}


# (two records; whether their difference is offered, why not, what differs in definition,
# what differs in coverage): one question over two references is not one number; separate
# runs of a stage are replicas
COMPARED = [
    (_record(), _record(), True, "", [], []),
    (_record(), _record(reference=PROD, frame=0), False, "DIFFERENT_RESOLVED_REFERENCE",
     ["reference"], []),
    (_record(), _record(digest="mindist"), False, "DIFFERENT_OBSERVABLE", ["observable"], []),
    (_record(), _record(context=False), False, "CONTEXT_NOT_RECORDED",
     ["context", "reference", "applied_transforms"], ["run", "window_ps"]),
    (_record(), _record(run="prod@ev-2"), True, "", [], ["run"]),
]


@pytest.mark.parametrize(("first", "second", "eligible", "why", "definition", "coverage"),
                         COMPARED)
def test_comparison_classifies_reference_system_coverage_and_replica_boundaries(
        first, second, eligible, why, definition, coverage):
    found = compare_measured(first, second)
    assert (found.numeric_delta_eligible, found.reason_code,
            [d["what"] for d in found.definition_diffs],
            [d["what"] for d in found.coverage_diffs]) == (eligible, why, definition, coverage)


def test_two_runs_of_one_stage_are_replicas_kept_apart(ws_ctx):
    from tests.conftest import planted_segments

    import myrmidon.engines.registry  # noqa: F401 — the engines declare a run's roles
    from myrmidon.analysis.comparison import compare_runs

    runs = [planted_segments(ws_ctx, "md", [{"trajectory": (f"md/{n}/md.xtc", f"frames {n}")}])
            for n in range(2)]
    found = compare_runs(ws_ctx, [f"md@{r[0]}" for r in runs])
    assert (found.numeric_delta_eligible, [(d["what"], d.get("replicas"))
                                           for d in found.coverage_diffs]) == (
        True, [("run", True)])
