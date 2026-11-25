"""Whether two measurements, or two runs, may be set side by side, and what differs between
them: in what was measured (the question, the reference the frames were superposed to, the
transformations, the units), in the system and protocol it was measured on, and in what the
values cover (the window, the frames, the run). A numeric difference is offered only where
the definitions agree; separate runs of one stage are replicas, each kept with its own
series, never joined. It compares the records the ledger holds; it measures nothing.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from myrmidon.analysis.system_view import run_input_record, system_view
from myrmidon.core.observable import Measurement, MeasurementContext
from myrmidon.core.stage_run import StageRun

#: why a difference of two numbers is not offered: one question, two references
DIFFERENT_RESOLVED_REFERENCE = "DIFFERENT_RESOLVED_REFERENCE"
#: why: they measure different questions
DIFFERENT_OBSERVABLE = "DIFFERENT_OBSERVABLE"
#: why: one question and reference, taken differently (transformations, units)
DIFFERENT_DEFINITION = "DIFFERENT_DEFINITION"
#: why: a record says nothing of how it was taken
CONTEXT_NOT_RECORDED = "CONTEXT_NOT_RECORDED"
#: why two runs are not set side by side as one quantity: their systems or protocols differ
DIFFERENT_SYSTEM_OR_PROTOCOL = "DIFFERENT_SYSTEM_OR_PROTOCOL"


class Comparison(BaseModel):
    """What differs between two records, by kind, each ``{"what", "first", "second"}``, and
    whether a difference of their numbers means anything (``reason_code`` when not)."""

    definition_diffs: list[dict] = Field(default_factory=list)
    system_protocol_diffs: list[dict] = Field(default_factory=list)
    coverage_diffs: list[dict] = Field(default_factory=list)
    numeric_delta_eligible: bool = True
    reason_code: str = ""


def _diff(out: list[dict], what: str, first, second) -> None:
    if first != second:
        out.append({"what": what, "first": first, "second": second})


def compare_measurements(first: Measurement, second: Measurement) -> Comparison:
    """Two measurements, as their ledger records compare (:func:`compare_measured`)."""
    return compare_measured(first.measured(), second.measured())


def compare_measured(first: dict, second: dict) -> Comparison:
    """Two measurements as the ledger records them (``ProvenanceEvent.measured``)."""
    out = Comparison()
    a, b = MeasurementContext.of_measured(first), MeasurementContext.of_measured(second)
    same_question = first.get("observable_digest") == second.get("observable_digest")
    _diff(out.definition_diffs, "observable", first.get("observable_digest"),
          second.get("observable_digest"))
    if "legacy_unverified" in (a.provenance, b.provenance):  # how it was taken is unknown
        out.definition_diffs.append({"what": "context", "first": a.provenance,
                                     "second": b.provenance})
    references = [(c.reference_artifact.sha256 if c.reference_artifact else None,
                   c.reference_frame) for c in (a, b)]
    _diff(out.definition_diffs, "reference", *[
        {"sha256": sha, "frame": frame} for sha, frame in references])
    _diff(out.definition_diffs, "applied_transforms", a.applied_transforms,
          b.applied_transforms)
    units = [{q.get("name", ""): q.get("unit", "") for q in m.get("quantities", [])}
             for m in (first, second)]
    _diff(out.definition_diffs, "units", *units)
    _diff(out.system_protocol_diffs, "manifest", a.manifest_digest, b.manifest_digest)
    if a.run_id != b.run_id:
        out.coverage_diffs.append({"what": "run", "first": a.run_id, "second": b.run_id,
                                   "replicas": a.run_id.split("@")[0] == b.run_id.split("@")[0]
                                   and bool(a.run_id)})
    window = [[c.coverage.observed_start_ps, c.coverage.observed_end_ps]
              if c.coverage else None for c in (a, b)]
    _diff(out.coverage_diffs, "window_ps", *window)
    _diff(out.coverage_diffs, "frames", first.get("frames"), second.get("frames"))
    held = {d["what"] for d in out.definition_diffs}
    if held:
        out.numeric_delta_eligible = False
        out.reason_code = (DIFFERENT_OBSERVABLE if not same_question
                           else CONTEXT_NOT_RECORDED if "context" in held
                           else DIFFERENT_RESOLVED_REFERENCE if "reference" in held
                           else DIFFERENT_DEFINITION)
    return out


def compare_runs(ctx, run_ids: list[str]) -> Comparison:
    """Runs (``<stage>@<event>``), each against the first: the states, force field, manifest
    and settings of their systems and protocols, and what each covers. Runs of one stage
    are replicas; their series stay their own."""
    ws = ctx.workspace
    runs = [StageRun.resolve(ws, run=r) for r in run_ids]
    views = [system_view(ws, r) for r in runs]
    out = Comparison()
    first, first_view = runs[0], views[0]
    for run, view in zip(runs[1:], views[1:], strict=True):
        _diff(out.system_protocol_diffs, "states",
              [(s["choice_id"], s["chosen"]) for s in first_view.intended_states],
              [(s["choice_id"], s["chosen"]) for s in view.intended_states])
        _diff(out.system_protocol_diffs, "forcefield", first_view.simulated.get("forcefield"),
              view.simulated.get("forcefield"))
        _diff(out.system_protocol_diffs, "manifest", first_view.manifest_digest,
              view.manifest_digest)
        for key in sorted({*first_view.settings, *view.settings}):
            _diff(out.system_protocol_diffs, f"setting {key}",
                  first_view.settings.get(key, {}).get("rendered"),
                  view.settings.get(key, {}).get("rendered"))
        asked = [run_input_record(ws, r.segments[0].file("run_input")).get("run_input", {})
                 for r in (first, run)]
        _diff(out.coverage_diffs, "nsteps", *[a.get("nsteps") for a in asked])
        _diff(out.coverage_diffs, "segments", len(first.segments), len(run.segments))
        out.coverage_diffs.append({"what": "run", "first": first.run_id,
                                   "second": run.run_id,
                                   "replicas": first.stage == run.stage})
    if out.system_protocol_diffs:
        out.numeric_delta_eligible = False
        out.reason_code = DIFFERENT_SYSTEM_OR_PROTOCOL
    return out
