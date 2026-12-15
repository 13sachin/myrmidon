"""The reference state, fitting stages and criteria of a force-field calibration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.fitting import DatasetSummary, FitStage
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import SimulationSpec
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition
from myrmidon.engines.fitting import GroupedSplit


class ForceEndpoint(BaseModel, extra="forbid"):
    """The primary force endpoint a calibration is read by, fixed before any candidate is
    fitted: the QM atoms it is taken over (the fitted molecules' heavy atoms, or every QM
    atom), the error measured (RMS(F_QM/MM - F_MM), or that over RMS(F_QM/MM)) in kJ mol^-1
    nm^-1, its frames weighted alike, and ``required_improvement``: the fractional reduction
    against the parent force field the researcher declares on the selection groups, as the
    proposal states it. A report shows the same number beside the reduction on the sealed
    final groups too, each row naming the groups it is computed on."""

    atoms: Literal["target_heavy", "all_qm"]
    metric: Literal["force_rmse", "relative_force_rmse"]
    unit: Literal["kJ/mol/nm"] = "kJ/mol/nm"
    weighting: Literal["uniform"] = "uniform"
    required_improvement: float = Field(gt=0, lt=1)


class NonRegressionBound(BaseModel, extra="forbid"):
    """The bound the researcher declares on how far a protocol observable moves between
    paired classical molecular dynamics of the parent and the candidate topology:
    ``max_change`` in ``unit``, as a loss (a decrease), a gain or either."""

    observable: str = Field(min_length=1)
    max_change: float = Field(ge=0)
    direction: Literal["loss", "gain", "either"] = "either"
    unit: str = ""


class ForceMatchingDesign(BaseModel, extra="forbid"):
    """The design a guided force-field calibration is held to, stated before any candidate
    is fitted: the fitted molecules (topology moleculetypes), their net charge in the parent
    topology and the spin multiplicity of the reference calculation, the chemistry the
    candidate claims to describe (one bonding and coordination topology), the primary force
    endpoint, the parameter stages a candidate may fit, in order, the protocol observables
    paired classical molecular dynamics must keep within bounds, and the grouped split of
    the references; without a split, a dataset holds out the trailing frames of each
    source."""

    targets: list[str] = Field(min_length=1)
    net_charge: int
    multiplicity: int = Field(default=1, ge=1)
    applicability: str = Field(min_length=1)
    endpoint: ForceEndpoint
    stages: list[FitStage] = Field(min_length=1)
    non_regression: list[NonRegressionBound] = Field(default_factory=list)
    split: GroupedSplit | None = None

    @model_validator(mode="after")
    def _once(self) -> ForceMatchingDesign:
        named = [b.observable for b in self.non_regression]
        if len(set(self.stages)) != len(self.stages) or len(set(named)) != len(named):
            raise ValueError("force_matching: each fit stage and each non-regression "
                             "observable is named once")
        return self


def approval(protocol: SimulationSpec) -> dict:
    """The complete calibration design the candidate is frozen against."""
    return {"force_matching": protocol.workflow.design.model_dump(mode="json")}


def protocol_checks(ctx: ToolContext, spec: SimulationSpec) -> tuple[list[Precondition], dict]:
    """Every bound names a measurement the protocol declares."""
    unknown = [b.observable for b in spec.workflow.design.non_regression
               if b.observable not in spec.observables]
    if not unknown:
        return [], {}
    return [Precondition(
        id="MANDATE_STAGE", needs=["observables"],
        message=f"non-regression observable(s) {', '.join(unknown)} are no observables "
        "of the protocol",
        suggestion="name a protocol observable for each non-regression bound")], {}


def design_lines(spec: SimulationSpec, pad: str) -> tuple[list[str], list[dict]]:
    """The targets, endpoint, bounds and reference split shown at approval."""
    fm = spec.workflow.design
    e = fm.endpoint
    lines = [
        f"{pad}calibration: {', '.join(fm.targets)} (net charge {fm.net_charge:+d}, "
        f"multiplicity {fm.multiplicity}), fitting {' then '.join(fm.stages)}; "
        f"applies to {fm.applicability}",
        f"{pad}  endpoint: {e.metric} over {e.atoms} ({e.unit}, {e.weighting} weights), "
        f"reduced by {e.required_improvement:.0%} against the parent on selection",
        *(f"{pad}  non-regression: {b.observable} moves at most {b.max_change:g}"
          + (f" {b.unit}" if b.unit else "") + f" ({b.direction})"
          for b in fm.non_regression)]
    if fm.split is not None:
        lines.append(f"{pad}  split: " + "; ".join(
            f"{name} {g.role}" + (f" (conformer {g.conformer})" if g.conformer else "")
            for name, g in fm.split.groups.items()))
    return lines, []


def design_frozen(existing: SimulationSpec | dict, spec: SimulationSpec, ran: set[str],
                  events: tuple[ProvenanceEvent, ...]) -> tuple[list[Precondition], None]:
    """The design stands once a reference dataset has been assembled under it."""
    if isinstance(existing, dict):
        return [], None
    old = existing.workflow.design
    new = spec.design_of(existing.workflow.kind)
    if old == new or not any(ev.ok and isinstance(ev.result, DatasetSummary) for ev in events):
        return [], None
    changed = [k for k in type(old).model_fields
               if new is None or getattr(new, k) != getattr(old, k)]
    return [Precondition(
        id="FORCE_MATCHING_DESIGN_FROZEN", needs=["workflow"],
        message=f"a reference dataset was assembled under the calibration design, and this "
        f"write changes its {', '.join(changed)}: what a calibration is judged by is stated "
        "before its data are seen",
        suggestion="protocol_write with workflow.design as the study holds it (leave it out "
        "to keep it); another endpoint is a calibration of its own in a new study",
        details={"reason": "design_changed", "fields": changed})], None
