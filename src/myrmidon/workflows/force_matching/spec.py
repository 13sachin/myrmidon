"""The reference state, fitting stages and criteria of a force-field calibration."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, model_validator

from myrmidon.core.fitting import (
    DatasetSummary,
    FitStage,
    FitSummary,
    FrozenEvaluationSummary,
    SplitRole,
    digest,
)
from myrmidon.core.observable import Observable
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.simulation import CriteriaSet, SimulationSpec
from myrmidon.core.study_spec import BranchName, Design, StudySpec
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Precondition
from myrmidon.engines.fitting import (
    DatasetInputs,
    DatasetSource,
    FitInputs,
    GroupedSplit,
    ReferenceState,
    SplitGroup,
)
from myrmidon.execution.fitting import EvaluationCall


class ForceEndpoint(BaseModel, extra="forbid"):
    """RMS(F_QM/MM - F_MM) over the named atoms, optionally divided by RMS(F_QM/MM)."""

    atoms: Literal["target_heavy", "all_qm"]
    metric: Literal["force_rmse", "relative_force_rmse"]
    unit: Literal["kJ/mol/nm"] = "kJ/mol/nm"
    weighting: Literal["uniform"] = "uniform"


class NonRegressionBound(BaseModel, extra="forbid"):
    """The largest mean paired change, as a loss (a decrease), a gain or either."""

    observable: str = Field(min_length=1)
    max_change: float = Field(ge=0)
    direction: Literal["loss", "gain", "either"] = "either"
    unit: str = ""


class CalibrationCriteria(BaseModel, extra="forbid", allow_inf_nan=False):
    """The values a resolved criteria set supplies to this design."""

    required_improvement: float = Field(gt=0, lt=1)
    non_regression: list[NonRegressionBound]
    held_out_fraction: float = Field(gt=0, lt=1)
    lj_contact_shell_nm: float = Field(gt=0)

    @model_validator(mode="after")
    def _once(self) -> CalibrationCriteria:
        named = [b.observable for b in self.non_regression]
        if len(set(named)) != len(named):
            raise ValueError("name each non-regression observable once")
        return self


class _Calibration(BaseModel, extra="forbid"):
    """The molecules, reference state, scope, force endpoint and ordered fit stages.
    Without a grouped split the trailing frames of each source are held out."""

    targets: list[str] = Field(min_length=1)
    net_charge: int
    multiplicity: int = Field(default=1, ge=1)
    applicability: str = Field(min_length=1)
    endpoint: ForceEndpoint
    stages: list[FitStage] = Field(min_length=1)
    sources: list[DatasetSource] = Field(default_factory=list, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def _once(self) -> _Calibration:
        if len(set(self.stages)) != len(self.stages):
            raise ValueError("name each fit stage once")
        return self


class ForceMatchingDesign(_Calibration):
    split: GroupedSplit | None = None
    estimates: dict[str, float] = Field(default_factory=dict, exclude_if=lambda v: not v)


class _Group(SplitGroup):
    role: SplitRole | None = None


class _Split(GroupedSplit):
    groups: dict[str, _Group]


class _Design(_Calibration, Design):
    kind: Literal["force_matching"]
    qm_region: list[str] = Field(min_length=1)
    endpoint: ForceEndpoint | None = None
    split: _Split | None = None
    lj_atoms: list[PositiveInt] = Field(default_factory=list)

    @property
    def dataset(self) -> str:
        """A changed state or split cannot reuse an assembly under earlier choices.
        These inputs reach the recorded step through the protocol, outside its call."""
        inputs = self.model_dump(mode="json", include={"net_charge", "multiplicity", "split"})
        return f"reference_{digest(inputs)[:12]}"


class _Sampling(BaseModel, extra="forbid"):
    starts: list[BranchName] = Field(min_length=1)
    reserve_steps: PositiveInt
    arm_steps: PositiveInt


class ForceMatchingSpec(StudySpec):
    """A prepared system, coupled stage sources and one chain of revisions to freeze."""

    design: _Design
    sampling: _Sampling
    measure: dict[str, Observable]


def undecided(spec: ForceMatchingSpec) -> list[str]:
    """Choices still needed for a sealed comparison and paired validation."""
    design = spec.design
    out = ["design.endpoint"] if design.endpoint is None else []
    if not design.split:
        out.append("design.split")
    else:
        out.extend(f"design.split.groups.{name}.role"
                   for name, group in design.split.groups.items() if not group.role)
    stated = spec.criteria.overrides if spec.criteria else {}
    out.extend(f"criteria.overrides.{name}" for name in ("required_improvement", "non_regression")
               if stated.get(name) is None)
    return out


def criteria(held: CriteriaSet) -> CalibrationCriteria:
    """Read the values frozen in the protocol, independent of installed defaults."""
    return CalibrationCriteria.model_validate({k: c.value for k, c in held.criteria.items()})


def step_inputs(spec: SimulationSpec, request: BaseModel) -> dict:
    """Resolve the reference partition, fit radius and frozen identity before execution."""
    design = spec.workflow.design
    if isinstance(request, DatasetInputs):
        state = ReferenceState(net_charge=design.net_charge, multiplicity=design.multiplicity)
        inputs = {"state": state, "split": design.split, "target": request.target or design.targets}
        if request.target and request.target != design.targets:
            inputs["charge_targets"] = design.targets
        if not design.split:
            inputs["held_out_fraction"] = criteria(spec.criteria).held_out_fraction
        return inputs
    if isinstance(request, FitInputs) and request.stage == "lj":
        return {"contact_shell_nm": criteria(spec.criteria).lj_contact_shell_nm}
    if isinstance(request, EvaluationCall):
        return {"stages": design.stages, "design_digest": digest(spec.guided_design())}
    return {}


def design_problems(design: ForceMatchingDesign, spec: SimulationSpec) -> list[str]:
    """The protocol carries the complete resolved set under its own digest."""
    if spec.criteria is None:
        return ["a calibration needs its resolved criteria set"]
    if spec.criteria.digest != spec.criteria.computed_digest():
        return ["the criteria differ from their recorded digest"]
    criteria(spec.criteria)
    return []


def approval(protocol: SimulationSpec) -> dict:
    """Bind the candidate to both the design and the resolved criteria."""
    # Machine-dependent estimates are added after freezing.
    workflow = protocol.workflow.model_dump(mode="json", exclude={"design": {"estimates"}})
    return {"workflow": workflow,
            "criteria_digest": protocol.criteria.computed_digest()}


def design_frozen(existing: SimulationSpec | dict, spec: SimulationSpec, ran: set[str],
                  events: tuple[ProvenanceEvent, ...]) -> tuple[list[Precondition], None]:
    """Hold the design and criteria used by recorded results, excluding cost estimates."""
    if isinstance(existing, dict) or existing.guided_design() == spec.guided_design():
        return [], None
    results = (DatasetSummary, FitSummary, FrozenEvaluationSummary)
    if not any(ev.ok and isinstance(ev.result, results) for ev in events):
        return [], None
    return [Precondition(
        id="FORCE_MATCHING_DESIGN_FROZEN", needs=["workflow", "criteria"],
        message="this study already holds results under its calibration design and criteria",
        suggestion="omit workflow and criteria to keep them, or use a new study for a different "
        "design or criteria")], None


def protocol_checks(ctx: ToolContext, spec: SimulationSpec) -> tuple[list[Precondition], dict]:
    """Every bound names a measurement the protocol declares."""
    bounds = criteria(spec.criteria).non_regression
    unknown = [b.observable for b in bounds if b.observable not in spec.observables]
    if not unknown:
        return [], {}
    return [Precondition(
        id="MANDATE_STAGE", needs=["observables"],
        message=f"non-regression observable(s) {', '.join(unknown)} are no observables "
        "of the protocol",
        suggestion="name a protocol observable for each non-regression bound")], {}


def design_lines(spec: SimulationSpec, pad: str) -> tuple[list[str], list[dict]]:
    """The targets, endpoint, bounds and reference split shown at approval."""
    from myrmidon.orchestration.report import criteria_lines

    fm = spec.workflow.design
    e = fm.endpoint
    units = f"{e.unit}, " if e.metric == "force_rmse" else ""
    lines = [
        f"{pad}calibration: {', '.join(fm.targets)} (net charge {fm.net_charge:+d}, "
        f"multiplicity {fm.multiplicity}), fitting {' then '.join(fm.stages)}; "
        f"applies to {fm.applicability}",
        f"{pad}  endpoint: {e.metric} over {e.atoms} ({units}{e.weighting} weights)"]
    lines.extend(f"{pad}  {source.group}: {source.label()}" for source in fm.sources)
    lines.extend(f"{pad}  {step} estimate if booked: {price:g} core-h"
                 for step, price in fm.estimates.items())
    if fm.split is not None:
        lines.append(f"{pad}  split: " + "; ".join(
            f"{name} {g.role}" + (f" (conformer {g.conformer})" if g.conformer else "")
            for name, g in fm.split.groups.items()))
    lines.extend(f"{pad}  {line}" for line in criteria_lines(spec.criteria) if line)
    return lines, []
