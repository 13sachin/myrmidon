"""Compile a calibration on a prepared parent system and a frozen revision of it."""

from __future__ import annotations

from typing import get_args

from pydantic import ValidationError

from myrmidon.core.fitting import FitStage, SplitRole
from myrmidon.core.lineage import fit_chain
from myrmidon.core.study_spec import CompiledSpec
from myrmidon.core.tool import ToolContext
from myrmidon.execution.accounting import cores_booked, estimate_core_h
from myrmidon.execution.fitting import (
    DatasetCall,
    EvaluationCall,
    FitCall,
    assemble_dataset,
    evaluate_frozen,
    fit_revision,
)
from myrmidon.execution.gate import booking_resources
from myrmidon.orchestration.mandate import question_problem
from myrmidon.orchestration.spec import resolved_criteria
from myrmidon.workflows.force_matching.spec import ForceMatchingSpec, criteria, undecided


def problems(spec: ForceMatchingSpec, ctx: ToolContext | None = None) -> list[str]:
    """Check what the sources, the paired arms and the criteria will read."""
    from myrmidon.orchestration.protocol import observable_problems

    design = spec.design
    out = [f"{field}: undecided" for field in undecided(spec)]
    if question_problem(spec.aim):
        out.append("aim: state the question the mandate will hold")
    if not spec.system.source.files:
        out.append("system.source.files: supply the prepared parent system")
    elif not spec.system.source.files.get("index"):
        out.append("system.source.files.index: supply the reference region's index")
    if not spec.system.model:
        out.append("system.model.force_field: name the parent force field")
    if not set(design.targets) <= set(design.qm_region):
        out.append("design.targets: each fitted molecule must belong to the QM region")
    if not design.sources or any(not s.study or not s.stage or s.references or s.qm_input
                                 for s in design.sources):
        out.append("design.sources: name collected stages of another study of this project")
    if design.split:
        groups = design.split.groups
        if {s.group for s in design.sources} != set(groups):
            out.append("design.sources: supply sources for exactly the declared groups")
        missing = set(get_args(SplitRole)) - {g.role for g in groups.values()}
        if missing and all(g.role for g in groups.values()):
            out.append("design.split.groups: no group for " + ", ".join(sorted(missing)))
    if ("lj" in design.stages) != bool(design.lj_atoms):
        out.append("design.lj_atoms: name fitted atom numbers only for a Lennard-Jones fit")
    if len(set(spec.sampling.starts)) != len(spec.sampling.starts):
        out.append("sampling.starts: name each reserved start once")
    if design.primary not in spec.measure:
        out.append("design.primary: name a measurement of the paired arms")
    for name, observable in spec.measure.items():
        out.extend(f"measure.{why}" for why in observable_problems(name, observable))
        if observable.over != "each_arm":
            out.append(f"measure.{name}.over: measure each_arm")
        if observable.reference_state:
            out.append(f"measure.{name}.reference_state: each arm uses its shared start")
        if any(f"{name}_{arm}_{start}" in spec.measure for start in spec.sampling.starts
               for arm in ("parent", "fitted")):
            out.append(f"measure.{name}: a paired measurement would replace another name")
    held, _, errors = resolved_criteria(spec, ctx.config.criteria_set if ctx else None)
    if held and not errors:
        try:
            bounds = criteria(held).non_regression
        except ValidationError as exc:
            for error in exc.errors():
                name = error["loc"][0] if error["loc"] else "non_regression"
                out.append(f"criteria.overrides.{name}: {error['msg']}")
        else:
            if not bounds:
                out.append("criteria.overrides.non_regression: the paired comparison needs "
                           "a bounded observable")
            for bound in bounds:
                if bound.observable not in spec.measure:
                    out.append(f"criteria.overrides.non_regression: no measurement of "
                               f"{bound.observable}")
    if spec.overrides:
        out.append("overrides: the paired stages take their settings from sampling")
    if spec.locks:
        out.append("locks: no stage lock binds this field")
    return out


def _fit(spec: ForceMatchingSpec, stage: FitStage, parent: str = "") -> FitCall:
    return FitCall(dataset=spec.design.dataset, stage=stage, parent_fit=parent,
                   lj_atoms=spec.design.lj_atoms if stage == "lj" else [])


def _protocol(spec: ForceMatchingSpec, files: dict[str, str], fitted: str = "", *,
              paired: bool = True) -> dict:
    """State both arms for pricing and the final protocol, only the parent before assembly."""
    design, sampling = spec.design, spec.sampling
    system = [{"kind": kind, "path": path} for kind, path in files.items()]
    if fitted:
        system.append({"kind": "topology", "path": fitted})
    conditions = spec.system.conditions
    md = {"kind": "molecular_dynamics", "ensemble": "NPT" if conditions.pressure_bar else "NVT",
          **conditions.model_dump(exclude_none=True)}
    stages = [{"name": f"reserve_{s}", **md, "steps": sampling.reserve_steps}
              for s in sampling.starts]
    observables = {}
    for start in sampling.starts:
        for arm in (("parent", "fitted") if paired else ("parent",)):
            stage = f"{arm}_{start}"
            stages.append({"name": stage, **md, "steps": sampling.arm_steps,
                           "starts_from": f"reserve_{start}",
                           **({"parallel_group": f"pair_{start}"} if paired else {}),
                           **({"parameters_from": fitted} if arm == "fitted" else {})})
            for name, observable in spec.measure.items():
                key = name if stage == f"parent_{sampling.starts[0]}" else f"{name}_{stage}"
                observables[key] = {**observable.model_dump(mode="json", exclude_unset=True),
                                    "over": stage}
    return {"system_files": system, "hamiltonian": {"mm": spec.system.model.force_field},
            "stages": stages, "observables": observables,
            "workflow": {"kind": design.kind, "design": design.model_dump(
                mode="json", exclude={"kind", "primary", "qm_region", "lj_atoms"})}}


def build(ctx: ToolContext, spec: ForceMatchingSpec, deposit: str | None, step):
    """Run the stated revisions in order through the recorded steps. Freeze the last one
    without scoring it. Only the resulting bundle can supply the fitted arm's topology."""
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    files = spec.system.source.files
    held = resolved_criteria(spec, ctx.config.criteria_set)[0]
    initial = ProtocolStatement(**_protocol(spec, files, paired=False), criteria=held)
    if step(write_study_protocol, initial, "design", reuse=False) is None:
        return None
    dataset = DatasetCall(name=spec.design.dataset, sources=spec.design.sources,
                          topology=files["topology"], coords=files["structure"],
                          index=files["index"], target=spec.design.targets)
    if step(assemble_dataset, dataset, "design.sources") is None:
        return None
    parent = ""
    for i, stage in enumerate(spec.design.stages):
        outputs = step(fit_revision, _fit(spec, stage, parent), f"design.stages.{i}")
        if outputs is None:
            return None
        topology = next(a.path for a in outputs if a.role == "topology")
        chain = fit_chain(ctx.workspace, topology)
        if not chain:
            return f"design.stages.{i}: the fitted topology differs from its recorded revision"
        parent = chain[0].fit
    freeze = EvaluationCall(dataset=dataset.name, selected_fit=parent, freeze_only=True)
    bundle = step(evaluate_frozen, freeze, "design.stages")
    if bundle is None:
        return None
    return {"fitted": {"topology": next(a.path for a in bundle if a.role == "topology")}}


def preview_spec(spec: ForceMatchingSpec) -> CompiledSpec:
    """Include the paired arms, leaving the frozen topology unbound."""
    if not spec.system.model:
        return CompiledSpec()
    return CompiledSpec(protocol=_protocol(spec, spec.system.source.files))


def compile_spec(ctx: ToolContext, spec: ForceMatchingSpec, systems: dict[str, dict[str, str]],
                 archived: str) -> CompiledSpec:
    """Price the paired runs through the protocol and the reruns by their recorded calls."""
    fitted = systems.get("fitted", {}).get("topology")
    if not fitted:
        return CompiledSpec(problems=["design.stages: no frozen topology for the fitted arm"])
    protocol = _protocol(spec, systems[""], fitted)
    protocol["workflow"]["design"]["estimates"] = {
        row["stage"]: row["core_h"] for row in prices(ctx, spec)}
    return CompiledSpec(protocol=protocol, mandate={
        "question": spec.aim, "system_files": [archived], **spec.budget.model_dump()})


def prices(ctx: ToolContext, spec: ForceMatchingSpec) -> list[dict]:
    """Estimate each fit and the frozen evaluation on the configured booking route."""
    calls = {stage: _fit(spec, stage) for stage in spec.design.stages}
    calls["evaluation"] = EvaluationCall(dataset=spec.design.dataset, selected_fit="")
    rows = []
    for name, call in calls.items():
        sized = call.sized(ctx)
        resources = booking_resources(ctx, sized.resources(), ctx.config.backend)
        rows.append(dict(stage=name, basis=sized.walltime_basis, partition=resources.partition,
                         cores=cores_booked(resources, ctx.config.compute),
                         walltime_min=resources.walltime_min,
                         core_h=estimate_core_h(resources, ctx.config.compute)))
    return rows
