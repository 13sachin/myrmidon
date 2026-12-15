"""A workflow no framework module names: one supplied system minimised, then held at one
temperature from the minimised structure. A distribution registers it under the entry-point
group ``myrmidon.workflows`` as ``toy``; its starting spec ships beside it in ``specs/``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from myrmidon.core.simulation import SimulationSpec
from myrmidon.core.study_spec import CompiledSpec, StudySpec, Workflow
from myrmidon.core.validation import Precondition

MINIMISE, RELAX = "minimise", "relax"
#: the figure its report rests on, by the plot a figure's evidence states
TRACE = "relaxation_trace"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToyDesign(_Section):
    kind: Literal["toy"]


class Relaxation(_Section):
    """The workflow's own section of the spec: the steps of the run at
    ``system.conditions.temperature_k``, undecided until somebody states them."""

    steps: int | None = Field(ge=1)


class ToySpec(StudySpec):
    design: ToyDesign
    relaxation: Relaxation


def undecided(spec: ToySpec) -> list[str]:
    return ["relaxation.steps"] if spec.relaxation.steps is None else []


def problems(spec: ToySpec, ctx=None) -> list[str]:
    return [f"{name}: undecided" for name in undecided(spec)]


def build(ctx, spec: ToySpec, deposit, step) -> dict[str, dict[str, str]]:
    """Nothing to build: the study runs on the files its spec states."""
    return {}


def compile_spec(ctx, spec: ToySpec, systems: dict[str, dict[str, str]], archived: str
                 ) -> CompiledSpec:
    return CompiledSpec(
        protocol={
            "system_description": "one supplied system, minimised and relaxed",
            "system_files": [{"path": path, "kind": kind} for kind, path in systems[""].items()],
            "hamiltonian": {"mm": spec.system.model.force_field},
            "stages": [
                {"name": MINIMISE, "kind": "energy_minimization"},
                {"name": RELAX, "kind": "molecular_dynamics", "ensemble": "NVT",
                 "temperature_k": spec.system.conditions.temperature_k,
                 "steps": spec.relaxation.steps, "starts_from": MINIMISE}],
            "workflow": {"kind": "toy", "design": {"minimise": MINIMISE, "relax": RELAX}}},
        mandate={"question": spec.aim, "ceiling_core_h": spec.budget.ceiling_core_h,
                 "system_files": [archived]})


class Relaxed(_Section):
    """The design a toy study's protocol states: the stage that minimises the system and
    the one that relaxes it from there."""

    minimise: str
    relax: str


def approval(protocol: SimulationSpec) -> dict:
    design = protocol.workflow.design
    return {"sequence": [design.minimise, design.relax]}


def protocol_checks(ctx, protocol: SimulationSpec) -> tuple[list[Precondition], dict]:
    design = protocol.workflow.design
    parent = protocol.starts_from(design.relax)
    if parent is None or parent.name != design.minimise:
        return [Precondition(id="TOY_SEQUENCE", needs=["stages"],
                             message=f"{design.relax} must start from {design.minimise}")], {}
    return [], {"steps": protocol.stage(design.relax).steps}


def design_lines(protocol: SimulationSpec, pad: str) -> tuple[list[str], list[dict]]:
    design = protocol.workflow.design
    return [f"{pad}relaxation: {design.relax}, from the structure {design.minimise} leaves"], []


def claim_checks(protocol, at, claim, evidence, stages, view) -> list[Precondition]:
    if evidence and claim.evidence == evidence["stage"] == protocol.workflow.design.relax:
        return []
    return [Precondition(id="TOY_RELAXATION_REQUIRED", needs=["claims"],
                         message="Cite the recorded relaxation submission",
                         details={"claim": at, "reason": "missing_relaxation"})]


def claim_evidence(ws, protocol, view, digests, since, compact=False) -> dict:
    stage = protocol.workflow.design.relax
    event = next((e for e in reversed(view.calls) if e.ok and e.tool == "stage_run"
                  and e.mandate in digests and e.params.get("stage") == stage), None)
    if not event:
        return {}
    return {stage: {"record": {"stage": stage, "event": event.event_id},
                    "rows": ([f"- {stage} submitted in {event.event_id}"], []),
                    "result": {"kind": "submission", "event": event.event_id}}}


def report_rows(ws, spec: ToySpec, protocol: SimulationSpec, events, digests, since
                ) -> tuple[list[str], dict]:
    """Which of the design's stages a run was submitted of, as the ledger records it."""
    design = protocol.design_of("toy")
    ran = {event.params.get("stage") for event in events
           if event.tool == "stage_run" and event.ok}
    held = {stage: stage in ran for stage in (design.minimise, design.relax)}
    return ([f"- {stage}: {'a run was submitted' if run else 'no run'}"
             for stage, run in held.items()], {"submitted": held})


def figure_roles(spec: ToySpec | None, protocol) -> list[str]:
    return [TRACE]


WORKFLOW = Workflow(spec=ToySpec, undecided=undecided, problems=problems, build=build,
                    compile_spec=compile_spec, report_rows=report_rows,
                    figure_roles=figure_roles, design=TypeAdapter(Relaxed),
                    design_lines=design_lines, approval=approval, protocol_checks=protocol_checks,
                    claim_checks=claim_checks, claim_evidence=claim_evidence)
