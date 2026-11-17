"""A mandate stage as one step: what its run reads, compiled in one call; and its run, submitted
in one call, whichever engine and job shape the stage comes to."""

from __future__ import annotations

import time
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract, includes_of
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.lineage import latest_outputs, stage_files, stage_parameters
from myrmidon.core.mandate import compute_digest, read_mandate
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import PREVIEW_HELP, REGISTRY, ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.facts import system_facts, system_requirements
from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.registry import (
    Layout,
    adapter,
    adapter_with,
    adapters,
    rendered_files,
    run_kinds,
)
from myrmidon.execution.backend import Resources
from myrmidon.execution.jobs import submit_job
from myrmidon.knowledge.methods import TemplateStore, running_adapter, templates_for
from myrmidon.tools.inputsets import system_file
from myrmidon.tools.qm_region import region_selections

adapters()  # each engine registers what collects its jobs


class StagePrepareParams(BaseModel):
    stage: str = Field(description="a stage the study's mandate names (method.stages)")
    structure: str | None = Field(
        default=None, description="what the stage starts from; default: the structure the run "
        "it starts from left, or for a coupled stage and the first stage the system's")
    topology: str | None = Field(default=None, description="default: the one the stage's "
                                 "parameters_from names, else the system's; another, to run "
                                 "this one render on it")
    index: str | None = Field(default=None, description="default: the system's")
    restraint_reference: str | None = Field(
        default=None, description="coordinates position restraints hold atoms at; default: the "
        "structure the stage starts from")
    overrides: dict = Field(default_factory=dict, description="engine keys to set yourself, "
                            "each recorded as origin 'user' and said; every other value is "
                            "the mandate's, the method's or the system's")
    max_warn: int = Field(default=0, description="warnings the compile of the run input may "
                          "suppress: each is a physics decision")


def _starting_structure(ctx: ToolContext, mandate, stage) -> tuple[str | None, str]:
    """(the structure a stage's run input is compiled against, why when there is none yet): the
    one the run it starts from left; the first stage's, the system's. A stage extending itself
    starts from what the stage before it left. A coupled stage continuing a coupled one takes its
    coordinates from the restart, so it compiles against what the first of them did: the last
    classical structure before the chain. A parameter fit moves no atom: a stage after one starts
    on the structure the fit reads."""
    seen: set[str] = {stage.name}
    names = [s.name for s in mandate.method.stages]
    begins = mandate.method.starts_from(stage)
    if begins is not None and begins.name == stage.name:
        at = names.index(stage.name)
        begins = mandate.method.stages[at - 1] if at else None
    if begins is not None and begins.kind == "parameter_fit":
        reads = mandate.method.starts_from(begins) or begins  # as the fit's run reads it
        return system_file(ctx, mandate, "structure", reads.name), ""
    while stage.regime != "mm" and begins is not None and begins.regime != "mm":
        if begins.name in seen:
            begins = None
            break
        seen.add(begins.name)
        begins = mandate.method.starts_from(begins)
    if begins is None:
        return system_file(ctx, mandate, "structure"), ""
    try:
        left = StageRun.of(ctx.workspace, begins.name).file("structure")
    except StageRunError:
        left = None
    return (left.path, "") if left else (None, f"{begins.name}'s run has not been collected, "
                                         "and this stage starts from the structure it leaves")


def _prepare_findings(ctx: ToolContext, mandate, stage, structure: str | None) -> list[Finding]:
    """What each engine says stops the stage's render on these coordinates."""
    return [f for a in adapters() if a.prepare_findings
            for f in a.prepare_findings(ctx, mandate, stage, structure)]


def _partition(ctx: ToolContext, mandate, stage, structure: str | None,
               topology: str | None) -> tuple[Observation | None, list[ArtifactRef]]:
    """Call the partitioning tool when its adapter says this stage needs a new partition."""
    engine = adapter_with("prepare_partition")
    if engine is None:
        return None, []
    topology = topology or system_file(ctx, mandate, "topology", stage.name)
    call = engine.prepare_partition(
        ctx, mandate, stage, structure, topology,
        lambda names: region_selections(ctx, topology, structure, names)[0])
    if call is None:
        return None, []
    params, artifacts = call
    return REGISTRY.call(engine.partition_tool, ctx, params), artifacts


def _refused(summary: str, code: str, findings: list, hint: str = "", **fields) -> Observation:
    return Observation(ok=False, summary=summary, findings=findings,
                       error=ToolError(code=code, message=summary, hint=hint), **fields)


@tool(
    "stage_prepare",
    report_params=('stage', 'structure', 'topology', 'max_warn'),
    description="Compile a mandate stage into everything its run reads, in one call: its "
    "engine files (each value's origin in a sidecar), complete with what the system holds, "
    "and the compiled run input; the engine's own checks come back as findings.",
    tags={"mandate", "run"},
    expensive=True,
    contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                "index": "index", "restraint_reference": "structure"},
                      reads={"mdp": "mdp"}),
)
def stage_prepare(ctx: ToolContext, params: StagePrepareParams) -> Observation:
    mandate = read_mandate(ctx.workspace)
    stage = mandate.method.stage(params.stage) if mandate is not None else None
    if stage is None:
        names = ", ".join(s.name for s in mandate.method.stages) if mandate else ""
        return _refused(f"the mandate names no stage {params.stage!r}"
                        + (f"; its stages: {names}" if names else ""),
                        "MANDATE_STAGE_UNKNOWN", [])
    prepared_under = compute_digest(ctx.workspace, mandate)
    templates = templates_for(stage.model_dump(mode="json"), TemplateStore.default())
    if not templates:
        return _refused(f"no template tells an engine stage {stage.name} ({stage.kind}, "
                        f"{stage.regime}, {stage.ensemble})", "MANDATE_STAGE_TEMPLATE", [])
    structure, later = _starting_structure(ctx, mandate, stage)
    structure = params.structure or structure
    topology, waits = ((params.topology, "") if params.topology
                       else stage_parameters(ctx.workspace, mandate, stage))
    later = later or waits
    if (not structure and later and stage.qm_region is not None
            and not system_file(ctx, mandate, "qm_selection", stage.name)):
        pending = _later(stage.name, later)
        return _refused(pending.message, pending.id, [pending],
                        "collect the preceding run, then stage_prepare this stage again")
    if structure:
        facts = system_facts({"structure": resolve_in_ws(ctx, structure)})
        precheck(ctx, [*facts.findings("system"),
                       *system_requirements(stage.regime, facts.value)])
    partitioned, partition_artifacts = _partition(ctx, mandate, stage, structure, topology)
    if partitioned is not None and not partitioned.ok:
        return _refused(f"stage {stage.name}'s QM region could not be partitioned: "
                        + partitioned.summary,
                        partitioned.error.code if partitioned.error else "QM_PARTITION_FAILED",
                        partitioned.findings, artifacts=partition_artifacts)
    stopping = _prepare_findings(ctx, mandate, stage, structure)
    if stopping:
        return _refused(stopping[0].message, stopping[0].id, stopping,
                        stopping[0].suggestion or "", artifacts=partition_artifacts)
    index = params.index or system_file(ctx, mandate, "index", stage.name)
    stage_dir = ctx.workspace.stage(stage.name)
    derived_index = None
    index_sources = []
    index_engine = adapter_with("stage_index")
    partition_engine = adapter_with("prepare_partition")
    region_index = (latest_outputs(ctx.workspace, partition_engine.partition_tool,
                                   stage.name).get("index") if partition_engine else None)
    if stage.regime != "mm" and region_index and index_engine is not None:
        sources = [resolve_in_ws(ctx, p) for p in (index, region_index) if p]
        try:
            derived_index = index_engine.stage_index(
                resolve_in_ws(ctx, index) if index else None,
                resolve_in_ws(ctx, region_index), fresh_path(stage_dir / "index.ndx"))
        except ValueError as exc:
            return _refused(str(exc), "QM_INDEX_GROUP_UNRESOLVED", [],
                            artifacts=partition_artifacts)
        index_sources = [ArtifactRef.from_path(p, "index", root=ctx.workspace.root)
                         for p in dict.fromkeys(sources)]
        index = ctx.workspace.relpath(derived_index)
    prepared: dict[str, str] = {}
    values: dict[str, dict] = {}
    findings: list = [*(partitioned.findings if partitioned is not None else [])]
    for template in templates:
        engine = adapter(template.engine)
        output = stage_dir / (template.file_name
                              or f"{stage.name}{rendered_files()[template.renders][1]}")
        rendered = REGISTRY.call("inputset_apply", ctx, {
            "stage": stage.name, "output": ctx.workspace.relpath(output),
            "structure": structure, "topology": topology, "index": index,
            "overrides": {k: v for k, v in params.overrides.items() if engine.reads_key(k)}})
        findings += rendered.findings
        if not rendered.ok:
            return _refused(rendered.summary, rendered.error.code if rendered.error
                            else "STAGE_RENDER_FAILED", findings,
                            rendered.error.hint if rendered.error else "", files=prepared,
                            artifacts=partition_artifacts)
        kind = rendered_files()[template.renders][0]
        prepared[kind] = ctx.workspace.relpath(output)
        values[kind] = rendered.values
    checked = _protocol_rules(ctx, mandate, stage, values)
    broken = [r for r in checked if r.status == "violated"]
    if broken:
        return _refused(f"{broken[0].id}: {broken[0].message} ({broken[0].detail})",
                        broken[0].id, [Precondition(
                            id=r.id, message=f"{r.message} ({r.detail})",
                            suggestion="state the stage so that the rule holds: "
                            "mandate_write with revise=true and the reason")
                            for r in broken], files=prepared,
                        artifacts=partition_artifacts)
    held, compiled_on, refusal = _held_system(ctx, mandate, stage, params, stage_dir, topology)
    findings += held.get("findings", []) if held else []
    if refusal is not None:
        refusal.artifacts += partition_artifacts
        return refusal
    obs = _with_run_input(ctx, params, stage, stage_dir, templates, prepared, findings,
                          {"structure": structure, "topology": compiled_on, "index": index,
                           "restraint_reference": params.restraint_reference}, later, held)
    obs.artifacts += partition_artifacts
    if held and held.get("generated") and obs.ok:  # made here, from the system's topology
        root = ctx.workspace.root
        topology, *rows = held["generated"]
        made = [ArtifactRef.from_path(topology, "topology", root=root),
                *(ArtifactRef.from_path(p, "itp", root=root) for p in rows)]
        obs.artifacts += made
        # what the call made is its output; the topology it derived them from, its input
        source = ArtifactRef.from_path(held["source"], "topology", root=root)
        obs.inputs = [*(i for i in obs.inputs if i.path not in {m.path for m in made}
                        and i.path != source.path), source]
    if derived_index is not None:
        made = ArtifactRef.from_path(derived_index, "index", root=ctx.workspace.root)
        obs.artifacts += [made, ArtifactRef.from_path(
            sidecar_path(derived_index.parent, derived_index.name), "provenance",
            root=ctx.workspace.root)]
        obs.inputs = [i for i in obs.inputs if i.path != made.path]
        obs.inputs += [i for i in index_sources if i.path not in {a.path for a in obs.inputs}]
    if obs.ok:
        obs.result = StagePreparation(stage=stage.name, mandate_digest=prepared_under)
    obs.values = values
    obs.invariants = [r.model_dump() for r in checked]
    if partitioned is not None:  # what the selection the harness made holds, to review
        obs.partition = {key: getattr(partitioned, key, None) for key in (
            "selections", "qm_atoms", "declared_charge", "derived_multiplicity", "electrons",
            "guessed_elements", "min_vacuum_bohr", "qm_cell_bohr", "pseudopotentials")}
    obs.quiet = {"values"}  # each value and its origin is in the sidecar beside its file
    return obs


def _protocol_rules(ctx: ToolContext, mandate, stage, values: dict[str, dict]) -> list:
    """The rules of the mandate's protocol across its stages, over every file this stage
    just rendered and what the other stages already rendered."""
    from myrmidon.tools.inputsets import protocol_of, rendered_by_stage

    protocol = protocol_of(ctx, mandate)
    if protocol is None or not protocol.invariants:
        return []
    known = rendered_by_stage(ctx)
    known[stage.name] = {k: v for rendered in values.values() for k, v in rendered.items()}
    return protocol.check_invariants(known)


def _held_system(ctx: ToolContext, mandate, stage, params: StagePrepareParams, stage_dir: Path,
                 topology: str | None) -> tuple[dict | None, str | None, Observation | None]:
    """(what the stage's run input is held to — the system's manifest, and the atoms its
    restraints hold, None when a define of the caller's own replaces them —, the topology it
    is compiled from, why the stage cannot be): the switches the manifest verified for its
    restraints, and where none holds an atom asked, a topology derived beside the stage that
    includes rows generated for it."""
    from myrmidon.analysis.selection import SelectionFinding, mandate_manifest, stage_restraints
    from myrmidon.engines.facts import data_dir_of
    from myrmidon.knowledge.catalog import canonical

    manifest = mandate_manifest(ctx, mandate)
    if manifest is None or manifest.status != "resolved" or not topology:
        return None, topology, None
    if any(canonical(k) == "define" for k in params.overrides):
        return {"manifest": manifest, "restrained": None}, topology, None  # the caller's own
    if not stage.restraints:
        return {"manifest": manifest, "restrained": set()}, topology, None
    plan = stage_restraints(ctx, mandate, stage.restraints, manifest)
    why = plan.message if isinstance(plan, SelectionFinding) else plan.why
    if why:
        findings = [] if isinstance(plan, SelectionFinding) else plan.findings
        return None, topology, _refused(f"stage {stage.name}'s restraints cannot be met: {why}",
                                        "RESTRAINT_COVERAGE", [*findings, Finding(
                                            id="RESTRAINT_COVERAGE", message=why)])
    if plan.generate:
        engine = adapter_with("write_restraints")
        search = [*(Path(p) for p in manifest.context.include_paths),
                  *([data_dir_of(ctx.engines)] if data_dir_of(ctx.engines) else [])]
        written, why = engine.write_restraints(resolve_in_ws(ctx, topology), search, plan,
                                               stage_dir, stage.name)
        if not written:
            return None, topology, _refused(
                f"stage {stage.name}'s restraints cannot be met: {why}", "RESTRAINT_COVERAGE",
                [Finding(id="RESTRAINT_COVERAGE", message=why)])
        return {"manifest": manifest, "restrained": plan.atoms, "findings": plan.findings,
                "generated": written,
                "source": resolve_in_ws(ctx, topology)}, ctx.workspace.relpath(written[0]), None
    return {"manifest": manifest, "restrained": plan.atoms,
            "findings": plan.findings}, topology, None


def _with_run_input(ctx: ToolContext, params: StagePrepareParams, stage, stage_dir: Path,
                    templates: list, prepared: dict[str, str], findings: list,
                    system: dict[str, str | None], later: str,
                    held: dict | None = None) -> Observation:
    """The stage's rendered files, with the run input the engine compiles from them when it
    has one and what it needs is there: what the compile read is this call's input."""
    root = ctx.workspace.root
    inputs: list[ArtifactRef] = []
    artifacts: list[ArtifactRef] = []
    command = None
    for template in templates:
        engine = adapter(template.engine)
        if engine.compile_run_input is None or template.auxiliary:
            continue
        kind = rendered_files()[template.renders][0]
        files = {k: resolve_in_ws(ctx, v) for k, v in system.items() if v}
        compiled = engine.compile_run_input(ctx, ctx.workspace.resolve(prepared[kind]), files,
                                            stage_dir, stage.name, params.max_warn,
                                            system=held)
        if compiled is None:
            findings.append(_later(stage.name, later or "the stage's structure or topology is "
                                   "not among the system's files"))
            continue
        findings += compiled.findings
        if not compiled.ok:
            return _refused(compiled.summary, compiled.error.code, findings, compiled.error.hint,
                            files=prepared, log_tail=compiled.log_tail,
                            command=compiled.command)
        artifacts += compiled.artifacts
        command = compiled.command
        prepared |= {a.role: a.path for a in compiled.artifacts}
        inputs += [ArtifactRef.from_path(ctx.workspace.resolve(prepared[kind]), kind, root=root),
                   *(ArtifactRef.from_path(path, k, root=root) for k, path in files.items())]
        if "topology" in files:  # what the topology includes, the engine reads with it
            # the includes of the study, its project and the project's other studies, not the
            # engine's force-field library
            own = [root.resolve(), *([Path(ctx.workspace.origin).resolve()]
                                     if ctx.workspace.origin else [])]
            inputs += [ArtifactRef.from_path(path, "topology.include", root=root)
                       for path in includes_of("topology", files["topology"])
                       if any(path.resolve().is_relative_to(d) for d in own)
                       or ctx.workspace.sibling_path(path)]
    return Observation(
        ok=True,
        summary=f"stage {stage.name} prepared: " + ", ".join(sorted(prepared.values())),
        files=prepared, findings=findings, artifacts=artifacts, inputs=inputs, command=command,
        refs=[f"stage:{stage.name}"])


def _later(stage: str, why: str):
    return Finding(id="STAGE_RUN_INPUT_LATER",
                   message=f"stage {stage}'s run input is not compiled yet: {why}; prepare the "
                   "stage again once it is there")


#: the longest one call of a walk waits, in all: within what a client lets a tool call take
WALK_SECONDS = 540
#: the states of a stage's latest run that a job still owes its collection
LIVE = ("queued", "running", "unknown", "ended, not collected")


class StageRunParams(BaseModel):
    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("cores", "walltime_min", "partition")

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    stage: str = Field(description="a stage the study's mandate names; stage_prepare it first, "
                       "or name through")
    through: str | None = Field(
        default=None, description="run from `stage` through this stage in the mandate's "
        "order, preparing, submitting, collecting and measuring each stage's deliverables "
        "until a finding, refusal or abnormal diagnosis stops the walk")
    wait_seconds: int | None = Field(
        default=None, ge=0, le=WALK_SECONDS, description="seconds this call waits in all; "
        f"unset, none for one stage and {WALK_SECONDS} through several")
    walltime_min: int | None = Field(
        default=None, ge=1, description="scheduler time limit; unset, sized from the stage's "
        "length at the pace measured on this machine, within what the partition grants")
    cores: int | None = Field(
        default=None, ge=1, description="cores to divide among the engine's ranks and threads; "
        "unset, one node of the partition, which is what a whole-node partition bills")
    partition: str | None = Field(default=None, description="scheduler partition for this run "
                                  "(default: the machine config's)")
    account: str | None = Field(default=None, description="scheduler account to bill for this "
                                "run, instead of the machine config's")
    fit_mode: Literal["both", "charges", "bonded"] = Field(
        default="both", description="a parameter_fit: what it fits, charges (DRESP), bonded "
        "parameters, or both; a stage that states its fit_mode runs that")
    continue_run: bool = Field(
        default=False, description="go on from what this stage's last run left: a run stopped at "
        "its walltime, or one a stage that starts from itself extends")
    extend_ps: float | None = Field(default=None, gt=0, description="with continue_run: how many "
                                    "ps further than the run's end; unset, to the end it states")
    frames: list[int] = Field(default_factory=list, description="a stage of single points over "
                              "frames: the frames this run computes (the first alone, a probe); "
                              "unset, every frame of its scan no run has computed")
    snapshot: str | None = Field(default=None, description="a geometry snapshot_select wrote, for "
                                 "a coupled stage to start from in place of the restart's")
    inputs: dict[str, str] = Field(
        default_factory=dict, description="files by kind, each read in place of what the ledger "
        "says the stage reads (trajectory, restart, geometry, ...); the rest are resolved")
    layout: dict = Field(default_factory=dict, description="filled by the harness: the ranks and "
                         "threads the engine's rules chose, and why")

    @model_validator(mode="after")
    def _one_stage_or_a_walk(self) -> StageRunParams:
        own = sorted(self.model_fields_set - {"stage", "through", "wait_seconds"})
        if self.walks() and any(getattr(self, name) != type(self).model_fields[name].default
                                and getattr(self, name) not in ([], {}) for name in own):
            raise ValueError(f"{', '.join(own)} is of one stage's run, and a walk sizes each "
                             "stage itself: leave out through and wait_seconds")
        return self

    def walks(self) -> bool:
        """Whether the call walks stages (``through``, or a wait on its one stage) in place
        of submitting one: it books nothing itself, each stage's own call does."""
        return self.through is not None or bool(self.wait_seconds)

    def resources(self) -> Resources:
        """What the run books: its layout's ranks and threads for its walltime."""
        return Resources(
            ntasks=(self.layout.get("ntasks", 1) + self.layout.get("partner_ntasks", 0)),
            cpus_per_task=self.layout.get("cpus_per_task", 1),
            walltime_min=self.walltime_min or 60,
            partition=self.partition, account=self.account)

    def sized(self, ctx: ToolContext) -> StageRunParams:
        """The call with what it leaves to the harness filled: the files the ledger says the
        stage reads (so the gate holds each to the mandate), its layout on these cores, and its
        walltime within what the partition grants."""
        mandate = read_mandate(ctx.workspace)
        stage = mandate.method.stage(self.stage) if mandate is not None else None
        engine = _engine_of(stage)
        if engine is None or self.walks():
            return self
        begins = mandate.method.starts_from(stage)
        # a stage that starts from itself extends a run that left something to extend; until one
        # has, its run is a first run
        continuing = self.continue_run or (
            begins is not None and begins.name == stage.name
            and _left_a_restart(ctx, stage.name))
        inputs = {**stage_files(ctx.workspace, stage.name), **self.inputs}
        supplied, input_findings = engine.stage_inputs(ctx, mandate, stage, inputs, continuing)
        inputs |= {**supplied, **self.inputs}
        snapshot = self.snapshot or self.inputs.get("geometry")
        if snapshot:
            inputs["geometry"] = snapshot
        inputs = {k: v for k, v in inputs.items() if k in run_kinds() or k in self.inputs}
        files = {k: ctx.workspace.resolve(v) for k, v in inputs.items()}
        _, node = ctx.config.compute.billing(self.partition)
        cores = self.cores or node.cores_per_node
        layout_reading = engine.layout_facts(files, stage)
        found = engine.resolve_layout(cores, layout_reading.value)
        minutes, why = self.walltime_min, ""
        if minutes is None:
            minutes, why = engine.size_walltime(ctx, stage, files, found, found.cores,
                                                self.extend_ps, continuing, self.frames)
            minutes = minutes or ctx.config.compute.unmeasured_walltime_min
            if node.max_walltime_min and minutes > node.max_walltime_min:
                minutes = node.max_walltime_min
                why += f"; capped at the {minutes} min the partition grants: continue the stage"
        # a scan's run names the frames it computes, so a run beside it computes others
        frames, frame_findings = (engine.scan_frames(ctx, stage, self.frames)
                                  if engine.scan_frames else (None, []))
        return self.model_copy(update={
            # what the stage states the fit moves, unless the call says otherwise, which is
            # refused
            "fit_mode": (self.fit_mode if "fit_mode" in self.model_fields_set
                         else stage.fit_mode or self.fit_mode),
            "frames": self.frames if frames is None else frames,
            "inputs": inputs, "cores": cores, "walltime_min": minutes,
            "continue_run": continuing, "snapshot": snapshot,
            "layout": {"ntasks": found.ntasks, "cpus_per_task": found.cpus_per_task,
                       "partner_ntasks": found.partner_ntasks, "why": found.why,
                       "walltime_why": why,
                       "findings": [f.model_dump(mode="json")
                                    for f in [*found.findings, *frame_findings, *input_findings,
                                              *layout_reading.findings("layout inputs")]]}})


def _left_a_restart(ctx: ToolContext, stage: str) -> bool:
    """Whether the latest run of ``stage``, however it ended, left a state to go on from."""
    try:
        left = StageRun.left(ctx.workspace, stage)
    except StageRunError:
        return False
    return any(left.file(role) is not None for role in ("checkpoint", "restart"))


def _engine_of(stage):
    """The adapter that runs this stage; None for no stage or one no template tells."""
    return running_adapter(stage) if stage is not None else None


def _run_findings(ctx: ToolContext, params: StageRunParams) -> list[Finding]:
    """Run checks plus the evidence sizing read, including on early refusals."""
    found = _run_checks(ctx, params)
    for value in params.layout.get("findings", []):
        finding = Finding.read(value)
        if finding not in found:
            found.append(finding)
    return found


def _run_checks(ctx: ToolContext, params: StageRunParams) -> list[Finding]:
    """What stops the stage's run: no such stage, or what its engine says of its inputs."""
    mandate = read_mandate(ctx.workspace)
    stage = mandate.method.stage(params.stage) if mandate is not None else None
    order = [s.name for s in mandate.method.stages] if mandate else []
    unknown = [n for n in (params.stage, params.through) if n is not None and n not in order]
    if unknown:
        return [Precondition(id="MANDATE_STAGE_UNKNOWN",
                             message=f"the mandate names no stage {unknown[0]!r}"
                             + (f"; its stages: {', '.join(order)}" if order else ""),
                             needs=["stage", "through"])]
    if params.walks():
        if params.through and order.index(params.through) < order.index(params.stage):
            return [Precondition(
                id="STAGE_WALK_ORDER", needs=["stage", "through"],
                message=f"{params.through} comes before {params.stage} in the mandate's "
                f"order ({', '.join(order)})")]
        return []
    engine = _engine_of(stage)
    if engine is None:
        return [Precondition(id="MANDATE_STAGE_TEMPLATE",
                             message=f"no engine here runs stage {stage.name} ({stage.kind}, "
                             f"{stage.regime})",
                             suggestion="doctor says which engines this machine has; name "
                             "the missing one to the researcher")]
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    unknown = sorted(set(files) - run_kinds())
    if unknown:
        return [Precondition(id="STAGE_INPUT_UNKNOWN",
                             message=f"a stage's run reads no {', '.join(unknown)}; it reads "
                             + ", ".join(sorted(run_kinds())), needs=["inputs"])]
    missing = [Precondition(id=f"INPUT_MISSING_{kind.upper()}",
                            message=f"{kind} not found: {params.inputs[kind]}",
                            needs=["inputs"])
               for kind, path in files.items() if not path.is_file()]
    if missing:
        return missing
    scanned = stage.scan is not None and stage.scan.parameter == "frames"
    outside = sorted({int(f) for f in params.frames}
                     - ({int(f) for f in stage.scan.values} if scanned else set()))
    if outside:
        return [Precondition(id="STAGE_FRAMES_NOT_SCANNED",
                             message=f"frames {outside} are none of stage {stage.name}'s scan",
                             suggestion="name frames the stage's scan holds, or revise the "
                             "mandate's scan", needs=["frames"])]
    remaining, frame_findings = (engine.scan_frames(ctx, stage, [])
                                 if scanned and engine.scan_frames and not params.frames
                                 else (None, []))
    if remaining == []:
        return [Precondition(
            id="STAGE_NOTHING_TO_RUN",
            message=f"every frame of stage {stage.name}'s scan has been computed, or is in a "
            "job not yet collected", needs=["frames"],
            suggestion=f"job_status on a running one; dataset_collect stage={stage.name}; or "
            "name frames to compute again"), *frame_findings]
    if stage.fit_mode and params.fit_mode != stage.fit_mode:
        return [Precondition(
            id="STAGE_FIT_MODE",
            message=f"stage {stage.name} fits {stage.fit_mode}, as the mandate states; this "
            f"call asks for {params.fit_mode}", needs=["fit_mode"],
            suggestion="leave fit_mode out, or revise the mandate with the researcher's reason")]
    if params.extend_ps and not params.continue_run:
        return [Precondition(
            id="STAGE_EXTEND_WITHOUT_CONTINUE",
            message="extend_ps goes further than a run went, and this call starts one afresh",
            suggestion="continue_run: true, to extend the stage's last run",
            needs=["continue_run"])]
    if params.continue_run and not {"checkpoint", "restart"} & set(files):
        return [Precondition(
            id="STAGE_NOTHING_TO_CONTINUE",
            message=f"stage {stage.name} has left nothing to continue from: no run of it wrote a "
            "checkpoint or a restart, or its job has not been collected",
            suggestion=f"job_status on its job, or stage_run stage={stage.name} from the start")]
    return [*_source_findings(ctx, params, files), *engine.job_findings(
        ctx, stage, files, params.walltime_min or 60, params.extend_ps, params.continue_run)]


def _source_findings(ctx: ToolContext, params: StageRunParams, files: dict) -> list[Finding]:
    """Where the parameter files the run reads came from, and what was changed in them since
    they were rendered: said before the job, so a hand's edit is on the record."""
    from myrmidon.core.contracts import parameter_kinds
    from myrmidon.core.sourcing import parameter_source, sourced_finding, unsourced_finding
    from myrmidon.engines.file_origin import edit_findings

    named = [params.inputs[k] for k in files if k in parameter_kinds()]
    sources = [parameter_source(ctx.workspace, path) for path in named]
    found = [f for f in (unsourced_finding(sources), sourced_finding(sources)) if f is not None]
    for path in named:
        found += edit_findings(ctx, path)
    return found


@tool(
    "stage_run",
    report_params=('stage', 'cores', 'walltime_min', 'continue_run', 'extend_ps'),
    description="Submit a mandate stage's run under the approved mandate (inputs and starting "
    "state from the ledger, ranks and walltime sized); returns a job_id for job_status. With "
    "through: walk the stages in order, each prepared, run, collected, diagnosed, measured.",
    tags={"mandate", "run"},
    expensive=True,
    contract=Contract(by_kind="inputs", consumes={"snapshot": "geometry"}),
)
def stage_run(ctx: ToolContext, params: StageRunParams) -> Observation:
    precheck(ctx, _run_findings(ctx, params))
    mandate = read_mandate(ctx.workspace)
    if params.walks():
        return _run_through(ctx, params, mandate)
    stage = mandate.method.stage(params.stage)
    engine = _engine_of(stage)
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    layout = Layout(params.layout["ntasks"], params.layout["cpus_per_task"],
                    params.layout["partner_ntasks"], params.layout["why"])
    job = engine.build_job(ctx, stage, files, layout, params)
    job_id, est = submit_job(ctx, job.spec, kind=job.kind, label=job.label, meta=job.meta)
    walltime_why = params.layout.get("walltime_why")
    return Observation(
        ok=True,
        summary=f"stage {stage.name} submitted as {job_id}: {job.summary} ({layout.why}; booked "
        f"{est} core-h for {params.walltime_min} min"
        + (f": {walltime_why}" if walltime_why else "") + "). Poll with job_status.",
        command=job.spec.argv, artifacts=job.artifacts, findings=job.findings,
        job_id=job_id, state="QUEUED",
        core_h_estimate=est, refs=[f"stage:{stage.name}"])


def _stopping(obs: Observation) -> bool:
    """Whether a step of a walk is a judgment point: it failed, was refused or waits, or it
    carries a finding that stops a call or is the researcher's to accept."""
    return not obs.ok or any(f.severity in ("block", "warn") for f in obs.findings)


def _stop(code: str, message: str, hint: str) -> Observation:
    """A stage the walk does not carry on by itself: why, and the calls that follow."""
    return Observation(ok=False, summary=message,
                       error=ToolError(code=code, message=message, hint=hint))


def _diagnosed(ctx: ToolContext, stage: str, submission: str) -> bool:
    """Whether the stage's run was diagnosed since the call that submitted it."""
    after = False
    for ev in ctx.workspace.ledger.events():
        after = after or ev.event_id == submission
        if after and ev.tool == "run_diagnose" and ev.params.get("stage") == stage:
            return True
    return False


def _walk_stage(ctx: ToolContext, mandate, stage, deadline: float
                ) -> tuple[str, Observation | None, str | None]:
    """One stage taken from where it stands, as the study's position states it: (its line,
    the result that stops the walk, the job still running when the wait ended).

    A job of the stage in flight is waited on when it is the stage's present run under
    this mandate, and stops the walk when it is not (a stage prepared anew, a revised
    mandate): the stage is never submitted while a job of it is live. A run collected
    under this mandate is not run again; one that failed, or was made under an earlier
    mandate, stops the walk, for the model to say whether it runs again. Any other stage
    is prepared, unless it is for this mandate, and submitted through its own calls, each
    held at the gate. A run is diagnosed once, whoever collected it, and the stage's
    deliverables not yet measured are measured."""
    from myrmidon.orchestration.position import position

    name = stage.name
    at = next(s for s in position(ctx.workspace).stages if s.name == name)
    run = at.present
    current = run is not None and not at.prior_mandate
    flying = next((r for r in reversed(at.runs) if r.state in LIVE), None)
    if flying is not None and not (current and flying is run):
        return f"{name}: job {flying.job_id} of it is in flight", _stop(
            "STAGE_JOB_IN_FLIGHT", f"job {flying.job_id} of stage {name} is in flight, and "
            "the stage was prepared or the mandate revised since it was submitted: the walk "
            "neither waits on it nor submits beside it",
            f"job_status job_id={flying.job_id} to collect it, or job_cancel; then make "
            "this call again"), None
    if run is not None and at.prior_mandate:
        return f"{name}: ran under an earlier mandate", _stop(
            "STAGE_RAN_UNDER_EARLIER_MANDATE", f"stage {name}'s run was made under an earlier "
            "revision of the mandate: the walk does not run it again by itself",
            f"stage_run stage={name} alone runs it again under this mandate; to keep its "
            "run, start the walk at the next stage"), None
    if current and run.state == "collected, failed":
        return f"{name}: its run failed", _stop(
            "STAGE_RUN_FAILED", f"stage {name}'s run failed and is collected: the walk does "
            "not run it again by itself",
            f"run_diagnose stage={name} for the cause; then stage_run stage={name} alone, "
            "with continue_run where it left a restart"), None
    job_id, submission = (run.job_id, run.submission) if current else (None, None)
    if not current:
        if at.preparation.state != "prepared":
            prepared = REGISTRY.call("stage_prepare", ctx, {"stage": name})
            if _stopping(prepared):
                return f"{name}: stopped at its preparation", prepared, None
        submitted = REGISTRY.call("stage_run", ctx, {"stage": name})
        if _stopping(submitted):
            return f"{name}: stopped at its submission", submitted, None
        job_id, submission = submitted.job_id, submitted.provenance_id
    if not current or run.state in LIVE:
        left = max(0, int(deadline - time.monotonic()))
        status = REGISTRY.call("job_status", ctx, {"job_id": job_id, "wait_seconds": left})
        if not status.ok:
            return f"{name}: its job {job_id} did not end as a run", status, None
        if status.state in ("QUEUED", "RUNNING", "UNKNOWN"):
            return f"{name}: job {job_id} {str(status.state).lower()}", None, job_id
    if not _diagnosed(ctx, name, submission):
        diagnosed = REGISTRY.call("run_diagnose", ctx, {"stage": name})
        if _stopping(diagnosed):
            return f"{name}: stopped at its diagnosis", diagnosed, None
    measured = []
    done = set(run.measured) if current else set()
    for deliverable in mandate.deliverables:
        if deliverable.over != name or deliverable.name in done:
            continue
        result = REGISTRY.call("observable_measure", ctx, {"deliverable": deliverable.name})
        if _stopping(result):
            return f"{name}: stopped measuring {deliverable.name}", result, None
        measured.append(deliverable.name)
    return (f"{name}: " + (f"job {job_id} collected" if job_id else "collected")
            + (f", measured {', '.join(measured)}" if measured else "")), None, None


def _run_through(ctx: ToolContext, params: StageRunParams, mandate) -> Observation:
    """The stages from ``stage`` through ``through`` walked in the mandate's order under one
    deadline, each from where it stands (``_walk_stage``). The walk returns at the first
    step that needs judgment, with that step's result; when its wait ends with a job still
    running, with the job; and, once it has waited its time out, before it starts another
    stage. Made again, it goes on from there. The steps are the stages' own calls: this
    call writes no file, and no event of its own unless it stops."""
    order = [s.name for s in mandate.method.stages]
    first, last = order.index(params.stage), order.index(params.through or params.stage)
    seconds = WALK_SECONDS if params.wait_seconds is None else params.wait_seconds
    deadline = time.monotonic() + seconds
    again = ("A run that lands within minutes: make this call again. A longer one: say the "
             "job and end the turn; the same call, made later, goes on from there.")
    lines: list[str] = []
    for stage in mandate.method.stages[first:last + 1]:
        if lines and seconds and time.monotonic() >= deadline:
            return Observation(
                ok=True, record=False, walked=lines, next_stage=stage.name,
                summary="\n".join([*lines, f"this call's {seconds} s are used before "
                                   f"{stage.name}: make this call again to go on"]))
        line, stopped, running = _walk_stage(ctx, mandate, stage, deadline)
        lines.append(line)
        if stopped is not None:
            return Observation(
                ok=False, summary="\n".join([*lines, stopped.summary]), error=stopped.error
                or ToolError(code="STAGE_WALK_STOPPED", message=line,
                             hint="read the step's findings, decide, then make this call "
                             "again to go on"),
                findings=stopped.findings, walked=lines, stopped_at=stage.name,
                stopped_event=stopped.provenance_id, refs=[f"stage:{stage.name}"],
                # the step that stopped is on the record as its own call: this one is the
                # look that found it, never a second run of the stage
                kind="observe")
        if running is not None:
            return Observation(
                ok=True, record=False, walked=lines, job_id=running, running=stage.name,
                summary="\n".join([*lines, f"the wait of {seconds} s ended with job {running} "
                                   f"still in flight. {again}"]))
    return Observation(ok=True, record=False, summary="\n".join(lines), walked=lines)
