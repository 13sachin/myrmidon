"""A mandate stage as one step: what its run reads, compiled in one call, whichever engine
and job shape the stage comes to."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.analysis.qm_region import preparation_request
from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract, includes_of
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.lineage import latest_outputs, stage_parameters
from myrmidon.core.mandate import compute_digest, read_mandate
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import REGISTRY, ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.facts import system_facts, system_requirements
from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.inputs import resolve_in_ws, system_file
from myrmidon.engines.registry import (
    NativePreparation,
    adapter,
    adapter_with,
    adapters,
    qm_partitioner,
    rendered_files,
)
from myrmidon.execution.seed import place_companions, seed_deck_findings
from myrmidon.knowledge.methods import TemplateStore, templates_for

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
                            "the mandate's, the method's or the system's. A CPMD key is "
                            "'&SECTION/KEYWORD' with its value lines as one string (a block's "
                            "body, an &ATOMS sub-block); true for a keyword alone")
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
    engine = qm_partitioner()
    if engine is None:
        return None, []
    topology = topology or system_file(ctx, mandate, "topology", stage.name)
    call = engine.prepare_partition(
        ctx, preparation_request(ctx, mandate, stage, structure, topology))
    if call is None:
        return None, []
    return REGISTRY.call(engine.tool, ctx, call.parameters), call.artifacts


def _refused(summary: str, code: str, findings: list, hint: str = "", **fields) -> Observation:
    return Observation(ok=False, summary=summary, findings=findings,
                       error=ToolError(code=code, message=summary, hint=hint), **fields)


@tool(
    "stage_prepare",
    report_params=('stage', 'structure', 'topology', 'max_warn'),
    description="Prepare a mandate stage's engine inputs and checks. A stage compiles its "
    "physical settings with value provenance; a supplied (native) inventory is copied as "
    "approved, its CPMD input with the overrides set in it as recorded edits. overrides "
    "set any engine key, section or block on either.",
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
    if stage.native is not None:
        if any((params.structure, params.topology, params.index, params.restraint_reference,
                params.max_warn)):
            return _refused("a supplied inventory carries its own compiled system: "
                            "structure, topology, index and restraints are its files; revise "
                            "the inventory to change them", "NATIVE_SYSTEM_SUPPLIED", [],
                            "set its engine keys with overrides")
        engine = adapter(stage.native.engine)
        if engine.prepare_native is None:
            return _refused(f"{engine.name} has no native preparation transport",
                            "NATIVE_TRANSPORT_UNAVAILABLE", [])
        obs = engine.prepare_native(ctx, NativePreparation(mandate, stage, params.overrides))
        if obs.ok:
            obs.result = StagePreparation(stage=stage.name, mandate_digest=prepared_under)
        return obs
    templates = templates_for(stage.model_dump(mode="json"), TemplateStore.default())
    if not templates:
        return _refused(f"no template tells an engine stage {stage.name} ({stage.kind}, "
                        f"{stage.regime}, {stage.ensemble})", "MANDATE_STAGE_TEMPLATE", [])
    unread = seed_deck_findings(stage, {rendered_files()[t.renders][0] for t in templates})
    if unread:
        return _refused(unread[0].message, unread[0].id, unread, unread[0].suggestion or "")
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
        # the engine's own code, words, hint and kept log, as the partition stated them
        summary = f"stage {stage.name}'s QM region could not be partitioned: " + (
            partitioned.summary)
        return Observation(
            ok=False, summary=summary, findings=partitioned.findings,
            error=partitioned.error or ToolError(code="QM_PARTITION_FAILED", message=summary),
            artifacts=[*partition_artifacts, *partitioned.artifacts],
            **({"log": partitioned.log} if partitioned.log else {}))
    stopping = _prepare_findings(ctx, mandate, stage, structure)
    if stopping:
        return _refused(stopping[0].message, stopping[0].id, stopping,
                        stopping[0].suggestion or "", artifacts=partition_artifacts)
    index = params.index or system_file(ctx, mandate, "index", stage.name)
    stage_dir = ctx.workspace.stage(stage.name)
    derived_index = None
    index_sources = []
    index_engine = adapter_with("stage_index")
    partition_engine = qm_partitioner()
    region_index = (latest_outputs(ctx.workspace, partition_engine.tool,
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
        obs.artifacts += place_companions(ctx.workspace, stage, stage_dir)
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
    from myrmidon.execution.tools_inputsets import protocol_of, rendered_by_stage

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
    includes rows generated for it. A finding of the manifest that stops a run of the
    system (a molecule of several pieces) stops the stage."""
    from myrmidon.analysis.selection import SelectionFinding, mandate_manifest, stage_restraints
    from myrmidon.engines.facts import data_dir_of
    from myrmidon.knowledge.catalog import canonical

    manifest = mandate_manifest(ctx, mandate)
    stopping = [f for f in (manifest.findings if manifest is not None else [])
                if isinstance(f, Finding) and f.severity == "block"]
    if stopping:
        return None, topology, _refused(
            f"stage {stage.name}'s system cannot run: {stopping[0].message}", stopping[0].id,
            stopping, stopping[0].suggestion or "")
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
