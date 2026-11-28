"""The stage tools: render an engine file from an input set, prepare a mandate stage, run it,
and look at, collect or cancel its job.

Input-set tools: apply one to render an engine file.

A mandate stage as one step: what its run reads, compiled in one call, whichever engine
and job shape the stage comes to.

A mandate stage's run as one step: submitted in one call, whichever engine and job shape
the stage comes to; with ``through``, the approved stages walked in order.

Job tools: look at a tracked job, collect it once it has ended, cancel it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.artifacts import ArtifactRef, fresh_path
from myrmidon.core.contracts import Contract, Produces, includes_of
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.lineage import COLLECTS, latest_outputs, stage_files, stage_parameters
from myrmidon.core.mandate import compute_digest, read_mandate
from myrmidon.core.observation import (
    InputSetSource,
    Observation,
    ToolError,
    failed,
    inputset_ref,
    refused,
)
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import PREVIEW_HELP, REGISTRY, ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines.facts import system_facts, system_requirements
from myrmidon.engines.file_origin import sidecar_path
from myrmidon.engines.inputs import (
    materialize_symlink,
    resolve_in_ws,
    symlink_component,
    system_file,
)
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import (
    Layout,
    adapter,
    adapter_with,
    adapters,
    qm_partitioner,
    rendered_files,
    run_kinds,
)
from myrmidon.errors import JobNotFoundError
from myrmidon.execution import receipt
from myrmidon.execution.backend import JobState, Resources
from myrmidon.execution.collect import collect_job, run_progress
from myrmidon.execution.jobs import booked_on, refresh, submit_job
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.qm_region import preparation_request
from myrmidon.execution.seed import (
    COMPANION,
    companion_findings,
    place_companions,
    prepare_compiled,
    seed_deck_findings,
    stage_companions,
)
from myrmidon.knowledge.catalog import canonical
from myrmidon.knowledge.methods import TemplateStore, running_adapter, templates_for


def get_protocol_store(ctx: ToolContext):
    from myrmidon.knowledge.inputsets import InputSetStore

    if ctx.inputsets is not None:
        return ctx.inputsets
    return InputSetStore.default()


class InputSetApplyParams(BaseModel):
    inputset: str = Field(default="", description="a site or project input set's id, from "
                          "catalog_lookup, for a run outside the mandate's stages; omit it "
                          "to render a mandate stage (stage=), which every shipped template "
                          "serves")
    method: str | None = Field(
        default=None,
        description="for a purpose input set, its method set: how interactions are computed. "
        "Default for GROMACS: the one covering the force field the topology includes")
    topology: str | None = Field(
        default=None, description="the topology the run uses: the force field, the solute's "
        "restraints and the coupling groups are read from it")
    index: str | None = Field(default=None, description="the index file the run uses: "
                              "coupling groups an index splits, the QM atoms' group")
    structure: str | None = Field(default=None, description="the structure the run starts "
                                  "from: whether it continues a run (carries velocities)")
    output: str | None = Field(
        default=None,
        description="workspace-relative path to write, e.g. '02_run/nvt.mdp'; omitted, every "
        "value is resolved with its origin and sources and nothing is written",
    )
    stage: str | None = Field(
        default=None,
        description="a stage the study's mandate names (method.stages): its file is "
        "compiled from the stage's physical terms, the force field's method and the "
        "system's facts, whatever inputset the call names. The output's suffix names the "
        "engine (.mdp, .inp); topology and index default to the mandate's",
    )
    overrides: dict = Field(
        default_factory=dict,
        description="parameters to set yourself, each recorded as origin 'user' (a changed "
        "value as INPUTSET_VALUE_OVERRIDDEN), and what the input set lists as "
        "required_from_user",
    )
    materialize: bool = Field(
        default=False,
        description="if the output path goes through a symlink, replace that link with a "
        "private real copy before writing",
    )

    def sized(self, ctx: ToolContext) -> InputSetApplyParams:
        """A stage the study's mandate names is rendered from the mandate, whatever input
        set the call also names: its physical terms, not a set's, are what is approved."""
        from myrmidon.core.mandate import read_mandate

        if not (self.stage and self.inputset):
            return self
        mandate = read_mandate(ctx.workspace)
        if mandate is None or mandate.method.stage(self.stage) is None:
            return self
        return self.model_copy(update={"inputset": ""})


def _file(ctx: ToolContext, path: str | None) -> Path | None:
    from myrmidon.engines.inputs import resolve_in_ws

    if not path:
        return None
    real = resolve_in_ws(ctx, path)
    return real if real.is_file() else None


def _covers(method, forcefield: str) -> bool:
    return any(forcefield.lower().startswith(p.lower()) for p in method.forcefields)


def _method_for(ctx: ToolContext, params: InputSetApplyParams, inputset, store
                ) -> tuple[object | None, list[Finding]]:
    """The method set a purpose set is rendered with: the call's, or for an engine whose
    topology includes a force field, the one covering it."""
    from myrmidon.engines.registry import adapter

    if inputset.axis != "purpose":
        return None, []
    ref = params.method
    try:
        reads_forcefield = adapter(inputset.engine).forcefield
    except KeyError:
        reads_forcefield = None
    top = _file(ctx, params.topology) if reads_forcefield else None
    ff = reads_forcefield(top) if top is not None else None
    candidates = sorted(m.id for m in store.all()
                        if m.axis == "method" and m.engine == inputset.engine)
    if ref:
        try:
            method, wanted_ver = store.get_versioned(ref)
        except KeyError:
            method, wanted_ver = None, None
        if method is None or method.axis != "method" or method.engine != inputset.engine:
            return None, [Precondition(
                id="INPUTSET_METHOD_UNKNOWN",
                message=f"{ref} is not a {inputset.engine} method set; known: "
                + (", ".join(candidates) or "none"),
                suggestion="name one of them as method", needs=["method"])]
        if wanted_ver is not None and str(method.version) != wanted_ver:
            return None, [Precondition(
                id="INPUTSET_OTHER_VERSION",
                message=f"requested {method.id} at v{wanted_ver}; "
                        f"this machine has v{method.version}",
                suggestion=f"use {method.id}@v{method.version}", needs=["method"])]
        if ff is not None and method.forcefields and not _covers(method, ff.value):
            return None, [Precondition(
                id="INPUTSET_METHOD_MISMATCH",
                message=f"the topology includes {ff.value}; {method.id} is for "
                f"{', '.join(method.forcefields)}*",
                suggestion="the method set for the topology's force field", needs=["method"])]
        return method, []
    if ff is not None:
        matches = [m for m in store.all() if m.axis == "method"
                   and m.engine == inputset.engine and _covers(m, ff.value)]
        if len(matches) == 1:
            return matches[0], [Finding(
                id="INPUTSET_METHOD_READ",
                message=f"the topology includes {ff.value}: {matches[0].id} "
                f"v{matches[0].version} computes its interactions")]
        return None, [Precondition(
            id="INPUTSET_METHOD_MISSING",
            message=f"no method set covers {ff.value}, the force field the topology includes; "
            "known: " + (", ".join(candidates) or "none"),
            suggestion="a method set for it in the site layer, ~/.config/myrmidon/inputsets/",
            needs=["method"])]
    return None, [Precondition(
        id="INPUTSET_METHOD_MISSING",
        message=f"{inputset.id} says what the run is for, not how its interactions are "
        "computed: name the method set — one of " + (", ".join(candidates) or "none")
        + (", or pass the topology, whose force field names it"
           if reads_forcefield else ""),
        suggestion="method = the method set the study uses", needs=["method", "topology"])]


def _facts(ctx: ToolContext, params: InputSetApplyParams, inputset, method) -> Reading[dict]:
    """The keys the purpose reads from the system, read from the files the call names."""
    rules = {spec.from_system for layer in (inputset, method) if layer is not None
             for spec in layer.parameters.values() if spec.from_system}
    if not rules:
        return Reading({})
    return read_facts(ctx, params.topology, params.index, params.structure, rules)


def read_facts(ctx: ToolContext, topology: str | None, index: str | None,
               structure: str | None, rules: set[str] | None = None) -> Reading[dict]:
    """The facts the named system files hold, each naming the files it read as the study
    names them, so the record holds no machine path."""
    from myrmidon.engines.facts import data_dir_of, system_facts

    data = data_dir_of(ctx.engines)
    files = {"topology": _file(ctx, topology), "index": _file(ctx, index),
             "structure": _file(ctx, structure)}
    facts = system_facts({k: v for k, v in files.items() if v is not None}, data, rules)
    rel = ctx.workspace.relpath
    return Reading({k: f.model_copy(update={"read": [rel(Path(x)) for x in f.read]})
                    for k, f in facts.value.items()}, facts.unread)


def _resolve_protocol(ctx: ToolContext, params: InputSetApplyParams):
    """(inputset, method, resolution, findings) — no resolution means do not render; the
    findings may also be advisory."""
    from myrmidon.knowledge.inputsets import resolve

    if params.stage and not params.inputset:
        return _resolve_stage(ctx, params)
    if not params.inputset:
        return None, None, None, [Precondition(
            id="INPUTSET_NOT_FOUND", message="name the input set, or the mandate stage",
            needs=["inputset", "stage"])]
    store = get_protocol_store(ctx)
    try:
        inputset, wanted_ver = store.get_versioned(params.inputset)
    except KeyError:
        known = ", ".join(sorted(p.id for p in store.all())) or "none"
        return None, None, None, [
            Precondition(
                id="INPUTSET_NOT_FOUND",
                message=f"no inputset {params.inputset!r} in any layer; known: {known}",
                suggestion="find one with catalog_lookup",
            )
        ]
    if wanted_ver is not None and str(inputset.version) != wanted_ver:
        return inputset, None, None, [
            Precondition(
                id="INPUTSET_OTHER_VERSION",
                message=f"requested {inputset.id} at v{wanted_ver}; this machine has "
                f"v{inputset.version}",
                suggestion=f"use {inputset.id}@v{inputset.version}",
                needs=["inputset"],
            )
        ]
    method, findings = _method_for(ctx, params, inputset, store)
    if any(f.severity == "block" for f in findings):
        return inputset, None, None, findings
    reading = _facts(ctx, params, inputset, method)
    findings.extend(reading.findings("system"))
    resolution = resolve(inputset, params.overrides, method=method, facts=reading.value)
    return inputset, method, resolution, findings


def _renderers() -> dict[str, str]:
    return {suffix: renders for renders, (_, suffix) in rendered_files().items()}


def _resolve_stage(ctx: ToolContext, params: InputSetApplyParams):
    """(template, None, resolution, findings) for a mandate stage: the template of the
    engine the output's suffix names, compiled over the mandate and the system's facts."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.execution.gate import manifest_facts
    from myrmidon.execution.stage import compile_stage, expected_keys
    from myrmidon.knowledge.methods import (
        MethodStore,
        TemplateStore,
        effective_step_ps,
        methods_for,
        templates_for,
        with_inherited,
    )

    mandate = read_mandate(ctx.workspace)
    stage = mandate.method.stage(params.stage) if mandate is not None else None
    if stage is None:
        names = ", ".join(s.name for s in mandate.method.stages) if mandate else ""
        return None, None, None, [Precondition(
            id="MANDATE_STAGE_UNKNOWN",
            message=f"the mandate names no stage {params.stage!r}"
            + (f"; its stages: {names}" if names else "; write the mandate's stages first"),
            suggestion="a stage the mandate names, or inputset for a run outside them",
            needs=["stage"])]
    renders = _renderers().get(Path(params.output).suffix) if params.output else None
    store = TemplateStore.default()
    view = stage.model_dump(mode="json")
    found = [t for t in templates_for(view, store) if renders is None or t.renders == renders]
    if len(found) != 1:
        engines = ", ".join(sorted({t.engine for t in templates_for(view, store)})) or "none"
        return None, None, None, [Precondition(
            id="MANDATE_STAGE_TEMPLATE",
            message=f"stage {stage.name} ({stage.kind}, {stage.regime}) is told to: {engines}"
            + ("; name the file it renders: its suffix (.mdp, .inp, .dat) says which" if found
               else "; no template tells an engine this stage — run it with its own tool")
            + "; or omit stage to render a named input set outside the mandate",
            needs=["output"])]
    template = with_inherited(found[0], store)

    def system(kind: str, given: str | None) -> str | None:
        return given or system_file(ctx, mandate, kind)

    reading = read_facts(ctx, system("topology", params.topology), system("index", params.index),
                       params.structure)
    facts = reading.value
    facts |= _starting_facts(ctx, mandate, stage, template)
    facts |= manifest_facts(ctx, mandate)
    ff = facts.get("forcefield")
    methods = methods_for(mandate, MethodStore.default(), ff.value if ff else None)
    if methods.missing:
        return template, None, None, [Precondition(
            id="INPUTSET_METHOD_MISSING", message="; ".join(methods.missing),
            suggestion="a method for it goes in the site layer, ~/.config/myrmidon/methods/",
            needs=["topology"]), *reading.findings("system")]
    begins = mandate.method.starts_from(stage)
    stage, read, started = _ramp_from_run(
        ctx, stage, begins.name if begins else None,
        effective_step_ps(mandate, stage, template, methods, store)[0], template.ramp_hold_au)
    resolution = compile_stage(mandate, stage, template, templates=store, methods=methods,
                               facts=facts, overrides=params.overrides)
    if read is not None:  # the ramp's keys trace to the log they were read from
        for key in _from_run_keys(template, store):
            if key in resolution.values and resolution.origin.get(key) != "user":
                resolution.read[key] = read
    findings: list[Finding] = [Finding(id="STAGE_RAMP_FROM_RUN", message=started)] \
        if started else []
    findings.extend(reading.findings("system"))
    findings.extend(_seeded(ctx, stage, template, resolution))
    if params.overrides:
        from myrmidon.core.lineage import same_words, satisfies

        locked, _ = expected_keys(mandate, stage.name, template.engine, templates=store,
                                  methods=methods, facts=facts)
        broken = [f"{k} = {resolution.values[k]} (\"{said}\")"
                  for k, (constraint, said, _) in locked.items()
                  if resolution.origin.get(k) == "user"
                  and not satisfies(resolution.values[k], constraint)
                  and not same_words(resolution.values[k], constraint)]
        if broken:
            findings.append(Finding(
                id="MANDATE_LOCK_OVERRIDDEN",
                message=f"stage {stage.name}: {', '.join(broken)} breaks what the researcher "
                "locked; a job on this file is refused at submission",
                suggestion="drop the override"))
    return template, None, resolution, findings


def _seeded(ctx: ToolContext, stage, template, resolution) -> list[Finding]:
    """The stage's seed deck for this template's file placed in its resolution, its step
    kept (``execution/seed.py``)."""
    from myrmidon.engines.registry import adapter
    from myrmidon.execution.seed import deck_findings
    from myrmidon.knowledge.catalog import load
    from myrmidon.knowledge.methods import TemplateStore, timestep_key

    if stage.seed is None:
        return []
    catalog = load(template.engine)
    step = timestep_key(template, TemplateStore.default())
    return deck_findings(ctx.workspace, stage, rendered_files()[template.renders][0],
                         adapter(template.engine).read_values, catalog, resolution,
                         frozenset({catalog.identity(step[0])} if step else ()))


def _from_run_keys(template, store) -> set[str]:
    """The template's keys a render supplies from the run before (knowledge/methods.FROM_RUN)."""
    from myrmidon.knowledge.methods import FROM_RUN, flattened

    forms, _ = flattened(template, store)
    return {key for key, form in forms.items() if form.from_stage in FROM_RUN}


def _starting_facts(ctx: ToolContext, mandate, stage, template) -> dict:
    """What a render reads from the run its stage starts from: that its run left no state to
    restart from, and what the engine takes from the file that run's stage collected."""
    from myrmidon.core.stage_run import StageRun, StageRunError
    from myrmidon.engines.registry import adapter
    from myrmidon.knowledge.catalog import SystemFact
    from myrmidon.knowledge.methods import FRESH_START

    begins = mandate.method.starts_from(stage)
    try:
        run = StageRun.of(ctx.workspace, begins.name) if begins is not None else None
    except StageRunError:
        run = None
    facts: dict = {}
    own_first = run is None and begins is not None and begins.name == stage.name
    if own_first or (run is not None and run.file("restart") is None):
        facts[FRESH_START] = SystemFact(key=FRESH_START, value="yes", rule="starting_run")
    engine = adapter(template.engine)
    if engine.input_facts is not None:
        from myrmidon.core.lineage import latest_dataset

        dataset = latest_dataset(ctx.workspace, begins.name if begins is not None else None)
        if dataset is not None:
            facts |= engine.input_facts(ctx, ctx.workspace.resolve(dataset))
    return facts


def _ramp_from_run(ctx: ToolContext, stage, begins: str | None, step: float | None,
                   hold_au: float | None = None):
    """(the stage with its ramp started where the stage it starts from ended, the record of
    what was read, what to say): the final ionic temperature the engine log of that stage's
    latest collected run states, read only when the log is the one collected. The stage as
    it is, with why, while that stage has not run."""
    from myrmidon.core.mandate import Ramp
    from myrmidon.core.stage_run import StageRun, StageRunError
    from myrmidon.engines.facts import run_facts
    from myrmidon.execution.stage import ramp_started

    ramp = stage.temperature_k
    if not isinstance(ramp, Ramp) or (ramp.start_k is not None
                                      and ramp.rate_k_per_au is not None):
        return stage, None, ""
    if ramp.start_k is not None:
        return ramp_started(stage, ramp.start_k, step, hold_au), None, ""
    try:
        run = StageRun.of(ctx.workspace, begins) if begins else None
    except StageRunError:
        run = None
    if run is None:
        return stage, None, (f"stage {stage.name} ramps from where {begins} ended, "
                             f"and no run of {begins} has been collected: run and "
                             f"collect it first, or state the ramp's start_k")
    try:
        log = run.artifact("qm_log")
    except StageRunError as exc:
        return stage, None, (f"{exc}: the final ionic temperature the ramp starts from is "
                             "not read; state the ramp's start_k")
    path = ctx.workspace.root / log.path
    reading = run_facts(path.read_text(errors="replace"))
    if reading.unread:
        return stage, None, "; ".join(f.message for f in reading.findings(str(path)))
    start = reading.value.get("final_temperature_k")
    if start is None:
        return stage, None, f"{log.path} states no final ionic temperature to ramp from"
    started = ramp_started(stage, start, step, hold_au)
    read = {"rule": f"final ionic temperature of {begins}'s run",
            "files": [log.path], "sha256": log.sha256}
    return started, read, (
        f"stage {stage.name} ramps from {start:g} K, where {begins} ended "
        f"({log.path}), to {ramp.to_k:g} K at {started.temperature_k.rate_k_per_au:g} K per "
        "a.u. at the method's time step"
        + (f", reaching it {hold_au:g} a.u. before the stage ends and holding it" if hold_au
           else ", reaching it at the stage's last step"))


def _render_kind(resolution, output: str | None) -> str | None:
    """What to render: the input set says so, else the output suffix does.

    `None` means nothing is rendered — either because no output was asked for (the values
    are the answer) or because the input set declares `renders: none`.
    """
    if output is None or resolution.renders == "none":
        return None
    kind = resolution.renders or _renderers().get(Path(output).suffix)
    return kind if kind in rendered_files() else None


def _check_invariants(ctx: ToolContext, inputset, resolution, method=None,
                      stage: str | None = None):
    """The input set's or template's own rules, over the values it resolves to; a rule across
    a protocol's stages is the compiler's (``compile_mandate``, ``stage_prepare``)."""
    from myrmidon.knowledge.inputsets import evaluate_invariants

    own = [*inputset.invariants, *(method.invariants if method is not None else [])]
    return evaluate_invariants(own, {"": resolution.values}) if own else []


def inputset_apply_gate(ctx: ToolContext, params: InputSetApplyParams):
    warnings: list[Finding] = []
    checked = ["protocol_exists", "method"]
    inputset, method, resolution, findings = _resolve_protocol(ctx, params)
    if resolution is None:
        return findings, checked
    warnings.extend(findings)
    checked.append("required_parameters")
    # a ramp's keys come from the run it starts from: why they did not is what to act on
    ramp = next((f.message for f in findings if f.id == "STAGE_RAMP_FROM_RUN"), None)
    from_run_keys = set()
    if ramp is not None:
        from myrmidon.knowledge.methods import TemplateStore

        from_run_keys = _from_run_keys(inputset, TemplateStore.default())
    for key, how in resolution.missing.items():
        from_run = key in from_run_keys
        warnings.append(
            Precondition(
                id="INPUTSET_REQUIRED_PARAM_MISSING",
                message=f"{inputset.id} does not supply {key!r} and it was not given: "
                f"{how}",
                assumption=f"rendering without {key} would leave the engine to default it",
                suggestion=ramp if from_run else f"confirm {key} and pass it in overrides",
            )
        )
    checked.append("renderer")
    kind = _render_kind(resolution, params.output)
    if kind is None and params.output is not None:
        # An input set that renders no file cannot be written into one, and the message says
        # what to do instead rather than what is missing.
        if resolution.renders == "none":
            message = (
                f"{inputset.id} renders no file — it states values; catalog_lookup with "
                "its id gives them with their origins and sources."
            )
        else:
            message = (
                ".mdp, CPMD input and fit input files are rendered; declare the "
                "inputset's `renders` or give the output an .mdp/.inp/.dat suffix."
            )
        warnings.append(
            Precondition(
                id="INPUTSET_RENDERER_UNSUPPORTED", message=message, needs=["output"]
            )
        )
    checked.append("invariants")
    for result in _check_invariants(ctx, inputset, resolution, method,
                                    params.stage if not params.inputset else None):
        if result.status == "violated":
            warnings.append(
                Precondition(
                    id=result.id,
                    message=f"{result.message} ({result.detail})",
                    suggestion="set the values the rule names so that it holds",
                )
            )
        elif result.status == "deferred":
            warnings.append(
                Finding(
                    id=result.id,
                    message=f"{result.message} — cannot be checked yet: {result.detail}",
                )
            )
    checked.append("overrides")
    deviations = resolution.overrides
    if deviations:
        detail = "; ".join(f"{k}: {v['inputset']} -> {v['user']}" for k, v in deviations.items())
        warnings.append(
            Finding(
                id="INPUTSET_VALUE_OVERRIDDEN",
                message=f"{len(deviations)} validated value(s) of {inputset.id} replaced: "
                + detail,
                assumption="the inputset's validated value would be silently replaced",
            )
        )
    return warnings, checked


#: the artifact kind each rendered file is
def _rendered_kinds() -> dict[str, str]:
    return {renders: kind for renders, (kind, _) in rendered_files().items()}


def _rendered_kind(ctx, params: dict) -> str | None:
    """The kind of file the call would render; None when nothing would be written or the
    set is unknown."""
    from myrmidon.knowledge.inputsets import resolve

    if params.get("stage") and not params.get("inputset"):
        output = params.get("output")
        renders = _renderers().get(Path(output).suffix) if output else None
        return _rendered_kinds().get(renders) if renders else None
    try:
        inputset = get_protocol_store(ctx).get(str(params.get("inputset", "")))
    except (KeyError, AttributeError):
        return None
    kind = _render_kind(resolve(inputset, dict(params.get("overrides") or {})),
                        params.get("output"))
    return _rendered_kinds().get(kind) if kind else None


@tool(
    "inputset_apply",
    description="Render a run-parameter file, recording where every value came from (the set, "
                "the system, or you); a stage's input complete, for a run outside the stages an "
                "input set. stage_prepare renders every file of a stage in one call. Never write "
                "an .mdp by hand.",
    tags={"knowledge", "inputsets", "files"},
    contract=Contract(produces=(Produces(kind_of=_rendered_kind),)),
)
def inputset_apply(ctx: ToolContext, params: InputSetApplyParams) -> Observation:
    precheck(ctx, inputset_apply_gate(ctx, params)[0])
    from myrmidon.core.mandate import read_mandate
    from myrmidon.engines.registry import StageRender, adapter_rendering

    inputset, method, resolution, findings = _resolve_protocol(ctx, params)
    if resolution is None:  # the gate already refused; belt and braces
        return refused(findings)
    method_tag = f"{method.id}@v{method.version}" if method is not None else None

    root = ctx.workspace.root
    rendered_stage = bool(params.stage and not params.inputset)
    origins = list(resolution.origin.values())
    from_system = sum(1 for v in origins if v.startswith("system:"))
    from_user = sum(1 for v in origins if v == "user")
    # the rest is the knowledge's: an input set's, or a stage's template, method and terms
    from_protocol = len(origins) - from_system - from_user
    source = ("the mandate's stage, its templates and method" if rendered_stage
              else "the input sets")
    if params.output is None:
        # Resolve only: the values with their origins are the answer, and nothing is
        # written. An input set whose `renders` is "none" has no other way to be read —
        # a box clearance or a QM padding is a value a tool takes as a parameter, not a
        # line in a file — and reading one is still a call the ledger records.
        invariants = _check_invariants(ctx, inputset, resolution, method,
                                       params.stage if rendered_stage else None)
        return Observation(
            ok=True,
            summary=f"{inputset.id} v{inputset.version} resolves to "
            f"{len(resolution.values)} value(s), {from_protocol} from {source}, "
            f"{from_system} read from the system, {from_user} from you; nothing written.",
            pitfalls=inputset.pitfalls,
            inputset=inputset.id,
            protocol_version=inputset.version,
            method=method_tag,
            renders=inputset.renders,
            invariants=[r.model_dump() for r in invariants],
            values=resolution.values,
            origin=resolution.origin,
            owner=resolution.owner,
            overrides=resolution.overrides,
            additions=resolution.additions,
            sources=[InputSetSource(**s.model_dump()) for s in resolution.sources],
        )

    target = (root / params.output).resolve()
    if not str(target).startswith(str(root) + "/"):
        return failed("FILE_OUTSIDE_STUDY",
                      f"refused: '{params.output}' escapes the workspace",
                      "set output to a path inside the study")
    link = symlink_component(root, params.output)
    materialized = None
    if link is not None:
        if not params.materialize:
            return failed(
                "FILE_THROUGH_SYMLINK",
                f"refused: '{params.output}' goes through the symlink "
                f"{ctx.workspace.relpath(link)} -> {link.resolve()}; writing would change "
                "the shared target. materialize=true replaces the link with a private copy.",
                "set materialize=true")
        materialized = materialize_symlink(link)
        target = (root / params.output).resolve()

    label = f"{inputset.id} v{inputset.version}" + (
        f" with {method.id} v{method.version}" if method is not None else "") + (
        f" for stage {params.stage}" if rendered_stage else "")
    header = [
        "written by myrmidon inputset_apply — do not edit by hand",
        f"inputset: {label}",
        "each value names its origin; the machine-readable map is in "
        f"{target.name}.myrmidon.json",
    ]
    kind = _render_kind(resolution, params.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    # an input set supplies the method, never the system: a stage's file takes the rest from
    # what the system holds, as its engine says
    engine = adapter_rendering(kind)
    mandate = read_mandate(ctx.workspace) if rendered_stage else None
    extra: dict = {}
    render_findings: list[Finding] = []
    if mandate is not None and engine.stage_text is not None:
        files = {k: ctx.workspace.resolve(path) for k in (engine.qm.kinds if engine.qm else ())
                 if (path := system_file(ctx, mandate, k, params.stage))}
        seed = mandate.method.stage(params.stage).seed
        deck = seed.deck(_rendered_kinds()[kind]) if seed is not None else None
        if deck is not None and deck.pin is not None:  # the deck the stage is compiled on
            files["seed"] = ctx.workspace.resolve(deck.pin.path)
        text = engine.stage_text(StageRender(
            mandate.method.stage(params.stage), resolution.values, resolution.origin, header,
            files))
        target.write_text(text.text)
        extra = text.sidecar
        render_findings = text.findings
        findings = [*findings, *render_findings]
    else:
        target.write_text(engine.render(resolution.values, resolution.origin, header))

    invariants = _check_invariants(ctx, inputset, resolution, method,
                                   params.stage if rendered_stage else None)
    sidecar = target.with_name(target.name + ".myrmidon.json")
    sidecar.write_text(
        json.dumps(
            {
                "inputset": inputset.id,
                "protocol_version": inputset.version,
                "stage": params.stage if rendered_stage else None,
                "method": method_tag or resolution.method,
                "renders": kind,
                "values": resolution.values,
                "origin": resolution.origin,
                "evidence": {k: v.model_dump() for k, v in resolution.evidence.items()},
                "owner": resolution.owner,
                "overridden": resolution.overridden,
                "read": resolution.read,
                "engine_defaults": resolution.engine_defaults,
                "overrides": resolution.overrides,
                "invariants": [r.model_dump() for r in invariants],
                "sources": [s.model_dump(exclude_none=True) for s in resolution.sources],
                "written_by": "inputset_apply",
                **extra,
            },
            indent=1,
            sort_keys=True,
        )
    )

    blocking = [f for f in render_findings if isinstance(f, Precondition)]
    if blocking:
        return refused([*blocking, *(f for f in render_findings if f not in blocking)],
            summary="Rendered inputs retain blocking engine findings; preparation is incomplete",
            sidecar=ctx.workspace.relpath(sidecar),
            artifacts=[ArtifactRef.from_path(target, _rendered_kinds()[kind], root=root),
                       ArtifactRef.from_path(sidecar, "provenance", root=root)])

    note = (
        f" (replaced symlink {ctx.workspace.relpath(link)} with a private copy of "
        f"{materialized})" if materialized else ""
    )
    # An input set names the failures that shaped it, so they arrive when the recipe is
    # chosen rather than after the run has crashed. Each is a finding id a gate or
    # diagnostic raises with its full text when it fires.
    traps = (
        f" Known ways this recipe fails: {', '.join(inputset.pitfalls)}."
        if inputset.pitfalls else ""
    )
    # how the run starts, read from the structure it starts from: said, so nobody counts
    # the file's columns to learn it
    key = next((k for k in resolution.read if canonical(k) == "continuation"
                and str(resolution.origin.get(k, "")).startswith("system:")), None)
    begins = ""
    if key is not None:
        start = resolution.read[key]
        moving = str(resolution.values.get(key, "")).lower() == "yes"
        where = ", ".join(start.get("files") or []) or "the structure"
        begins = (f" The run continues from the velocities {where} carries." if moving else
                  f" {where} carries no velocities: the run draws them at its temperature.")
    return Observation(
        ok=True,
        summary=f"Wrote {ctx.workspace.relpath(target)} from {label}: "
        f"{from_protocol} value(s) from {source}, {from_system} read from the system, "
        f"{from_user} from you{note}.{begins}{traps}",
        pitfalls=inputset.pitfalls,
        inputset=inputset.id,
        protocol_version=inputset.version,
        method=method_tag,
        renders=kind,
        invariants=[r.model_dump() for r in invariants],
        values=resolution.values,
        origin=resolution.origin,
        owner=resolution.owner,
        overrides=resolution.overrides,
        additions=resolution.additions,
        sources=[InputSetSource(**s.model_dump()) for s in resolution.sources],
        sidecar=ctx.workspace.relpath(sidecar),
        findings=[f for f in findings if f.severity != "block"],
        artifacts=[
            ArtifactRef.from_path(target, _rendered_kinds()[kind], root=root),
            ArtifactRef.from_path(sidecar, "provenance", root=root),
        ],
        # the rendered file's parent in the ledger: the input set's bytes it came from
        refs=[inputset_ref(inputset.id, inputset.version, inputset.sha256),
              *([f"stage:{params.stage}"] if rendered_stage else [])],
        # where each value came from and why is in the sidecar beside the file
        quiet={"origin", "owner", "sources"},
    )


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
    if begins is not None and begins.kind == "force_matching":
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
    description="Prepare a mandate stage's engine inputs and checks, with value provenance, "
    "on its seed's decks where it has them; a compiled seed (a tpr, a complete CPMD input) "
    "is copied as approved, overrides set as recorded edits. overrides set any engine key, "
    "section or block.",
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
    if stage.seed is not None and stage.seed.compiled:
        if any((params.structure, params.topology, params.index, params.restraint_reference,
                params.max_warn)):
            return _refused("a compiled seed carries its own system: structure, topology, "
                            "index and restraints are its tpr's; revise the seed to change "
                            "them", "SEED_SYSTEM_COMPILED", [],
                            "set its engine keys with overrides")
        obs = prepare_compiled(ctx, stage, params.overrides,
                               _prepare_findings(ctx, mandate, stage, None))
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
    from myrmidon.execution.stage import rendered_by_stage
    from myrmidon.knowledge.methods import protocol_of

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
        "until a finding, refusal or a run that did not finish stops the walk")
    wait_seconds: int | None = Field(
        default=None, ge=0, le=WALK_SECONDS, description="seconds this call waits in all; "
        f"unset, none for one stage and {WALK_SECONDS} through several")
    walltime_min: int | None = Field(
        default=None, ge=1, description="scheduler time limit; unset, sized from the stage's "
        "length at the pace measured on this machine, within what the partition grants. "
        "Required for what no template prices: a task, a compiled seed")
    cores: int | None = Field(
        default=None, ge=1, description="cores to divide among the engine's ranks and threads; "
        "unset, one node of the partition, which is what a whole-node partition bills")
    partition: str | None = Field(default=None, description="scheduler partition for this run "
                                  "(default: the machine config's)")
    account: str | None = Field(default=None, description="scheduler account to bill for this "
                                "run, instead of the machine config's")
    fit_mode: Literal["both", "charges", "bonded"] = Field(
        default="both", description="a force_matching stage: what it fits, charges (DRESP), "
        "bonded parameters, or both; a stage that states its fit_mode runs that")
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
        "says the stage reads (trajectory, restart, geometry, ...); the rest are resolved. "
        "A seeded stage's supplied files hold only at their approved bytes or recorded edits")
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
        inputs = {k: v for k, v in inputs.items()
                  if k in run_kinds() or k.startswith(COMPANION) or k in self.inputs}
        files = {k: ctx.workspace.resolve(v) for k, v in inputs.items()}
        _, node = ctx.config.compute.billing(self.partition)
        cores = self.cores or node.cores_per_node
        layout_reading = engine.layout_facts(files, stage)
        found = engine.resolve_layout(cores, layout_reading.value)
        # a compiled seed's layout is its own to fit: no smaller one is compiled for it
        capacity = [Precondition(id="STAGE_LAYOUT_CAPACITY", needs=["cores"], message=(
            f"stage {stage.name}'s layout takes {found.cores} cores, given {cores}"))
                    ] if found.cores > cores and stage.seed and stage.seed.compiled else []
        minutes, why = self.walltime_min, ""
        if minutes is None and not _unpriced(stage):  # nothing it runs has a pace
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
                                    for f in [*capacity, *found.findings, *frame_findings,
                                              *input_findings,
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
                             suggestion="the engine's binary in the machine config "
                             "(myrmidon doctor)")]
    files = {k: ctx.workspace.resolve(v) for k, v in params.inputs.items()}
    if (stage.seed is not None and stage.seed.compiled
            and (params.continue_run or params.extend_ps or params.snapshot or params.frames
                 or params.fit_mode != "both")):
        return [Precondition(id="SEED_TRANSFORMATION_UNAVAILABLE",
            suggestion="no continuation, extension, snapshot or frame overrides; a revised "
                       "seed instead",
            message="a compiled seed carries its own initialization")]
    unknown = sorted(k for k in set(files) - run_kinds() if not k.startswith(COMPANION))
    prepared = stage_files(ctx.workspace, stage.name)  # a companion other than these is given
    seeded = companion_findings(ctx.workspace, stage, files, {
        k: v for k, v in params.inputs.items() if k.startswith(COMPANION) and v != prepared.get(k)})
    if _unpriced(stage) and params.walltime_min is None:
        seeded.append(Precondition(id="STAGE_WALLTIME_REQUIRED", needs=["walltime_min"],
                                   message=f"stage {stage.name} runs what no template prices "
                                   "(an engine task, a compiled seed): state its walltime_min"))
    if seeded:
        return seeded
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
            suggestion="leave fit_mode out")]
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
    description="Run an approved stage, or walk stages with through. A task or a compiled seed "
    "needs walltime_min; a compiled seed runs its approved bytes, its execution edits recorded. "
    "Returns job_id; job_status retains logs/errors and file_read reads them.",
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
    placed = stage_companions(ctx.workspace, stage, files, Path(job.spec.cwd))
    job.artifacts += placed
    if placed and job.spec.receipt_inputs:  # what the node reads is hashed, companions too
        job.spec.receipt_inputs = [*job.spec.receipt_inputs,
                                   *(str(ctx.workspace.resolve(a.path)) for a in placed)]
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


def _unpriced(stage) -> bool:
    """A stage no template prices: an engine task, or a compiled seed."""
    return stage.kind == "task" or (stage.seed is not None and stage.seed.compiled)


def _stopping(obs: Observation) -> bool:
    """Whether a step of a walk is a judgment point: it failed, was refused or waits, or it
    carries a finding that stops a call or is the researcher's to accept."""
    return not obs.ok or any(f.severity in ("block", "warn") for f in obs.findings)


def _stop(code: str, message: str, hint: str) -> Observation:
    """A stage the walk does not carry on by itself: why, and the calls that follow."""
    return Observation(ok=False, summary=message,
                       error=ToolError(code=code, message=message, hint=hint))


def _inspected(ctx: ToolContext, stage: str, submission: str) -> bool:
    """Whether the stage's run was inspected since the call that submitted it."""
    after = False
    for ev in ctx.workspace.ledger.events():
        after = after or ev.event_id == submission
        if after and ev.tool == "stage_inspect" and ev.params.get("stage") == stage:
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
    held at the gate. A run is inspected once, whoever collected it, and the stage's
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
            f"stage_inspect stage={name} for the cause; then stage_run stage={name} alone, "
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
    theirs = []  # what the collection left the researcher to accept, said once the stage is done
    if not current or run.state in LIVE:
        left = max(0, int(deadline - time.monotonic()))
        status = REGISTRY.call("job_status", ctx, {"job_id": job_id, "wait_seconds": left})
        if not status.ok:
            return f"{name}: its job {job_id} did not end as a run", status, None
        if status.state in ("QUEUED", "RUNNING", "UNKNOWN"):
            return f"{name}: job {job_id} {str(status.state).lower()}", None, job_id
        theirs = [f for f in status.findings if f.severity == "warn"]
    if current and run.state not in LIVE and not _inspected(ctx, name, submission):
        # collected before this walk (a job_status, the runner): what it left stands too
        collected = ctx.workspace.ledger.get(run.source_event)
        theirs = [f for f in (collected.findings if collected else []) if f.severity == "warn"]
    said = ""
    if not _inspected(ctx, name, submission):
        inspected = REGISTRY.call("stage_inspect", ctx, {"stage": name})
        if _stopping(inspected):
            return f"{name}: stopped at its inspection", inspected, None
        said = getattr(inspected, "headline", "") or ""
    measured = []
    done = set(run.measured) if current else set()
    for deliverable in mandate.deliverables:
        if deliverable.over != name or deliverable.name in done:
            continue
        result = REGISTRY.call("observable_measure", ctx, {"deliverable": deliverable.name})
        if _stopping(result):
            return f"{name}: stopped measuring {deliverable.name}", result, None
        measured.append(deliverable.name)
    line = (f"{name}: " + (f"job {job_id} collected" if job_id else "collected")
            + (f" ({said})" if said else "")
            + (f", measured {', '.join(measured)}" if measured else ""))
    if theirs:  # whether the next stage starts from this one is the scientist's to say
        stopped = _stop("STAGE_COLLECTED_WITH_A_FINDING", f"stage {name} is collected and "
                        "its run left a finding to decide on before the walk goes on: "
                        + "; ".join(f.message for f in theirs),
                        "stage_run with stage (and through) set from the next stage goes "
                        f"on from it; stage_run stage={name} alone runs this one again")
        stopped.findings = theirs
        return line, stopped, None
    return line, None, None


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


class JobIdParams(BaseModel):
    job_id: str = Field(description="id returned by an async submission tool")


class JobStatusParams(JobIdParams):
    wait_seconds: int = Field(
        default=0,
        ge=0,
        le=600,
        description="block up to this long, returning as soon as the job reaches a "
        "terminal state. USE THIS (e.g. 60-300) instead of polling in a loop — each "
        "poll otherwise costs a full model turn.",
    )


@tool(
    "job_status",
    description="One tracked job: its state and progress while it runs; once ended, the same call "
                "collects it (outputs hashed into the ledger, or the log's last lines and the "
                "scheduler's word on a failure). Pass wait_seconds to block until it ends instead "
                "of polling turn by turn.",
    tags={"jobs"},
)
def job_status(ctx: ToolContext, params: JobStatusParams) -> Observation:
    try:
        record, state, exit_code, changed = refresh(ctx, params.job_id)
    except JobNotFoundError as exc:
        return _unknown(exc)
    if params.wait_seconds and not state.terminal:
        deadline = time.monotonic() + params.wait_seconds
        # first look soon, then back off to every 5 s: a job that ends in half a second is
        # collected at once, and a scheduler is asked a handful of times more at most
        interval = 0.2
        while time.monotonic() < deadline and record.meta.get('refresh_status') != 'failed':
            time.sleep(min(interval, max(0.1, deadline - time.monotonic())))
            interval = min(5.0, interval * 2)
            record, state, exit_code, moved = refresh(ctx, params.job_id)
            changed = changed or moved
            if state.terminal:
                break
    if state.terminal:
        return collected(ctx, params.job_id, state, exit_code)

    progress, line = run_progress(record)
    status = f"is {state.value}"
    if record.meta.get('refresh_status') == 'failed':
        status = f"last known {state.value}; refresh failed: {record.meta['refresh_error']}"
    obs = Observation(
        ok=True,
        summary=f"{params.job_id} {status}" + (f", {line}" if line else ""),
        job_id=params.job_id,
        state=state.value,
        exit_code=exit_code,
        progress=progress,
        core_h_estimate=record.meta.get("core_h_estimate"),
    )
    # A poll that found nothing new is not an event: on a long campaign unchanged polls
    # would otherwise be most of the ledger, burying the calls that mattered.
    # One that did see a change is still a look, not an action, so it is recorded as an
    # observation: the summary counts it apart from the work.
    obs.record = changed
    obs.kind = "observe"
    return obs


def _unknown(exc: JobNotFoundError) -> Observation:
    """A job id the study's job store does not hold."""
    return failed("JOB_NOT_FOUND", str(exc), "job_id: the id a submission returned")


def collected(ctx: ToolContext, job_id: str, state: JobState,
              exit_code: int | None) -> Observation:
    """A job that has ended, collected exactly once into the ledger.

    The first look after the end is the collection — a ``call`` event carrying the
    artifacts (they are in the ledger because *this* call is the one that finds out).
    Every later look returns the same outcome as an observation.
    """
    store = open_jobstore(ctx.workspace)
    record = store.get(job_id)
    already = bool(record.meta.get("collected"))
    obs = collect_job(ctx, record, state, exit_code)
    _held_to_receipt(ctx, obs, record)
    for key, value in (
        ("job_id", job_id), ("state", state.value), ("exit_code", exit_code),
        ("core_h_estimate", record.meta.get("core_h_estimate")),
    ):
        if getattr(obs, key, None) in (None, ""):
            setattr(obs, key, value)
    if not obs.summary.startswith(job_id):
        obs.summary = f"{job_id} {state.value.lower()}: {obs.summary}"
    if already:
        obs.kind, obs.record = "observe", False
    else:
        store.set_meta(job_id, collected=True)
        obs.kind, obs.record = "call", True
        # the job's outputs were made from what its submission read: the ledger's edge
        # from a run's files back to its inputs is this event naming that call
        if record.meta.get("event_id"):
            obs.refs = [*obs.refs, f"{COLLECTS}{record.meta['event_id']}"]
    return obs


def _held_to_receipt(ctx: ToolContext, obs: Observation, record) -> None:
    """The job's node receipt against the inputs its submission hashed: a file that changed
    before the engine read it — other than into what a job this one waited on wrote, by its
    collection in the ledger — ran an experiment nobody approved, so the result is refused."""
    moved, execution = receipt.changed(record.spec.receipt, record.meta.get("input_hashes", {}))
    if execution:
        obs.execution = execution
    if moved:
        written = _written_by(ctx, record.meta.get("after") or [])
        moved = {p: sha for p, sha in moved.items()
                 if written.get(str(Path(p).resolve())) != sha}
    if not moved:
        return
    names = ", ".join(ctx.workspace.relpath(Path(p)) for p in sorted(moved))
    refusal = Precondition(
        id="RECEIPT_INPUT_CHANGED",
        message=f"{names} changed between the submission and the job's start on the node: "
        "the run read other bytes than the ones the call was checked and booked against",
        suggestion="build the input again and submit it anew; the run's files are kept but "
        "not accepted")
    obs.ok = False
    obs.findings = [refusal, *obs.findings]
    obs.error = ToolError(code=refusal.id, message=refusal.message, hint=refusal.suggestion)
    obs.summary = f"{record.job_id} not accepted: {refusal.message}"


def _written_by(ctx: ToolContext, jobs: list[str]) -> dict[str, str]:
    """absolute path -> hash, for what the given jobs wrote as their collections recorded
    it; a job that has ended uncollected is collected first, so the ledger can say."""
    if not jobs:
        return {}
    for job_id in jobs:
        rec, state, _, _ = refresh(ctx, job_id)
        if state.terminal and not rec.meta.get("collected"):
            REGISTRY.call("job_status", ctx, {"job_id": job_id})
    root = Path(ctx.workspace.root)
    out = {}
    for event in ctx.workspace.ledger.events():
        if event.tool == "job_status" and event.ok and event.params.get("job_id") in jobs:
            for art in event.outputs:
                path = Path(art.path) if Path(art.path).is_absolute() else root / art.path
                out[str(path.resolve())] = art.sha256
    return out


@tool(
    "job_cancel",
    description="Cancel a tracked job (best effort).",
    tags={"jobs"},
)
def job_cancel(ctx: ToolContext, params: JobIdParams) -> Observation:
    store = open_jobstore(ctx.workspace)
    try:
        record = store.get(params.job_id)
    except JobNotFoundError as exc:
        return _unknown(exc)
    if record.state.terminal:
        return failed("JOB_ALREADY_ENDED", f"{params.job_id} already {record.state.value}",
                      "job_status: what the job left", job_id=params.job_id,
                      state=record.state.value)
    booked_on(ctx.backend, record).cancel(record.handle, record.spec)
    store.update(params.job_id, JobState.CANCELLED)
    return Observation(
        ok=True,
        summary=f"{params.job_id} cancelled",
        job_id=params.job_id,
        state=JobState.CANCELLED.value,
    )
