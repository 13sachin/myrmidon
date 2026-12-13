"""A stage's engine files before its run: an input set or a protocol stage rendered into an
engine file, every value naming its origin (the set, the method, the system or the caller),
and a protocol stage prepared in one step — its QM region partitioned, each of its files
rendered, its restraints held, its run input compiled — the library behind
``inputset_apply`` and ``stage_prepare``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from myrmidon.core.artifacts import ArtifactRef, consumed_inputs, fresh_path
from myrmidon.core.contracts import Contract, Produces, includes_of
from myrmidon.core.contracts import canonical as artifact_kind
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.lineage import (
    RECOVERY_CANDIDATE,
    RECOVERY_CANDIDATE_PREFIX,
    RECOVERY_MANIFEST,
    check_recovery_hashes,
    latest_outputs,
    recovery_directory,
    recovery_evidence,
    recovery_publication,
    stage_parameters,
)
from myrmidon.core.observation import (
    InputSetSource,
    Observation,
    ToolError,
    failed,
    inputset_ref,
    refused,
)
from myrmidon.core.provenance import CALL_EVENT, ProvenanceEvent, collection_event_id
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun, StageRunError
from myrmidon.core.tool import ToolContext, knowledge_refs, precheck, recorded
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
    adapter,
    adapter_with,
    adapters,
    qm_partitioner,
    rendered_files,
    run_kinds,
)
from myrmidon.execution.qm_region import partition_region, preparation_request
from myrmidon.execution.seed import (
    COMPANION,
    place_companions,
    prepare_compiled,
    seed_deck_findings,
)
from myrmidon.knowledge.catalog import canonical
from myrmidon.knowledge.methods import TemplateStore, templates_for


class InputSetRequest(BaseModel):
    """One engine file rendered from an input set or a protocol stage."""

    inputset: str = Field(default="", description="an input set's id, for a run outside the "
                          "protocol's stages; empty renders the protocol stage ``stage``")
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
        description="study-relative path to write, e.g. '02_run/nvt.mdp'; omitted, every "
        "value is resolved with its origin and sources and nothing is written")
    stage: str | None = Field(
        default=None,
        description="a stage the study's protocol names: its file is compiled from the "
        "stage's physical terms, the force field's method and the system's facts, whatever "
        "input set is named. The output's suffix names the engine (.mdp, .inp); topology and "
        "index default to the protocol's")
    overrides: dict = Field(
        default_factory=dict,
        description="parameters set by the caller, each recorded as origin 'user' (a changed "
        "value as INPUTSET_VALUE_OVERRIDDEN), and what the input set lists as "
        "required_from_user")
    materialize: bool = Field(
        default=False,
        description="if the output path goes through a symlink, replace that link with a "
        "private real copy before writing")

    def sized(self, ctx: ToolContext) -> InputSetRequest:
        """A stage the study's protocol names is rendered from the protocol, whatever input
        set the call also names: its physical terms, not a set's, are what is approved."""
        if not (self.stage and self.inputset):
            return self
        spec = read_protocol(ctx.workspace)
        if spec is None or spec.stage(self.stage) is None:
            return self
        return self.model_copy(update={"inputset": ""})


class StagePrepareRequest(BaseModel):
    """A protocol stage's engine inputs, compiled in one step."""

    stage: str = Field(description="a stage the study's protocol names")
    recovery: bool = Field(default=False, description="publish inputs for the "
                           "assigned stopped attempt; give only stage with recovery=true")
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
    overrides: dict = Field(default_factory=dict, description="engine keys set by the caller, "
                            "each recorded as origin 'user'; every other value is the "
                            "protocol's, the method's or the system's. A CPMD key is "
                            "'&SECTION/KEYWORD' with its value lines as one string (a block's "
                            "body, an &ATOMS sub-block); true for a keyword alone")
    max_warn: int = Field(default=0, description="warnings the compile of the run input may "
                          "suppress: each is a physics decision")


def get_protocol_store(ctx: ToolContext):
    from myrmidon.knowledge.inputsets import InputSetStore

    if ctx.inputsets is not None:
        return ctx.inputsets
    return InputSetStore.default()


def _file(ctx: ToolContext, path: str | None) -> Path | None:
    from myrmidon.engines.inputs import resolve_in_ws

    if not path:
        return None
    real = resolve_in_ws(ctx, path)
    return real if real.is_file() else None


def _covers(method, forcefield: str) -> bool:
    return any(forcefield.lower().startswith(p.lower()) for p in method.forcefields)


def _method_for(ctx: ToolContext, params, inputset, store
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


def _facts(ctx: ToolContext, params, inputset, method) -> Reading[dict]:
    """The keys the purpose reads from the system, read from the files the call names."""
    rules = {spec.from_system for layer in (inputset, method) if layer is not None
             for spec in layer.parameters.values() if spec.from_system}
    if not rules:
        return Reading({})
    return read_facts(ctx, params.topology, params.index, params.structure, rules)


def read_facts(ctx: ToolContext, topology: str | None, index: str | None,
               structure: str | None, rules: set[str] | None = None,
               stage=None, stages: Sequence[str] = ()) -> Reading[dict]:
    """The facts the named system files hold, each naming the files it read as the study
    names them, so the record holds no machine path; with ``stage``, also those of the files
    its QM region's partition wrote among the protocol's ``stages`` (the QM atoms a coupled
    run counts first)."""
    from myrmidon.engines.facts import data_dir_of, system_facts
    from myrmidon.execution.gate import partition_files

    data = data_dir_of(ctx.engines)
    files = {"topology": _file(ctx, topology), "index": _file(ctx, index),
             "structure": _file(ctx, structure)}
    files = {**partition_files(ctx, stage, stages), **files}
    facts = system_facts({k: v for k, v in files.items() if v is not None}, data, rules)
    rel = ctx.workspace.relpath
    return Reading({k: f.model_copy(update={"read": [rel(Path(x)) for x in f.read]})
                    for k, f in facts.value.items()}, facts.unread)


def _resolve_protocol(ctx: ToolContext, params, rules: Sequence = ()):
    """(inputset, method, resolution, findings) — no resolution means do not render; the
    findings may also be advisory."""
    from myrmidon.knowledge.inputsets import resolve

    if params.stage and not params.inputset:
        return _resolve_stage(ctx, params, rules)
    if not params.inputset:
        return None, None, None, [Precondition(
            id="INPUTSET_NOT_FOUND", message="name the input set, or the protocol stage",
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


def _resolve_stage(ctx: ToolContext, params, rules: Sequence):
    """(template, None, resolution, findings) for a protocol stage: the template of the
    engine the output's suffix names, compiled over the spec and the system's facts."""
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

    spec = read_protocol(ctx.workspace)
    stage = spec.stage(params.stage) if spec is not None else None
    if stage is None:
        names = ", ".join(s.name for s in spec.stages) if spec else ""
        return None, None, None, [Precondition(
            id="MANDATE_STAGE_UNKNOWN",
            message=f"the protocol names no stage {params.stage!r}"
            + (f"; its stages: {names}" if names else "; protocol_write its stages first"),
            suggestion="a stage the protocol names, or inputset for a run outside them",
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
            + "; or omit stage to render a named input set outside the protocol",
            needs=["output"])]
    template = with_inherited(found[0], store)

    def system(kind: str, given: str | None) -> str | None:
        return given or system_file(ctx, spec, kind)

    reading = read_facts(ctx, system("topology", params.topology), system("index", params.index),
                         system("structure", params.structure),
                         stage=stage, stages=[s.name for s in spec.stages])
    facts = reading.value
    facts |= _starting_facts(ctx, spec, stage)
    facts |= manifest_facts(ctx, spec)
    ff = facts.get("forcefield")
    methods = methods_for(spec, MethodStore.default(), ff.value if ff else None)
    if methods.missing:
        return template, None, None, [Precondition(
            id="INPUTSET_METHOD_MISSING", message="; ".join(methods.missing),
            suggestion="a method for it goes in the site layer, ~/.config/myrmidon/methods/",
            needs=["topology"]), *reading.findings("system")]
    begins = spec.starts_from(stage)
    stage, read, started = _ramp_from_run(
        ctx, stage, begins.name if begins else None,
        effective_step_ps(list(rules), stage, template, methods, store)[0],
        template.ramp_hold_au)
    resolution = compile_stage(spec, stage, template, templates=store, methods=methods,
                               facts=facts, overrides=params.overrides, rules=list(rules))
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

        locked, _ = expected_keys(spec, list(rules), stage.name, template.engine,
                                  templates=store, methods=methods, facts=facts)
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


def _starting_facts(ctx: ToolContext, spec, stage) -> dict:
    """What a render reads from the run its stage starts from: that its run left no state to
    restart from."""
    from myrmidon.core.stage_run import StageRun, StageRunError
    from myrmidon.knowledge.catalog import SystemFact
    from myrmidon.knowledge.methods import FRESH_START

    begins = spec.starts_from(stage)
    try:
        run = StageRun.of(ctx.workspace, begins.name) if begins is not None else None
    except StageRunError:
        run = None
    facts: dict = {}
    own_first = run is None and begins is not None and begins.name == stage.name
    if own_first or (run is not None and run.file("restart") is None):
        facts[FRESH_START] = SystemFact(key=FRESH_START, value="yes", rule="starting_run")
    return facts


def _ramp_from_run(ctx: ToolContext, stage, begins: str | None, step: float | None,
                   hold_au: float | None = None):
    """(the stage with its ramp started where the stage it starts from ended, the record of
    what was read, what to say): the final ionic temperature the engine log of that stage's
    latest collected run states, read only when the log is the one collected. The stage as
    it is, with why, while that stage has not run."""
    from myrmidon.core.simulation import Ramp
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
    """The input set's or template's own rules, over the values it resolves to."""
    from myrmidon.knowledge.inputsets import evaluate_invariants

    own = [*inputset.invariants, *(method.invariants if method is not None else [])]
    return evaluate_invariants(own, {"": resolution.values}) if own else []


def inputset_apply_gate(ctx: ToolContext, params, rules: Sequence = ()):
    """(what stops the render or is worth saying of it, what was checked)."""
    warnings: list[Finding] = []
    checked = ["protocol_exists", "method"]
    inputset, method, resolution, findings = _resolve_protocol(ctx, params, rules)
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
                ".mdp and CPMD input files are rendered; declare the inputset's "
                "`renders` or give the output an .mdp/.inp suffix."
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


def rendered_kind(ctx, params: dict) -> str | None:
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


@recorded("inputset_apply", contract=Contract(produces=(Produces(kind_of=rendered_kind),)))
def apply_inputset(ctx: ToolContext, params: InputSetRequest, *, rules: Sequence = ()
                   ) -> Observation:
    """An input set's or a protocol stage's file rendered as ``inputset_apply`` asks,
    every value naming its origin, held to the researcher's lock ``rules`` (omitted, the
    locks are checked at submission); with no output, the values resolved and nothing
    written."""
    return _render_inputset(ctx, params, rules)


def _render_inputset(ctx: ToolContext, params: InputSetRequest, rules: Sequence,
                     *, recovery: bool = False) -> Observation:
    precheck(ctx, inputset_apply_gate(ctx, params, rules)[0])
    from myrmidon.engines.registry import StageRender, adapter_rendering

    inputset, method, resolution, findings = _resolve_protocol(ctx, params, rules)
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
    source = ("the protocol's stage, its templates and method" if rendered_stage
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
    spec = read_protocol(ctx.workspace) if rendered_stage else None
    extra: dict = {}
    render_inputs: list[ArtifactRef] = []
    render_findings: list[Finding] = []
    if spec is not None and engine.stage_text is not None:
        files = {k: ctx.workspace.resolve(path) for k in (engine.qm.kinds if engine.qm else ())
                 if (path := system_file(ctx, spec, k, params.stage))}
        seed = spec.stage(params.stage).seed
        deck = seed.deck(_rendered_kinds()[kind]) if seed is not None else None
        if deck is not None and deck.pin is not None:  # the deck the stage is compiled on
            files["seed"] = ctx.workspace.resolve(deck.pin.path)
        if recovery:
            render_inputs = [ArtifactRef.from_path(path, role, root=root)
                             for role, path in files.items()]
        text = engine.stage_text(StageRender(
            spec.stage(params.stage), resolution.values, resolution.origin, header,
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
        inputs=render_inputs,
        # the rendered file's parent in the ledger: the input set's bytes it came from
        refs=[inputset_ref(inputset.id, inputset.version, inputset.sha256),
              *([f"stage:{params.stage}"] if rendered_stage else [])],
        # where each value came from and why is in the sidecar beside the file
        quiet={"origin", "owner", "sources"},
    )


def _own_system(ctx: ToolContext, spec, stage) -> dict[str, str]:
    """The files of the system a stage runs on where it is another than the protocol's first:
    the topology its ``parameters_from`` names among the protocol's system files, with the
    structure and the index the recorded call that built that topology wrote with it. Empty
    for the protocol's own system, and for parameters no recorded call wrote a structure with
    (a force-matched revision's are the protocol's system's atoms). The call is the latest
    that wrote the topology's bytes at the path the stage names: two poses of one ligand in
    one host have topologies of the same bytes, each at its own path beside its own
    structure."""
    from myrmidon.core.artifacts import sha256_cached
    from myrmidon.core.lineage import lineage

    named = stage.parameters_from
    if (not named or spec.stage(named) is not None
            or named == system_file(ctx, spec, "topology")):
        return {}
    topology = ctx.workspace.resolve(named)
    if not topology.is_file():
        return {}
    wrote = next((ev for ev in reversed(lineage(ctx.workspace).writers.get(
        sha256_cached(topology), [])) if any(out.path == named for out in ev.outputs)), None)
    with_it: dict[str, str] = {}
    for out in wrote.outputs if wrote is not None else ():
        if out.role in ("structure", "index") and (ctx.workspace.root / out.path).is_file():
            with_it.setdefault(out.role, out.path)
    return {"topology": named, **with_it} if "structure" in with_it else {}


def _starting_structure(ctx: ToolContext, spec, stage, own: dict[str, str]
                        ) -> tuple[str | None, str]:
    """(the structure a stage's run input is compiled against, why when there is none yet): the
    one the run it starts from left; the first stage's, the system's, and so the first stage's
    on another system the study built (``own``, :func:`_own_system`), that system's. A stage
    extending itself starts from what the stage before it left. A coupled stage continuing a
    coupled one takes its coordinates from the restart, so it compiles against what the first
    of them did: the last classical structure before the chain."""
    seen: set[str] = {stage.name}
    names = [s.name for s in spec.stages]
    begins = spec.starts_from(stage)
    if begins is not None and begins.name == stage.name:
        at = names.index(stage.name)
        begins = spec.stages[at - 1] if at else None
    while stage.regime != "mm" and begins is not None and begins.regime != "mm":
        if begins.name in seen:
            begins = None
            break
        seen.add(begins.name)
        begins = spec.starts_from(begins)
    if begins is None or (own and begins.parameters_from != stage.parameters_from):
        return own.get("structure") or system_file(ctx, spec, "structure"), ""
    try:
        left = StageRun.of(ctx.workspace, begins.name).file("structure")
    except StageRunError:
        left = None
    return (left.path, "") if left else (None, f"{begins.name}'s run has not been collected, "
                                         "and this stage starts from the structure it leaves")


def _prepare_findings(ctx: ToolContext, spec, stage, structure: str | None,
                      rules: Sequence = ()) -> list[Finding]:
    """What each engine says stops the stage's render on these coordinates."""
    return [f for a in adapters() if a.prepare_findings
            for f in a.prepare_findings(ctx, spec, stage, structure, rules)]


def _partition(ctx: ToolContext, spec, stage, structure: str | None, topology: str | None,
               rules: Sequence = ()) -> tuple[Observation | None, list[ArtifactRef]]:
    """Call the partitioning tool when its adapter says this stage needs a new partition."""
    engine = qm_partitioner()
    if engine is None:
        return None, []
    topology = topology or system_file(ctx, spec, "topology", stage.name)
    try:
        call = engine.prepare_partition(
            ctx, preparation_request(ctx, spec, stage, structure, topology, rules))
    except ValidationError as exc:  # the region the stage states cannot be partitioned
        return Observation(ok=False, summary=f"invalid parameters for {engine.tool}: {exc}",
                           error=ToolError(code="INVALID_PARAMS", message=str(exc),
                                           hint="state the stage's qm_region so that it "
                                           "partitions: protocol_write it again")), []
    if call is None:
        return None, []
    return partition_region(ctx, call.request), call.artifacts


def _refused(summary: str, code: str, findings: list, hint: str = "", **fields) -> Observation:
    return Observation(ok=False, summary=summary, findings=findings,
                       error=ToolError(code=code, message=summary, hint=hint), **fields)


@recorded("stage_prepare", expensive=True,
          contract=Contract(consumes={"structure": "structure", "topology": "topology",
                                      "index": "index", "restraint_reference": "structure"},
                            reads={"mdp": "mdp"}))
def prepare_stage(ctx: ToolContext, params: StagePrepareRequest, *, rules: Sequence = ()
                  ) -> Observation:
    """A protocol stage's engine inputs prepared as ``stage_prepare`` asks: its QM region
    partitioned where it needs one, each file rendered, its run input compiled, held to
    the researcher's lock ``rules`` (omitted, the locks are checked at submission); a
    compiled seed copied as approved. The preparation records what the protocol simulates
    (core/simulation.py::protocol_digest), the identity it is made under."""
    assignment = ctx.recovery
    if params.recovery or assignment is not None:
        if assignment is None or not params.recovery or assignment.stage != params.stage:
            return failed("RECOVERY_PREPARATION_DENIED",
                          f"stage {params.stage} has no matching recovery preparation call",
                          "use the assigned stage with recovery=true under an active reservation")
        extra = params.model_fields_set - {"stage", "recovery"}
        if extra:
            return failed("RECOVERY_PREPARATION_DENIED",
                          f"recovery preparation cannot set {', '.join(sorted(extra))}",
                          "give only the assigned stage and recovery=true")
        if reason := assignment.check():
            return failed("RECOVERY_PREPARATION_DENIED", reason,
                          "resolve the recorded issue before preparing this attempt")
        return _prepare_candidate(ctx, params, rules)
    return _prepare_stage(ctx, params, rules)


def _prepare_candidate(ctx: ToolContext, params: StagePrepareRequest,
                       rules: Sequence) -> Observation:
    from myrmidon.execution import receipt
    from myrmidon.execution.backend import JobState
    from myrmidon.execution.jobs import existing_jobstore

    ws = ctx.workspace
    assignment = ctx.recovery
    key = dict(stage=params.stage, submission=assignment.submission,
               mandate_digest=assignment.mandate_digest)
    suggestion = "restore the recorded inputs or renew the recovery assignment"
    try:
        prior, collection, source = recovery_evidence(ws, **key)
        directory = recovery_directory(ws, **key)
        store = existing_jobstore(ws)
        jobs = ([job for job in store.list() if job.label == f"stage:{params.stage}"]
                if store else [])
        parent = jobs[-1] if jobs else None
        if (parent is None or parent.meta.get("event_id") != prior.event_id
                or parent.meta.get("mandate") != prior.mandate or not parent.meta.get("collected")
                or parent.state not in {JobState.FAILED, JobState.CANCELLED}
                or (parent.meta.get("collection_event") or collection_event_id(parent.job_id))
                != collection.event_id):
            raise ValueError(f"submission {prior.event_id} has no matching collected job")
        receipts = parent.meta.get("input_hashes")
        if not isinstance(receipts, dict) or not receipts or (
                receipts.keys() != set(parent.spec.receipt_inputs)):
            raise ValueError(f"submission {prior.event_id} has incomplete input receipts")
        node_receipt = None
        if parent.spec.receipt:
            where = Path(parent.spec.receipt)
            node_receipt = where / receipt.BEFORE
            if (where.parent != parent.spec.cwd or not where.is_relative_to(ws.root)
                    or node_receipt != node_receipt.resolve()):
                raise ValueError(f"{node_receipt} is outside the original attempt or linked")
            if node_receipt.exists() and receipt.read_hashes(node_receipt) != receipts:
                raise ValueError(f"{node_receipt} differs from the original submission hashes")
        if directory is None:
            raise ValueError(f"the original directory for stage {params.stage} is missing")
    except (OSError, ValueError, RuntimeError) as exc:
        return failed("RECOVERY_SOURCE_UNVERIFIED", str(exc), suggestion)
    original = {ref.path: ref for ref in [*source.inputs, *prior.inputs, *prior.outputs]}
    recorded = {}
    for event in ws.ledger.events():
        if event.event_id == prior.event_id:
            break
        if event.ok and RECOVERY_CANDIDATE not in event.knowledge_refs:
            recorded.update((ref.path, ref) for ref in event.outputs)
    original.update((ref.path, ref) for path in list(original)
                    if (ref := recorded.get(path + ".myrmidon.json")))
    try:
        if node_receipt is not None and node_receipt.is_file():
            ref = ArtifactRef.from_path(node_receipt, "input_receipt", root=ws.root)
            original[ref.path] = ref
        check_recovery_hashes(ws.root, {path: ref.sha256 for path, ref in original.items()})
        check_recovery_hashes(ws.root, receipts)
        if publication := recovery_publication(ws, **key):
            revision, evidence = publication
            if revision["receipts"] != receipts:
                raise ValueError(f"submission {prior.event_id} has different input receipts")
            return Observation(ok=True, summary=f"Published inputs verified for {params.stage}",
                               files=revision["files"], candidate=revision["directory"],
                               artifacts=[ref for ref in evidence.outputs
                                          if ref.role != "recovery_revision"],
                               provenance_id=evidence.event_id, result=evidence.result,
                               record=False)
    except ValueError as exc:
        return failed("RECOVERY_SOURCE_CHANGED", str(exc), suggestion)

    candidate = None
    anchored = False
    try:
        directory.parent.mkdir(exist_ok=True)
        candidate = Path(tempfile.mkdtemp(prefix=RECOVERY_CANDIDATE_PREFIX, dir=directory.parent))
        obs = _prepare_stage(ctx, params, rules, candidate=candidate, source=source,
                             submitted_inputs=prior.inputs)
        if not obs.ok:
            return _refused(obs.summary, obs.error.code, obs.findings, obs.error.hint,
                            log_tail=obs.log_tail)
        if any(f.id == "STAGE_RUN_INPUT_LATER" for f in obs.findings):
            return failed("STAGE_RUN_INPUT_LATER", "recovery preparation requires every run input",
                          "restore the recorded sources for the stage")
        for ref in obs.inputs:
            if (old := recorded.get(ref.path)) and old.sha256 != ref.sha256:
                raise ValueError(f"{ref.path} differs from the original preparation evidence")
            if side := recorded.get(ref.path + ".myrmidon.json"):
                original[side.path] = side
        _bind_recovery_outputs(ws.root, obs, candidate, directory)
        check_recovery_hashes(ws.root, {path: ref.sha256 for path, ref in original.items()})
        check_recovery_hashes(ws.root, receipts)
        if reason := assignment.check():
            return failed("RECOVERY_PREPARATION_DENIED", reason,
                          "resolve the recorded issue before preparing this attempt")
        if (store.get(parent.job_id).meta.get("input_hashes") != receipts
                or [ev.event_id for ev in recovery_evidence(ws, **key)] != [
                    prior.event_id, collection.event_id, source.event_id]):
            raise ValueError(f"submission {prior.event_id} or its input receipts changed")
        obs.summary = f"Published inputs verified for recovery of stage {params.stage}"
        obs.candidate = str(directory.relative_to(ws.root))
        obs.refs += [RECOVERY_CANDIDATE, f"recovery-submission:{assignment.submission}",
                     f"recovery-mandate:{assignment.mandate_digest}",
                     f"recovery-source:{source.event_id}", f"recovery-staged:{candidate.name}"]
        revision = dict(**key, directory=obs.candidate, collection=collection.event_id,
                        source_preparation=source.event_id, files=obs.files, receipts=receipts,
                        hashes={ref.path: ref.sha256 for ref in obs.artifacts})
        manifest = candidate / RECOVERY_MANIFEST
        with manifest.open("x") as stream:
            json.dump(revision, stream, sort_keys=True)
        binding = ArtifactRef.from_path(manifest, "recovery_revision", root=ws.root).model_copy(
            update={"path": f"{obs.candidate}/{RECOVERY_MANIFEST}"})
        # Record the expected bytes before the directory becomes visible. A process
        # interrupted after the rename has already left the complete preparation evidence.
        inputs = {**original, **{ref.path: ref for ref in obs.inputs}}
        obs.provenance_id = ws.ledger.append(ProvenanceEvent(
            event_id=CALL_EVENT.get(), tool="stage_prepare", params=params.model_dump(mode="json"),
            command=obs.command, engine_versions=ctx.engine_versions(),
            inputs=list(inputs.values()), outputs=[*obs.artifacts, binding], result=obs.result,
            findings=obs.findings, knowledge_refs=knowledge_refs(obs), mandate=prior.mandate,
            synthetic=ws.ledger.synthetic(inputs.values(), obs.artifacts)))
        anchored = True
        obs.record = False
        candidate.rename(directory)
        return obs
    except (OSError, ValueError, RuntimeError) as exc:
        return failed("RECOVERY_CANDIDATE_INVALID", str(exc), suggestion)
    finally:
        if not anchored and candidate is not None:
            shutil.rmtree(candidate)


def _bind_recovery_outputs(root: Path, obs: Observation, candidate: Path, directory: Path) -> None:
    """Record all candidate files and relocate generated sidecar references before hashing."""
    outputs = {ref.path: ref for ref in obs.artifacts}
    if not obs.files or not set(obs.files.values()) <= outputs.keys():
        raise ValueError("the candidate has unrecorded run inputs")
    check_recovery_hashes(root, {path: ref.sha256 for path, ref in outputs.items()},
                          directory=candidate)
    old_prefix, new_prefix = (str(path.relative_to(root)) + "/"
                              for path in (candidate, directory))

    def published(ref: ArtifactRef) -> ArtifactRef:
        return ref.model_copy(update={"path": ref.path.replace(old_prefix, new_prefix, 1)}) \
            if ref.path.startswith(old_prefix) else ref

    files = {}
    artifacts = []
    for path in sorted(candidate.rglob("*")):
        if path.is_symlink() or (not path.is_dir() and (
                not path.is_file() or path.stat().st_nlink != 1)):
            raise ValueError(f"{path.relative_to(root)} is an unsafe generated file")
        if path.is_dir():
            continue
        name = str(path.relative_to(root))
        old = outputs.get(name)
        role = old.role if old else "preparation_evidence"
        if path.name.endswith(".myrmidon.json"):
            role = "provenance"
            sidecar = path.read_text()
            moved = sidecar.replace(old_prefix, new_prefix)
            if moved != sidecar:
                path.write_text(moved)
        ref = published(ArtifactRef.from_path(path, role, root=root))
        artifacts.append(ref)
        key = artifact_kind(role)
        if key in run_kinds() or key.startswith(COMPANION):
            files[key] = ref.path
    obs.artifacts, obs.files = artifacts, files
    obs.inputs = [published(ref) for ref in obs.inputs]


def _prepare_stage(ctx: ToolContext, params: StagePrepareRequest, rules: Sequence,
                   *, candidate: Path | None = None, source: ProvenanceEvent | None = None,
                   submitted_inputs: Sequence[ArtifactRef] = ()) -> Observation:
    spec = read_protocol(ctx.workspace)
    stage = spec.stage(params.stage) if spec is not None else None
    if stage is None:
        names = ", ".join(s.name for s in spec.stages) if spec else ""
        return _refused(f"the protocol names no stage {params.stage!r}"
                        + (f"; its stages: {names}" if names else ""),
                        "MANDATE_STAGE_UNKNOWN", [])
    if stage.seed is not None and stage.seed.compiled:
        if candidate is not None:
            return failed("RECOVERY_COMPILE_UNAVAILABLE",
                          f"stage {stage.name} uses a compiled seed",
                          "use the unchanged approved seed or authorize recompilable inputs")
        if any((params.structure, params.topology, params.index, params.restraint_reference,
                params.max_warn)):
            return _refused("a compiled seed carries its own system: structure, topology, "
                            "index and restraints are its tpr's; revise the seed to change "
                            "them", "SEED_SYSTEM_COMPILED", [],
                            "set its engine keys with overrides")
        obs = prepare_compiled(ctx, stage, params.overrides,
                               _prepare_findings(ctx, spec, stage, None, rules))
        if obs.ok:
            obs.result = StagePreparation(stage=stage.name,
                                          protocol_digest=spec.simulation_digest())
        return obs
    if source is not None and source.result.protocol_digest != spec.simulation_digest():
        return failed("RECOVERY_SOURCE_CHANGED", f"the protocol for stage {stage.name} changed",
                      "seek approval for a new preparation")
    if source is not None and (source.params.get("restraint_reference")
                               or source.params.get("max_warn", 0)):
        return failed("RECOVERY_SOURCE_UNVERIFIED",
                      "the original preparation used a restraint reference or warning override",
                      "use the recorded inputs or seek approval for a new preparation")
    if candidate is not None and spec.system.manifest is None:
        from myrmidon.engines.facts import system_manifest

        files = {}
        for ref in spec.system.files:
            path = ctx.workspace.resolve(ref.path)
            if path.is_file():
                files.setdefault(ref.kind, path)
        if system_manifest(ctx, files, cached_only=True) is None:
            return failed("RECOVERY_MANIFEST_UNAVAILABLE",
                          f"stage {stage.name} has no verified system manifest to reuse",
                          "restore the recorded manifest before preparing recovery")
    templates = templates_for(stage.model_dump(mode="json"), TemplateStore.default())
    if not templates:
        return _refused(f"no template tells an engine stage {stage.name} ({stage.kind}, "
                        f"{stage.regime}, {stage.ensemble})", "MANDATE_STAGE_TEMPLATE", [])
    unread = seed_deck_findings(stage, {rendered_files()[t.renders][0] for t in templates})
    if unread:
        return _refused(unread[0].message, unread[0].id, unread, unread[0].suggestion or "")
    own = _own_system(ctx, spec, stage)
    structure, later = _starting_structure(ctx, spec, stage, own)
    structure = params.structure or structure
    topology, waits = ((params.topology, "") if params.topology
                       else stage_parameters(ctx.workspace, spec, stage))
    later = later or waits
    if (not structure and later and stage.qm_region is not None
            and not system_file(ctx, spec, "qm_selection", stage.name)):
        pending = _later(stage.name, later)
        return _refused(pending.message, pending.id, [pending],
                        "collect the preceding run, then stage_prepare this stage again")
    if structure:
        facts = system_facts({"structure": resolve_in_ws(ctx, structure)})
        precheck(ctx, [*facts.findings("system"),
                       *system_requirements(stage.regime, facts.value)])
    # Recovery reads the recorded partition. The partition step can write to the
    # shared stage directory when its selection needs to change.
    partitioned, partition_artifacts = (None, []) if candidate is not None else _partition(
        ctx, spec, stage, structure, topology, rules)
    if partitioned is not None and not partitioned.ok:
        # the engine's own code, words, hint and kept log, as the partition stated them
        summary = f"stage {stage.name}'s QM region could not be partitioned: " + (
            partitioned.summary)
        return Observation(
            ok=False, summary=summary, findings=partitioned.findings,
            error=partitioned.error or ToolError(code="QM_PARTITION_FAILED", message=summary),
            artifacts=[*partition_artifacts, *partitioned.artifacts],
            **({"log": partitioned.log} if partitioned.log else {}))
    region_engine = qm_partitioner()
    if stage.regime != "mm" and region_engine is not None:
        # the run input holds the QM atoms in the image their QM input was written in
        structure, whole_stops = region_engine.compile_structure(ctx, spec, stage, structure)
        if whole_stops:
            return _refused(whole_stops[0].message, whole_stops[0].id, whole_stops,
                            whole_stops[0].suggestion or "", artifacts=partition_artifacts)
    stopping = _prepare_findings(ctx, spec, stage, structure, rules)
    if stopping:
        return _refused(stopping[0].message, stopping[0].id, stopping,
                        stopping[0].suggestion or "", artifacts=partition_artifacts)
    own = own if topology == stage.parameters_from else {}
    index = params.index or (own.get("index") if own
                             else system_file(ctx, spec, "index", stage.name))
    stage_dir = candidate if candidate is not None else ctx.workspace.stage(stage.name)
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
    renders: list[Observation] = []
    findings: list = [*(partitioned.findings if partitioned is not None else [])]
    for template in templates:
        engine = adapter(template.engine)
        output = stage_dir / (template.file_name
                              or f"{stage.name}{rendered_files()[template.renders][1]}")
        if candidate is not None and not output.resolve().is_relative_to(candidate):
            return failed("RECOVERY_CANDIDATE_INVALID", f"{output.name} escapes the candidate",
                          "inspect the stage template")
        request = InputSetRequest(
            stage=stage.name, output=ctx.workspace.relpath(output),
            structure=structure, topology=topology, index=index,
            overrides={k: v for k, v in params.overrides.items() if engine.reads_key(k)})
        if candidate is None:
            rendered = apply_inputset(ctx, request, rules=rules)
        else:
            inputs = consumed_inputs(request.model_dump(exclude={"output"}, exclude_none=True),
                                     ctx.workspace.root, ctx.workspace.origin)
            rendered = _render_inputset(ctx, request, rules, recovery=True)
            rendered.inputs += inputs
            renders.append(rendered)
        findings += rendered.findings
        if not rendered.ok:
            return _refused(rendered.summary, rendered.error.code if rendered.error
                            else "STAGE_RENDER_FAILED", findings,
                            rendered.error.hint if rendered.error else "", files=prepared,
                            artifacts=partition_artifacts)
        kind = rendered_files()[template.renders][0]
        if source is not None:
            deck = next(ref for ref in rendered.artifacts if ref.role == kind)
            allowed = {ref.sha256 for ref in [*source.inputs, *submitted_inputs]
                       if ref.role in (kind, f"inputs.{kind}")}
            if allowed != {deck.sha256}:
                return failed("RECOVERY_SOURCE_CHANGED",
                              f"the regenerated {kind} differs from submission evidence",
                              "use the recorded deck or seek approval for a new preparation")
        prepared[kind] = ctx.workspace.relpath(output)
        values[kind] = rendered.values
    held, compiled_on, refusal = _held_system(ctx, spec, stage, params, stage_dir, topology,
                                              own)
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
        original_topology = ArtifactRef.from_path(held["source"], "topology", root=root)
        obs.inputs = [*(i for i in obs.inputs if i.path not in {m.path for m in made}
                        and i.path != original_topology.path), original_topology]
    if derived_index is not None:
        made = ArtifactRef.from_path(derived_index, "index", root=ctx.workspace.root)
        obs.artifacts += [made, ArtifactRef.from_path(
            sidecar_path(derived_index.parent, derived_index.name), "provenance",
            root=ctx.workspace.root)]
        obs.inputs = [i for i in obs.inputs if i.path != made.path]
        obs.inputs += [i for i in index_sources if i.path not in {a.path for a in obs.inputs}]
    if obs.ok:
        obs.artifacts += place_companions(ctx.workspace, stage, stage_dir)
        obs.result = StagePreparation(stage=stage.name, protocol_digest=spec.simulation_digest())
        if source is not None:
            changed = _changed_compile_inputs(source, obs)
            if changed:
                return failed("RECOVERY_SOURCE_CHANGED",
                              "the compiler's recorded inputs differ at " + ", ".join(changed),
                              "use the recorded inputs or seek approval for a new preparation")
        for rendered in renders:
            obs.artifacts += rendered.artifacts
            obs.inputs += rendered.inputs
            obs.refs += [ref for ref in rendered.refs if ref not in obs.refs]
    obs.values = values
    obs.findings = [*obs.findings, *_handoff_findings(ctx, spec, stage, structure)]
    if partitioned is not None:  # what the selection the harness made holds, to review
        obs.partition = {key: getattr(partitioned, key, None) for key in (
            "selections", "qm_atoms", "declared_charge", "derived_multiplicity", "electrons",
            "guessed_elements", "min_vacuum_bohr", "qm_cell_bohr", "pseudopotentials",
            "cut_bonds", "mm_residue_remainders", "mm_remaining_charge", "total_coupled_charge",
            "periodic")}
    obs.quiet = {"values"}  # each value and its origin is in the sidecar beside its file
    return obs


def _changed_compile_inputs(source: ProvenanceEvent, candidate: Observation) -> list[str]:
    # Rendered decks are checked separately. Derived inputs can have different paths;
    # compare the external files that supply the derived inputs or feed the compiler directly.
    deck_roles = {kind for kind, _ in rendered_files().values()}
    original_outputs = {ref.path for ref in source.outputs}
    candidate_outputs = {ref.path for ref in candidate.artifacts}
    original = {(ref.path, ref.sha256) for ref in source.inputs
                if ref.role not in deck_roles and ref.path not in original_outputs}
    regenerated = {(ref.path, ref.sha256) for ref in candidate.inputs
                   if ref.role not in deck_roles and ref.path not in candidate_outputs}
    return sorted({path for path, _ in original ^ regenerated})


def _handoff_findings(ctx: ToolContext, spec, stage, structure: str | None) -> list[Finding]:
    """A coupled stage continuing a coupled one that left a restart says where its
    coordinates come from: that restart, so the classical ``structure`` its MM input is
    compiled on supplies none."""
    from myrmidon.knowledge.methods import FRESH_START

    begins = spec.starts_from(stage)
    if (stage.regime == "mm" or begins is None or begins.regime == "mm"
            or begins.name == stage.name or FRESH_START in _starting_facts(ctx, spec, stage)):
        return []
    return [Finding(
        id="COUPLED_RESTART_HANDOFF",
        message=f"stage {stage.name} takes coordinates, velocities and wavefunction from "
        f"{begins.name}'s restart; "
        + (f"{structure} compiles only its MM topology" if structure
           else "its starting structure compiles only its MM topology"))]


def _held_system(ctx: ToolContext, spec, stage, params, stage_dir: Path,
                 topology: str | None, own: dict[str, str] | None = None
                 ) -> tuple[dict | None, str | None, Observation | None]:
    """(what the stage's run input is held to — the system's manifest, and the atoms its
    restraints hold, None when a define of the caller's own replaces them —, the topology it
    is compiled from, why the stage cannot be): the switches the manifest verified for its
    restraints, and where none holds an atom asked, a topology derived beside the stage that
    includes rows generated for it. A finding of the manifest that stops a run of the
    system (a molecule of several pieces) stops the stage. A stage on another system the
    study built (``own``, :func:`_own_system`) is held to the manifest of that system's
    files, kept under the study's ``system/`` by its digest so what its run leaves is
    measured in it."""
    from myrmidon.analysis.selection import SelectionFinding, protocol_manifest, stage_restraints
    from myrmidon.core.simulation import pin_manifest
    from myrmidon.engines.facts import data_dir_of, system_manifest
    from myrmidon.knowledge.catalog import canonical

    manifest = protocol_manifest(ctx, spec)
    if own:
        built = system_manifest(ctx, {k: resolve_in_ws(ctx, v) for k, v in own.items()},
                                cached_only=params.recovery)
        if params.recovery and (built is None or built.status != "resolved"):
            return None, topology, failed("RECOVERY_MANIFEST_UNAVAILABLE",
                                          f"stage {stage.name} has no verified system manifest",
                                          "restore the recorded manifest before recovery")
        if built is not None and built.status == "resolved":
            if not params.recovery:
                pin_manifest(ctx.workspace, built)
            manifest = built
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
    plan = stage_restraints(ctx, spec, stage.restraints, manifest)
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


def _with_run_input(ctx: ToolContext, params, stage, stage_dir: Path,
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
        if engine.compile_run_input is None:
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
