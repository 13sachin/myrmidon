"""A study's protocol written, bound and compiled, and a published protocol's stages tried
on the built system at no cost: the library behind protocol_write and protocol_preview, and
the compile mandate_write, mandate_show and the terminal's study and loop commands read.

The protocol (core/simulation.py) is what is simulated. A protocol written again within the
researcher's bounds (orchestration/mandate.py) leaves the approval standing; one that breaks
a lock or the pinned system is refused, its change the researcher's revision.

A comparison the protocol states (core/simulation.py::ComparisonSpec) is held to what it
was when its runs began: the atoms it says react are resolved against the built system
before anything is priced, its design stands once a run of one of its matched starts was
submitted, and one follow-up start is added to it, naming the allowed follow-up it is
taken under.

A guided active-site study states its design (the QM/MM workflow's model reads it): one
state characterized by itself, or a signed effect between the arms of a comparison. The
design is resolved against the completed protocol before anything is priced
(:func:`resolved_design`): each primary observable binds one declared deliverable on the
stage that samples it, and a design that does not is refused. It stands, with its primary
bindings, once a production run it reads was submitted. A comparison stated without a
design is resolved by the names its measurements were given, and stays unresolved where
those name nothing on the stage it designates.

A published protocol's stages are tried in a throwaway study under ``.myrmidon/preview/``,
removed afterwards so the study's ledger records none of it: a protocol is written from it
— its stages, observables and Hamiltonian — over the study's own structure, topology and
index, and the compiler prices each stage for this system on this machine. Each stage is
then prepared on the built system as ``stage_prepare`` compiles it (for a run input, the
engine's own preprocessor); a stage that starts from what an earlier one leaves is prepared on the
system's structure in its place. With no system, the stages are priced for no system in
particular (``execution/pace.py::price_protocol``). A length the study sets differently
scales a stage's price by the steps it adds or takes away. What a stage could not render or
build is said with it; a value only the researcher can state is asked for.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field, GetJsonSchemaHandler, ValidationError
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import core_schema

from myrmidon.analysis.observables import OBSERVABLES, property_named
from myrmidon.core import mandate as mandates
from myrmidon.core import simulation
from myrmidon.core.access import SessionPolicy
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import run_length
from myrmidon.core.evidence import DecisionRequest, study_decisions
from myrmidon.core.manifest import SelectionDefinition, selection_key
from myrmidon.core.observation import Observation, ToolError, failed, refused
from myrmidon.core.simulation import read_protocol
from myrmidon.core.studies import record_decision
from myrmidon.core.study_spec import workflow as workflow_of
from myrmidon.core.tool import REGISTRY, ToolContext, precheck, recorded
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import PROTOCOL_FILE, Workspace
from myrmidon.engines.reading import Reading
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
from myrmidon.execution.qm_region import open_chemistry, region_charges

PREVIEW_DIR = "preview"
#: the system's files a stage is prepared on
SYSTEM_KINDS = ("structure", "topology", "index")


@dataclass
class PreviewStage:
    name: str
    what: str  # its regime and kind
    core_h: float | None = None  # the price, where the stage runs a job
    basis: str = ""
    rendered: bool | None = None  # None: not tried (no system, or not written over it)
    built: bool | None = None  # its run input compiled
    said: list[str] = field(default_factory=list)  # what refused it, or what it waits on

    def line(self) -> str:
        cost = f"{self.core_h:g} core-h" if self.core_h is not None else "unpriced"
        state = ("; renders and builds" if self.built else
                 "; renders" if self.rendered and self.built is None else
                 "; does NOT build" if self.rendered else
                 "; does NOT render" if self.rendered is False else
                 "; not tried" if self.said else "")
        return (f"{self.name} ({self.what}): {cost}{state}"
                + (f" — {self.basis}" if self.basis else "")
                + "".join(f"\n    {s}" for s in self.said))


def preview_stages(ctx: ToolContext, protocol, system: dict[str, str],
           overrides: dict[str, dict]) -> list[PreviewStage]:
    """Every stage of ``protocol``, priced, and — given the study's ``structure`` and
    ``topology`` (and ``index``) in ``system`` — each prepared on them."""
    trial = None
    if ctx.workspace is not None and system.get("structure") and system.get("topology"):
        root = Path(ctx.workspace.state_dir) / PREVIEW_DIR / uuid.uuid4().hex[:8]
        # made from the study, whose paths it resolves; it reads what the session reads
        trial = replace(ctx, workspace=Workspace.create(root, name="preview",
                                                        origin=ctx.workspace.root),
                        policy=SessionPolicy.of(ctx).beside(root),
                        unattended=True)
    try:
        return _stages(ctx, trial, protocol, system, overrides)
    finally:
        if trial is not None:
            shutil.rmtree(trial.workspace.root, ignore_errors=True)


def _stages(ctx, trial, protocol, system, overrides) -> list[PreviewStage]:
    from myrmidon.execution.pace import price_protocol, read_paces

    files = {k: str(ctx.workspace.resolve(v)) for k, v in system.items() if v} if trial else {}
    prices = {name: price.model_dump() for name, price in price_protocol(
        protocol, ctx.config.compute, read_paces(ctx.config.pace_file)).items()}
    unwritten = _written(trial, protocol, files, prices) if trial else {}
    common = {k: files[k] for k in SYSTEM_KINDS if k in files}
    out: list[PreviewStage] = []
    for physical in protocol.stages:
        price = prices.get(physical.name, {})
        stage = PreviewStage(physical.name, f"{physical.regime} {physical.kind}",
                             price.get("core_h"), price.get("basis", ""))
        out.append(stage)
        if trial is None:
            continue
        if physical.name in unwritten:
            stage.said.append(f"not written over this system: {unwritten[physical.name]}"
                              + ("; its overrides were not used"
                                 if overrides.get(physical.name) else ""))
            continue
        made = _prepared(trial, physical.name, common, overrides.get(physical.name, {}), stage)
        if stage.core_h:
            _scaled(stage, made)
    unknown = sorted(set(overrides) - {s.name for s in protocol.stages})
    if unknown and out:
        out[0].said.append(f"no stage {', '.join(unknown)}: their overrides were not used")
    return out


def _scaled(stage: PreviewStage, made) -> None:
    """The stage's price for the length its input is set to, against the stage's own."""
    _, steps, own = made or (None, None, None)
    if steps and own and steps != own:
        stage.core_h = round(stage.core_h * steps / own, 3)
        stage.basis += f"; × {steps / own:.3g} for the length set here"


def _written(trial, protocol, files: dict[str, str], prices: dict[str, dict]
             ) -> dict[str, str]:
    """Write the protocol as the trial study's own over the study's files, its price of
    each stage taking the place of ``prices``'; stage name -> why it is not in it. Stages a
    QM/MM Hamiltonian or a QM region cannot be written for on this system are left out, so
    the classical ones are still tried."""
    stages = [s.model_copy(deep=True) for s in protocol.stages]
    call = {"protocol": protocol.ref,
            "system_files": [simulation.SystemFile(path=files[k], kind=k)
                             for k in SYSTEM_KINDS if k in files],
            **({"hamiltonian": protocol.hamiltonian.model_copy(deep=True)}
               if protocol.hamiltonian is not None else {})}
    written = write_study_protocol(trial, ProtocolStatement(**call, stages=stages))
    if written.ok:
        prices.update(getattr(written, "stage_prices", None) or {})
        return {}
    why = written.error.message if written.error else written.summary
    classical = [s for s in stages if s.regime == "mm"]
    if classical and len(classical) < len(stages):
        call.pop("hamiltonian", None)
        written = write_study_protocol(trial, ProtocolStatement(**call, stages=classical))
        if written.ok:
            prices.update(getattr(written, "stage_prices", None) or {})
            return {s.name: why for s in stages if s not in classical}
    return {s.name: why for s in stages}


def _prepared(trial, name: str, common: dict, overrides: dict, stage: PreviewStage) -> tuple:
    """The stage prepared as stage_prepare compiles every file of it: (the run's ps and steps,
    the stage's own steps before any override), each None when unknown."""
    def length(obs) -> tuple:
        for kind, values in (getattr(obs, "values", None) or {}).items():
            (ps, steps), findings = run_length(kind, values)
            stage.said += [f.message for f in findings if f.message not in stage.said]
            if ps or steps:
                return ps, steps
        return None, None

    own = (length(prepare_stage(trial, StagePrepareRequest(stage=name, **common)))[1]
           if overrides else None)
    prepared = prepare_stage(trial, StagePrepareRequest(stage=name, **common,
                                                        overrides=overrides))
    asked = [f for f in prepared.findings if f.id == "INPUTSET_REQUIRED_PARAM_MISSING"]
    if asked:  # the researcher's value, not a broken stage: tried once given
        stage.said += [f"needs, from the researcher: {f.message}" for f in asked]
        return None, None, None
    stage.rendered = prepared.ok or bool(getattr(prepared, "files", None))
    stage.built = prepared.ok if stage.rendered else None
    stage.said += [f.message for f in prepared.findings if f.severity != "info"][:4]
    if not prepared.ok:
        stage.said.append(prepared.error.message if prepared.error else prepared.summary)
        stage.said += [line for line in (prepared.log_tail or "").splitlines()
                       if line.strip()][-8:]
        return None, None, None
    ps, steps = length(prepared)
    return ps, steps, own if overrides else steps


#: what the turn does after a ready mandate, in every client
APPROVAL_FORMS = ("tell the researcher its stages, what they measure and the estimated "
                  "core-hours against the ceiling, and that their approval opens the runs; "
                  "then end the turn: they approve with `/approve` (Hermes), in the approval "
                  "dialog (Pi), or with `myrmidon approve` at a terminal")


class _Design:
    """A workflow's design stated under the field that names it in a call
    (``simulation.LEGACY_DESIGNS``): read, and described to the caller, by the model of the
    workflow that owns it, which is loaded when a call is read. ``model``: the design is one
    model, described under that model's title and none of the field's."""

    def __init__(self, field: str, model: bool = False):
        self.kind = simulation.LEGACY_DESIGNS[field][0]
        self.ref = f"{field}:design" if model else None

    def __get_pydantic_core_schema__(self, source, handler) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            lambda stated: stated if stated is None
            else workflow_of(self.kind).design.validate_python(stated), ref=self.ref)

    def __get_pydantic_json_schema__(self, schema, handler: GetJsonSchemaHandler) -> dict:
        return handler(core_schema.nullable_schema(workflow_of(self.kind).design.core_schema))


class ProtocolStatement(BaseModel):
    """A protocol as a call states it: the fields it sets (``model_fields_set``), a stated None
    included; each other field is left as the study's protocol holds it (or, for a study
    with none, as its published protocol states it). An observable is stated as a
    deliverable is (``simulation.observable_of``): the Observable's fields and the
    ``reference_frame`` it is measured from."""

    system_description: str | None = Field(default=None, description="what will be "
                                           "simulated, in words: molecules, force field, "
                                           "solvent, box, size")
    system_files: list[simulation.SystemFile] | None = Field(
        default=None, description="the files that are the system, each by path and kind")
    selections: dict[str, SelectionDefinition] | None = Field(
        default=None, description="named parts of the system the manifest has no id for")
    hamiltonian: simulation.Hamiltonian | None = Field(
        default=None, description="how the energy is computed: MM, QM and their coupling")
    protocol: str | None = Field(default=None, description="the published sequence "
                                 "followed, as <id>@v<N>")
    stages: list[simulation.Stage] | None = Field(
        default=None, description="what physically happens, stage by stage, in order")
    observables: dict[str, dict] | None = Field(
        default=None, description="what the report will contain, by name, in physical terms")
    comparisons: dict[str, simulation.ComparisonSpec] | None = Field(
        default=None, description="the comparisons between arms the study will draw, by "
        "name, stated before they run")
    active_site: Annotated[Any, _Design("active_site")] = Field(
        default=None, description="the design a guided active-site study answers its "
        "question by, stated before approval. One state: {kind: single_state, state: "
        "<label>, production: [<coupled stage>], primary: [{stage, deliverable: <an "
        "observable's name>, quantity, unit}], roles}. A signed effect between two arms: "
        "{kind: chemical_state_comparison (both arms coupled) | "
        "classical_baseline_comparison (one coupled arm, one classical), comparison: <a "
        "comparison's name>, bindings: {<matched start>: {<arm>: {stage, deliverable, "
        "quantity, unit}}}, expected_sign: positive|negative, meaningful_effect}. A "
        "deliverable a script measures states its quantity and its stage (over)")
    force_matching: simulation.ForceMatchingDesign | None = Field(
        default=None, description="the design a guided force-field calibration is held to, "
        "stated before any candidate is fitted: {targets: [<moleculetype>], net_charge, "
        "multiplicity, applicability: <the bonding and coordination topology it describes>, "
        "endpoint: {atoms: target_heavy|all_qm, metric: force_rmse|relative_force_rmse, "
        "weighting: uniform, required_improvement: <fraction on selection>}, "
        "stages: [charges|bonded|lj, in order], non_regression: [{observable: <an "
        "observable's name>, max_change, direction: loss|gain|either, unit}], split: "
        "{groups: {<group>: {role: training|selection|final, conformer}}, "
        "block_separation_frames}}. It stands once a dataset is assembled")
    cryoem_pose: Annotated[Any, _Design("cryoem_pose", model=True)] = Field(
        default=None,
        description="the candidate placements of one ligand against a cryo-EM map, "
        "stated before any candidate is refined: {ligand: <selection>, "
        "pocket: <selection>, candidates: {<pose>: {prepare: [<stage>, ...], refine: "
        "<density-guided stage>, release: [<density-off stage starting from it>, ...]}}, "
        "maps: half_maps|full_map, work_map: <path>, reserved_map: <path of the other "
        "half-map; none for full_map>}. It stands once a candidate's stage is submitted")
    criteria: simulation.CriteriaSet | None = Field(
        default=None, description="the criteria set the study's claims are judged against, "
        "as its study spec resolves it")
    #: the design the study's workflow holds the protocol to, by its kind, as a workflow's
    #: compiler states it; a call names its design by the field of its kind above
    workflow: SkipJsonSchema[simulation.WorkflowSection | None] = None

    def filled(self, **fields) -> ProtocolStatement:
        """The statement with these fields set, as stated from here on."""
        return self.model_copy(update=fields)


def _as_stated(params: ProtocolStatement) -> ProtocolStatement:
    """The call in the statement's own types, whatever spelling its fields were read in: each
    stage as the protocol holds it (its kind as the call spelled it), each system file by its
    path and kind, each observable as its fields."""
    values = dict(params)
    if params.stages is not None:
        values["stages"] = [simulation.Stage.model_validate(
            {**s.model_dump(), "kind": s._kind_as_written or s.kind}) for s in params.stages]
    if params.system_files is not None:
        values["system_files"] = [simulation.SystemFile(path=f.path, kind=f.kind)
                                  for f in params.system_files]
    if params.observables is not None:
        values["observables"] = {name: o.model_dump(mode="json") if isinstance(o, BaseModel)
                                 else o for name, o in params.observables.items()}
    return ProtocolStatement.model_construct(_fields_set=set(params.model_fields_set), **values)


def _unknown_params(observables: dict[str, dict]) -> list[str]:
    """Each observable param its tool does not take, as "name: tool takes no key"."""
    out = []
    for name, d in observables.items():
        tool = (str(d.get("tool") or "").split() or [""])[0]
        if not d.get("params") or tool not in {s.name for s in REGISTRY.specs()}:
            continue
        fields = REGISTRY.get(tool).params_model.model_fields
        out += [f"{name}: {tool} takes no {key!r}" for key in d["params"] if key not in fields]
    return out


def _selection_files(ws, stated: set[str], stages: set[str]) -> list[simulation.SystemFile]:
    """What the QM selection wrote is the system too, for a stage with a QM region: the kinds
    the call does not state, as the latest selection not made for one of the protocol's
    ``stages`` left them. What a stage's own preparation partitioned is that stage's, derived
    from the system, not part of it."""
    from myrmidon.core.lineage import latest_outputs
    from myrmidon.engines.registry import adapters

    return [simulation.SystemFile(path=wrote[kind], kind=kind)
            for engine in adapters() if engine.qm is not None
            for wrote in [latest_outputs(ws, engine.qm.tool, others=stages)]
            for kind in engine.qm.kinds if kind in wrote and kind not in stated]


def _mismatched_system_kinds(ws, system_files: Sequence) -> list[str]:
    """Each system file stated as a system or QM-partition kind that a call of the study
    wrote as another of those kinds, as "path was recorded as kind, not stated": an index
    the QM selection wrote is not its selection, though both name the same atoms."""
    from myrmidon.core.contracts import canonical
    from myrmidon.engines.registry import adapters

    checked = {*SYSTEM_KINDS, *(k for e in adapters() if e.qm is not None for k in e.qm.kinds)}
    recorded: dict[str, set[str]] = {}
    for ev in ws.ledger.events():
        if ev.ok and ev.kind == "call":
            for a in ev.outputs:
                if canonical(a.role) in checked:
                    recorded.setdefault(a.path, set()).add(canonical(a.role))
    out: list[str] = []
    for f in system_files:
        rel = ws.relpath(ws.resolve(f.path))
        wrote = recorded.get(rel, set())
        if canonical(f.kind) in checked and wrote and canonical(f.kind) not in wrote:
            out.append(f"{rel} was recorded as {' or '.join(sorted(wrote))!r}, "
                       f"not {f.kind!r}")
    return out


def compiled(ctx: ToolContext, spec: simulation.SimulationSpec | None, locks: list = (),
             facts: dict | None = None):
    """The protocol's stages compiled and priced (execution/stage.py) under the researcher's
    ``locks``, over the facts its system files hold (read here unless given) and the paces
    measured on this machine."""
    from myrmidon.engines.registry import adapter_with
    from myrmidon.engines.structure.prepare import atom_count
    from myrmidon.execution.gate import protocol_facts
    from myrmidon.execution.pace import read_paces, study_paces
    from myrmidon.execution.stage import ProtocolCompiled, compile_protocol
    from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for

    if spec is None or (not spec.stages and not spec.observables):
        return ProtocolCompiled()
    owner = adapter_with("qm_method")
    from myrmidon.analysis.selection import protocol_manifest, protocol_selection, references

    ws = ctx.workspace
    reading = protocol_facts(ctx, spec) if facts is None else Reading(facts)
    facts = reading.value
    ff = facts.get("forcefield")
    structure = next((f for f in spec.system.files if f.kind == "structure"), None)
    manifest = protocol_manifest(ctx, spec)
    sides = {selection_key(ref): protocol_selection(ctx, spec, ref, manifest)
             for ref in references(spec)}
    _read_in_own_system(ctx, spec, sides)
    paces, pace_findings = study_paces(ws)
    count_read = atom_count(ws.resolve(structure.path)) if structure else Reading(None)
    methods = methods_for(spec, MethodStore.default(), ff.value if ff else None)
    result = compile_protocol(
        spec, templates=TemplateStore.default(), methods=methods,
        facts=facts, atoms=count_read.value,
        paces=[*paces, *read_paces(ctx.config.pace_file)],
        compute=ctx.config.compute,
        sides=sides, manifest=manifest, ws=ws,
        qm=owner.qm_method.pricer(ctx, spec, manifest, list(locks))
        if owner is not None and owner.qm_method is not None else None,
        rules=list(locks))
    result.notes.extend(f.message for f in [*pace_findings, *reading.findings("system"),
                                          *count_read.findings(structure.path if structure
                                                               else "structure")])
    return result


def _read_in_own_system(ctx: ToolContext, spec: simulation.SimulationSpec, sides: dict) -> None:
    """The atoms an observable over another system's stage names, which the protocol's own
    manifest lacks, resolved in the manifest of the system that stage runs on."""
    from myrmidon.analysis.selection import SelectionFinding, protocol_selection
    from myrmidon.core.observable import tuple_references
    from myrmidon.engines.facts import system_manifest
    from myrmidon.execution.prepare import _own_system

    held: dict[str, object] = {}
    for o in spec.observables.values():
        stage = spec.stage(o.over)
        absent = [ref for ref in tuple_references(o).values()
                  if isinstance(sides.get(selection_key(ref)), SelectionFinding)]
        own = _own_system(ctx, spec, stage) if stage is not None and absent else {}
        if own:
            held.setdefault(own["topology"], system_manifest(ctx, {
                kind: ctx.workspace.resolve(path) for kind, path in own.items()}))
            for ref in absent if held[own["topology"]] is not None else ():
                sides[selection_key(ref)] = protocol_selection(ctx, spec, ref,
                                                               held[own["topology"]])


def _from_protocol(ctx: ToolContext, params: ProtocolStatement) -> ProtocolStatement | None:
    """The call with what its published protocol states as its defaults: its stages and their
    observables, and its Hamiltonian, where the call states none of its own; the
    researcher's edits are the protocol's. None when this machine has no protocol of that
    name."""
    from myrmidon.knowledge.methods import ProtocolStore

    if not params.protocol:
        return params
    store = ctx.protocols or ProtocolStore.default()
    try:
        protocol = store.get_versioned(params.protocol)[0]
    except (KeyError, ValueError):
        return None
    update: dict = {"protocol": protocol.ref}
    if not params.stages:  # its observables are measured over its own stages
        update["stages"] = [s.model_copy(deep=True) for s in protocol.stages]
        if not params.observables and "observables" not in params.model_fields_set:
            update["observables"] = {d["name"]: {k: v for k, v in d.items() if k != "name"}
                                     for d in protocol.deliverables}
    if params.hamiltonian is None and protocol.hamiltonian is not None:
        update["hamiltonian"] = protocol.hamiltonian.model_copy(deep=True)
    return params.filled(**update)


def _carried(params: ProtocolStatement, held: simulation.SimulationSpec
             ) -> ProtocolStatement:
    """The call over the protocol the study holds: the fields it states, the held protocol's
    for the rest; the parts read from the system files only while the files stay, and the
    stages, with the observables, the comparisons and the guided design over them, only
    while the call names no other published protocol to take them from; the calibration
    design, which names no stage, always."""
    s = held.system
    observables = {name: {**o.model_dump(mode="json", exclude={"reference_state"}),
                          "reference_frame": _frame_words(o)}
                   for name, o in held.observables.items()}
    stated = params.model_fields_set
    other = "protocol" in stated and params.protocol != held.protocol
    held_fields = {
        "system_description": s.description,
        "system_files": [simulation.SystemFile(path=f.path, kind=f.kind) for f in s.files],
        "selections": {**_selections_of(s.subsystems), **s.selections},
        **({} if "system_files" in stated or other
           else {"hamiltonian": held.hamiltonian}),
        **({} if other else {"protocol": held.protocol, "stages": held.stages,
                             "observables": observables,
                             "comparisons": held.comparisons}),
        **({} if other or stated & {"workflow", *simulation.LEGACY_DESIGNS}
           else {"workflow": held.workflow}),
        "force_matching": held.force_matching, "criteria": held.criteria}
    return params.filled(**{k: v for k, v in held_fields.items() if k not in stated})


def _frame_words(o) -> str | None:
    """An observable's reference state as a call states it: unset for the stage's own first
    frame, a stage's name for where it ended, a structure's path."""
    state = o.reference_state
    if state is None or state.kind == "stage_start":
        return None
    return state.stage if state.kind == "stage_end" else state.path


def _selections_of(subsystems: dict) -> dict[str, SelectionDefinition]:
    """A schema 2 mandate's subsystems, as a protocol carries them: each the selection of the
    one molecule or residue name it names, narrowed to its residue numbers. One that names
    several, or a chain, the manifest's resolution judges by its name: a component or group
    of that name, else a finding naming the ids it has."""
    out = {}
    for name, sub in subsystems.items():
        of = sub.molecules or sub.resnames
        if len(of) == 1 and not sub.chains and of[0] != name:
            out[name] = SelectionDefinition(of=of[0], residues=[str(r) for r in sub.resid])
    return out


def _bind(ctx: ToolContext, spec: simulation.SimulationSpec) -> tuple[list[str], dict | None]:
    """(what keeps a reference from binding, the manifest as an observation shows it): the
    manifest of the protocol's system files, published by the engine that reads them and kept
    under the study's ``system/``, and every reference the protocol makes — a stage's
    restraints and QM region, an observable's sides, a named selection — resolved against it
    (analysis/selection.py) and kept beside it, each file pinned by its SHA-256."""
    from myrmidon.analysis.selection import SelectionFinding, references, resolve
    from myrmidon.engines.facts import system_manifest

    ws = ctx.workspace
    files = {}
    for f in spec.system.files:
        path = ws.resolve(f.path)
        if path.is_file():
            files.setdefault(f.kind, path)
    made = system_manifest(ctx, files)
    refs = references(spec)
    spec.system.manifest, spec.system.resolved = None, {}
    if made is None:
        if not refs:
            return [], None
        named = ", ".join(selection_key(r) for r in refs)
        lacking = [k for k in ("structure", "topology") if k not in files]
        if lacking:  # the call's own files, not an engine, keep the references unresolved
            return [f"{named}: system_files holds no {' or '.join(lacking)} file the study "
                    f"has, so there is nothing to resolve them against (needs: system_files "
                    f"of kind structure and topology)"], None
        return [f"{named}: no engine here publishes a manifest of the system's "
                "files to resolve them against"], None
    spec.system.manifest = simulation.pin_manifest(ws, made)
    problems = []
    # what only an observable over another system's stage names is that system's to resolve,
    # as the measurement reads it in that system's own manifest
    own = {selection_key(r) for r in references(spec.model_copy(update={"observables": {
        n: o for n, o in spec.observables.items()
        if not getattr(spec.stage(o.over), "parameters_from", "")}}))}
    for ref in refs:
        found = resolve(made, ref, spec.system.selections, ws)
        if isinstance(found, SelectionFinding) and selection_key(ref) not in own:
            continue
        if isinstance(found, SelectionFinding):
            problems.append(f"{ref} resolves to no atoms of the system: {found.message}"
                            + (f" (it has: {', '.join(found.candidates[:12])})"
                               if found.candidates else ""))
            continue
        spec.system.resolved[selection_key(ref)] = simulation.pin_selection(ws, found)
    view = made.view()
    view["selection_findings"] = [f.model_dump(mode="json")
        for ref in refs
        if (selection := simulation.pinned_selection(ws, spec, selection_key(ref))) is not None
        for f in selection.findings]
    return problems, view


def _method_card(ctx: ToolContext, spec: simulation.SimulationSpec, methods, *,
                 preview=False, rules: Sequence = ()):
    """The knowledge card with the region's potentials resolved by the engine under the
    researcher's lock ``rules``, and that resolution (None without a QM part)."""
    from myrmidon.analysis.selection import protocol_manifest
    from myrmidon.engines.registry import adapter_with
    from myrmidon.knowledge.methods import MethodFit, method_context, protocol_of

    if preview:
        from myrmidon.engines.facts import system_manifest

        files = {f.kind: ctx.workspace.resolve(f.path) for f in spec.system.files}
        manifest = system_manifest(ctx, files, cached_only=True) if files else None
    else:
        manifest = protocol_manifest(ctx, spec)
    owner = adapter_with("qm_method")
    evidence = (owner.qm_method.evidence(ctx, spec, manifest, rules)
                if owner is not None and owner.qm_method is not None and "qm" in methods.values
                else None)
    qm = methods.specs.get("qm")
    fit = (MethodFit(verdict=evidence.verdict, elements=list(evidence.elements),
                     reason=evidence.reason) if evidence else None)
    card = method_context(
        methods.layered(), protocol_of(ctx, spec),
        fits={qm.id: fit} if qm and fit else None,
        choices={m.id: methods.values[role] for role, m in methods.specs.items()})
    return card, evidence


def _method_evidence(ctx: ToolContext, spec: simulation.SimulationSpec, facts: dict,
                     rules: Sequence = ()):
    """The method card the protocol's Hamiltonian is computed with, its evidence shown beside
    the energy, refused before anything binds where its methods or potentials are unknown."""
    from myrmidon.knowledge.methods import MethodStore, methods_for

    ff = facts.get("forcefield")
    methods = methods_for(spec, MethodStore.default(), ff.value if ff else None)
    precheck(ctx, [Precondition(id="MANDATE_METHOD_UNKNOWN", message=message,
                               suggestion="name a loaded method for this role",
                               needs=["hamiltonian"]) for message in methods.missing])
    card, evidence = _method_card(ctx, spec, methods, rules=rules)
    findings = []
    if evidence is not None:
        precheck(ctx, list(evidence.refusals))
        if evidence.verdict == "unknown":
            findings.append(Finding(id="QM_METHOD_FIT_UNKNOWN", message=f"{evidence.reason}: "
                                    + ", ".join(evidence.elements)))
    spec.hamiltonian.evidence = card.approval_lines()
    return card, findings


def _read_system(spec: simulation.SimulationSpec, facts: dict) -> str:
    """What the protocol leaves unstated of the system, read from its files into it: the
    force field's method from the topology's include. Returns the sentence that asks the
    model to confirm it; "" when nothing was read."""
    from myrmidon.knowledge.methods import MethodStore, methods_for

    said = []
    ff = facts.get("forcefield")
    found = methods_for(spec, MethodStore.default(), ff.value if ff else None)
    if "mm" in found.specs and spec.hamiltonian.mm != found.specs["mm"].id:
        # left out, or named by the force field rather than the method that computes it
        named = spec.hamiltonian.mm or (ff.value if ff else "")
        spec.hamiltonian.mm = found.specs["mm"].id
        said.append(f"force field {named}, computed as {spec.hamiltonian.mm}")
    return ("Read from the topology: " + "; ".join(said) + ". Confirm them, or write them "
            "as they are.") if said else ""


def incoherent(said: list[str], findings: Sequence[Finding] = (),
             code: str = "MANDATE_STAGE") -> Observation:
    """The refusal of a protocol or mandate whose parts do not hold together: each reason a
    finding."""
    return Observation(
        ok=False, summary="it does not hold together as written: " + " ".join(said),
        findings=[Finding(id=code, message=m) for m in said] + list(findings),
        error=ToolError(code=code, message=said[0],
                        hint="make the stages, the references and the locks agree: name "
                        "the components, groups or selections the manifest shows"))


def unsupported_scan(stages: Sequence[simulation.Stage]) -> Observation | None:
    """The refusal of a stage scanning another parameter than its frames: only a scan over
    frames is run, so any other would be priced once per value and run once."""
    said = [f"stage {s.name}: scan over {s.scan.parameter}; a stage scans its frames only"
            for s in stages if s.scan is not None and s.scan.parameter != "frames"]
    if not said:
        return None
    return incoherent(said, code="SCAN_PARAMETER_UNSUPPORTED").model_copy(update={
        "error": ToolError(code="SCAN_PARAMETER_UNSUPPORTED", message=said[0],
                           hint="write one single_point_calculation stage per parameter "
                           "value; Stage.scan runs parameter='frames' only")})


def _observe_protocol(ctx: ToolContext, spec: simulation.SimulationSpec, comp,
                      summary: str) -> Observation:
    return Observation(
        ok=True, summary=summary, path=PROTOCOL_FILE,
        estimate_core_h=comp.estimate_core_h, unpriced=list(comp.unpriced),
        stage_prices={name: p.model_dump() for name, p in comp.prices.items()},
        text="\n".join(mandates.protocol_lines(spec, comp, detail=True)))


def _derived_charges(ws) -> dict[str, int]:
    """Each coupled stage's QM charge the study's ledger last records as taken from its
    atoms' topology charges (a ``default``), by its path: what a protocol written again
    derives anew from the system as it is then, unless the researcher has since said
    another."""
    out: dict[str, int] = {}
    for _, d in study_decisions(ws.ledger.events(), forms=False):
        if d.subject.endswith(".qm_region.charge"):
            if d.by == "default" and d.choice.lstrip("+-").isdigit():
                out[d.subject] = int(d.choice)
            else:
                out.pop(d.subject, None)
    return out


def _record_charges(ctx: ToolContext, spec: simulation.SimulationSpec,
                    derived: dict[str, tuple[int, str]], recorded: dict[str, int]) -> None:
    """Each QM charge the protocol took from its atoms' topology charges, recorded on the
    ledger as the default it is (decision_record), with the manifest it was read from; one
    the ledger records already at that value is not recorded twice."""
    source = spec.system.manifest.path if spec.system.manifest else None
    for path, (value, words) in derived.items():
        if recorded.get(path) == value:
            continue
        record_decision(ctx, DecisionRequest.model_validate({
            "category": "modeling", "subject": path, "choice": str(value), "by": "default",
            "basis": {"says": words, "references": [
                {"kind": "file", "ref": source, "claim": "the topology charges of the "
                 "region's atoms, as the system's manifest holds them"}] if source else []}}))


#: what of a comparison stands once a run of one of its matched starts was submitted
_FROZEN_FIELDS = ("hypothesis", "competing_explanation", "observable", "roles", "arms",
                 "contrast", "meaningful_effect", "allowed_followups")


def workflow_design_blocker(spec, baseline):
    """Match the signed design, retaining the one declared extension's new bindings."""
    if not baseline:
        return "the protocol has no recorded approval baseline"
    approved = dict(baseline.get("design") or {})
    current = spec.guided_design() or {}
    groups = approved.pop("parallel_groups", {})
    if groups != spec.parallel_groups():
        return "parallel group membership differs from the approved protocol"
    if current == approved:
        return ""
    old = approved.get("comparison") or {}
    previous = {s["id"] for s in old.get("matched_starts", [])}
    allowed = {f["id"] for f in old.get("allowed_followups", [])}
    now = current.get("comparison") or {}
    extra = [s for s in now.get("matched_starts", []) if s["id"] not in previous]
    if len(extra) == 1 and extra[0].get("followup") in allowed:
        now["matched_starts"].remove(extra[0])
        (current.get("design", {}).get("bindings") or {}).pop(extra[0]["id"], None)
        if current == approved:
            return ""
    return "the recorded scientific design differs from its approval"


def _held_comparisons(ws, existing: simulation.SimulationSpec | None,
                      spec: simulation.SimulationSpec
                      ) -> list[Precondition]:
    """What refuses the protocol's comparisons. A comparison the study holds stands as
    written once a run of one of its matched starts was submitted: its ``_FROZEN_FIELDS``,
    each matched start already run and the follow-up any held start states are not changed
    or removed, and a start is added only as a follow-up, naming in its ``followup`` one
    the comparison allows (COMPARISON_FROZEN). A comparison takes one follow-up start: a second, or
    several at once, is refused (COMPARISON_BRANCH_EXHAUSTED). What a follow-up costs is
    the mandate's ceiling's to hold, where every run is priced."""
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.orchestration.position import LedgerView, run_positions

    if existing is None or not (existing.comparisons or existing.workflow):
        return []
    store = existing_jobstore(ws)
    ran = {run.stage for run in run_positions(LedgerView.read(ws),
                                              store.list() if store else [])}
    refusals: list[Precondition] = []
    for cid, old in existing.comparisons.items():
        begun = [s for s in old.matched_starts if ran & set(s.stages.values())]
        if not begun:
            continue
        new = spec.comparisons.get(cid)
        stated = {s.id: s for s in new.matched_starts} if new is not None else {}
        held = {s.id: s for s in old.matched_starts}
        added = [s for s in stated.values() if s.id not in held]
        changed = [f for f in _FROZEN_FIELDS
                   if new is None or getattr(new, f) != getattr(old, f)]
        changed += [f"matched_starts.{s.id}" for s in begun if stated.get(s.id) != s]
        changed += [f"matched_starts.{s.id}.followup" for s in old.matched_starts
                    if s not in begun and s.id in stated
                    and stated[s.id].followup != s.followup]
        changed += [f"matched_starts.{s.id}" for s in added if not s.followup]
        if changed:
            refusals.append(Precondition(
                id="COMPARISON_FROZEN", needs=["comparisons"],
                message=f"comparison {cid} has runs of its matched start(s) "
                f"{', '.join(s.id for s in begun)} submitted, and this write changes its "
                f"{', '.join(changed)}: what a comparison tests is stated before it is run",
                suggestion=f"protocol_write with comparisons.{cid} as the study holds it "
                "(leave comparisons out to keep it); a matched start is added only with "
                "its followup naming one of the comparison's allowed_followups ("
                + (", ".join(f.id for f in old.allowed_followups) or "it allows none")
                + "), and a new question is a new comparison under another name",
                details={"comparison": cid, "reason": "design_changed", "fields": changed}))
            continue
        if not added:
            continue
        before = [s.id for s in old.matched_starts if s.followup and s.id in stated]
        if len(added) > 1 or before:
            refusals.append(Precondition(
                id="COMPARISON_BRANCH_EXHAUSTED", needs=["comparisons"],
                message=f"comparison {cid} takes one follow-up once its runs are submitted, "
                f"and this write adds {', '.join(s.id for s in added)}"
                + (f" beside {', '.join(before)}" if before else ""),
                suggestion="study_report the comparison over the matched starts it has, "
                "with what remains open as the claim's next_test",
                details={"comparison": cid, "starts": [s.id for s in added],
                         "reason": "second_followup"}))
    return [*refusals, *_held_design(existing, spec, ran)]


#: the one refusal of a guided design that does not bind its primary observable
DESIGN_UNRESOLVED = "ACTIVE_SITE_DESIGN_UNRESOLVED"
#: what two arms' deliverables agree on to be one observable: the property, the atoms and
#: the cutoffs that define the number; the stage is what the comparison varies
_MATCHED_FIELDS = frozenset({"property", "target", "reference", "atoms", "pairs", "angles",
                             "dihedrals", "cutoff_angstrom", "angle_cutoff_deg", "element",
                             "identity"})
#: what marks a deliverable's name as several things listed in words
_LISTED = (",", ";", "\n")


def _bound(spec: simulation.SimulationSpec, binding,
           where: dict, unresolved: list[dict]) -> dict:
    """One primary binding as it resolves on the protocol: its row, with the quantity and
    unit the deliverable's property declares where the binding leaves them unset; what
    keeps it from binding one measurement is added to ``unresolved``."""
    row = {**where, "stage": binding.stage, "deliverable": binding.deliverable,
           "quantity": binding.quantity, "unit": binding.unit}

    def no(reason: str, message: str) -> dict:
        unresolved.append({"reason": reason, **where, "stage": binding.stage,
                           "deliverable": binding.deliverable,
                           "message": f"{binding.deliverable!r} over {binding.stage}: "
                           + message})
        return row

    o = spec.observables.get(binding.deliverable)
    if o is None:
        if any(mark in binding.deliverable for mark in _LISTED):
            return no("prose_list", "a list in words names no one deliverable")
        return no("deliverable_unknown", "the protocol declares no such observable ("
                  + (", ".join(spec.observables) or "it declares none") + ")")
    if o.over != binding.stage:
        return no("stage_mismatch", f"that observable is measured over {o.over or 'no stage'}")
    declared = OBSERVABLES.get(o.property)
    if declared is None:  # a tool's or a script's own measurement: nothing declares its parts
        return row if binding.quantity else no(
            "measurement_undeclared", "a measurement no property declares states the "
            "quantity read of it")
    names = (list(getattr(o, declared.named_atoms))
             if declared.named_atoms and not declared.combines
             else [declared.name] if declared.stated_by == "extractor" else [])
    if binding.quantity and names and binding.quantity not in names:
        return no("quantity_unknown", f"it states {', '.join(names)}, not {binding.quantity}")
    if not binding.quantity and len(names) > 1:
        return no("quantity_ambiguous", f"it states {', '.join(names)}: name one")
    if binding.unit and declared.unit and binding.unit != declared.unit:
        return no("unit_mismatch", f"it is stated in {declared.unit}, not {binding.unit}")
    return {**row, "quantity": binding.quantity or (names[0] if names else ""),
            "unit": binding.unit or declared.unit}


def _compared_rows(spec: simulation.SimulationSpec, design,
                   comp: simulation.ComparisonSpec, unresolved: list[dict]) -> list[dict]:
    """The rows of a comparison design, one per matched start and arm it binds, held to the
    comparison it references: a binding for every arm of every start and for no other, on
    the stage that start runs the arm on, all of one observable in one unit, and the arms'
    Hamiltonians the ones its kind compares."""
    def no(reason: str, message: str, **where) -> None:
        unresolved.append({"reason": reason, **where, "message": message})

    rows: list[dict] = []
    bound: list[dict] = []  # the rows nothing keeps from binding, compared with each other
    starts = {start.id: start for start in comp.matched_starts}
    for sid, arms in design.bindings.items():
        for arm in arms if sid in starts else [""]:
            if sid not in starts or arm not in comp.arms:
                no("binding_unmatched", f"the comparison has no matched start {sid!r}"
                   + (f" with an arm {arm!r}" if arm else ""), start=sid, arm=arm)
    for sid, start in starts.items():
        for arm in comp.arms:
            binding = design.bindings.get(sid, {}).get(arm)
            where = {"start": sid, "arm": arm}
            if binding is None:
                no("binding_missing", f"matched start {sid} binds no deliverable for arm "
                   f"{arm}", **where)
            elif binding.stage != start.stages[arm]:
                no("stage_mismatch", f"matched start {sid} runs arm {arm} on "
                   f"{start.stages[arm]}, not {binding.stage}", **where, stage=binding.stage,
                   deliverable=binding.deliverable)
            else:
                open_before = len(unresolved)
                rows.append(_bound(spec, binding, where, unresolved))
                bound += rows[-1:] if len(unresolved) == open_before else []
    def matched(name: str) -> dict:
        definition = spec.observables[name].model_dump(mode="json", include=_MATCHED_FIELDS)
        if design.kind == "chemical_state_comparison":
            # arms built apart name their own atoms (a proton's hydrogen differs by state):
            # what they share is the labels of the atoms' tuples
            definition |= {f: sorted(definition[f]) for f in ("pairs", "angles", "dihedrals")
                           if f in definition}
        return definition

    stated = [(row, matched(row["deliverable"])) for row in bound]
    for row, definition in stated[1:]:
        first, reference = stated[0]
        where = {"start": row["start"], "arm": row["arm"], "deliverable": row["deliverable"]}
        if definition != reference or row["quantity"] != first["quantity"]:
            no("definition_mismatch", f"{row['deliverable']!r} is not the observable "
               f"{first['deliverable']!r} is: an effect is taken between two measurements "
               "of one property of the same atoms", **where)
        elif row["unit"] and first["unit"] and row["unit"] != first["unit"]:
            no("unit_mismatch", f"{row['deliverable']!r} is stated in {row['unit']} and "
               f"{first['deliverable']!r} in {first['unit']}", **where)
    if any(mark in comp.observable for mark in _LISTED):
        no("prose_list", f"comparison {design.comparison} names its observable as a list "
           "in words; a design measures one", deliverable=comp.observable)
    if None not in (design.meaningful_effect, comp.meaningful_effect) \
            and design.meaningful_effect != comp.meaningful_effect:
        no("effect_mismatch", f"the design's smallest effect that matters is "
           f"{design.meaningful_effect:g} and comparison {design.comparison}'s "
           f"{comp.meaningful_effect:g}")
    coupled = {arm: {spec.stage(start.stages[arm]).regime != "mm" for start in starts.values()}
               for arm in comp.arms}
    pair = comp.contrast_arms()
    held = (all(c == {True} for c in coupled.values())
            if design.kind == "chemical_state_comparison" else
            sorted(map(sorted, (coupled[arm] for arm in pair))) == [[False], [True]])
    if not held:
        no("regime_mismatch", "two chemical states are both sampled with the coupled "
           "Hamiltonian at every matched start"
           if design.kind == "chemical_state_comparison" else
           f"a classical baseline contrasts one arm sampled with the coupled Hamiltonian "
           f"and one with the classical at every matched start, and {' and '.join(pair)} "
           "are not that")
    return rows


def _named_rows(spec: simulation.SimulationSpec, cid: str, comp: simulation.ComparisonSpec,
                measured: Sequence[tuple[str, str]], unresolved: list[dict]) -> list[dict]:
    """The rows of a comparison stated without a design, by the names its measurements
    were given: per matched start and arm, the deliverable declared, or the measurement
    recorded (``measured``: name and stage), over the stage that start runs the arm on, as
    ``<observable>_<arm>_<start>``, else ``<observable>_<arm>``, else ``<observable>``. No
    other stage is read; a start and arm nothing names stays unresolved."""
    rows = []
    for start in comp.matched_starts:
        for arm in comp.arms:
            stage = start.stages[arm]
            on_stage = {name for name, o in spec.observables.items() if o.over == stage} | {
                name for name, over in measured if over == stage}
            found = next((name for name in (f"{comp.observable}_{arm}_{start.id}",
                                            f"{comp.observable}_{arm}", comp.observable)
                          if name in on_stage), None)
            if found is None:
                listed = any(mark in comp.observable for mark in _LISTED)
                unresolved.append({
                    "reason": "prose_list" if listed else "binding_missing",
                    "start": start.id, "arm": arm, "stage": stage,
                    "message": f"comparison {cid}: nothing measured over {stage} is named "
                    f"for arm {arm} of matched start {start.id} by {comp.observable!r}"})
                continue
            rows.append({"start": start.id, "arm": arm, "stage": stage, "deliverable": found,
                         "quantity": "", "unit": ""})
    return rows


def resolved_design(spec: simulation.SimulationSpec, comparison: str = "",
                    measured: Sequence[tuple[str, str]] = ()) -> dict | None:
    """The evidence design of a protocol as it resolves on that protocol, never on another
    stage than the one it designates and never by rewriting it: the guided design it
    states (``comparison`` unset, or the comparison that design references), else the
    comparison named, read by its measurements' names (``_named_rows``; ``measured``: the
    name and stage of each recorded measurement the protocol does not declare). None for a
    protocol that states neither.

    - ``kind``: the design's, or ``legacy_comparison``; ``guided`` whether it was stated.
    - ``state``, ``comparison``, ``contrast``, ``expected_sign``, ``meaningful_effect``: of
      the state or the comparison it answers by ("" or None where it has none);
      ``meaningful_effect_unit`` the unit its primary measurement is stated in, which the
      smallest effect is in ("" where nothing declares it).
    - ``bindings``: per primary measurement its ``start`` and ``arm`` (a single state: ""
      and the state's label), ``stage``, ``deliverable``, ``quantity`` and ``unit`` ("" where
      nothing declares them).
    - ``unresolved``: what keeps it from binding one measurement each, by ``reason`` with
      its ``message`` and where it is; empty for a design that resolves."""
    design = spec.design_of("qmmm")
    unresolved: list[dict] = []
    guided = design is not None and comparison in ("", getattr(design, "comparison", None))
    if guided and design.kind == "single_state":
        rows = []
        for name in design.production:
            stage = spec.stage(name)
            reason = ("stage_mismatch" if stage is None else
                      "regime_mismatch" if stage.regime == "mm" else
                      "binding_missing" if all(b.stage != name for b in design.primary)
                      else "")
            if reason:
                unresolved.append({"reason": reason, "stage": name, "message": {
                    "stage_mismatch": f"production stage {name!r} is no stage of the protocol",
                    "regime_mismatch": f"production stage {name} is classical: one state is "
                    "characterized over stages sampled with the coupled Hamiltonian",
                    "binding_missing": f"production stage {name} binds no primary "
                    "deliverable"}[reason]})
        for binding in design.primary:
            where = {"start": "", "arm": design.state}
            if binding.stage not in design.production:
                unresolved.append({
                    "reason": "stage_mismatch", **where, "stage": binding.stage,
                    "deliverable": binding.deliverable,
                    "message": f"{binding.deliverable!r} is bound over {binding.stage}, "
                    "which is none of the design's production stages"})
            else:
                rows.append(_bound(spec, binding, where, unresolved))
        compared = None
    elif guided:
        compared = spec.comparisons.get(design.comparison)
        if compared is None:
            unresolved.append({
                "reason": "comparison_unknown", "message": f"the protocol states no "
                f"comparison {design.comparison!r} ("
                + (", ".join(spec.comparisons) or "it states none") + ")"})
        rows = _compared_rows(spec, design, compared, unresolved) if compared else []
    elif comparison in spec.comparisons:
        compared = spec.comparisons[comparison]
        rows = _named_rows(spec, comparison, compared, measured, unresolved)
    else:
        return None
    cells = [(row["stage"], row["deliverable"], row["quantity"]) for row in rows]
    unresolved += [{"reason": "ambiguous_binding", **row,
                    "message": f"{row['deliverable']!r} over {row['stage']} is bound more "
                    "than once: each state, start and arm is read by a measurement of its "
                    "own"} for row, cell in zip(rows, cells, strict=True)
                   if cells.count(cell) > 1]
    return {
        "kind": design.kind if guided else "legacy_comparison", "guided": guided,
        "state": getattr(design, "state", "") if guided else "",
        "comparison": (getattr(design, "comparison", "") if guided else comparison),
        "contrast": compared.contrast if compared else "",
        "expected_sign": (getattr(design, "expected_sign", None) if guided else None)
        or (compared.expected_sign if compared else None),
        "meaningful_effect": (getattr(design, "meaningful_effect", None) if guided else None)
        or (compared.meaningful_effect if compared else None),
        "meaningful_effect_unit": next((row["unit"] for row in rows if row.get("unit")), ""),
        "bindings": rows, "unresolved": unresolved}


def _held_design(existing: simulation.SimulationSpec, spec: simulation.SimulationSpec,
                 ran: set[str]) -> list[Precondition]:
    """What refuses a change to the guided design the study holds, given the stages a run
    was submitted of (``ran``): one state's design stands whole once one of its production
    stages ran; a comparison design's kind, comparison, expected sign and smallest effect,
    and the primary bindings of each matched start already run, stand once one of those
    starts ran (ACTIVE_SITE_DESIGN_FROZEN). A follow-up start binds its own arms."""
    old = existing.design_of("qmmm")
    if old is None:
        return []
    if old.kind == "single_state":
        begun = {""} if ran & set(old.production) else set()
    else:
        compared = existing.comparisons.get(old.comparison)
        begun = {start.id for start in (compared.matched_starts if compared else [])
                 if ran & set(start.stages.values())}
    if not begun:
        return []

    def standing(of: simulation.SimulationSpec) -> dict:
        stated = of.design_of("qmmm")
        resolved = resolved_design(of) if stated is not None else None
        if resolved is None:
            return {}
        return {**{k: resolved[k] for k in ("kind", "state", "comparison", "expected_sign",
                                            "meaningful_effect")},
                "production": getattr(stated, "production", None),
                "roles": getattr(stated, "roles", None),
                "bindings": [row for row in resolved["bindings"] if row["start"] in begun]}

    was, now = standing(existing), standing(spec)
    changed = [k for k, v in was.items() if (now.get(k) or None) != (v or None)]
    if not changed:
        return []
    return [Precondition(
        id="ACTIVE_SITE_DESIGN_FROZEN", needs=["active_site"],
        message="a production run the study's design reads was submitted, and this write "
        f"changes its {', '.join(changed)}: what a study measures to answer its question is "
        "stated before it is run",
        suggestion="protocol_write with active_site as the study holds it (leave it out "
        "to keep it); another primary contrast is a design of its own in a new study",
        details={"reason": "design_changed", "fields": changed})]


def _held_ligand_placement(ws, existing: simulation.SimulationSpec | None,
                      spec: simulation.SimulationSpec) -> list[Precondition]:
    """What refuses a change to the pose screen the study holds: once a run of any
    candidate's stage is submitted, its candidates, maps, mask and tolerances stand
    (CRYOEM_POSE_DESIGN_FROZEN), so no candidate is dropped and no tolerance chosen after
    an outcome is seen."""
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.orchestration.position import LedgerView, run_positions

    old = existing.design_of("ligand_placement") if existing is not None else None
    new = spec.design_of("ligand_placement")
    if old is None or old == new:
        return []
    store = existing_jobstore(ws)
    ran = {run.stage for run in run_positions(LedgerView.read(ws),
                                              store.list() if store else [])}
    if not ran & set(old.stages()):
        return []
    changed = [k for k in type(old).model_fields
               if new is None or getattr(new, k) != getattr(old, k)]
    return [Precondition(
        id="CRYOEM_POSE_DESIGN_FROZEN", needs=["cryoem_pose"],
        message=f"a candidate pose's stage was submitted under the pose screen, and this write "
        f"changes its {', '.join(changed)}: what a screen is judged by is stated before any "
        "pose is refined",
        suggestion="protocol_write with cryoem_pose as the study holds it (leave it out to "
        "keep it); another screen is a study of its own",
        details={"reason": "design_changed", "fields": changed})]


def _held_calibration(ws, existing: simulation.SimulationSpec | None,
                      spec: simulation.SimulationSpec) -> list[Precondition]:
    """What refuses a change to the calibration design the study holds: once a reference
    dataset was assembled, its targets, endpoint, stages, bounds and split stand
    (FORCE_MATCHING_DESIGN_FROZEN), so no endpoint is chosen after the data are seen."""
    from myrmidon.core.fitting import DatasetSummary

    old = existing.force_matching if existing is not None else None
    if old is None or old == spec.force_matching or not any(
            ev.ok and isinstance(ev.result, DatasetSummary) for ev in ws.ledger.events()):
        return []
    new = spec.force_matching
    changed = [k for k in simulation.ForceMatchingDesign.model_fields
               if new is None or getattr(new, k) != getattr(old, k)]
    return [Precondition(
        id="FORCE_MATCHING_DESIGN_FROZEN", needs=["force_matching"],
        message=f"a reference dataset was assembled under the calibration design, and this "
        f"write changes its {', '.join(changed)}: what a calibration is judged by is stated "
        "before its data are seen",
        suggestion="protocol_write with force_matching as the study holds it (leave it out "
        "to keep it); another endpoint is a calibration of its own in a new study",
        details={"reason": "design_changed", "fields": changed})]


#: what one state's design's reaction roles are resolved under, beside the comparisons'
ACTIVE_SITE = "active_site"


def _reaction_roles(ctx: ToolContext, spec: simulation.SimulationSpec
                    ) -> tuple[list[Precondition], dict[str, dict[str, dict]]]:
    """(what keeps the reaction roles stated from being the reaction's, comparison -> arm
    -> the atoms its roles resolved to): each comparison's roles, and one state's design's
    (under ``ACTIVE_SITE``, by its state's label), resolved against the system's manifest
    and structure and the topology each arm's stages run on
    (analysis/selection.py::resolve_reaction_roles). A protocol with no built
    system resolves none: nothing of it can run."""
    from myrmidon.analysis.selection import protocol_manifest, resolve_reaction_roles
    from myrmidon.core.lineage import stage_parameters, system_file

    ws = ctx.workspace
    stated = {cid: (comp.roles, {arm: [start.stages[arm] for start in comp.matched_starts]
                                 for arm in comp.arms})
              for cid, comp in spec.comparisons.items() if comp.roles is not None}
    design = spec.design_of("qmmm")
    if design is not None and getattr(design, "roles", None) is not None:
        stated[ACTIVE_SITE] = (design.roles, {design.state: design.production})
    manifest = protocol_manifest(ctx, spec) if stated else None
    if manifest is None:
        return [], {}
    refusals: list[Precondition] = []
    resolved: dict[str, dict[str, dict]] = {}
    for cid, (roles, arms) in stated.items():
        seen: dict[tuple[str, str], object] = {}
        for arm, names in arms.items():
            for name in dict.fromkeys(names):
                topology = stage_parameters(ws, spec, spec.stage(name))[0]
                structure = system_file(ws, spec, "structure", name)
                if not (topology and structure):
                    continue
                if (topology, structure) not in seen:
                    seen[topology, structure] = found = resolve_reaction_roles(
                        ctx, ws.resolve(topology), ws.resolve(structure), manifest,
                        roles, selections=spec.system.selections)
                    if isinstance(found, Precondition):
                        found.details.update(comparison=cid, arm=arm, stage=name)
                        refusals.append(found)
                found = seen[topology, structure]
                if not isinstance(found, Precondition):
                    resolved.setdefault(cid, {})[arm] = found.model_dump(
                        exclude_defaults=True)
    return refusals, resolved


@recorded("protocol_write")
def write_study_protocol(ctx: ToolContext, params: ProtocolStatement) -> Observation:
    """The study's protocol written from a protocol_write call: the call's fields over the
    protocol the study holds and its published protocol's, bound to the system's manifest,
    each coupled stage's QM charge read from its atoms, compiled and priced stage by stage
    under the researcher's locks; refused where it does not hold together, where its guided
    design binds no one declared measurement, or where it breaks what a mandate pins or
    locks (a revision of the mandate is the researcher's). The design as resolved is
    returned beside the stage prices."""
    ws = ctx.workspace
    if (old := mandates.schema_refusal(ws)) is not None:
        return refused([old])
    existing = read_protocol(ws)
    params = _as_stated(params)
    named_protocol = "protocol" in params.model_fields_set
    # the files a held protocol carries stood when it was written; only a call's own are held
    # to how the study recorded them
    files_stated = "system_files" in params.model_fields_set
    if existing is not None:
        params = _carried(params, existing)
    stated = params
    params = _from_protocol(ctx, params)
    if params is None and not named_protocol:
        params = stated  # a held protocol's published sequence this machine lacks
    if params is None:
        from myrmidon.knowledge.methods import ProtocolStore

        known = ", ".join(sorted(p.id for p in (ctx.protocols or ProtocolStore.default()).all()))
        why = f"no protocol {stated.protocol!r} on this machine; published: {known}"
        return Observation(ok=False, summary=why, error=ToolError(
            code="PROTOCOL_UNKNOWN", message=why, hint="name one of them, or none"))
    params = params.model_copy(update=dict(
        system_description=params.system_description or "",
        system_files=params.system_files or [], selections=params.selections or {},
        protocol=params.protocol or "", stages=params.stages or [],
        comparisons=params.comparisons or {},
        observables={name: {**d, "property": property_named(d["property"])}
                     if d.get("property") else d
                     for name, d in (params.observables or {}).items()}))
    try:
        params = _seed_sources(ctx, params, existing)
    except (ValueError, OSError, KeyError) as exc:
        return failed("SEED_INPUT_UNRESOLVED", str(exc))
    missing = [f.path for f in params.system_files if not ws.resolve(f.path).is_file()]
    if missing:
        return failed("MANDATE_SYSTEM_FILE_MISSING", "no such system file(s): "
                      + ", ".join(missing), "system_files: files the study holds")
    mismatched = _mismatched_system_kinds(ws, params.system_files) if files_stated else []
    if mismatched:
        return failed("MANDATE_SYSTEM_FILE_KIND_MISMATCH",
                      "system_files kind disagrees with how the study recorded the file: "
                      + "; ".join(mismatched),
                      "pass each ledger-written file under the artifact kind that wrote it, "
                      "or omit derived QM selection files so protocol_write attaches them")
    unknown = _unknown_params(params.observables)
    if unknown:
        return failed("MANDATE_DELIVERABLE_PARAM_UNKNOWN", "an observable's params are its "
                      "tool's parameters: " + "; ".join(unknown),
                      "observables: each one's params, only keys its tool takes")
    viewed, refusal = _system_views(ctx, params)
    if refusal is not None:
        return refusal
    from myrmidon.core.contracts import includes_of

    files = [simulation.SystemFile(path=ws.relpath(at), kind=f.kind, source=ws.sibling_path(at))
             for f in params.system_files for at in [ws.resolve(f.path)]]
    if any(s.qm_region is not None for s in params.stages):
        files += _selection_files(ws, {f.kind for f in files}, {s.name for s in params.stages})
    for f in list(files):  # generated/shared roots own their discovered includes
        for path in includes_of(f.kind, ws.resolve(f.path)):
            if ws.relpath(path) not in {x.path for x in files}:
                files.append(simulation.SystemFile(path=ws.relpath(path), kind="itp",
                                                   source=ws.sibling_path(path)))
    # a topology a stage runs on, by the path its system file is held at
    names = {s.name for s in params.stages}
    stages = [s.model_copy(update={"parameters_from": ws.relpath(ws.resolve(s.parameters_from))})
              if s.parameters_from and s.parameters_from not in names else s
              for s in params.stages]
    try:
        held = mandates.read_mandate(ws)
        spec = simulation.SimulationSpec(
            protocol=params.protocol, hamiltonian=params.hamiltonian or simulation.Hamiltonian(),
            question=held.question if held is not None else
            existing.question if existing is not None else "",
            system=simulation.SystemSpec(description=params.system_description, files=files,
                                         selections=params.selections),
            stages=stages, comparisons=params.comparisons, workflow=params.workflow,
            force_matching=params.force_matching, criteria=params.criteria,
            # a study keeps the layout its protocol file was first written in
            schema=existing.schema_version if existing is not None
            else simulation.PROTOCOL_SCHEMA,
            **{name: getattr(params, name) for name in simulation.LEGACY_DESIGNS})
        spec.observables = {name: simulation.observable_of(d, spec)
                            for name, d in params.observables.items()}
        bounds = spec.force_matching.non_regression if spec.force_matching else []
        unknown = [b.observable for b in bounds if b.observable not in spec.observables]
        if unknown:
            raise ValueError(f"force_matching: non-regression observable(s) "
                             f"{', '.join(unknown)} are no observables of the protocol")
    except (ValidationError, ValueError) as exc:  # the parts do not hold together
        said = ([e["msg"].removeprefix("Value error, ") for e in exc.errors()
                 if e["type"] == "value_error"] if isinstance(exc, ValidationError)
                else [str(exc)])
        if not said:
            raise
        return incoherent(said)
    if (refusal := unsupported_scan(spec.stages)) is not None:
        return refusal
    held_design = [*_held_comparisons(ws, existing, spec), *_held_calibration(ws, existing, spec),
                   *_held_ligand_placement(ws, existing, spec)]
    if held_design:
        return refused(held_design)
    design = resolved_design(spec) if spec.design_of("qmmm") is not None else None
    if design is not None and design["unresolved"]:
        # nothing is priced for a question no declared measurement answers
        return refused([Precondition(
            id=DESIGN_UNRESOLVED, needs=["active_site"], message=said.pop("message"),
            suggestion="protocol_write with active_site binding each production stage, or "
            "each arm of each matched start, to one observable the protocol declares over "
            "that stage", details=said) for said in map(dict, design["unresolved"])])
    from myrmidon.execution.gate import protocol_facts

    locks = list(held.locks) if held is not None else []
    approved = mandates.holding(ws)
    moved = mandates.unpinned(ws, spec, approved) if approved is not None else []
    if moved:  # the system the researcher approved is theirs to change, by a revision
        why = (f"{', '.join(moved)}: not the files the approved mandate pins; the system is "
               "the researcher's to change")
        return incoherent([why], code="MANDATE_SYSTEM").model_copy(update={
            "error": ToolError(code="MANDATE_SYSTEM", message=why,
                               hint="protocol_write over the pinned system, or ask the "
                               "researcher: mandate_write with revise=true and the reason")})
    unresolved, manifest_view = _bind(ctx, spec)
    if unresolved:  # every stage and measurement reads these atoms: nothing binds without them
        return incoherent([*mandates.lock_findings(spec, locks), *unresolved])
    unreactive, roles = _reaction_roles(ctx, spec)
    if unreactive:  # a comparison over atoms that are not the reaction's measures nothing
        return refused(unreactive)
    reading = protocol_facts(ctx, spec)
    facts = reading.value
    findings = [*reading.findings("system"), *(Finding.model_validate(f) for f in
                (manifest_view or {}).get("selection_findings", []))]
    read = _read_system(spec, facts)
    card, method_findings = _method_evidence(ctx, spec, facts, locks)
    defaults = _derived_charges(ws)
    asked, derived = region_charges(ctx, spec, locks, defaults)
    chemistry = open_chemistry(ws, spec.stages, locks)
    findings += chemistry.findings
    from myrmidon.knowledge.methods import TemplateStore, step_problems

    unbound = step_problems(spec, locks, TemplateStore.default())
    if approved is not None:
        # what the researcher locked is theirs to change, by a revision
        broken = list(mandates.lock_findings(spec, approved.locks))
        baseline = mandates.approved_protocol(ws, approved).get("design") or {}
        if spec.parallel_groups() != baseline.get("parallel_groups", {}):
            broken.append("parallel group membership differs from the approved protocol")
        if broken:
            return incoherent(broken, findings, code="MANDATE_DECISION").model_copy(update={
                "error": ToolError(code="MANDATE_DECISION", message=broken[0],
                                   hint="keep the stage as the researcher locked it, or ask "
                                   "them: mandate_write with revise=true and the reason")})
    comp = compiled(ctx, spec, locks, facts)
    precheck(ctx, comp.requirements)
    if unbound or comp.problems:  # what would be run cannot be compiled as written
        return incoherent([*unbound, *comp.problems], findings)
    findings += method_findings
    spec = simulation.write_protocol(ws, spec)
    _record_charges(ctx, spec, derived, defaults)
    questions = [*chemistry.questions, *asked]
    summary = ("protocol written: stages " + ", ".join(s.name for s in spec.stages)
               + (", measuring " + ", ".join(spec.observables) if spec.observables else "")
               + f"; estimated {comp.estimate_core_h:g} core-h"
               + (f" ({', '.join(comp.unpriced)} unpriced)" if comp.unpriced else "")
               + (". Ask the researcher: " + " ".join(questions) if questions else "")
               + (". The approved mandate holds it: stage_prepare its stages" if approved
                  else ". mandate_write states the question, the ceiling and the "
                  "researcher's locks for their approval"))
    if read:
        summary += " " + read
    if comp.notes:
        summary += " Note: " + " ".join(comp.notes)
    obs = _observe_protocol(ctx, spec, comp, summary)
    obs.questions = questions
    obs.findings = findings + [Finding(id="MANDATE_NOTE", message=m) for m in comp.notes]
    obs.facts = [read, *(what for _, what in derived.values())] if read or derived else []
    obs.manifest = manifest_view
    if roles:
        obs.reaction_roles = roles
    if design is not None:
        obs.active_site = design
    obs.method_context = card.compact()
    obs.method_evidence = card.model_dump(mode="json")
    obs.quiet = {"text"}
    obs.artifacts = [ArtifactRef.from_path(ws.root / PROTOCOL_FILE, "protocol", ws.root),
                     *(ArtifactRef.from_path(ws.resolve(pin.path), "data", ws.root)
                       for pin in spec.pins()), *viewed]
    return obs


def _pinned(ctx: ToolContext, files: list, prior: list) -> list:
    """Each supplied file pinned by its bytes: read from its source, or from the pin a revision
    holds for the same source; a pin the call states must be those bytes."""
    import hashlib

    from myrmidon.engines.inputs import require_input

    ws, out = ctx.workspace, []
    for file in files:
        carried = any(file.pin is not None and file.pin == old.pin and file.source == old.source
                      for old in prior)
        source, missing = require_input(
            ctx, "seed", file.pin.path if carried and file.pin else file.source)
        if missing:
            raise ValueError(missing.message)
        if not source.is_file():
            raise ValueError(f"supplied source is not a file: {file.source}")
        content = source.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if file.pin is not None and file.pin.sha256 != digest:
            raise ValueError(f"source bytes differ from the supplied pin: {file.source}")
        pin = simulation.pin_file(ws, Path(file.destination).name, content)
        if simulation.file_hash(ws, pin.path) != digest:
            raise ValueError(f"supplied pin bytes differ after storage: {file.source}")
        out.append(file.model_copy(update={"pin": pin}))
    return out


def _seed_sources(ctx, params, existing):
    """Pin each stage's seed files once; only a previously held pin replaces its source."""
    held = {s.name: s for s in existing.stages} if existing else {}
    stages = []
    for stage in params.stages:
        prior = held.get(stage.name)
        if stage.seed:
            stage = stage.model_copy(update={"seed": stage.seed.model_copy(update={
                "files": _pinned(ctx, stage.seed.files, prior.seed.files
                                 if prior is not None and prior.seed else [])})})
        stages.append(stage)
    return params.model_copy(update={"stages": stages})


def _system_views(ctx: ToolContext, params: ProtocolStatement
                  ) -> tuple[list[ArtifactRef], Observation | None]:
    """Each engine's view of the system, for the stages it runs, made before anything is
    priced: a system an engine's programs cannot take is refused here, as the harness's
    fault, before any core-hour is booked. The files the views wrote, for this call's
    record; a view of the same topology made earlier is reused and writes none."""
    from myrmidon.engines.registry import HARNESS_CONVERSION_FAILED, ViewFailed
    from myrmidon.knowledge.methods import running_adapter

    ws = ctx.workspace
    files = {f.kind: ws.resolve(f.path) for f in params.system_files}
    if "topology" not in files:
        return [], None
    engines = {a.name: a for stage in params.stages
               if not (stage.seed and stage.seed.compiled)
               and (a := running_adapter(stage)) is not None
               and a.system_view is not None}
    wrote: list[ArtifactRef] = []
    for engine in engines.values():
        try:
            view = engine.system_view(ctx, files)
        except ViewFailed as exc:  # No data lost: its cause is the refusal's message
            return [], failed(
                HARNESS_CONVERSION_FAILED, f"{engine.name} cannot take the system as built: "
                f"{exc}", "Myrmidon could not derive the form of the system this engine "
                "reads: a harness limitation to report with its cause, not a file to repair",
                summary=f"the protocol is not written: Myrmidon could not give {engine.name} "
                "the system in the form it reads")
        wrote += [ArtifactRef.from_path(path, "system_view", ws.root) for path in view.written]
    return wrote, None


class ProtocolPreviewRequest(BaseModel):
    protocol: str = Field(description="a published protocol, as <id> or <id>@v<N>")
    structure: str | None = Field(default=None, description="the built system's structure: "
                                  "with the topology, each stage is rendered and built on it")
    topology: str | None = Field(default=None, description="the built system's topology")
    index: str | None = Field(default=None, description="the built system's index, when the "
                              "stages' groups need one")
    overrides: dict[str, dict] = Field(default_factory=dict, description="step name (a "
                                       "_prep step) -> the engine keys the study sets "
                                       "differently from its stage, e.g. a length: priced "
                                       "and built as set")


@recorded("protocol_preview", navigation=True, needs_workspace=False)
def preview_protocol(ctx: ToolContext, params: ProtocolPreviewRequest) -> Observation:
    """A published protocol's stages priced and, given the built system, each rendered and
    built on it (``preview_stages``), with the method card the mandate would carry."""
    store = ctx.protocols
    try:
        protocol, wanted = store.get_versioned(params.protocol)
    except (KeyError, AttributeError):
        known = ", ".join(sorted(p.id for p in store.all())) if store else "none"
        return failed("PROTOCOL_UNKNOWN", f"no protocol {params.protocol!r}; published: "
                      f"{known}", "protocol: one of the published ids")
    if wanted is not None and str(protocol.version) != wanted:
        return failed("PROTOCOL_OTHER_VERSION", f"this machine has {protocol.id} at "
                      f"v{protocol.version}, not v{wanted}",
                      f"protocol: {protocol.id}@v{protocol.version}")
    system = {"structure": params.structure, "topology": params.topology,
              "index": params.index}
    tried = preview_stages(ctx, protocol, system, params.overrides)
    from myrmidon.knowledge.methods import MethodStore, methods_for

    proposed = simulation.SimulationSpec(
        protocol=protocol.ref, hamiltonian=protocol.hamiltonian or simulation.Hamiltonian(),
        system=simulation.SystemSpec(files=[simulation.SystemFile(path=path, kind=kind)
                                            for kind, path in system.items() if path]),
        stages=protocol.stages)
    card, _ = _method_card(ctx, proposed, methods_for(proposed, MethodStore.default()),
                           preview=True)
    priced = [s for s in tried if s.core_h]
    unpriced = [s.name for s in tried if s.core_h is None and s.basis.startswith("unpriced")]
    total = round(sum(s.core_h for s in priced), 3)
    broken = [s.name for s in tried if s.rendered is False or s.built is False]
    built = [s for s in tried if s.built]
    return Observation(
        ok=not broken, estimate_core_h=total, broken=broken,
        method_context=("method defaults (stage overrides below):\n" if params.overrides else "")
        + card.compact(), method_evidence=card.model_dump(mode="json"),
        stage_overrides={stage: {key: {"value": value, "source": None,
                                      "validated_on": "not stated"}
                                 for key, value in overrides.items()}
                         for stage, overrides in params.overrides.items()},
        error=ToolError(code="PROTOCOL_STAGES_BROKEN", message=", ".join(broken)
                        + " do not render or build on this system: `text` says why")
        if broken else None,
        summary=f"{protocol.id}@v{protocol.version}: {len(priced)} stage(s) book jobs, "
        f"{total:g} core-h on this machine"
        + ("" if params.structure and params.topology else " for no system in particular")
        + (f", not counting {', '.join(unpriced)}, which nothing here prices yet"
           if unpriced else "")
        + (f"; {len(built)} stage(s) render and build on this system" if built else "")
        + (f"; {', '.join(broken)} do NOT: read `text`" if broken else "")
        + f". protocol_write with protocol={protocol.id}@v{protocol.version} prices them "
        "for the study's own system.",
        text="\n".join(s.line() for s in tried if s.core_h or s.rendered is not None or s.said))
