"""A study's protocol written, bound and compiled; its mandate written for the researcher
to approve; and a published protocol's stages tried on the built system at no cost: the
library behind protocol_write, mandate_write, mandate_show and protocol_preview, which the
terminal's study and loop commands read too.

The protocol (core/simulation.py) is what is simulated; the mandate (core/mandate.py) is
what the researcher bounds it by — the question, the pinned system, their locks and the
ceiling. A protocol written again within those bounds leaves the approval standing; one that
breaks a lock or the pinned system is refused, its change the researcher's revision. There
is no approve tool: a `ready` return is the signal. The model tells the researcher the
stages and their cost in core-hours and ends its turn; the researcher approves with
`/approve` in Hermes, the dialog in Pi, or `myrmidon approve` at a terminal
(core/mandate.py records it).

A published protocol's stages are tried in a throwaway study under ``.myrmidon/preview/``,
removed afterwards so the study's ledger records none of it: a protocol is written from it
— its stages, observables and Hamiltonian — over the study's own structure, topology and
index, the compiler prices each stage for this system on this machine and checks the
protocol's rules across its stages on what it compiles. Each stage is then prepared on the
built system as ``stage_prepare`` compiles it (for a run input, the engine's own
preprocessor); a stage that starts from what an earlier one leaves is prepared on the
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
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myrmidon.analysis.observables import property_named, schema_words
from myrmidon.core import mandate as mandates
from myrmidon.core import simulation
from myrmidon.core.access import SessionPolicy
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import run_length
from myrmidon.core.evidence import study_decisions
from myrmidon.core.manifest import SelectionDefinition, selection_key
from myrmidon.core.observable import Align, AtomFilter, AtomPair, Statistic, Window
from myrmidon.core.observation import Observation, ToolError, failed, refused
from myrmidon.core.simulation import read_protocol
from myrmidon.core.tool import REGISTRY, ToolContext, books, precheck
from myrmidon.core.validation import Finding
from myrmidon.core.workspace import PROTOCOL_FILE, Workspace
from myrmidon.engines.reading import Reading
from myrmidon.execution.jobs import Spend, spent_under_mandates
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
        protocol, ctx.config.compute, read_paces(ctx.config.studies_root)).items()}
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
    stages = [s.model_dump(mode="json", exclude_none=True) for s in protocol.stages]
    call = {"protocol": protocol.ref,
            "system_files": [{"path": files[k], "kind": k} for k in SYSTEM_KINDS if k in files],
            **({"hamiltonian": protocol.hamiltonian.model_dump(mode="json", exclude_none=True)}
               if protocol.hamiltonian is not None else {})}
    written = REGISTRY.call("protocol_write", trial, {**call, "stages": stages})
    if written.ok:
        prices.update(getattr(written, "stage_prices", None) or {})
        return {}
    why = written.error.message if written.error else written.summary
    classical = [s for s in stages if s.get("regime", "mm") == "mm"]
    if classical and len(classical) < len(stages):
        call.pop("hamiltonian", None)
        written = REGISTRY.call("protocol_write", trial, {**call, "stages": classical})
        if written.ok:
            prices.update(getattr(written, "stage_prices", None) or {})
            return {s["name"]: why for s in stages if s not in classical}
    return {s["name"]: why for s in stages}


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

    own = (length(REGISTRY.call("stage_prepare", trial, {"stage": name, **common}))[1]
           if overrides else None)
    prepared = REGISTRY.call("stage_prepare", trial, {
        "stage": name, **common, **({"overrides": overrides} if overrides else {})})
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


class SystemFileIn(BaseModel):
    path: str = Field(description="a file that is the system, as the study resolves it")
    kind: str = Field(description="its artifact kind: structure, topology, index, "
                      "qm_selection, cpmd_restart, ...")


class ObservableIn(BaseModel):
    """A number the report will contain: in physical terms, an observable (``property``)
    of a ``target`` subsystem — against a ``reference`` subsystem for a relation between
    two —, its atoms filtered alike on every side, superposed on ``align_to`` from
    ``reference_frame``, summarised over the run of stage ``over`` by ``statistics``; or the
    measuring ``tool`` and the ``params`` that define it."""

    model_config = ConfigDict(extra="forbid")

    property: str = ""
    target: str = ""
    reference: str = ""
    atoms: AtomFilter | None = None  # heavy, unless stated
    align_to: Align | None = None
    #: stage_start, unless stated; an earlier stage (where it ended); "minimised"; a path
    reference_frame: str | None = None
    over: str = ""
    statistics: list[Statistic] = Field(default_factory=list)
    tool: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    pairs: dict[str, AtomPair] = Field(default_factory=dict, exclude_if=lambda v: not v)
    #: the part of the stage's run its statistics reduce; the whole run when unset
    window: Window | None = Field(default=None, exclude_if=lambda v: v is None)


class ProtocolWriteParams(BaseModel):
    system_description: str = Field(default="", description="what will be simulated, in "
                                    "words: molecules, force field, solvent, box, size")
    system_files: list[SystemFileIn] = Field(default_factory=list, description="the files "
                                             "that are the system, built in this session")
    selections: dict[str, SelectionDefinition] = Field(
        default_factory=dict, description="named parts of the system the manifest has no id "
        "for: name -> {of: <component, group or selection>, residues: [\"57\", \"50-60\"] "
        "(numbering: structure) or [\"A:HIS57\"] (numbering: deposit), within: {of, "
        "distance_nm, coordinates: <a structure file>, frame, periodic, include: "
        "atoms|residues}}. Stages and observables name these, or the manifest's "
        "component and group ids (protein, ligand, Protein_chain_A#1, ...), which "
        "system_build and this tool's manifest show")
    hamiltonian: simulation.Hamiltonian | None = Field(
        default=None, description="how the energy is computed: mm (a method id; read from "
        "the topology's force field when omitted); qm {functional (libxc name), "
        "pseudopotential_species {El: file}, pseudopotential_lmax {El: S|P|D|F}, "
        "pseudopotential_loc, pseudopotential_boundaries {El: cap file}, cutoff_ry}, where "
        "method (e.g. blyp_mt) is a preset filling only what is left unset; coupling "
        "{scheme, multipole_order, cutoff_bohr}")
    protocol: str = Field(default="", description="the published sequence followed, as "
                          "<id>@v<N>")
    stages: list[simulation.Stage] = Field(
        default_factory=list, description="what physically happens, stage by stage, in "
        "order: {name, kind: energy_minimization|molecular_dynamics|"
        "single_point_calculation|force_matching, regime: mm|qmmm|qm, starts_from: <stage "
        "it continues, default the one before>, ensemble: "
        "NVE|NVT|NPT, temperature_k, pressure_bar, duration_ps or "
        "steps, restraints: [what is held: a component, group or selection, or {target, "
        "atoms: all|heavy|backbone, k_kj_mol_nm2}; heavy atoms unless stated], sampling_ps "
        "(unset on a stage an observable reads frames of: a default the approval shows), "
        "qm_region {components: [names or {of: protein, residues: [A:42A], atoms: sidechain}], "
        "charge, "
        "multiplicity, padding_nm}, scan {parameter, values}, converge, fit_mode: "
        "both|charges|bonded (what a force_matching stage moves), parameters_from: <an "
        "earlier force_matching stage, or a system topology's path: the parameter set it runs on, "
        "default the system's>}. Each stage's "
        "engine file is compiled from these; stage_prepare stage=<name> writes them")
    observables: dict[str, ObservableIn] = Field(
        default_factory=dict, description="what the report will contain, by name, in "
        "physical terms: {property, target: <component, group or selection>, reference: "
        "<another> for a relation, atoms: heavy|backbone|ca|all (on every side alike), "
        "align_to: {subsystem: <component, group or selection>, atoms}, reference_frame: "
        "stage_start|<an earlier stage, where it ended>|minimised|<structure file>, over: "
        "<stage>, statistics: [...], window: {last_ps} or {from_ps}}. " + schema_words()
        + ". The harness compiles the call that measures it. pair_distance uses pairs: "
        "{label: [{of: ligand, name: N1}, {of: protein, residue: A:42A, name: OG}]}; "
        "endpoints may also be "
        "1-based atom ordinals. Each endpoint is resolved and pinned before approval")


class MandateWriteParams(BaseModel):
    question: str = Field(default="", description="the researcher's question, verbatim; a "
                          "revision keeps the revised mandate's")
    ceiling_core_h: float | None = Field(default=None, description="the most the researcher "
                                         "lets the study book: theirs to state")
    locks: list[mandates.LockRule] = Field(
        default_factory=list, description="what the researcher decided in this "
        "conversation that the protocol must keep: their words in `said`, and in `locks` "
        "the protocol fields it fixes by path: {\"production.duration_ps\": 1000, "
        "\"nvt.restraints\": [protein, ligand], \"*.temperature_k\": 300}; a value, a list "
        "(one of) or {min, max}. `keys` on `target` locks a booking tool's parameter, the "
        "backend's, or an engine key of a stage's files. A choice the system files, the "
        "ceiling or the approval already hold is recorded with decision_record instead")
    system_files: list[SystemFileIn] = Field(
        default_factory=list, description="files the approval pins besides the protocol's "
        "system files; unset, the protocol's alone")
    reruns: int = Field(default=1, ge=0, description="identical reruns of a failed job the "
                        "harness may make on its own")
    model_fixes: int = Field(default=2, ge=0, description="changes outside the researcher's "
                             "locks the model may make on its own after a failure")
    deadline_h: float | None = Field(default=None, description="hours after which the "
                                     "harness stops and asks")
    questions: list[str] = Field(default_factory=list, max_length=mandates.MAX_QUESTIONS,
                                 description="what only the researcher can still answer "
                                 "(at most 3); the mandate waits on them")
    revise: bool = Field(default=False, description="replace an approved mandate with a new "
                         "revision, which the researcher approves again; every field the "
                         "call leaves out but questions and reason is the revised mandate's")
    reason: str = Field(default="", description="why the approved mandate is revised")


def _unknown_params(observables: dict[str, ObservableIn]) -> list[str]:
    """Each observable param its tool does not take, as "name: tool takes no key"."""
    out = []
    for name, d in observables.items():
        tool = (d.tool.split() or [""])[0]
        if not d.params or tool not in {s.name for s in REGISTRY.specs()}:
            continue
        fields = REGISTRY.get(tool).params_model.model_fields
        out += [f"{name}: {tool} takes no {key!r}" for key in d.params if key not in fields]
    return out


def _unread_targets(ctx: ToolContext, decisions: list[mandates.LockRule],
                    stages: list[simulation.Stage] | None = None) -> list[Finding]:
    """A lock whose target names no input set, no stage of the protocol (read as the
    templates the stage is told with), no tool that books, no backend and is
    not ``*``, or a key nothing on its target reads — the tool's or the booking's
    parameters, the engine keys of the set's engine, any of these for ``*`` — is checked
    against nothing at submission: the researcher would approve a lock that holds nothing."""
    from myrmidon.execution.backend import Resources
    from myrmidon.knowledge.catalog import engines, for_engine, installed_version
    from myrmidon.knowledge.inputsets import rendering_engine
    from myrmidon.knowledge.methods import TemplateStore, running_adapter, templates_for

    booking = {spec.name: spec for spec in REGISTRY.specs() if books(spec)}
    backends = {"slurm", "local", str(getattr(ctx.config, "backend", ""))}
    known = {"*", *backends, *booking}
    # a finding a researcher's decision accepts: its keys are the evidence it is bound to
    from myrmidon.engines.registry import adapters

    decided = {check.id for owner in adapters() for check in owner.checks if check.decided}
    known |= decided
    sets = {s.id: s for s in ctx.inputsets.all()} if ctx.inputsets is not None else {}
    # a template a stage is told with renders files the gate reads by its id, as a purpose
    # set's are; one only extended (kinds: []) is never what a render cites
    sets |= {t.id: t for t in TemplateStore.default().all() if t.kinds and t.id not in sets}
    known |= set(sets)
    # a stage of the method stands for the templates it is told with
    told = {stage.name: [t.id for t in templates_for(stage.model_dump(mode="json"),
                                                     TemplateStore.default())
                         if not t.auxiliary]
            for stage in stages or [] if stage.name not in known}
    known |= set(told)
    # a compiled seed's decks are read by the engines whose run inputs they are
    compiled = {s.name: running_adapter(s).name for s in stages or []
                if s.seed and s.seed.compiled and running_adapter(s) is not None}
    catalogs = {}
    for engine in engines():
        try:
            catalogs[engine] = for_engine(ctx.engines or {}, engine)
        except Exception:  # noqa: BLE001 — an engine with no shipped catalog reads nothing
            continue

    def known_to(catalog, key: str) -> bool:  # an unverified key is the engine's to read
        return catalog.reads(key, written=True, installed=installed_version(
            ctx.engines, catalog.engine)) != "unknown"

    def read_on(target: str, key: str) -> bool:
        if target in decided:
            return True
        if target in compiled:
            catalog = catalogs.get(compiled[target])
            return catalog is not None and known_to(catalog, key)
        if target in told:
            return any(read_on(template, key) for template in told[target])
        if target in booking:
            return key in booking[target].params_model.model_fields
        if target in backends:
            return key in Resources.model_fields
        if target in sets:
            inputset = sets[target]
            # the gate reads a rendered file by the purpose set it came from: a method set
            # and a set that renders nothing are read by nothing at submission
            if getattr(inputset, "axis", None) == "method" or inputset.renders == "none":
                return False
            catalog = catalogs.get(inputset.engine
                                   or rendering_engine(inputset.renders) or "")
            return key in inputset.parameters or (
                catalog is not None and known_to(catalog, key))
        return (any(read_on(t, key) for t in (*booking, *backends))
                or any(known_to(c, key) for c in catalogs.values()))

    def readable(target: str) -> list[str]:
        """The keys a target reads, for the nearest-spelling suggestion."""
        if target in compiled:
            catalog = catalogs.get(compiled[target])
            return list(catalog.keys) if catalog is not None else []
        if target in told:
            return [key for template in told[target] for key in readable(template)]
        if target in booking:
            return list(booking[target].params_model.model_fields)
        if target in backends:
            return list(Resources.model_fields)
        if target in sets:
            inputset = sets[target]
            catalog = catalogs.get(inputset.engine
                                   or rendering_engine(inputset.renders) or "")
            return [*inputset.parameters, *(catalog.keys if catalog is not None else [])]
        return []

    out = []
    for d in decisions:
        target = simulation.canonical_template(d.target.split("@")[0])
        if target not in known:
            out.append(f"the lock \"{d.said}\" targets {d.target!r}, which no submission "
                       "reads: name a stage of the protocol, a template a stage is told with "
                       "(not one only extended) or an input set id, a tool that books a job, "
                       "the backend, "
                       "or *. A choice the system files, the ceiling or the approval already "
                       "hold keeps its words with no keys")
            continue
        unread = sorted(k for k in d.keys if not read_on(target, k))
        if not unread:
            continue
        inputset = sets.get(target)
        if inputset is not None and getattr(inputset, "axis", None) == "method":
            why = "a method set's values are read through the purpose set rendered with it: " \
                  "lock them on that purpose set"
        elif inputset is not None and inputset.renders == "none":
            why = f"{target} renders no file: lock the values on the tool that takes them"
        else:
            near = [] if target == "*" else sorted({m for k in unread for m in
                                                     get_close_matches(k, readable(target),
                                                                       n=3, cutoff=0.6)})
            why = f"{target} reads no such key" + (
                f" (nearest it reads: {', '.join(near)})" if near else "")
        out.append(f"the lock \"{d.said}\" locks {', '.join(unread)} on {target}: "
                   f"{why}. A choice the system files, the ceiling or the approval already "
                   "hold keeps its words with no keys")
    return [Finding(id="MANDATE_TARGET_UNREAD", message=m)
            for m in out]


def _selection_files(ws, stated: set[str]) -> list[simulation.SystemFile]:
    """What the QM selection wrote is the system too, for a stage with a QM region: the kinds
    the call does not state, as the selection left them."""
    from myrmidon.core.lineage import latest_outputs
    from myrmidon.engines.registry import adapters

    return [simulation.SystemFile(path=wrote[kind], kind=kind)
            for engine in adapters() if engine.qm is not None
            for wrote in [latest_outputs(ws, engine.qm.tool)]
            for kind in engine.qm.kinds if kind in wrote and kind not in stated]


def _spent(ctx: ToolContext) -> Spend:
    ws = ctx.workspace
    return spent_under_mandates(ws, mandates.approved_digests(ws), ctx.backend,
                                ctx.config.compute)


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
    paces, pace_findings = study_paces(ws)
    count_read = atom_count(ws.resolve(structure.path)) if structure else Reading(None)
    methods = methods_for(spec, MethodStore.default(), ff.value if ff else None)
    result = compile_protocol(
        spec, templates=TemplateStore.default(), methods=methods,
        facts=facts, atoms=count_read.value,
        paces=[*paces, *read_paces(ctx.config.studies_root)],
        compute=ctx.config.compute, invariants=_protocol_invariants(ctx, spec),
        sides=sides, manifest=manifest, ws=ws,
        qm=owner.qm_method.pricer(ctx, spec, manifest)
        if owner is not None and owner.qm_method is not None else None,
        rules=list(locks))
    result.notes.extend(f.message for f in [*pace_findings, *reading.findings("system"),
                                          *count_read.findings(structure.path if structure
                                                               else "structure")])
    return result


def _protocol_invariants(ctx: ToolContext, spec: simulation.SimulationSpec) -> list:
    from myrmidon.knowledge.methods import protocol_of

    protocol = protocol_of(ctx, spec)
    return list(protocol.invariants) if protocol is not None else []


def _from_protocol(ctx: ToolContext, params: ProtocolWriteParams) -> ProtocolWriteParams | None:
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
            update["observables"] = {
                d["name"]: ObservableIn.model_validate({k: v for k, v in d.items()
                                                        if k != "name"})
                for d in protocol.deliverables}
    if params.hamiltonian is None and protocol.hamiltonian is not None:
        update["hamiltonian"] = protocol.hamiltonian.model_copy(deep=True)
    return params.model_copy(update=update)


def _carried(params: ProtocolWriteParams, held: simulation.SimulationSpec
             ) -> ProtocolWriteParams:
    """The call over the protocol the study holds: the fields it states, the held protocol's
    for the rest; the parts read from the system files only while the files stay, and the
    stages only while the call names no other published protocol to take them from."""
    s = held.system
    stated = params.model_fields_set
    observables = {name: ObservableIn.model_validate({
        **o.model_dump(mode="json", exclude={"reference_state"}),
        "reference_frame": _frame_words(o)}) for name, o in held.observables.items()}
    other = "protocol" in stated and params.protocol != held.protocol
    held_fields = {
        "system_description": s.description,
        "system_files": [SystemFileIn(path=f.path, kind=f.kind) for f in s.files],
        "selections": {**_selections_of(s.subsystems), **s.selections},
        **({} if "system_files" in stated or other else {"hamiltonian": held.hamiltonian}),
        **({} if other else {"protocol": held.protocol, "stages": held.stages,
                             "observables": observables})}
    return params.model_copy(update={k: v for k, v in held_fields.items() if k not in stated})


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
        return ([f"{', '.join(selection_key(r) for r in refs)}: "
                 "no engine here publishes a manifest of the system's "
                 "files to resolve them against"] if refs else []), None
    spec.system.manifest = simulation.pin_manifest(ws, made)
    problems = []
    for ref in refs:
        found = resolve(made, ref, spec.system.selections, ws)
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
                 preview=False):
    """The knowledge card with the region's potentials resolved by the engine, and that
    resolution (None without a QM part)."""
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
    evidence = (owner.qm_method.evidence(ctx, spec, manifest)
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


def _method_evidence(ctx: ToolContext, spec: simulation.SimulationSpec, facts: dict):
    """The method card the protocol's Hamiltonian is computed with, its evidence shown beside
    the energy, refused before anything binds where its methods or potentials are unknown."""
    from myrmidon.core.validation import Precondition
    from myrmidon.knowledge.methods import MethodStore, methods_for

    ff = facts.get("forcefield")
    methods = methods_for(spec, MethodStore.default(), ff.value if ff else None)
    precheck(ctx, [Precondition(id="MANDATE_METHOD_UNKNOWN", message=message,
                               suggestion="name a loaded method for this role",
                               needs=["hamiltonian"]) for message in methods.missing])
    card, evidence = _method_card(ctx, spec, methods)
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


def _unbound(said: list[str], findings: Sequence[Finding] = (),
             code: str = "MANDATE_STAGE") -> Observation:
    """The refusal of a protocol or mandate whose parts do not hold together: each reason a
    finding."""
    return Observation(
        ok=False, summary="it does not hold together as written: " + " ".join(said),
        findings=[Finding(id=code, message=m) for m in said] + list(findings),
        error=ToolError(code=code, message=said[0],
                        hint="make the stages, the references and the locks agree: name "
                        "the components, groups or selections the manifest shows"))


#: what a lock may name that no stage holds, and what holds it instead
HELD_ELSEWHERE = {"ceiling_core_h": "ceiling_core_h, which the researcher approves,",
                  "cost": "ceiling_core_h, which the researcher approves,",
                  "subsystems": "the system's manifest", "selections": "the system's "
                  "selections", "system": "the system",
                  "hamiltonian": "the system's Hamiltonian",
                  "deliverables": "the observables", "observables": "the observables"}


def _held_elsewhere_dropped(spec: simulation.SimulationSpec, locks: list) -> list[str]:
    """Drops each lock on a field outside the protocol's stages (a path whose head is no
    stage's name), keeping the researcher's words, and says so: the approval or the system
    already holds what it names."""
    stages = {s.name for s in spec.stages}
    said = []
    for rule in locks:
        for path in list(rule.locks):
            head = path.split(".")[0]
            held = HELD_ELSEWHERE.get(head) if head not in stages else None
            if held:
                del rule.locks[path]
                said.append(f"\"{rule.said}\": its lock on {path} is dropped, since "
                            f"{held} holds it; the lock stands as its words")
    return said


def _unread_dropped(spec: simulation.SimulationSpec, locks: list) -> list[str]:
    """Drops each lock, or item of a locked mapping, that nothing the stages compile to
    reads, keeping the researcher's words, and says so. Run once the locks are known to agree
    with the stages: a lock that contradicts its stage is refused, never dropped."""
    from myrmidon.execution.stage import unread_locks
    from myrmidon.knowledge.methods import TemplateStore

    said = []
    for at, path, item, _ in unread_locks(spec, locks, TemplateStore.default()):
        on, _ = simulation.lock_path(path)
        if any(s.seed and s.seed.compiled and (on == "*" or s.name == on)
               for s in spec.stages):
            continue
        rule = locks[at]
        held = rule.locks.get(path)
        if item is not None and isinstance(held, dict):
            held.pop(item, None)
            if held:
                said.append(f"\"{rule.said}\": its lock on {path}.{item} is dropped, "
                            "since nothing the stages compile to reads it; the rest binds")
                continue
        rule.locks.pop(path, None)
        said.append(f"\"{rule.said}\": its lock on {path} is dropped, since nothing the "
                    "stages compile to reads it; the lock stands as its words")
    return said


def _questions(ctx: ToolContext, spec: simulation.SimulationSpec | None, locks: list
               ) -> tuple[list[str], list[Finding]]:
    """What only the researcher can answer of the protocol, and what its region's chemistry
    left unread: a QM region's chemistry its selection leaves open and no lock settles, and a
    coupled stage's charge its atoms do not decide (execution/qm_region.py)."""
    if spec is None:
        return [], []
    chemistry = open_chemistry(ctx.workspace, spec.stages, locks)
    asked, _ = region_charges(ctx, spec.model_copy(deep=True), locks, {})
    return [*chemistry.questions, *asked], list(chemistry.findings)


def _pins_of(ws, spec: simulation.SimulationSpec | None, files: list[SystemFileIn]
             ) -> list[simulation.Pin]:
    """What an approval binds by its bytes: the protocol's system files, each file a stage's
    seed supplies, and the files the call names besides, each once."""
    paths = [*(f.path for f in (spec.system.files if spec else [])),
             *(file.pin.path for stage in (spec.stages if spec else []) if stage.seed
               for file in stage.seed.files if file.pin is not None),
             *(ws.relpath(ws.resolve(f.path)) for f in files)]
    return [simulation.Pin(path=p, sha256=simulation.file_hash(ws, p) or "")
            for p in dict.fromkeys(paths)]


def _observe_protocol(ctx: ToolContext, spec: simulation.SimulationSpec, comp,
                      summary: str) -> Observation:
    return Observation(
        ok=True, summary=summary, path=PROTOCOL_FILE,
        estimate_core_h=comp.estimate_core_h, unpriced=list(comp.unpriced),
        stage_prices={name: p.model_dump() for name, p in comp.prices.items()},
        text="\n".join(mandates.protocol_lines(spec, comp, detail=True)))


def _observe(ctx: ToolContext, mandate: mandates.Mandate, summary: str) -> Observation:
    ws = ctx.workspace
    held = mandates.holding(ws)
    spent = _spent(ctx)
    spec = read_protocol(ws)
    comp = compiled(ctx, spec, mandate.locks)
    decided = [d for _, d in study_decisions(ws.ledger.events())]
    return Observation(
        ok=True, summary=summary, path=mandates.MANDATE_FILE, status=mandate.status,
        digest=mandate.digest, revision=mandate.revision, questions=mandate.questions,
        estimate_core_h=comp.estimate_core_h, unpriced=list(comp.unpriced),
        stage_prices={name: p.model_dump() for name, p in comp.prices.items()},
        ceiling_core_h=mandate.ceiling_core_h, spent_core_h=spent.total,
        used_core_h=spent.used, in_flight_core_h=spent.in_flight,
        approved=held is not None and held.digest == mandate.digest,
        why_not=mandates.why_not_holding(ws),
        text=mandates.render(mandate, spec, comp=comp, spent=spent, detail=True,
                             decided=decided))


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
        REGISTRY.call("decision_record", ctx, {
            "category": "modeling", "subject": path, "choice": str(value), "by": "default",
            "basis": {"says": words, "references": [
                {"kind": "file", "ref": source, "claim": "the topology charges of the "
                 "region's atoms, as the system's manifest holds them"}] if source else []}})


def write_study_protocol(ctx: ToolContext, params: ProtocolWriteParams) -> Observation:
    """The study's protocol written from a protocol_write call: the call's fields over the
    protocol the study holds and its published protocol's, bound to the system's manifest,
    each coupled stage's QM charge read from its atoms, compiled and priced stage by stage
    under the researcher's locks; refused where it does not hold together, or where it breaks
    what a mandate pins or locks (a revision of the mandate is the researcher's)."""
    ws = ctx.workspace
    if (old := mandates.schema_refusal(ws)) is not None:
        return refused([old])
    existing = read_protocol(ws)
    named_protocol = "protocol" in params.model_fields_set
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
    params = params.model_copy(update={"observables": {
        name: d.model_copy(update={"property": property_named(d.property)}) if d.property else d
        for name, d in params.observables.items()}})
    try:
        params = _seed_sources(ctx, params, existing)
    except (ValueError, OSError, KeyError) as exc:
        return failed("SEED_INPUT_UNRESOLVED", str(exc))
    missing = [f.path for f in params.system_files if not ws.resolve(f.path).is_file()]
    if missing:
        return failed("MANDATE_SYSTEM_FILE_MISSING", "no such system file(s): "
                      + ", ".join(missing), "system_files: files the study holds")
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
        files += _selection_files(ws, {f.kind for f in files})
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
        spec = simulation.SimulationSpec(
            protocol=params.protocol, hamiltonian=params.hamiltonian or simulation.Hamiltonian(),
            system=simulation.SystemSpec(description=params.system_description, files=files,
                                         selections=params.selections),
            stages=stages)
        spec.observables = {name: simulation.observable_of(d.model_dump(mode="json"), spec)
                            for name, d in params.observables.items()}
    except (ValidationError, ValueError) as exc:  # the parts do not hold together
        said = ([e["msg"].removeprefix("Value error, ") for e in exc.errors()
                 if e["type"] == "value_error"] if isinstance(exc, ValidationError)
                else [str(exc)])
        if not said:
            raise
        return _unbound(said)
    from myrmidon.execution.gate import protocol_facts

    held = mandates.read_mandate(ws)
    locks = list(held.locks) if held is not None else []
    approved = mandates.holding(ws)
    moved = mandates.unpinned(ws, spec, approved) if approved is not None else []
    if moved:  # the system the researcher approved is theirs to change, by a revision
        why = (f"{', '.join(moved)}: not the files the approved mandate pins; the system is "
               "the researcher's to change")
        return _unbound([why], code="MANDATE_SYSTEM").model_copy(update={
            "error": ToolError(code="MANDATE_SYSTEM", message=why,
                               hint="protocol_write over the pinned system, or ask the "
                               "researcher: mandate_write with revise=true and the reason")})
    unresolved, manifest_view = _bind(ctx, spec)
    if unresolved:  # every stage and measurement reads these atoms: nothing binds without them
        return _unbound([*mandates.lock_findings(spec, locks), *unresolved])
    reading = protocol_facts(ctx, spec)
    facts = reading.value
    findings = [*reading.findings("system"), *(Finding.model_validate(f) for f in
                (manifest_view or {}).get("selection_findings", []))]
    read = _read_system(spec, facts)
    card, method_findings = _method_evidence(ctx, spec, facts)
    defaults = _derived_charges(ws)
    asked, derived = region_charges(ctx, spec, locks, defaults)
    chemistry = open_chemistry(ws, spec.stages, locks)
    findings += chemistry.findings
    from myrmidon.knowledge.methods import TemplateStore, step_problems

    unbound = step_problems(spec, locks, TemplateStore.default())
    if approved is not None:
        # what the researcher locked is theirs to change, by a revision
        broken = mandates.lock_findings(spec, approved.locks)
        if broken:
            return _unbound(broken, findings, code="MANDATE_DECISION").model_copy(update={
                "error": ToolError(code="MANDATE_DECISION", message=broken[0],
                                   hint="keep the stage as the researcher locked it, or ask "
                                   "them: mandate_write with revise=true and the reason")})
    comp = compiled(ctx, spec, locks, facts)
    precheck(ctx, comp.requirements)
    if unbound or comp.problems:  # what would be run cannot be compiled as written
        return _unbound([*unbound, *comp.problems], findings)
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
    obs.method_context = card.compact()
    obs.method_evidence = card.model_dump(mode="json")
    obs.quiet = {"text"}
    obs.artifacts = [ArtifactRef.from_path(ws.root / PROTOCOL_FILE, "protocol", ws.root),
                     *(ArtifactRef.from_path(ws.resolve(pin.path), "data", ws.root)
                       for pin in spec.pins()), *viewed]
    return obs


def write_mandate(ctx: ToolContext, params: MandateWriteParams) -> Observation:
    """The study's mandate written from a mandate_write call: the question, the ceiling, the
    researcher's locks held to the protocol as it stands, the recovery terms, and the system
    pinned by its bytes; ``ready`` with its digest, or ``needs_input`` with the researcher's
    questions, or the refusal of a lock that holds nothing or breaks the protocol."""
    ws = ctx.workspace
    if (old := mandates.schema_refusal(ws)) is not None:
        return refused([old])
    existing = mandates.read_mandate(ws)
    spec = read_protocol(ws)
    if params.revise and existing is not None:
        stated = {k for k in params.model_fields_set if k != "question" or params.question.strip()}
        params = params.model_copy(update={k: v for k, v in {
            "question": existing.question, "ceiling_core_h": existing.ceiling_core_h or None,
            "locks": [rule.model_copy(deep=True) for rule in existing.locks],
            "reruns": existing.recovery.reruns, "model_fixes": existing.recovery.model_fixes,
            "deadline_h": existing.recovery.deadline_h}.items() if k not in stated})
    if not params.question.strip():
        return failed("MANDATE_QUESTION_MISSING", "a mandate states the researcher's "
                      "question, verbatim", "question: the researcher's words")
    missing = [f.path for f in params.system_files if not ws.resolve(f.path).is_file()]
    if missing:
        return failed("MANDATE_SYSTEM_FILE_MISSING", "no such system file(s): "
                      + ", ".join(missing), "system_files: files the study holds")
    approved = existing is not None and existing.digest in mandates.approved_digests(ws)
    if approved and not params.revise:
        return failed("MANDATE_CHANGE_NOT_A_REVISION", f"mandate revision {existing.revision} is "
                      "approved; a change to it is a revision, which the researcher approves",
                      "revise=true with the reason")
    if params.revise and approved and not params.reason.strip():
        return failed("MANDATE_REVISION_REASON_MISSING", "a revision says why",
                      "reason: why the approved mandate changes")
    locks = [rule.model_copy(deep=True) for rule in params.locks]
    unread = _unread_targets(ctx, locks, spec.stages if spec else [])
    if unread:  # a lock that holds nothing is not put to the researcher as one
        return Observation(ok=False, summary="a lock binds nothing as written: "
                           + " ".join(f.message for f in unread), findings=unread,
                           error=ToolError(code="MANDATE_TARGET_UNREAD",
                                           message=unread[0].message,
                                           hint="lock the researcher's words on keys the "
                                           "target reads; a choice the system files, the "
                                           "ceiling or the approval hold is a decision_record; "
                                           "how a number is measured goes in its "
                                           "observable's params"))
    view = spec or simulation.SimulationSpec()
    dropped = _held_elsewhere_dropped(view, locks)
    from myrmidon.knowledge.methods import TemplateStore, step_problems

    unbound = [*mandates.lock_findings(view, locks),
               *step_problems(view, locks, TemplateStore.default())]
    if unbound:  # the researcher would approve locks the protocol does not keep
        return _unbound(unbound)
    dropped += _unread_dropped(view, locks)
    comp = compiled(ctx, spec, locks)
    if comp.problems:
        return _unbound(list(comp.problems))
    # the harness's own questions first: the model's cannot crowd them out
    questions = []
    if params.ceiling_core_h is None:
        questions.append("How many core-hours may this study book at most?")
    seeded = spec is not None and any(s.seed and s.seed.compiled for s in spec.stages)
    if not params.system_files and not (spec and spec.system.files) and not seeded:
        questions.append("Which files are the system to simulate?")
    asked, chemistry_findings = _questions(ctx, spec, locks)
    questions += [*asked, *params.questions]
    mandate = mandates.Mandate(
        question=params.question, system_pins=_pins_of(ws, spec, params.system_files),
        locks=locks, ceiling_core_h=params.ceiling_core_h or 0.0,
        recovery=mandates.Recovery(reruns=params.reruns, model_fixes=params.model_fixes,
                                   deadline_h=params.deadline_h),
        status="needs_input" if questions else "ready",
        questions=questions[:mandates.MAX_QUESTIONS],
        revision=existing.revision + 1 if approved else
        (existing.revision if existing is not None else 1),
        # a draft revision written again keeps why it exists
        reason=params.reason or (existing.reason if existing is not None and not approved
                                 else ""))
    mandate = mandates.write_mandate(ws, mandate)
    if mandate.status == "needs_input":
        summary = (f"mandate revision {mandate.revision} waits on the researcher: ask them "
                   + " ".join(mandate.questions) + " Then write it again with the answers.")
    else:
        summary = ("ready for the researcher: stages "
                   + ", ".join(s.name for s in (spec.stages if spec else []))
                   + (", measuring " + ", ".join(spec.observables)
                      if spec is not None and spec.observables else "")
                   + f"; estimated {comp.estimate_core_h:g} of "
                   f"the ceiling's {mandate.ceiling_core_h:g} core-h"
                   + (f" ({', '.join(comp.unpriced)} unpriced)" if comp.unpriced else "")
                   + ": " + APPROVAL_FORMS + ".")
    if dropped:
        summary += " Note: " + " ".join(dropped)
    obs = _observe(ctx, mandate, summary)
    obs.findings = [*chemistry_findings, *(Finding(id="MANDATE_NOTE", message=m)
                                           for m in dropped)]
    # the model wrote it; the researcher reads it rendered, and the approval's receipt, the
    # digest, is theirs: it stays on the record, not in what the model is shown to say
    obs.quiet = {"text", "digest"}
    obs.artifacts = [ArtifactRef.from_path(ws.root / mandates.MANDATE_FILE,
                                           mandates.MANDATE_ROLE, ws.root)]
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


def _system_views(ctx: ToolContext, params: ProtocolWriteParams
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



def show_mandate(ctx: ToolContext) -> Observation:
    """The study's mandate as the researcher reads it, whether an approval of it holds, and
    what its jobs used and hold in flight against the ceiling."""
    mandate = mandates.read_mandate(ctx.workspace)
    old = mandates.schema_refusal(ctx.workspace)
    if mandate is None:
        return refused([old]) if old is not None else failed(
            "MANDATE_ABSENT", "this study has no mandate", "mandate_write once the system is built")
    obs = _observe(ctx, mandate, "")
    if old is not None:  # shown as the history it is
        obs.findings.append(Finding(**old.model_dump(exclude={"severity"})))
    obs.summary = (f"mandate revision {mandate.revision}, "
                   + ("approved" if obs.approved else f"not approved: {obs.why_not}")
                   + f"; {obs.used_core_h:g} core-h used, {obs.in_flight_core_h:g} in flight, "
                   f"of {obs.ceiling_core_h:g}")
    obs.kind = "observe"
    return obs


def preview_protocol(ctx: ToolContext, params) -> Observation:
    """A published protocol's stages priced and, given the built system, each rendered and
    built on it (``preview_stages``), with the method card the mandate would carry; ``params``
    is a protocol_preview call."""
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
