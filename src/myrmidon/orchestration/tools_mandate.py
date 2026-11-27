"""The mandate tools: write the study's mandate for the researcher, and show it.

There is no approve tool: a `ready` return is the signal. The model tells the researcher the
stages and their cost in core-hours and ends its turn; the researcher approves with
`/approve` in Hermes, the dialog in Pi, or `myrmidon approve` at a terminal
(core/mandate.py records it).
"""

from __future__ import annotations

from collections.abc import Sequence
from difflib import get_close_matches
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from myrmidon.analysis.observables import property_named, schema_words
from myrmidon.core import mandate as mandates
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.manifest import SelectionDefinition, selection_key
from myrmidon.core.observation import Observation, ToolError, failed
from myrmidon.core.tool import REGISTRY, ToolContext, books, precheck, tool
from myrmidon.core.validation import Finding
from myrmidon.engines.reading import Reading
from myrmidon.execution.jobs import spent_under_mandates

#: what the turn does after a ready mandate, in every client
APPROVAL_FORMS = ("tell the researcher its stages, what they measure and the estimated "
                  "core-hours against the ceiling, and that their approval opens the runs; "
                  "then end the turn: they approve with `/approve` (Hermes), in the approval "
                  "dialog (Pi), or with `myrmidon approve` at a terminal")


class SystemFileIn(BaseModel):
    path: str = Field(description="a file that is the system, as the study resolves it")
    kind: str = Field(description="its artifact kind: structure, topology, index, "
                      "qm_selection, cpmd_restart, ...")


class MandateWriteParams(BaseModel):
    question: str = Field(default="", description="the researcher's question, verbatim; a "
                          "revision keeps the revised mandate's")
    system_description: str = Field(default="", description="what will be simulated, in "
                                    "words: molecules, force field, solvent, box, size")
    system_files: list[SystemFileIn] = Field(default_factory=list, description="the files "
                                             "that are the system, built in this session")
    selections: dict[str, SelectionDefinition] = Field(
        default_factory=dict, description="named parts of the system the manifest has no id "
        "for: name -> {of: <component, group or selection>, residues: [\"57\", \"50-60\"] "
        "(numbering: structure) or [\"A:HIS57\"] (numbering: deposit), within: {of, "
        "distance_nm, coordinates: <a structure file>, frame, periodic, include: "
        "atoms|residues}}. Stages and deliverables name these, or the manifest's "
        "component and group ids (protein, ligand, Protein_chain_A#1, ...), which "
        "system_build and this tool's manifest show")
    hamiltonian: mandates.Hamiltonian | None = Field(
        default=None, description="how the energy is computed: mm (a method id; read from "
        "the topology's force field when omitted), qm {method, cutoff_ry}, coupling "
        "{scheme, multipole_order, cutoff_bohr}")
    protocol: str = Field(default="", description="the published sequence followed, as "
                          "<id>@v<N>")
    stages: list[mandates.Stage] = Field(
        default_factory=list, description="what physically happens, stage by stage, in "
        "order: {name, kind: minimize|dynamics|single_point|parameter_fit, regime: "
        "mm|qmmm|qm, starts_from: <stage it continues, default the one before>, ensemble: "
        "NVE|NVT|NPT, temperature_k, pressure_bar, duration_ps or "
        "steps, restraints: [what is held: a component, group or selection, or {target, "
        "atoms: all|heavy|backbone, k_kj_mol_nm2}; heavy atoms unless stated], sampling_ps "
        "(unset on a stage a deliverable reads frames of: a default the approval shows), "
        "qm_region {components: [names or {of: protein, residues: [A:42A], atoms: sidechain}], "
        "charge, "
        "multiplicity, padding_nm}, scan {parameter, values}, converge, fit_mode: "
        "both|charges|bonded (what a parameter_fit moves), parameters_from: <an earlier "
        "parameter_fit stage, or a system topology's path: the parameter set it runs on, "
        "default the system's>}. Each stage's "
        "engine file is compiled from these; stage_prepare stage=<name> writes them")
    decisions_yours: list[mandates.Decision] = Field(
        default_factory=list, description="what the researcher decided in this "
        "conversation: their words in `said`, and in `locks` the stage fields it fixes by "
        "path: {\"production.duration_ps\": 1000, \"nvt.restraints\": [protein, ligand], "
        "\"*.temperature_k\": 300}; a value, a list (one of) or {min, max}. A choice the "
        "system files, the ceiling or the approval already hold (force field, budget, 'ask "
        "me first') keeps its `said` with no locks. `keys` on `target` locks a booking "
        "tool's parameter or the backend's")
    decisions_proposed: list[mandates.Proposal] = Field(
        default_factory=list, description="what you propose on their behalf, each with its "
        "source")
    deliverables: list[mandates.Deliverable] = Field(
        default_factory=list, description="what the report will contain, in physical "
        "terms: {name, property, target: <component, group or selection>, reference: "
        "<another> for a relation, atoms: heavy|backbone|ca|all (on every side alike), "
        "align_to: {subsystem: <component, group or selection>, atoms}, reference_frame: "
        "stage_start|<an earlier stage, where it ended>|minimised|<structure file>, over: "
        "<stage>, statistics: [...], window: {last_ps} or {from_ps}}. " + schema_words()
        + ". The harness compiles the call that measures it. pair_distance uses pairs: "
        "{label: [{of: ligand, name: N1}, {of: protein, residue: A:42A, name: OG}]}; "
        "endpoints may also be "
        "1-based atom ordinals. Each endpoint is resolved and pinned before approval")
    ceiling_core_h: float | None = Field(default=None, description="the most the researcher "
                                         "lets the study book: theirs to state")
    reruns: int = Field(default=1, ge=0, description="identical reruns of a failed job the "
                        "harness may make on its own")
    model_fixes: int = Field(default=2, ge=0, description="changes outside the researcher's "
                             "decisions the model may make on its own after a failure")
    deadline_h: float | None = Field(default=None, description="hours after which the "
                                     "harness stops and asks")
    questions: list[str] = Field(default_factory=list, max_length=mandates.MAX_QUESTIONS,
                                 description="what only the researcher can still answer "
                                 "(at most 3); the mandate waits on them")
    revise: bool = Field(default=False, description="replace an approved mandate with a new "
                         "revision, which the researcher approves again; every field the "
                         "call leaves out but questions and reason is the revised mandate's "
                         "(new system files: the manifest and Hamiltonian are read again)")
    reason: str = Field(default="", description="why the approved mandate is revised")


def _unknown_params(deliverables: list[mandates.Deliverable]) -> list[str]:
    """Each deliverable param its tool does not take, as "name: tool takes no key"."""
    out = []
    for d in deliverables:
        tool = (d.tool.split() or [""])[0]
        if not d.params or tool not in {s.name for s in REGISTRY.specs()}:
            continue
        fields = REGISTRY.get(tool).params_model.model_fields
        out += [f"{d.name}: {tool} takes no {key!r}" for key in d.params if key not in fields]
    return out


def _unread_targets(ctx: ToolContext, decisions: list[mandates.Decision],
                    stages: list[mandates.Stage] | None = None) -> list[Finding]:
    """A decision whose target names no input set, no stage of the method (read as the
    templates the stage is told with), no tool that books, no backend and is
    not ``*``, or a key nothing on its target reads — the tool's or the booking's
    parameters, the engine keys of the set's engine, any of these for ``*`` — is checked
    against nothing at submission: the researcher would approve a lock that holds nothing."""
    from myrmidon.execution.backend import Resources
    from myrmidon.knowledge.catalog import engines, load
    from myrmidon.knowledge.inputsets import rendering_engine
    from myrmidon.knowledge.methods import TemplateStore, templates_for

    booking = {spec.name: spec for spec in REGISTRY.specs() if books(spec)}
    backends = {"slurm", "local", str(getattr(ctx.config, "backend", ""))}
    known = {"*", *backends, *booking}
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
    native = {s.name: s.native.engine for s in stages or [] if s.native}
    catalogs = {}
    for engine in engines():
        try:
            catalogs[engine] = load(engine)
        except Exception:  # noqa: BLE001 — an engine with no shipped catalog reads nothing
            continue

    def known_to(catalog, key: str) -> bool:
        return catalog.parse(key, written=True) is not None

    def read_on(target: str, key: str) -> bool:
        if target in native:
            catalog = catalogs.get(native[target])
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
        if target in native:
            catalog = catalogs.get(native[target])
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
        if d.target.split("@")[0] not in known:
            out.append(f"the decision \"{d.said}\" targets {d.target!r}, which no submission "
                       "reads: name a stage of the method, a template a stage is told with "
                       "(not one only extended) or an input set id, a tool that books a job, "
                       "the backend, "
                       "or *. A choice the system files, the ceiling or the approval already "
                       "hold keeps its words with no keys")
            continue
        target = d.target.split("@")[0]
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
        out.append(f"the decision \"{d.said}\" locks {', '.join(unread)} on {target}: "
                   f"{why}. A choice the system files, the ceiling or the approval already "
                   "hold keeps its words with no keys")
    return [Finding(id="MANDATE_TARGET_UNREAD", message=m)
            for m in out]


def open_chemistry(ws, stages: list, decisions: list, selected_for: str | None = None
                   ) -> tuple[list[str], list[Finding]]:
    """What the latest QM partition (for a stage, if named) left open of the region's chemistry
    and no stage or decision settles, as the engine that partitions a region asks it."""
    from myrmidon.engines.registry import adapter_with

    engine = adapter_with("region_questions")
    generated = [stage for stage in stages if not stage.native]
    return engine.region_questions(ws, generated, decisions, selected_for) if engine else ([], [])


def _selection_files(ws, stated: set[str]) -> list[mandates.SystemFile]:
    """What the QM selection wrote is the system too, for a stage with a QM region: the kinds
    the call does not state, as the selection left them."""
    from myrmidon.core.lineage import latest_outputs
    from myrmidon.engines.registry import adapters

    return [mandates.SystemFile(path=wrote[kind], kind=kind)
            for engine in adapters() if engine.partition_tool
            for wrote in [latest_outputs(ws, engine.partition_tool)]
            for kind in engine.partition_kinds if kind in wrote and kind not in stated]


def _spent(ctx: ToolContext) -> mandates.Spend:
    ws = ctx.workspace
    return spent_under_mandates(ws, mandates.approved_digests(ws), ctx.backend,
                                ctx.config.compute)


def compiled(ctx: ToolContext, mandate: mandates.Mandate, facts: dict | None = None):
    """The mandate's stages compiled and priced (execution/stage.py) over the facts its
    system files hold (read here unless given) and the paces measured on this machine."""
    from myrmidon.engines.structure.prepare import atom_count
    from myrmidon.execution.gate import mandate_facts
    from myrmidon.execution.pace import read_paces, study_paces
    from myrmidon.execution.stage import MandateCompiled, compile_mandate
    from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for

    if not mandate.method.stages and not mandate.deliverables:
        return MandateCompiled()
    from myrmidon.analysis.selection import mandate_manifest, mandate_selection, references

    ws = ctx.workspace
    reading = mandate_facts(ctx, mandate) if facts is None else Reading(facts)
    facts = reading.value
    ff = facts.get("forcefield")
    structure = next((f for f in mandate.system.files
                      if f.kind == "structure" and not f.native_only), None)
    manifest = mandate_manifest(ctx, mandate)
    sides = {selection_key(ref): mandate_selection(ctx, mandate, ref, manifest)
             for ref in references(mandate)}
    paces, pace_findings = study_paces(ws)
    count_read = atom_count(ws.resolve(structure.path)) if structure else Reading(None)
    result = compile_mandate(
        mandate, templates=TemplateStore.default(),
        methods=methods_for(mandate, MethodStore.default(), ff.value if ff else None),
        facts=facts, atoms=count_read.value,
        paces=[*paces, *read_paces(ctx.config.studies_root)],
        compute=ctx.config.compute, invariants=_protocol_invariants(ctx, mandate),
        sides=sides, manifest=manifest, ws=ws)
    result.notes.extend(f.message for f in [*pace_findings, *reading.findings("system"),
                                          *count_read.findings(structure.path if structure
                                                               else "structure")])
    return result


def _region_charges(ctx: ToolContext, mandate: mandates.Mandate) -> list[str]:
    """Each coupled stage's QM region charge the stage leaves unstated, as the sum of the
    topology charges of the atoms its components resolved to (each atom once), proposed with
    the manifest as its source; the questions for a region whose sum is unknown or no integer
    (a region that cuts a molecule's charge distribution)."""
    from myrmidon.analysis.selection import mandate_manifest, mandate_selection, union
    from myrmidon.core.manifest import ResolvedSelection

    manifest = mandate_manifest(ctx, mandate)
    source = mandate.system.manifest.path if mandate.system.manifest else next(
        (f.path for f in mandate.system.files if f.kind == "topology"), "")

    def charge(names: list[str]) -> float | None:
        if manifest is None:
            return None
        found = [mandate_selection(ctx, mandate, n, manifest) for n in names]
        if not all(isinstance(f, ResolvedSelection) for f in found):
            return None  # a name that resolves to no atoms: the question is asked
        return union(manifest, found, "+".join(selection_key(n) for n in names)).charge

    # a charge this derivation proposed and the researcher has not confirmed is derived again,
    # from the system as it is now: a revision keeps no charge an older topology gave
    proposed = {path: value for p in mandate.decisions.proposed for path, value in p.locks.items()
                if path.endswith(".qm_region.charge")}
    asked = []
    for stage in mandate.method.stages:
        if stage.native:
            continue
        region = stage.qm_region
        path = f"{stage.name}.qm_region.charge"
        if region is None:
            continue
        locked = mandates.charge_lock(mandate.decisions.yours, stage.name)
        if path in proposed:
            # a proposal is read again when the stage still holds it, and gone when the stage
            # states a charge of its own or the researcher decides one
            if proposed[path] == region.charge or locked is not None:
                region.charge = None
            mandate.decisions.proposed = [p for p in mandate.decisions.proposed
                                          if path not in p.locks]
        if region.charge is None and isinstance(locked, int):
            region.charge = locked  # the researcher's
        if region.charge is not None:
            continue
        total = charge(list(region.components))
        if total is None or abs(total - round(total)) > 1e-3:
            asked.append(f"What is stage {stage.name}'s QM region charge? (its atoms' "
                         "topology charges " + ("sum to no integer" if total is not None
                                                else "are not all read") + ")")
            continue
        region.charge = round(total)
        names = [n if isinstance(n, str) else mandates.selection_words(n)
                 for n in region.components]
        mandate.decisions.proposed.append(mandates.Proposal(
            what=f"stage {stage.name}'s QM region carries charge {region.charge}, the sum of "
            f"the topology charges of {', '.join(names)}",
            locks={f"{stage.name}.qm_region.charge": region.charge}, source=source))
    return asked


def _knowledge_resolver(ctx: ToolContext):
    """The loaded stores' exact versions, supplied to the kernel's reference check."""
    from functools import partial

    from myrmidon.knowledge.methods import (
        MethodStore,
        ProtocolStore,
        TemplateStore,
        knowledge_exists,
    )

    return partial(knowledge_exists, methods=MethodStore.default(),
                   protocols=ctx.protocols or ProtocolStore.default(),
                   templates=TemplateStore.default())


def _derived_choices(ctx: ToolContext, mandate: mandates.Mandate) -> None:
    """One choice per molecule a recorded call prepared for the system, derived from that
    call and the choice it settled (``core/lineage.py::prepared_forms`` and
    ``study_choices``, ``core/mandate.py::derived_choice``) in place
    of any the mandate held or the call states: written again, the mandate holds the same
    single choice, and a proposal cannot replace the form the call prepared."""
    from myrmidon.core.evidence import Basis, unresolved
    from myrmidon.core.lineage import prepared_forms, study_choices

    forms = prepared_forms(ctx.workspace, [f.path for f in mandate.system.files])
    # the statement each call settled, by the event that stated it: its settlement reaches
    # the approval as the state's label and who settled it
    stated = {(event, choice.id): choice for choice, _, event in study_choices(ctx.workspace)}
    derived = {ev.event_id: mandates.derived_choice(ev, form, next(
        (stated[s.event, s.choice_id] for s in ev.choices_settled
         if (s.event, s.choice_id) in stated), None)) for ev, form in forms}
    kept = []
    comments_from = [*mandate.decisions.proposed,
                     *(p for d in mandate.decisions.yours for p in d.preparations)]
    for p in comments_from:
        origins = {p.event, *(r.ref for r in p.references if r.kind == "event")} & derived.keys()
        if len(origins) == 1:
            precheck(ctx, unresolved(Basis(says=p.what, references=p.references), ctx.workspace,
                                    knowledge_exists=_knowledge_resolver(ctx)))
            choice = derived[next(iter(origins))]
            # Recorded facts stay authoritative; supplied words are labelled commentary.
            comments = [*p.comments, *([p.what] if p.what != choice.what else []),
                        *([p.source] if p.source and p.source != choice.source else [])]
            choice.comments = list(dict.fromkeys([*choice.comments, *comments]))
            for reference in p.references:
                if reference not in choice.references:
                    choice.references.append(reference)
        elif not p.event:
            kept.append(p)
    for d in mandate.decisions.yours:
        d.preparations = []
    proposed = []
    for ev, form in forms:
        choice = derived[ev.event_id]
        owner = next((d for d in mandate.decisions.yours
                      if d.target in (ev.tool, "*")
                      and d.keys.get("net_charge") == form.net_charge), None)
        if owner is None:
            proposed.append(choice)
        else:
            owner.preparations.append(choice)
    mandate.decisions.proposed = [*proposed, *kept]


def _protocol_invariants(ctx: ToolContext, mandate: mandates.Mandate) -> list:
    from myrmidon.execution.tools_inputsets import protocol_of

    protocol = protocol_of(ctx, mandate)
    return list(protocol.invariants) if protocol is not None else []


def _from_protocol(ctx: ToolContext, params: MandateWriteParams) -> MandateWriteParams | None:
    """The call with what its protocol states as its defaults: its stages and their
    deliverables, and its Hamiltonian, where the call states none of its own; the
    researcher's edits are the mandate's. None when this machine has no protocol of that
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
    if not params.stages:  # its deliverables are measured over its own stages
        update["stages"] = [s.model_copy(deep=True) for s in protocol.stages]
        if not params.deliverables and "deliverables" not in params.model_fields_set:
            update["deliverables"] = [d.model_copy(deep=True) for d in protocol.deliverables]
    if params.hamiltonian is None and protocol.hamiltonian is not None:
        update["hamiltonian"] = protocol.hamiltonian.model_copy(deep=True)
    return params.model_copy(update=update)


def _bind(ctx: ToolContext, mandate: mandates.Mandate) -> tuple[list[str], dict | None]:
    """(what keeps a reference from binding, the manifest as an observation shows it): the
    manifest of the mandate's system files, published by the engine that reads them and kept
    under the study's ``system/``, and every reference the mandate makes — a stage's
    restraints and QM region, a deliverable's sides, a named selection — resolved against it
    (analysis/selection.py) and kept beside it, each file pinned by its SHA-256."""
    from myrmidon.analysis.selection import SelectionFinding, references, resolve
    from myrmidon.engines.facts import system_manifest

    ws = ctx.workspace
    files = {}
    for f in mandate.system.files:
        if f.native_only:
            continue
        path = ws.resolve(f.path)
        if path.is_file():
            files.setdefault(f.kind, path)
    made = system_manifest(ctx, files)
    refs = references(mandate)
    mandate.system.manifest, mandate.system.resolved = None, {}
    if made is None:
        return ([f"{', '.join(selection_key(r) for r in refs)}: "
                 "no engine here publishes a manifest of the system's "
                 "files to resolve them against"] if refs else []), None
    mandate.system.manifest = mandates.pin_manifest(ws, made)
    problems = []
    for ref in refs:
        found = resolve(made, ref, mandate.system.selections, ws)
        if isinstance(found, SelectionFinding):
            problems.append(f"{ref} resolves to no atoms of the system: {found.message}"
                            + (f" (it has: {', '.join(found.candidates[:12])})"
                               if found.candidates else ""))
            continue
        mandate.system.resolved[selection_key(ref)] = mandates.pin_selection(ws, found)
    view = made.view()
    view["selection_findings"] = [f.model_dump(mode="json")
        for ref in refs
        if (selection := mandates.pinned_selection(ws, mandate, selection_key(ref))) is not None
        for f in selection.findings]
    return problems, view


def _method_card(ctx: ToolContext, mandate: mandates.Mandate, methods, *, preview=False):
    """Read the selected atoms and installed species for the shared knowledge card."""
    from myrmidon.analysis.selection import mandate_manifest, mandate_selection
    from myrmidon.core.manifest import ResolvedSelection
    from myrmidon.engines.registry import adapter_with
    from myrmidon.execution.tools_inputsets import protocol_of
    from myrmidon.knowledge.methods import method_context

    if preview:
        from myrmidon.engines.facts import system_manifest

        files = {f.kind: ctx.workspace.resolve(f.path) for f in mandate.system.files
                 if not f.native_only}
        manifest = system_manifest(ctx, files, cached_only=True) if files else None
    else:
        manifest = mandate_manifest(ctx, mandate)
    names = {selection_key(n): n for s in mandate.method.stages if s.qm_region
             for n in s.qm_region.components}
    selections = [mandate_selection(ctx, mandate, names[key], manifest)
                  for key in sorted(names)] if manifest else []
    library_reader = adapter_with("library_species")
    libraries = {}
    for method in methods.specs.values():
        family = method.parameters.get("pseudopotentials")
        if method.kind == "qm" and family and library_reader:
            libraries[method.id] = library_reader.library_species(family.value)
    return method_context(methods.specs.values(), protocol_of(ctx, mandate), manifest,
                          selections=selections if all(isinstance(s, ResolvedSelection)
                                                       for s in selections) else None,
                          libraries=libraries,
                          choices={m.id: methods.values[role]
                                   for role, m in methods.specs.items()})


def _method_evidence(ctx: ToolContext, mandate: mandates.Mandate,
                     stated: MandateWriteParams, facts: dict):
    """Bind method evidence and defaulted choices before the researcher approves them."""
    from myrmidon.core.evidence import Basis, Reference, unresolved
    from myrmidon.core.validation import Precondition
    from myrmidon.knowledge.methods import MethodStore, methods_for

    store = MethodStore.default()
    ff = facts.get("forcefield")
    methods = methods_for(mandate, store, ff.value if ff else None)
    precheck(ctx, [Precondition(id="MANDATE_METHOD_UNKNOWN", message=message,
                               suggestion="name a loaded method for this role",
                               needs=["hamiltonian"]) for message in methods.missing])
    card = _method_card(ctx, mandate, methods)
    findings = []
    for method in card.methods:
        if method.library:
            findings.extend(method.library.findings)
        fit = method.fit
        if fit is None:
            continue
        message = f"{method.id}: {fit.reason} " + ", ".join(fit.elements)
        precheck(ctx, [Precondition(id="QM_ELEMENT_NOT_COVERED", message=message,
                                   suggestion="choose a method and library covering the region",
                                   needs=["hamiltonian.qm"])]
                 if fit.verdict == "incompatible" else [])
        if fit.verdict == "unknown":
            findings.append(Finding(id="QM_METHOD_FIT_UNKNOWN", message=message))
    mandate.system.hamiltonian.evidence = card.approval_lines()
    derived = {p.target: p for p in mandate.decisions.proposed if p.derived}
    mandate.decisions.proposed = [p for p in mandate.decisions.proposed if not p.derived]
    explicit = stated.hamiltonian
    for role, method in methods.specs.items():
        target = f"hamiltonian.{role}"
        previous = derived.get(target)
        same = previous is not None and any(
            r.ref == f"method:{method.ref}" for r in previous.references if r.kind == "knowledge")
        if explicit is not None and getattr(explicit, role) and not same:
            continue
        if any(p.target == target for p in mandate.decisions.proposed):
            continue
        references = [Reference(kind="knowledge", ref=f"method:{method.ref}",
                                claim=f"the {role} method and its stated values")]
        if card.protocol:
            references.append(Reference(kind="knowledge", ref=card.protocol.reference,
                                        claim="the protocol selecting this method"))
        mandate.decisions.proposed.append(mandates.Proposal(
            what=f"Compute {role} with {method.id}", target=target, derived=True,
            source="the published protocol or the topology's force field",
            references=references))
    resolver = _knowledge_resolver(ctx)
    for proposal in mandate.decisions.proposed:
        precheck(ctx, unresolved(Basis(says=proposal.what, references=proposal.references),
                                ctx.workspace, knowledge_exists=resolver))
    return card, findings


def _read_system(mandate: mandates.Mandate, facts: dict) -> str:
    """What the mandate leaves unstated of the system, read from its files into it: the
    force field's method from the topology's include. Returns the sentence that asks the
    model to confirm it; "" when nothing was read."""
    from myrmidon.knowledge.methods import MethodStore, methods_for

    said = []
    system = mandate.system
    ff = facts.get("forcefield")
    found = methods_for(mandate, MethodStore.default(), ff.value if ff else None)
    if "mm" in found.specs and system.hamiltonian.mm != found.specs["mm"].id:
        # left out, or named by the force field rather than the method that computes it
        named = system.hamiltonian.mm or (ff.value if ff else "")
        system.hamiltonian.mm = found.specs["mm"].id
        said.append(f"force field {named}, computed as {system.hamiltonian.mm}")
    return ("Read from the topology: " + "; ".join(said) + ". Confirm them, or write them "
            "as they are.") if said else ""


def _unbound(said: list[str], findings: Sequence[Finding] = ()) -> Observation:
    """The refusal of a mandate whose parts do not hold together: each reason a finding."""
    return Observation(
        ok=False, summary="the mandate does not hold together as written: " + " ".join(said),
        findings=[Finding(id="MANDATE_STAGE", message=m) for m in said] + list(findings),
        error=ToolError(code="MANDATE_STAGE", message=said[0],
                        hint="make the stages, the references and the locks agree: name "
                        "the components, groups or selections the manifest shows"))


def _observe(ctx: ToolContext, mandate: mandates.Mandate, summary: str) -> Observation:
    ws = ctx.workspace
    held = mandates.holding(ws)
    spent = _spent(ctx)
    comp = compiled(ctx, mandate)
    return Observation(
        ok=True, summary=summary, path=mandates.MANDATE_FILE, status=mandate.status,
        digest=mandate.digest, revision=mandate.revision, questions=mandate.questions,
        estimate_core_h=mandate.cost.estimate_core_h,
        stage_prices={name: p.model_dump() for name, p in comp.prices.items()},
        ceiling_core_h=mandate.cost.ceiling_core_h, spent_core_h=spent.total,
        used_core_h=spent.used, in_flight_core_h=spent.in_flight,
        approved=held is not None and held.digest == mandate.digest,
        why_not=mandates.why_not_holding(ws),
        text=mandates.render(mandate, spent, compiled=comp.lines, priced=comp.priced,
                             measured=comp.measured, detail=True,
                             sampled=comp.sampled_words()))


def _carried(params: MandateWriteParams, held: mandates.Mandate) -> MandateWriteParams:
    """A revision: the fields the call states, and the held mandate's for the rest; the
    parts read from the system files only while the files stay."""
    s = held.system
    stated = {k for k in params.model_fields_set if k != "question" or params.question.strip()}
    held_fields = {
        "question": held.question, "system_description": s.description,
        "system_files": [SystemFileIn(path=f.path, kind=f.kind) for f in s.files
                         if not f.native_only],
        "selections": {**_selections_of(s.subsystems), **s.selections},
        **({} if "system_files" in stated else {"hamiltonian": s.hamiltonian}),
        "protocol": held.method.protocol, "stages": held.method.stages,
        "decisions_yours": held.decisions.yours, "decisions_proposed": held.decisions.proposed,
        "deliverables": held.deliverables, "ceiling_core_h": held.cost.ceiling_core_h or None,
        "reruns": held.recovery.reruns, "model_fixes": held.recovery.model_fixes,
        "deadline_h": held.recovery.deadline_h,
    }
    return params.model_copy(update={k: v for k, v in held_fields.items() if k not in stated})


def _selections_of(subsystems: dict) -> dict[str, SelectionDefinition]:
    """A schema 2 mandate's subsystems, as a revision carries them: each the selection of the
    one molecule or residue name it names, narrowed to its residue numbers. One that names
    several, or a chain, the manifest's resolution judges by its name: a component or group
    of that name, else a finding naming the ids it has."""
    out = {}
    for name, sub in subsystems.items():
        of = sub.molecules or sub.resnames
        if len(of) == 1 and not sub.chains and of[0] != name:
            out[name] = SelectionDefinition(of=of[0], residues=[str(r) for r in sub.resid])
    return out


#: what a lock may name that no stage holds, and what holds it instead
HELD_ELSEWHERE = {"ceiling_core_h": "ceiling_core_h, which the researcher approves,",
                  "cost": "ceiling_core_h, which the researcher approves,",
                  "subsystems": "the system's manifest", "selections": "the system's "
                  "selections", "system": "the system",
                  "hamiltonian": "the system's Hamiltonian",
                  "deliverables": "the deliverables"}


def _held_elsewhere_dropped(mandate: mandates.Mandate) -> list[str]:
    """Drops each lock on a field of the mandate outside its stages (a path whose head is
    no stage's name), keeping the decision's words, and says so: the approval or the
    system already holds what it names."""
    stages = {s.name for s in mandate.method.stages}
    said = []
    for decision in mandate.decisions.yours:
        for path in list(decision.locks):
            head = path.split(".")[0]
            held = HELD_ELSEWHERE.get(head) if head not in stages else None
            if held:
                del decision.locks[path]
                said.append(f"\"{decision.said}\": its lock on {path} is dropped, since "
                            f"{held} holds it; the decision stands as its words")
    return said


def _unread_dropped(mandate: mandates.Mandate) -> list[str]:
    """Drops each lock, or item of a locked mapping, that nothing the stages compile to
    reads, keeping the decision's words, and says so. Run once the locks are known to agree
    with the stages: a lock that contradicts its stage is refused, never dropped."""
    from myrmidon.execution.stage import unread_locks
    from myrmidon.knowledge.methods import TemplateStore

    said = []
    for at, path, item, _ in unread_locks(mandate, TemplateStore.default()):
        on, _ = mandates.lock_path(path)
        if any(s.native and (on == "*" or s.name == on) for s in mandate.method.stages):
            continue
        decision = mandate.decisions.yours[at]
        held = decision.locks.get(path)
        if item is not None and isinstance(held, dict):
            held.pop(item, None)
            if held:
                said.append(f"\"{decision.said}\": its lock on {path}.{item} is dropped, "
                            "since nothing the stages compile to reads it; the rest binds")
                continue
        decision.locks.pop(path, None)
        said.append(f"\"{decision.said}\": its lock on {path} is dropped, since nothing the "
                    "stages compile to reads it; the decision stands as its words")
    return said


def _built(params: MandateWriteParams, files: list, questions: list[str],
           existing: mandates.Mandate | None, approved: bool) -> mandates.Mandate:
    """The mandate the call states, with the revision it is."""
    return mandates.Mandate(
        question=params.question,
        # each file by its path in the study, which a later file of the same name elsewhere
        # cannot take over
        system=mandates.System(description=params.system_description, files=files,
                               selections=params.selections,
            hamiltonian=params.hamiltonian or mandates.Hamiltonian()),
        method=mandates.Method(protocol=params.protocol, stages=params.stages),
        decisions=mandates.Decisions(yours=params.decisions_yours,
                                     proposed=params.decisions_proposed),
        deliverables=params.deliverables,
        cost=mandates.Cost(ceiling_core_h=params.ceiling_core_h or 0.0),
        recovery=mandates.Recovery(reruns=params.reruns, model_fixes=params.model_fixes,
                                   deadline_h=params.deadline_h),
        status="needs_input" if questions else "ready",
        questions=questions[:mandates.MAX_QUESTIONS],
        revision=existing.revision + 1 if approved else
        (existing.revision if existing is not None else 1),
        # a draft revision written again keeps why it exists
        reason=params.reason or (existing.reason if existing is not None and not approved
                                 else ""),
    )



def _native_sources(ctx, params, existing):
    """Resolve authorized native bytes once; only a previously held pin replaces its source."""
    import hashlib

    from myrmidon.engines.inputs import require_input
    from myrmidon.engines.registry import adapter

    ws = ctx.workspace
    held = {s.name: s.native for s in existing.method.stages if s.native} if existing else {}
    stages, enrolled = [], []
    for stage in params.stages:
        if not stage.native:
            stages.append(stage)
            continue
        adapter(stage.native.engine)
        files = []
        for file in stage.native.files:
            prior = held.get(stage.name)
            carried = prior is not None and any(
                file.pin is not None and file.pin == old.pin and file.source == old.source
                for old in prior.files)
            source, missing = require_input(
                ctx, "native", file.pin.path if carried and file.pin else file.source)
            if missing:
                raise ValueError(missing.message)
            if not source.is_file():
                raise ValueError(f"native source is not a file: {file.source}")
            content = source.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if file.pin is not None and file.pin.sha256 != digest:
                raise ValueError(f"native source bytes differ from supplied pin: {file.source}")
            pin = mandates.pin_file(ws, Path(file.destination).name, content)
            if mandates.file_hash(ws, pin.path) != digest:
                raise ValueError(f"native pin bytes differ after storage: {file.source}")
            files.append(file.model_copy(update={"pin": pin}))
            enrolled.append(mandates.SystemFile(path=pin.path, kind=file.role, native_only=True))
        stages.append(stage.model_copy(update={"native": stage.native.model_copy(
            update={"files": files})}))
    # Explicit shared roots keep their location and relative dependency context.
    roots = params.system_files
    shared = {(ws.resolve(file.path).resolve(), file.kind) for file in roots}
    enrolled = [file for file in enrolled
                if (ws.resolve(file.path).resolve(), file.kind) not in shared]
    return params.model_copy(update={"stages": stages, "system_files": roots}), enrolled

def _system_views(ctx: ToolContext, params: MandateWriteParams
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
               if not stage.native and (a := running_adapter(stage)) is not None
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
                summary=f"the mandate is not written: Myrmidon could not give {engine.name} "
                "the system in the form it reads")
        wrote += [ArtifactRef.from_path(path, "system_view", ws.root) for path in view.written]
    return wrote, None


@tool(
    "mandate_write",
    description="Write the mandate for the researcher to approve: question, system and "
                "its named selections, stages in physical terms, their decisions with the "
                "stage fields they lock, deliverables, their ceiling. Compiles and prices "
                "each stage. Returns `ready` with a digest, or `needs_input` with their questions.",
    tags={"mandate"},
)
def mandate_write(ctx: ToolContext, params: MandateWriteParams) -> Observation:
    ws = ctx.workspace
    existing = mandates.read_mandate(ws)
    named_protocol = "protocol" in params.model_fields_set
    if params.revise and existing is not None:
        params = _carried(params, existing)
    stated = params
    params = _from_protocol(ctx, params)
    if params is None and not named_protocol:
        params = stated  # a held mandate's protocol this machine lacks: its stages stand
    if params is None:
        from myrmidon.knowledge.methods import ProtocolStore

        known = ", ".join(sorted(p.id for p in (ctx.protocols or ProtocolStore.default()).all()))
        why = f"no protocol {stated.protocol!r} on this machine; published: {known}"
        return Observation(ok=False, summary=why, error=ToolError(
            code="PROTOCOL_UNKNOWN", message=why, hint="name one of them, or none"))
    if not params.question.strip():
        return failed("MANDATE_QUESTION_MISSING", "a mandate states the researcher's "
                      "question, verbatim", "question: the researcher's words")
    params = params.model_copy(update={"deliverables": [
        d.model_copy(update={"property": property_named(d.property)}) if d.property else d
        for d in params.deliverables]})
    try:
        params, native_roots = _native_sources(ctx, params, existing)
    except (ValueError, OSError, KeyError) as exc:
        return failed("NATIVE_INPUT_UNRESOLVED", str(exc))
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
    unread = _unread_targets(ctx, params.decisions_yours, params.stages)
    if unread:  # a lock that holds nothing is not put to the researcher as one
        return Observation(ok=False, summary="a decision binds nothing as written: "
                           + " ".join(f.message for f in unread), findings=unread,
                           error=ToolError(code="MANDATE_TARGET_UNREAD",
                                           message=unread[0].message,
                                           hint="lock the researcher's words on keys the "
                                           "target reads; a choice the system files, the "
                                           "ceiling or the approval hold keeps `said` with no "
                                           "keys; how a number is measured goes in its "
                                           "deliverable's params"))
    unknown = _unknown_params(params.deliverables)
    if unknown:
        return failed("MANDATE_DELIVERABLE_PARAM_UNKNOWN", "a deliverable's params are its "
                      "tool's parameters: " + "; ".join(unknown),
                      "deliverables: each one's params, only keys its tool takes")
    viewed, refusal = _system_views(ctx, params)
    if refusal is not None:
        return refusal

    # the harness's own questions first: the model's cannot crowd them out
    questions = []
    if params.ceiling_core_h is None:
        questions.append("How many core-hours may this study book at most?")
    if not params.system_files and not native_roots:
        questions.append("Which files are the system to simulate?")
    chemistry_questions, chemistry_findings = open_chemistry(
        ws, params.stages, params.decisions_yours)
    questions += chemistry_questions
    questions += params.questions
    from myrmidon.core.contracts import includes_of

    files = [mandates.SystemFile(path=ws.relpath(at), kind=f.kind, source=ws.sibling_path(at))
             for f in params.system_files for at in [ws.resolve(f.path)]] + native_roots
    if any(s.qm_region is not None and not s.native for s in params.stages):
        files += _selection_files(ws, {f.kind for f in files})
    for f in list(files):  # generated/shared roots own their discovered includes
        if f.native_only:
            continue
        for path in includes_of(f.kind, ws.resolve(f.path)):
            if ws.relpath(path) not in {x.path for x in files}:
                files.append(mandates.SystemFile(path=ws.relpath(path), kind="itp",
                                                 source=ws.sibling_path(path)))
    # a topology a stage runs on, by the path its system file is held at
    names = {s.name for s in params.stages}
    params = params.model_copy(update={"stages": [
        s.model_copy(update={"parameters_from": ws.relpath(ws.resolve(s.parameters_from))})
        if s.parameters_from and s.parameters_from not in names else s
        for s in params.stages]})
    try:
        mandate = _built(params, files, questions, existing, approved)
    except ValidationError as exc:  # the parts do not hold together: a stage order, say
        said = [e["msg"].removeprefix("Value error, ") for e in exc.errors()
                if e["type"] == "value_error"]
        if not said:
            raise
        return _unbound(said, chemistry_findings)
    from myrmidon.execution.gate import mandate_facts

    unresolved, manifest_view = _bind(ctx, mandate)
    if unresolved:  # every stage and measurement reads these atoms: nothing binds without them
        return _unbound([*mandates.lock_findings(mandate), *unresolved], chemistry_findings)
    reading = mandate_facts(ctx, mandate)
    facts = reading.value
    chemistry_findings.extend(reading.findings("system"))
    chemistry_findings.extend(Finding.model_validate(f) for f in
        (manifest_view or {}).get("selection_findings", []))
    read = _read_system(mandate, facts)
    _derived_choices(ctx, mandate)
    card, method_findings = _method_evidence(ctx, mandate, stated, facts)
    asked = _region_charges(ctx, mandate)
    if asked:
        mandate.questions = [*mandate.questions, *asked][:mandates.MAX_QUESTIONS]
        mandate.status = "needs_input"
    dropped = _held_elsewhere_dropped(mandate)
    from myrmidon.knowledge.methods import TemplateStore, step_problems

    unbound = [*mandates.lock_findings(mandate),
               *step_problems(mandate, TemplateStore.default())]
    if not unbound:
        dropped += _unread_dropped(mandate)
    comp = compiled(ctx, mandate, facts)
    precheck(ctx, comp.requirements)
    if unbound or comp.problems:  # what the researcher would approve cannot bind as written
        return _unbound([*unbound, *comp.problems], chemistry_findings)
    chemistry_findings.extend(method_findings)
    comp.notes += dropped
    mandate.cost.estimate_core_h = comp.estimate_core_h
    mandate.cost.unpriced = list(comp.unpriced)
    mandate = mandates.write_mandate(ws, mandate)
    if mandate.status == "needs_input":
        summary = (f"mandate revision {mandate.revision} waits on the researcher: ask them "
                   + " ".join(mandate.questions) + " Then write it again with the answers.")
    else:
        summary = ("ready for the researcher: stages "
                   + ", ".join(s.name for s in mandate.method.stages)
                   + (", measuring " + ", ".join(d.name for d in mandate.deliverables)
                      if mandate.deliverables else "")
                   + f"; estimated {mandate.cost.estimate_core_h:g} of "
                   f"the ceiling's {mandate.cost.ceiling_core_h:g} core-h"
                   + (f" ({', '.join(comp.unpriced)} unpriced)" if comp.unpriced else "")
                   + ": " + APPROVAL_FORMS + ".")
    if read:
        summary += " " + read
    if comp.notes:
        summary += " Note: " + " ".join(comp.notes)
    obs = _observe(ctx, mandate, summary)
    obs.findings = chemistry_findings + [
        Finding(id="MANDATE_NOTE", message=m) for m in comp.notes]
    obs.facts = [read] if read else []  # what was read from the system, to confirm
    obs.manifest = manifest_view
    obs.method_context = card.compact()
    obs.method_evidence = card.model_dump(mode="json")
    # the model wrote it; the researcher reads it rendered, and the approval's receipt, the
    # digest, is theirs: it stays on the record, not in what the model is shown to say
    obs.quiet = {"text", "digest"}
    obs.artifacts = [ArtifactRef.from_path(ws.root / mandates.MANDATE_FILE,
                                           mandates.MANDATE_ROLE, ws.root),
                     *(ArtifactRef.from_path(ws.resolve(pin.path), "data", ws.root)
                       for pin in mandate.pins()), *viewed]
    return obs


class MandateShowParams(BaseModel):
    pass


@tool(
    "mandate_show",
    description="The study's mandate as the researcher reads it, whether an approval of it "
    "holds, and what its jobs used and hold in flight against the ceiling.",
    tags={"mandate"},
    navigation=True,
)
def mandate_show(ctx: ToolContext, params: MandateShowParams) -> Observation:
    mandate = mandates.read_mandate(ctx.workspace)
    if mandate is None:
        return failed("MANDATE_ABSENT", "this study has no mandate",
                      "mandate_write once the system is built")
    obs = _observe(ctx, mandate, "")
    obs.summary = (f"mandate revision {mandate.revision}, "
                   + ("approved" if obs.approved else f"not approved: {obs.why_not}")
                   + f"; {obs.used_core_h:g} core-h used, {obs.in_flight_core_h:g} in flight, "
                   f"of {obs.ceiling_core_h:g}")
    obs.kind = "observe"
    return obs


class ProtocolPreviewParams(BaseModel):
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


@tool(
    "protocol_preview",
    description="Price a published protocol's stages for the mandate and, given the built "
    "system, render and build each on it (grompp, nothing run, nothing recorded): what "
    "mandate_write takes as the stages and the estimate.",
    tags={"mandate"},
    navigation=True,
    needs_workspace=False,
)
def protocol_preview(ctx: ToolContext, params: ProtocolPreviewParams) -> Observation:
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
    from myrmidon.orchestration.preview import stages

    system = {"structure": params.structure, "topology": params.topology,
              "index": params.index}
    tried = stages(ctx, protocol, system, params.overrides)
    from myrmidon.knowledge.methods import MethodStore, methods_for

    proposed = mandates.Mandate(
        question="Protocol preview", system=mandates.System(
            hamiltonian=protocol.hamiltonian or mandates.Hamiltonian(),
            files=[mandates.SystemFile(path=path, kind=kind)
                   for kind, path in system.items() if path]),
        method=mandates.Method(protocol=protocol.ref, stages=protocol.stages))
    card = _method_card(ctx, proposed, methods_for(proposed, MethodStore.default()), preview=True)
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
        + f". mandate_write with protocol={protocol.id}@v{protocol.version} prices them "
        "for the study's own system.",
        text="\n".join(s.line() for s in tried if s.core_h or s.rendered is not None or s.said))
