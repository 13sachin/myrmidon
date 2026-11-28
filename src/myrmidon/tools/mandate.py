"""The protocol and mandate tools: write what the study simulates, write the researcher's
bounds on it for their approval, show them, and preview a published protocol's stages
(orchestration/mandate_compile.py does each).
"""

from __future__ import annotations

import json
from typing import Annotated, Any

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    WithJsonSchema,
)

from myrmidon.analysis.observables import schema_words
from myrmidon.core import mandate as mandates
from myrmidon.core import simulation
from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.observable import Align, AtomFilter, AtomPair, Statistic, Window
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.orchestration.mandate_compile import (
    MandateStatement,
    ProtocolStatement,
    preview_protocol,
    show_mandate,
    write_mandate,
    write_study_protocol,
)


def _as_list(value: Any) -> Any:
    """A list as a model may write it: one item, null, or a JSON list as text."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, list):
                return parsed
        # one item, or several written in a line: names and numbers hold no space or comma
        return [w for w in text.replace(",", " ").split() if w]
    if isinstance(value, int | float) and not isinstance(value, bool):
        return [value]
    return value


def _as_restraints(value: Any) -> Any:
    """Restraints as a model may write them: targets as words, or ``{target, atoms}``."""
    return [{"target": item} if isinstance(item, str) else item for item in _as_list(value)]


class QMRegionIn(simulation.QMRegion):
    components: Annotated[list[str | SelectionDefinition], BeforeValidator(_as_list)] = Field(
        min_length=1, validation_alias=AliasChoices("components", "subsystems"))


class StageIn(simulation.Stage):
    """A stage as a model may write it: its restraints and its QM region's components as one
    name, a line of names or a JSON list as text."""

    restraints: Annotated[list[simulation.Restraint], BeforeValidator(_as_restraints),
                          WithJsonSchema({"anyOf": [{"type": "array", "items": {"anyOf": [
                              {"type": "string"},
                              {"type": "object", "properties": {
                                  "target": {"type": "string"},
                                  "atoms": {"enum": ["all", "heavy", "backbone"]},
                                  "k_kj_mol_nm2": {"type": "number"}},
                               "required": ["target"]}]}},
                              {"type": "string"}, {"type": "null"}]})] = Field(
        default_factory=list)
    qm_region: QMRegionIn | None = None

    def stage(self) -> simulation.Stage:
        """The stage as the protocol holds it, its kind as the call spelled it."""
        dumped = self.model_dump()
        dumped["kind"] = self._kind_as_written or dumped["kind"]
        return simulation.Stage.model_validate(dumped)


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
    stages: list[StageIn] = Field(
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


@tool(
    "protocol_write",
    description="Write or update the study's protocol: system and named selections, "
                "Hamiltonian, stages in physical terms, observables; a field left out stays "
                "as written. Compiles and prices each stage. Within the mandate's locks and "
                "pinned system the approval stands; a change breaking them is refused.",
    tags={"mandate"},
)
def protocol_write(ctx: ToolContext, params: ProtocolWriteParams) -> Observation:
    stated = params.model_fields_set
    return write_study_protocol(ctx, ProtocolStatement(**{k: v for k, v in {
        "system_description": params.system_description,
        "system_files": [simulation.SystemFile(path=f.path, kind=f.kind)
                         for f in params.system_files],
        "selections": params.selections, "hamiltonian": params.hamiltonian,
        "protocol": params.protocol, "stages": [stage.stage() for stage in params.stages],
        "observables": {name: o.model_dump(mode="json")
                        for name, o in params.observables.items()},
    }.items() if k in stated}, stated=frozenset(stated)))


@tool(
    "mandate_write",
    description="Write the mandate for the researcher to approve over the protocol as it "
                "stands: their question, their locks on the protocol in their own words, the "
                "ceiling, the recovery terms; the system is pinned by its bytes. Returns "
                "`ready` with a digest, or `needs_input` with their questions.",
    tags={"mandate"},
)
def mandate_write(ctx: ToolContext, params: MandateWriteParams) -> Observation:
    stated = params.model_fields_set
    return write_mandate(ctx, MandateStatement(
        **{k: getattr(params, k) for k in ("question", "ceiling_core_h", "locks", "reruns",
                                            "model_fixes", "deadline_h") if k in stated},
        system_files=[f.path for f in params.system_files], questions=params.questions,
        revise=params.revise, reason=params.reason, stated=frozenset(stated)))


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
    return show_mandate(ctx)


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
    description="Price a published protocol's stages and, given the built system, render and "
    "build each on it (grompp, nothing run, nothing recorded): what protocol_write takes as "
    "the stages and the estimate.",
    tags={"mandate"},
    navigation=True,
    needs_workspace=False,
)
def protocol_preview(ctx: ToolContext, params: ProtocolPreviewParams) -> Observation:
    return preview_protocol(ctx, params)
