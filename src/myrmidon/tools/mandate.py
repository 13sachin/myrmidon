"""The protocol and mandate tools: write what the study simulates, write the researcher's
bounds on it for their approval, show them, and preview a published protocol's stages
(orchestration/protocol.py and orchestration/mandate.py do each).
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetJsonSchemaHandler,
    WithJsonSchema,
)
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import core_schema

from myrmidon.analysis.observables import schema_words
from myrmidon.core import mandate as mandates
from myrmidon.core import simulation
from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.observable import (
    Align,
    AtomFilter,
    AtomPair,
    AtomQuad,
    AtomTriple,
    Statistic,
    Window,
)
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.registry import adapters, validate_stage_seed
from myrmidon.orchestration.mandate import (
    MandateShowRequest,
    MandateStatement,
    show_mandate,
    write_mandate,
)
from myrmidon.orchestration.protocol import (
    ProtocolPreviewRequest,
    ProtocolStatement,
    preview_protocol,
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

    @classmethod
    def __get_pydantic_json_schema__(cls, schema: core_schema.CoreSchema,
                                     handler: GetJsonSchemaHandler) -> dict:
        stated = handler(schema)
        stage = handler.resolve_ref_schema(stated)
        seed = handler.resolve_ref_schema(stage["properties"]["seed"]["anyOf"][0])
        seed["description"] = _seed_description()
        return stated

    def stage(self) -> simulation.Stage:
        """The stage as the protocol holds it, its kind as the call spelled it."""
        dumped = self.model_dump()
        dumped["kind"] = self._kind_as_written or dumped["kind"]
        return simulation.Stage.model_validate(dumped)


def _seed_description() -> str:
    companion = ("a file of role\n"
                 "``companion`` (an index, a reference structure, a PLUMED input) is placed "
                 "beside the run\nunder its destination.")
    engines = adapters()
    compiler = next((engine for engine in engines if engine.compiled_input_kind), None)
    quantum = next((engine for engine in engines if engine.qm is not None
                    and engine.run_input_kinds), None)
    compiled = compiler.compiled_input_kind if compiler is not None else ""
    decks = [role for role in compiler.run_input_kinds if role != compiled] if compiler else []
    if quantum is None or len(decks) != 1:
        roles = ", ".join(sorted({role for engine in engines for role in engine.seed_roles}))
        inputs = f"role: {roles}, or {companion}" if roles else companion
        return f"A researcher's own files for a stage, each pinned: {inputs}"
    deck = decks[0]
    qm_deck = quantum.run_input_kinds[0]
    return (
        f"A researcher's own engine files for a stage, each pinned: a deck (role ``{deck}`` or\n"
        f"``{qm_deck}``, at most one each) the stage's file is compiled on, the harness still\n"
        f"partitioning the QM region and compiling the run input; a compiled run input "
        f"(``{compiled}``, in\n"
        f"the {deck}'s place), with which the seed is a compiled system (``compiled``) the "
        "harness\n"
        f"transports, a {quantum.name.upper()} input beside it complete with its atoms "
        f"and coupling; {companion}")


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
    angles: dict[str, AtomTriple] = Field(default_factory=dict, exclude_if=lambda v: not v)
    dihedrals: dict[str, AtomQuad] = Field(default_factory=dict, exclude_if=lambda v: not v)
    #: the distance (Å) and D–H···A angle (deg) that define the number, where stated
    cutoff_angstrom: float | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    angle_cutoff_deg: float | None = Field(default=None, gt=0, le=180,
                                           exclude_if=lambda v: v is None)
    #: donor_occupancy: the candidate donors' element (polar atoms, unset), and whether each
    #: atom or each residue copy is one donor (atom, unset)
    element: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    identity: Literal["atom", "residue"] | None = Field(default=None,
                                                        exclude_if=lambda v: v is None)
    #: the part of the stage's run its statistics reduce; the whole run when unset
    window: Window | None = Field(default=None, exclude_if=lambda v: v is None)


class ProtocolWriteParams(ProtocolStatement):
    #: the criteria set is the researcher's, compiled from the study spec: no call states it
    criteria: SkipJsonSchema[None] = Field(default=None, exclude=True)
    system_files: list[SystemFileIn] | None = Field(default=None, description="the files "
                                             "that are the system, built in this session")
    selections: dict[str, SelectionDefinition] | None = Field(
        default=None, description="named parts of the system the manifest has no id "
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
    stages: list[Annotated[StageIn, AfterValidator(validate_stage_seed)]] | None = Field(
        default=None, description="the whole stage list, replacing the one written (name "
        "every stage to keep): what physically happens, stage by stage, in "
        "order: {name, kind: energy_minimization|molecular_dynamics|"
        "single_point_calculation, regime: mm|qmmm|qm, starts_from: <stage "
        "it continues, default the one before>, ensemble: "
        "NVE|NVT|NPT, or annealing_factor (simulated annealing: velocities scaled by it "
        "each step, no ensemble), temperature_k, pressure_bar, duration_ps or "
        "steps, restraints: [what is held: a component, group or selection, or {target, "
        "atoms: all|heavy|backbone, k_kj_mol_nm2}; heavy atoms unless stated], sampling_ps "
        "(unset on a stage an observable reads frames of: a default the approval shows), "
        "qm_region {components: [names or {of: protein, residues: [A:42A], atoms: sidechain}], "
        "charge, "
        "multiplicity, padding_nm}, scan {parameter, values}, converge, parameters_from: <a "
        "system topology's path: the parameter set it runs on, default the system's>}. Each "
        "stage's "
        "engine file is compiled from these; stage_prepare stage=<name> writes them")
    observables: dict[str, ObservableIn] | None = Field(
        default=None, description="what the report will contain, by name, in "
        "physical terms: {property, target: <component, group or selection>, reference: "
        "<another> for a relation, atoms: heavy|backbone|ca|all (on every side alike), "
        "align_to: {subsystem: <component, group or selection>, atoms}, reference_frame: "
        "stage_start|<an earlier stage, where it ended>|minimised|<structure file>, over: "
        "<stage>, statistics: [...], window: {last_ps} or {from_ps}, cutoff_angstrom: the "
        "shell or contact distance a coordination_number states}. " + schema_words()
        + ". The harness compiles the call that measures it. pair_distance uses pairs: "
        "{label: [{of: ligand, name: N1}, {of: protein, residue: A:42A, name: OG}]}; "
        "pair_difference (two pairs, the first less the second) and pair_minimum state one "
        "quantity from their pairs at each frame; endpoints may also be "
        "1-based atom ordinals. Each endpoint is resolved and pinned before approval")


class MandateWriteParams(MandateStatement):
    locks: list[mandates.LockRule] | None = Field(
        default=None, description="what the researcher decided in this "
        "conversation that the protocol must keep: their words in `said`, and in `locks` "
        "the protocol fields it fixes by path, <stage|*>.<field> of a stage (the "
        "hamiltonian is top-level in the protocol, not a stage field): "
        "{\"production.duration_ps\": 1000, "
        "\"nvt.restraints\": [protein, ligand], \"*.temperature_k\": 300}; a value, a list "
        "(one of; a list field's whole value) or {min, max}. `keys` on `target` locks a "
        "booking tool's parameter, the "
        "backend's, or an engine key of a stage's files. A choice the system files, the "
        "ceiling or the approval already hold is recorded with decision_record instead")
    system_files: list[SystemFileIn | str] = Field(
        default_factory=list, description="files the approval pins besides the protocol's "
        "system files; unset, the protocol's alone")


@tool(
    write_study_protocol,
    description="Write or update the study's protocol: system and named selections, "
                "Hamiltonian, stages in physical terms, observables; a field left out stays "
                "as written. Compiles and prices each stage. Within the mandate's locks and "
                "pinned system the approval stands; a change breaking them is refused.",
    tags={"mandate"},
)
def protocol_write(ctx: ToolContext, params: ProtocolWriteParams) -> Observation:
    return write_study_protocol(ctx, params)


@tool(
    write_mandate,
    description="Write the question, pinned system, locks, ceiling and recovery terms for "
                "researcher approval, with the running-job watch terms (the defaults unless "
                "watch is given). Returns ready with a digest, or needs_input with questions.",
    tags={"mandate"},
)
def mandate_write(ctx: ToolContext, params: MandateWriteParams) -> Observation:
    return write_mandate(ctx, params)


class MandateShowParams(MandateShowRequest):
    pass


@tool(
    show_mandate,
    description="The study's mandate as the researcher reads it, whether an approval of it "
    "holds, its running-job watch terms, and what its "
    "jobs used and hold in flight against the ceiling.",
    tags={"mandate"},
)
def mandate_show(ctx: ToolContext, params: MandateShowParams) -> Observation:
    return show_mandate(ctx, params)


class ProtocolPreviewParams(ProtocolPreviewRequest):
    pass


@tool(
    preview_protocol,
    description="Price a published protocol's stages and, given the built system, render and "
    "build each on it (grompp, nothing run, nothing recorded): what protocol_write takes as "
    "the stages and the estimate.",
    tags={"mandate"},
)
def protocol_preview(ctx: ToolContext, params: ProtocolPreviewParams) -> Observation:
    return preview_protocol(ctx, params)
