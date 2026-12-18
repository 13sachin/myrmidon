"""A study spec (``spec.yaml``): what one study asks and what was decided for it, as typed
values a biochemist states. It sits above the protocol: compiling it writes the protocol and
the mandate (orchestration/spec.py), and the revision the researcher approves is pinned
among the mandate's files.

The aim, a lock's words, the reasons for choices and any prose the workflow identifies
do not decide what is built, run or measured (``scientific_digest``)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from myrmidon import registered
from myrmidon.errors import MyrmidonError
from myrmidon.text import YAML_LOADER

if TYPE_CHECKING:
    from importlib.metadata import EntryPoint

    from pydantic import TypeAdapter

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observation import Observation, Result
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec
    from myrmidon.core.tool import ToolContext
    from myrmidon.core.validation import Precondition
    from myrmidon.core.workspace import Workspace

SPEC_FILE = "spec.yaml"

#: a residue as the deposit labels it: its chain, its name and number, an insertion code
#: kept (``A:ASP57``, ``A:MG130``, ``B:HIS184A``)
Label = Annotated[str, Field(examples=["A:ASP57"],
                             pattern=r"^[A-Za-z0-9]{1,4}:[A-Za-z0-9]{1,4}?-?\d+[A-Za-z]?$")]
#: one atom: of a residue by its label (``A:ASP189:OD1``), or of a component by its residue
#: name (``BEN:N2``)
Atom = Annotated[str, Field(examples=["A:ASP57:OD1"],
                            pattern=r"^([A-Za-z0-9]{1,4}:[A-Za-z0-9]{1,4}?-?\d+[A-Za-z]?"
                                    r"|[A-Za-z0-9]{1,4}):[A-Za-z0-9'*]{1,4}$")]
#: what a chemical state is stated for: a residue by its label, or a ligand by its residue
#: name (``BTN``)
Stated = Annotated[str, Field(pattern=r"^([A-Za-z0-9]{1,4}:[A-Za-z0-9]{1,4}?-?\d+[A-Za-z]?"
                                      r"|[A-Z0-9]{1,4})$")]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Spec):
    """Where the system comes from: a deposit's id, a coordinate file of the researcher's
    (PDB or mmCIF) built like a deposit, or a prepared system's files by their kind
    (``structure``, ``topology``)."""

    pdb: str | None = Field(default=None, examples=["1ABC"], pattern=r"^[0-9][A-Za-z0-9]{3}$")
    structure: str | None = Field(default=None, min_length=1)
    files: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one(self) -> Source:
        if [self.pdb is not None, self.structure is not None, bool(self.files)].count(True) != 1:
            raise ValueError("give exactly one of pdb, structure or files")
        if self.files and not {"structure", "topology"} <= set(self.files):
            raise ValueError("supplied files are a structure and a topology")
        return self


class Keep(_Spec):
    """What of the deposit the system keeps: the chains' polymer, the organic ligands (each
    split out and parametrised on its own), and these hetero groups and crystal waters by
    their labels, which stay with the polymer; everything else is discarded."""

    chains: list[str] = Field(min_length=1)
    ligands: list[Label] = Field(default_factory=list)
    hetero: list[Label] = Field(default_factory=list)
    waters: list[Label] = Field(default_factory=list)

    @model_validator(mode="after")
    def _once(self) -> Keep:
        labels = self.ligands + self.hetero + self.waters
        twice = sorted({label for label in labels if labels.count(label) > 1})
        if twice:
            raise ValueError(f"{', '.join(twice)} kept more than once")
        return self


class State(_Spec):
    """A chemical state, of one of three kinds: a residue's protonation form by the force
    field's residue name (``ASP``, ``ASH``, ``HIE``), with the atom that carries the proton
    where the form has a choice (``proton_on``); a monatomic ion's charge; or an organic
    ligand's, either as the molecule to parametrise (``smiles``, ``net_charge``, its spin,
    atom types and charge method) or as the researcher's own parameters (``itp``, with its
    ``gro`` where the deposit's coordinates are not used). The spin of what the QM region
    holds is the region's (``method.region.multiplicity``)."""

    form: str | None = Field(default=None, examples=["ASP"], pattern=r"^[A-Z0-9]{2,4}$")
    #: the heavy atom that carries the proton of a neutral acid's form (``OD1`` of ``ASH``),
    #: by the atom's name in the deposit; unstated, the force field's own place
    proton_on: str | None = Field(default=None, examples=["OD1"], pattern=r"^[A-Z0-9']{1,4}$")
    charge: int | None = None
    multiplicity: int | None = Field(default=None, ge=1)
    smiles: str | None = Field(default=None, min_length=1)
    net_charge: int | None = None
    atom_types: Literal["gaff2", "gaff"] | None = None
    charge_method: Literal["bcc", "gas"] | None = None
    itp: str | None = Field(default=None, min_length=1)
    gro: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _kind(self) -> State:
        organic = {"smiles", "net_charge", "atom_types", "charge_method"} & self.model_fields_set
        supplied = {"itp", "gro"} & self.model_fields_set
        ion = {"charge"} & self.model_fields_set
        if sum(map(bool, (self.form is not None, organic, supplied, ion))) > 1:
            raise ValueError("a state is one of a residue's form, an ion's charge, a ligand "
                             "to parametrise (smiles) or a ligand's own parameters (itp)")
        if self.proton_on is not None and self.form is None:
            raise ValueError("the atom that carries the proton is a residue form's")
        if organic and None in (self.smiles, self.net_charge, self.atom_types,
                                self.charge_method):
            raise ValueError("a ligand to parametrise states its smiles, net_charge, "
                             "atom_types and charge_method")
        if self.multiplicity is not None and self.smiles is None:
            raise ValueError("a spin multiplicity is a ligand's to parametrise; the spin of "
                             "what the QM region holds is method.region.multiplicity")
        if supplied and self.itp is None:
            raise ValueError("a ligand's own parameters are an itp")
        return self

    @property
    def ligand(self) -> bool:
        return self.smiles is not None or self.itp is not None


class Box(_Spec):
    shape: Literal["cubic", "dodecahedron", "triclinic"] = "cubic"
    clearance_nm: float = Field(gt=0)


class Ions(_Spec):
    neutralise: bool = True
    salt_molar: float = Field(default=0.0, ge=0)


class Model(_Spec):
    """The classical model: force field and water by the names the build reads them,
    the periodic box around the solute and the ions in it. A supplied system states its
    force field alone; a deposit's build needs the rest."""

    force_field: str = Field(min_length=1)
    water: str | None = Field(default=None, min_length=1)
    box: Box | None = None
    ions: Ions = Field(default_factory=Ions)


class Conditions(_Spec):
    temperature_k: float = Field(gt=0)
    pressure_bar: float | None = Field(default=None, gt=0)


class SystemPart(_Spec):
    source: Source = Field(examples=[{"pdb": "1ABC"}])
    keep: Keep | None = None
    states: dict[Stated, State] = Field(default_factory=dict)
    model: Model | None = None
    conditions: Conditions


#: a name used in stage names, such as a study arm or a starting configuration
BranchName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*$")]


class Design(_Spec):
    """What the study is designed to answer: its kind, the name of the workflow package that
    answers it (``workflow``), and the measurement the answer is read from (``primary``, a
    name under ``measure``). A kind's own design is validated by that workflow's spec."""

    kind: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    primary: str


class Candidates(_Spec):
    element: str | None = Field(default=None, examples=["C"], pattern=r"^[A-Z][a-z]?$")
    groups: list[str] = Field(min_length=1)


class Distance(_Spec):
    cutoff_angstrom: float = Field(gt=0)


class AlignTo(_Spec):
    subsystem: str = Field(min_length=1)
    atoms: Literal["backbone", "heavy", "ca"] = "backbone"


#: the quantities a spec measures, and the fields each one needs
QUANTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "pair_distance": ("pairs",),
    "pair_difference": ("pairs",),
    "pair_minimum": ("pairs",),
    "coordination_number": ("of", "candidates", "distance"),
    "donor_occupancy": ("of", "candidates", "distance"),
    "hydrogen_bonds": ("of",),
    "rmsd": ("of", "align_to"),
    "dipole_moment": (),
    "interaction_energy": (),
}


#: the quantities of named atom pairs: each pair's distance, the first pair's less the
#: second's, the smallest of them
PAIR_QUANTITIES = ("pair_distance", "pair_difference", "pair_minimum")


AtomPairs = dict[str, tuple[Atom, Atom]]


class Measure(_Spec):
    """One measurement, defined before the run, over a stage (``over``: a stage, or a role
    the design gives stages): the distance of named atom pairs, or at each frame the
    first of two pairs' distance less the second's
    (``pair_difference``) or the smallest of several (``pair_minimum``); the molecules
    (``coordination_number``) or donor atoms or residues (``donor_occupancy``) of
    ``candidates`` within a cutoff of ``of``; the hydrogen bonds of ``of`` (with
    ``reference``); the RMSD of ``of`` superposed on ``align_to``; or a quantity the engine
    states."""

    quantity: Literal["pair_distance", "pair_difference", "pair_minimum", "coordination_number",
                      "donor_occupancy", "hydrogen_bonds", "rmsd", "dipole_moment",
                      "interaction_energy"]
    over: str = Field(min_length=1)
    of: str | None = Field(default=None, min_length=1)
    pairs: AtomPairs = Field(default_factory=dict)
    #: Alternative pair sets by study arm. The workflow validates the names and coverage.
    arm_pairs: dict[BranchName, AtomPairs] = Field(default_factory=dict)
    candidates: Candidates | None = None
    identity: Literal["atom", "residue"] | None = None
    reference: str | None = Field(default=None, min_length=1)
    angle_cutoff_deg: float | None = Field(default=None, gt=0, le=180)
    align_to: AlignTo | None = None
    distance: Distance | None = None

    @model_validator(mode="after")
    def _needs(self) -> Measure:
        lacking = [name for name in QUANTITY_FIELDS[self.quantity]
                   if not getattr(self, name) and not (name == "pairs" and self.arm_pairs)]
        if lacking:
            raise ValueError(f"a {self.quantity} measurement states {', '.join(lacking)}")
        if (self.pairs or self.arm_pairs) and self.quantity not in PAIR_QUANTITIES:
            raise ValueError(f"pairs are measured as {', '.join(PAIR_QUANTITIES)}")
        for held in [self.pairs, *self.arm_pairs.values()]:
            if held and self.quantity == "pair_difference" and len(held) != 2:
                raise ValueError("a pair_difference is of two pairs, the first less the second")
            if held and self.quantity == "pair_minimum" and len(held) < 2:
                raise ValueError("a pair_minimum is of two or more pairs")
        return self


class Budget(_Spec):
    """The compute the researcher allows, and the recovery left to the agent within it: the
    identical reruns of a failed stage, and the changes to the model it may make."""

    ceiling_core_h: float = Field(gt=0)
    reruns: int = Field(default=1, ge=0)
    model_fixes: int = Field(default=2, ge=0)


class SpecLock(_Spec):
    """A field the researcher locks (``field``, its dotted path), in their words: it holds
    for every run, and changing it needs a new approval."""

    field: str = Field(min_length=1)
    said: str = Field(min_length=1)


class Criteria(_Spec):
    """The criteria set the study's claims are judged against (``set``, as
    ``<name>@<version>``; unset, the lab's preferred set, else the one the design's template
    names) and each of its criteria the study states a value of its own for, by name (None:
    left for the researcher to decide)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    set_: str | None = Field(default=None, alias="set", examples=["example@1"],
                             pattern=r"^[a-z][a-z0-9-]*@\d+$")
    overrides: dict[str, Any] = Field(default_factory=dict)


class StudySpec(_Spec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    #: Fields excluded from the scientific digest, extended by the workflow's spec.
    prose: ClassVar[dict] = {"aim": True, "reasons": True}

    schema_: Literal[2] = Field(alias="schema")
    aim: str = ""
    system: SystemPart
    design: Design
    measure: dict[str, Measure] = Field(default_factory=dict)
    #: engine keys on a named stage, passed through as written
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    budget: Budget | None = None
    locks: list[SpecLock] = Field(default_factory=list)
    criteria: Criteria | None = Field(default=None, exclude_if=lambda v: v is None)
    #: the reason for each choice, by the dotted path of the field it is given for
    reasons: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def _bound(self) -> StudySpec:
        keep, states = self.system.keep, self.system.states
        ligands = [label for label, state in states.items() if state.ligand]
        if keep is not None:
            unkept = [label for label in ligands if ":" in label and label not in keep.ligands]
            if unkept:
                raise ValueError(f"system.states: {', '.join(unkept)} is a ligand not kept "
                                 "(system.keep.ligands)")
        for label in keep.ligands if keep is not None else []:
            if not any(key in (label, resname(label)) for key in ligands):
                raise ValueError(f"system.keep.ligands: {label} has no state to build it "
                                 "from (system.states: smiles or itp)")
        unread = [lock.field for lock in self.locks if value_at(self, lock.field) is None]
        if unread:
            raise ValueError(f"locks: {', '.join(unread)} holds no value to lock")
        return self

    def scientific_payload(self) -> dict[str, Any]:
        """What the spec decides, its prose aside, as ``scientific_digest`` reads it: the
        locks by the fields they hold. A workflow states here a choice its spec leaves to be
        inferred but its result depends on, so two specs that decide alike digest alike."""
        body = self.model_dump(mode="json", by_alias=True, exclude=self.prose)
        body["locks"] = sorted(lock["field"] for lock in body["locks"])
        return body

    def input_files(self):
        """Files named by the spec for preparation, before a step resolves its inputs."""
        source = self.system.source
        if source.structure:
            yield source.structure
        yield from source.files.values()
        for state in self.system.states.values():
            yield from filter(None, (state.itp, state.gro))

    def reserved_files(self) -> tuple[str, ...]:
        """Inputs the study withholds from setup until its workflow releases them."""
        return tuple(self.reserved_inputs().values())

    def reserved_inputs(self) -> dict[str, str]:
        """Withheld inputs by the field that names each file."""
        return {}

    def readings(self) -> dict[str, tuple[Any, str, bool]]:
        """How the approval reads a field whose value alone does not say what it means, by
        its dotted path: the value in effect, what it means, and whether it is inferred
        rather than stated. None here; a workflow's spec adds its own."""
        return {}


@dataclass
class CompiledSpec:
    """What a spec compiles to over its built system: the protocol call, the mandate call,
    and what kept it from compiling."""

    protocol: dict = field(default_factory=dict)
    mandate: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


@dataclass
class WorkflowBuild:
    """What a workflow's build hands its compiler: every system it runs on, by name (none
    where it runs no stage), and the files its compiler pins beyond them, each by a role
    the workflow names."""

    systems: dict[str, dict[str, str]]
    artifacts: dict[str, ArtifactRef] = field(default_factory=dict)


@dataclass(frozen=True)
class WorkflowKnowledge:
    """The package directory holding a workflow's skills, topics and published protocols."""

    root: Path
    #: words a lead may use to look up one of the skill or topic names
    aliases: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Advance:
    status: Literal["complete", "running", "needs_operator", "needs_lead", "needs_researcher"]
    stage: str = ""
    blocker: str = ""
    job_ids: tuple[str, ...] = ()
    watch: dict | None = None
    submission: str = ""
    operator_turns: int | None = None


@dataclass(frozen=True)
class ClaimReference:
    """A typed evidence citation and the field naming it on a claim or resolved design."""

    model: type[BaseModel]
    name: str
    description: str
    label: str
    state_label: str = ""
    kind_description: str = ""
    #: The result and supporting detail the draft can show for this citation.
    draft_result: str = ""
    draft_detail: str = ""


@dataclass(frozen=True)
class Workflow:
    """What a workflow package provides the framework, as its ``WORKFLOW``: the answers of one
    design kind, each called by the framework layer that owns the act. A hook left None has
    the framework's own answer."""

    #: the study spec of its kind: the framework's fields with the workflow's own
    spec: type[StudySpec] | None = None
    #: (spec) -> the fields of its own that nobody has chosen yet
    undecided: Callable[[StudySpec], list[str]] | None = None
    #: (spec, ctx) -> what keeps the spec from compiling, each as ``field: cause``
    problems: Callable[[StudySpec, ToolContext | None], list[str]] | None = None
    #: (ctx, spec, the deposit, step) -> the systems it runs on by name, built through the
    #: recorded steps (``step``, as ``orchestration/spec.py::build_spec`` runs each), or
    #: every system with the files its compiler pins beside them; None where a step
    #: stopped, a ``field: cause`` where what the spec states cannot be built
    build: Callable[[ToolContext, StudySpec, str | None, Callable[..., Any]],
                    dict[str, dict[str, str]] | WorkflowBuild | str | None] | None = None
    #: (ctx, spec, systems, the archived revision[, artifacts=a build's files by role]) ->
    #: the protocol and mandate calls over them
    compile_spec: Callable[..., CompiledSpec] | None = None
    #: (ws, spec, protocol, events, the digests reviewed, since) -> (its Results lines, its
    #: record): its own evidence check over the ledger
    report_rows: Callable[
        [Workspace, StudySpec | None, SimulationSpec, list[ProvenanceEvent], frozenset[str], Any],
        tuple[list[str], dict]] | None = None
    #: Typed results that can contribute independent rows even outside this workflow.
    #: Its report_rows receives no study spec when reporting standalone steps.
    standalone_results: tuple[type[Result], ...] = ()
    #: (workspace, protocol, events, since) -> fields shown to the reviewer, evidence
    #: bound after analysis, and whether work remains. Defaults to the full report record.
    review_evidence: Callable[
        [Workspace, SimulationSpec, list[ProvenanceEvent], Any], tuple[dict, dict, bool]
    ] | None = None
    #: (protocol, verified plot, measurements shown) -> the role the figure fills, or "".
    figure_role: Callable[[SimulationSpec, str, list[str]], str] | None = None
    #: (pinned spec or None, protocol) -> the figure roles its report owes
    figure_roles: Callable[[StudySpec | None, SimulationSpec], list[str]] | None = None
    #: (ctx) -> its own evaluation, run by the walk once every stage is walked
    evaluate: Callable[[ToolContext], Observation | None] | None = None
    #: Finish the protocol once all stages and live jobs have ended. Return outstanding
    #: work or a blocker on resume, or None when the study can complete.
    finish_study: Callable[[ToolContext, SimulationSpec], Advance | None] | None = None
    #: what reads the design its studies' protocols state (``SimulationSpec.workflow``)
    design: TypeAdapter | None = None
    #: What the workflow pins when the researcher approves the protocol.
    approval: Callable[[SimulationSpec], dict] | None = None
    #: (workspace, approved design) -> the parent SHA-256 and verified file hashes
    #: derived from it, or None. Only a parent pinned by the mandate qualifies.
    derived_files: Callable[[Workspace, dict], tuple[str, set[str]] | None] | None = None
    #: Refusals and the resolved design data to show on a successful write.
    protocol_checks: Callable[[ToolContext, SimulationSpec],
                              tuple[list[Precondition], dict]] | None = None
    #: (protocol, recorded step request) -> inputs supplied by the approved design
    #: and criteria, or {} for a step the workflow leaves to the caller.
    step_inputs: Callable[[SimulationSpec, BaseModel], dict] | None = None
    #: (design, protocol) -> what the design asks of the stage graph that it does not hold
    design_problems: Callable[[Any, SimulationSpec], list[str]] | None = None
    #: The approval lines and the planned facts behind them, given the protocol and indent.
    design_lines: Callable[[SimulationSpec, str], tuple[list[str], list[dict]]] | None = None
    #: Compare a write to the held protocol, submitted stages and ledger events, or
    #: compare the current protocol to its signed design with no run history.
    #: Return refusals and any permitted extension.
    design_frozen: Callable[
        [SimulationSpec | dict, SimulationSpec, set[str], tuple[ProvenanceEvent, ...]],
        tuple[list[Precondition], dict | None]] | None = None
    #: (design, the state of each stage's latest run) -> by branch of the design, its
    #: ``status`` and each of its ``stages``'; a stage of a branch that fails ends that
    #: branch alone, and the walk goes on with the others
    terminal: Callable[[Any, dict[str, str | None]], dict[str, dict]] | None = None
    #: The design as it resolves on the protocol, where it binds measurements.
    resolved: Callable[[SimulationSpec], dict | None] | None = None
    #: The report tool accepts the registered citation models before a study is open.
    claim_reference: ClaimReference | None = None
    #: Console field -> row model. Each reads the workflow's compact claim evidence
    #: with from_evidence and renders one line with render.
    board_rows: Mapping[str, type[BaseModel]] = field(default_factory=dict)
    #: (protocol, claim index, claim, evidence record, cited stages, ledger view)
    #: -> reasons the claim cannot stand, including any unbound observation.
    claim_checks: Callable[[SimulationSpec, int, Any, dict | None, set[str], Any],
                           list[Precondition]] | None = None
    #: (workspace, protocol, ledger view, approved digests, since, compact) -> by id,
    #: the evidence record, rows (Answer lines and values), result and optional readings.
    claim_evidence: Callable[[Workspace, SimulationSpec, Any, set[str], Any, bool],
                             dict[str, dict]] | None = None
    #: the skill lookup that teaches how a study of its design is reported
    guide: str = ""
    #: (ws, protocol) -> (what a confined script reads of the design, under the workflow's
    #: own keys of the script's context; the files it is handed with it): what of the design
    #: is sealed, and when it opens
    study_context: Callable[[Workspace, SimulationSpec],
                            tuple[dict, list[ArtifactRef]]] | None = None
    #: (the evidence a figure cites, the script's context) -> why a figure whose plot is one
    #: of the workflow's does not show its design whole, as (a reason's name, the reason),
    #: ("", "") where it does; None for a plot that is none of its own
    plots: Callable[[dict, dict], tuple[str, str] | None] | None = None
    #: The lead's tool names by phase, within the configured profile. A phase left out
    #: keeps the framework's tools for that phase.
    phase_tools: Mapping[str, frozenset[str]] | None = None
    #: (spec) -> the defaults an approval shows, each as (field path, value, basis)
    default_rows: Callable[[StudySpec], list[tuple[str, Any, str]]] | None = None
    #: The fields that state lengths, individually or by stage name
    length_fields: frozenset[str] = frozenset()
    #: (spec, stage names) -> where each compiled stage's length comes from
    length_origins: Callable[[StudySpec, list[str]], dict[str, str]] | None = None
    #: Published material available to every session.
    knowledge: WorkflowKnowledge | None = None
    #: Modules that publish tools to the registry for any session. Each import path maps
    #: to the import path of the framework tool module it follows, or None to append.
    tool_modules: Mapping[str, str | None] = field(default_factory=dict)
    #: Stages and pricing inputs before any system is built or any file is pinned.
    preview_spec: Callable[[StudySpec], CompiledSpec] | None = None
    #: Bookings priced separately from the protocol's stage graph.
    prices: Callable[[ToolContext, StudySpec], list[dict]] | None = None


#: the entry-point group a workflow is registered under, each ``<kind> = "<module>:WORKFLOW"``
#: Built-in workflows are registered the same way in the package's ``BUILT_IN`` table.
WORKFLOWS = "myrmidon.workflows"


def workflow_entries() -> dict[str, EntryPoint]:
    """Each registered workflow by the design kind it answers. The built-in table is read by
    the package's name, so no framework module imports a workflow."""
    return registered(WORKFLOWS, importlib.import_module(WORKFLOWS).BUILT_IN)


@cache
def workflow(kind: str) -> Workflow | None:
    """The workflow that answers a design kind: the ``WORKFLOW`` registered under it, loaded
    as the engine registry loads an engine; None for a kind none answers."""
    entry = workflow_entries().get(kind)
    return entry.load() if entry is not None else None


def workflows() -> list[Workflow]:
    """Every registered workflow, each once however many kinds name it."""
    return list({id(held): held for held in map(workflow, workflow_entries())}.values())


def workflow_root(kind: str) -> Path | None:
    """The directory of the package that answers a design kind, where its data ships beside
    its code, found without importing the package; None for a kind none answers."""
    entry = workflow_entries().get(kind)
    return Path(importlib.util.find_spec(entry.module).origin).parent if entry else None


def workflow_data(folder: str, pattern: str) -> list[Path]:
    """The data files the registered workflow packages ship in ``<package>/<folder>/`` that
    match ``pattern`` (starting specs and criteria sets), found by their path, so
    no package is imported."""
    roots = {workflow_root(kind) for kind in workflow_entries()}
    return sorted(path for root in roots for path in (root / folder).glob(pattern))


def _design_kind(data: Any) -> str | None:
    design = data.get("design") if isinstance(data, dict) else None
    kind = design.get("kind") if isinstance(design, dict) else None
    return kind if isinstance(kind, str) else None


def spec_model(data: Any) -> type[StudySpec]:
    """The spec model data is validated by: the workflow's of the design kind it states,
    else the framework's."""
    kind = _design_kind(data)
    held = workflow(kind) if kind is not None else None
    return held.spec if held and held.spec else StudySpec


def resname(label: str) -> str:
    """The residue name of a label (``A:BEN246`` -> ``BEN``)."""
    return re.sub(r"-?\d+[A-Za-z]?$", "", label.split(":", 1)[1])


def value_at(spec: StudySpec, path: str) -> Any:
    """The value at a dotted field path (``sampling.coupled.production_ps``); None where the
    spec states none."""
    node: Any = spec.model_dump(mode="json", by_alias=True)
    for part in path.split("."):
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def undecided(spec: StudySpec) -> list[str]:
    """The fields nobody has chosen that the design needs before it can be approved: the
    framework's, then those of the workflow that answers the design's kind."""
    out = []
    if spec.budget is None:
        out.append("budget.ceiling_core_h")
    deposited = spec.system.source.files == {}
    if deposited and spec.system.keep is None:
        out.append("system.keep")
    if deposited:
        model = spec.system.model
        out += [f"system.model.{name}" for name in ("force_field", "water", "box")
                if model is None or getattr(model, name) is None]
    held = workflow(spec.design.kind)
    return out + (held.undecided(spec) if held and held.undecided else [])


def parse_spec(data: Any) -> StudySpec:
    """Validate the draft with the registered model, retaining structured field errors."""
    kind = _design_kind(data)
    held = workflow(kind) if kind is not None else None
    if kind is not None and (held is None or held.spec is None):
        raise MyrmidonError(f"design.kind: no workflow answers {kind}")
    return spec_model(data).model_validate(data)


def spec_errors(data: Any) -> list[str]:
    """Each field the data states wrongly, by its dotted path, with the cause; none for a
    valid spec."""
    try:
        parse_spec(data)
    except MyrmidonError as exc:
        return [str(exc)]
    except ValidationError as exc:
        return [f"{'.'.join(str(p) for p in e['loc']) or 'spec'}: {e['msg']}"
                for e in exc.errors()]
    return []


def read_spec(path: Path) -> StudySpec:
    """The spec a file states; a file that is no valid spec is refused with each field it
    states wrongly."""
    try:
        data = yaml.load(Path(path).read_text(), Loader=YAML_LOADER)
    except (OSError, yaml.YAMLError) as exc:
        raise MyrmidonError(f"{path}: {exc}") from exc
    errors = spec_errors(data)
    if errors:
        raise MyrmidonError(f"{path}: " + "; ".join(errors))
    return spec_model(data).model_validate(data)


def scientific_digest(spec: StudySpec) -> str:
    """The digest of the study's choices, excluding prose. Inferred choices digest as
    what they resolve to (``StudySpec.scientific_payload``)."""
    body = spec.scientific_payload()
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
