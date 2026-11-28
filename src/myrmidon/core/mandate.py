"""The mandate: the researcher's authority to the model, bounded.

One document per study, `mandate.yaml`, in a research proposal's shape: the question, the
system and the files that are it, the method, what the researcher decided and what the model
proposes on their behalf, the deliverables, the cost and its ceiling, and what the harness may
do without them. The researcher reads it rendered as sentences (:func:`render`) and approves
it once; the submission gate reads the same file afterwards.

Its digest covers the file without the digest, the current contents of every file in
``system.files`` and of every file it pins (``system.manifest``, the resolved selections in
``system.resolved``): an edited mandate, a replaced system file or a pinned file whose bytes
changed is a different mandate, and an approval given for the old digest does not hold for
it. A schema 3 mandate names the system's parts by the ids its manifest gives them
(components, groups) and by the selections it defines; a schema 2 file states its
``subsystems`` in the topology's vocabulary and keeps the digest it was approved with; a
schema 1 file is refused (``MANDATE_SCHEMA_UNSUPPORTED``). A schema 2 study is history: read,
its digest verified, never written over, revised or booked under (``MANDATE_SCHEMA_FROZEN``). An
approval is a ledger event (``mandate_approve``) recorded by the researcher's own act —
`myrmidon approve`, a client's dialog, Hermes's `/approve` — never by a tool the model is
handed.

Nothing here knows an engine: a file's kind is the contracts' (core/contracts.py), and a
decision's keys are spelled as the target that reads them spells them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    WithJsonSchema,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.evidence import PreparedForm, Reference, study_decisions
from myrmidon.core.manifest import (
    Manifest,
    NamedAtom,
    ResolvedSelection,
    SelectionDefinition,
    read_manifest,
)
from myrmidon.core.observable import (
    Align,
    AtomFilter,
    AtomPair,
    Observable,
    StateRef,
    Statistic,
    Window,
)
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.core.validation import Finding, Locks, Precondition
from myrmidon.core.workspace import MANDATE_FILE
from myrmidon.text import YAML_LOADER

#: the ledger's name for a researcher's approval of a mandate; not a registered tool
APPROVE_EVENT = "mandate_approve"
MANDATE_ROLE = "mandate"
#: where every revision written is kept, by revision and digest
ARCHIVE_DIR = "mandates"
MAX_QUESTIONS = 3
#: the schema a mandate is written in: its parts named by the system's manifest
SCHEMA = 3
#: where a mandate's pinned manifest and resolved selections are kept, never overwritten
PINNED_DIR = "system"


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


def _listed(items: dict) -> WithJsonSchema:
    """A list's schema that also admits the spellings ``_as_list`` reads."""
    return WithJsonSchema({"anyOf": [{"type": "array", "items": items}, items,
                                     {"type": "null"}]})


#: names: a list of words, or one word
Words = Annotated[list[str], BeforeValidator(_as_list), _listed({"type": "string"})]


def _as_residues(value: Any) -> Any:
    """Residue numbers as a model may write them: a range as "first-last", or as a pair of
    numbers inside the list ([[1, 163]]; a flat [1, 163] is two residues)."""
    return [f"{item[0]}-{item[1]}" if isinstance(item, list) and len(item) == 2
            and all(isinstance(i, int) and not isinstance(i, bool) for i in item) else item
            for item in _as_list(value)]


#: residue numbers: a list of numbers or ranges ("first-last", or [first, last]), or one
Residues = Annotated[list[int | str], BeforeValidator(_as_residues), WithJsonSchema(
    {"anyOf": [{"type": "array", "items": {"anyOf": [
        {"type": "integer"}, {"type": "string"},
        {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}]}},
        {"type": "integer"}, {"type": "string"}, {"type": "null"}]})]


class _Strict(BaseModel):
    """A field the file does not define is an edit nobody made through the harness."""

    model_config = ConfigDict(extra="forbid")


class SystemFile(_Strict):
    path: str
    kind: str
    sha256: str = ""
    #: ``<study>/<path>``: the file as another study of this project wrote it, whose ledger
    #: says how it came to be; "" for the researcher's own file
    source: str = ""


SubsystemKind = Literal["protein", "ligand", "nucleic", "membrane", "cofactor", "solvent",
                        "ions"]


class Subsystem(_Strict):
    """A named physical part of the system as a schema 2 file states it, in the
    topology's and the structure's own vocabulary; read as a selection of the system's
    manifest (analysis/selection.py). ``kind`` is chemical only."""

    kind: SubsystemKind
    molecules: Words = Field(default_factory=list)  # moleculetype names
    resnames: Words = Field(default_factory=list)
    chains: Words = Field(default_factory=list)
    # residue numbers as the built structure numbers them; a range is "first-last"
    resid: Residues = Field(default_factory=list)
    charge: float | None = None

    def names(self) -> list[str]:
        """What the topology may call it: its molecule types, then its residue names."""
        return list(dict.fromkeys([*self.molecules, *self.resnames]))


#: the angular-momentum letters a pseudopotential channel is named by
_CHANNELS = frozenset("SPDFGH")


def _unset(value: Any) -> bool:
    return value is None or value in ({}, [])


class QM(_Strict):
    """The QM part of the Hamiltonian as independent choices: a functional, per element a
    potential file, its LMAX and LOC and a boundary cap's file, and a plane-wave cutoff.
    ``method`` names a preset (knowledge/methods/) whose values fill only what is left unset
    here; a per-element entry stated here wins over the preset's."""

    method: str | None = Field(default=None, exclude_if=_unset)
    functional: str | None = Field(default=None, exclude_if=_unset)
    pseudopotential_species: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    pseudopotential_lmax: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    pseudopotential_loc: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    pseudopotential_boundaries: dict[str, str] = Field(default_factory=dict, exclude_if=_unset)
    cutoff_ry: float | None = None

    def describe(self) -> str:
        """The choices as the approval reads them."""
        stated = self.model_dump(exclude={"method", "cutoff_ry"}, exclude_none=True)
        return " ".join([*filter(None, [self.method]), *(
            f"{k.removeprefix('pseudopotential_')} {v}" for k, v in stated.items() if v)]) + (
            f" at {self.cutoff_ry:g} Ry" if self.cutoff_ry else "")

    @model_validator(mode="after")
    def _stated(self) -> QM:
        if not self.method and not self.functional:
            raise ValueError("hamiltonian.qm needs a functional or a method preset")
        for name in ("pseudopotential_lmax", "pseudopotential_loc"):
            bad = {el: v for el, v in getattr(self, name).items() if v not in _CHANNELS}
            if bad:
                raise ValueError(f"{name}: {bad} is no channel letter; CPMD reads only S, P, "
                                 "D, F, G or H, in capitals")
        return self


class Coupling(_Strict):
    scheme: str  # a coupling method id (knowledge/methods/)
    multipole_order: int | None = None
    cutoff_bohr: float | None = None


class Hamiltonian(_Strict):
    """How the system's energy is computed: ``mm`` a force-field method id read from the
    topology, ``qm`` and ``coupling`` a QM method and its coupling with the values this
    study calibrates."""

    mm: str = ""
    qm: QM | None = None
    coupling: Coupling | None = None
    #: Evidence read by the tool when it writes this mandate, shown beside the energy.
    evidence: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _method(cls, data: Any) -> Any:
        """A Hamiltonian named by one word: the force field's method id, or ``mm`` for a
        classical one read from the topology."""
        if isinstance(data, str):
            word = data.strip()
            return {} if word.lower() in ("mm", "classical", "") else {"mm": word}
        return data


class Pin(_Strict):
    """A file the mandate binds by its contents: its path in the study and the SHA-256 of
    its bytes; a manifest's also by its payload digest (core/manifest.py)."""

    path: str
    sha256: str
    digest: str = ""
    #: what a selection's file holds, as the researcher reads it beside its name
    atoms: int | None = None
    charge: float | None = None


class System(_Strict):
    description: str = ""
    files: list[SystemFile] = Field(default_factory=list)
    #: a schema 2 file's parts; a schema 3 mandate names the manifest's
    subsystems: dict[str, Subsystem] = Field(default_factory=dict)
    hamiltonian: Hamiltonian = Field(default_factory=Hamiltonian)
    #: the manifest every reference is resolved against, as approved
    manifest: Pin | None = None
    #: scientific subsets, as intent: name -> definition over components, groups, selections
    selections: dict[str, SelectionDefinition] = Field(default_factory=dict)
    #: every reference the mandate makes -> the file of the atoms it resolved to
    resolved: dict[str, Pin] = Field(default_factory=dict)

    def pins(self) -> list[Pin]:
        """Every file the mandate binds by its contents besides its system files."""
        return [*([self.manifest] if self.manifest else []), *self.resolved.values()]


#: what a stage computes, by the community's name for it: a local minimum of the energy; a
#: trajectory integrated in time; the energy and forces at fixed nuclei (an MM rerun
#: included); force-field parameters fitted to reference forces; an engine operation a seed
#: states
StageKind = Literal["energy_minimization", "molecular_dynamics", "single_point_calculation",
                    "force_matching", "task"]
#: the kind names an older mandate, template, job or stage file states, by the name each
#: now is
LEGACY_KINDS = {"minimize": "energy_minimization", "dynamics": "molecular_dynamics",
                "single_point": "single_point_calculation", "parameter_fit": "force_matching"}


def canonical_kind(value):
    """A stage kind by its present name, an older study's spelling read as the one it is."""
    return LEGACY_KINDS.get(value, value) if isinstance(value, str) else value


def canonical_template(name: str) -> str:
    """A stage template's id by its present name: ``gromacs.dynamics``, as an older study
    names it, is ``gromacs.molecular_dynamics``."""
    engine, dot, kind = name.rpartition(".")
    return f"{engine}.{LEGACY_KINDS[kind]}" if dot and kind in LEGACY_KINDS else name


Regime = Literal["mm", "qmmm", "qm"]
Ensemble = Literal["NVE", "NVT", "NPT"]


class QMBoundary(_Strict):
    """An original MM atom capped across its explicit bond to a QM core atom."""

    core: NamedAtom
    cap: NamedAtom


class QMRegion(_Strict):
    """The atoms a stage treats quantum mechanically — components, groups or selections
    (a schema 2 file's ``subsystems``) — with the region's chemistry."""

    components: Annotated[list[str | SelectionDefinition], BeforeValidator(_as_list)] = Field(
        min_length=1, validation_alias=AliasChoices("components", "subsystems"))
    #: unset, the sum of its atoms' topology charges, which mandate_write proposes with the
    #: topology as its source; a sum that is no integer is the researcher's to state
    charge: int | None = None
    #: unset, what the region's electrons decide, as the QM selection read them
    multiplicity: int | None = Field(default=None, ge=1)
    padding_nm: float | None = None
    boundaries: list[QMBoundary] = Field(default_factory=list, exclude_if=lambda v: not v)


class Ramp(_Strict):
    """A temperature carried from where the stage the ramping stage starts from ended to
    ``to_k``: the start is a fact of that stage's run, known once it has run."""

    to_k: float
    start_k: float | None = None
    rate_k_per_au: float | None = None


class Scan(_Strict):
    """One value of ``parameter`` per point (``hamiltonian.qm.cutoff_ry``,
    ``<stage>.qm_region.padding_nm``, ``system.topology``)."""

    parameter: str
    values: list[Any] = Field(min_length=1)


class Converge(_Strict):
    observable: str
    tolerance: float
    reference: Any = None


RestraintAtoms = Literal["all", "heavy", "backbone"]
#: the atoms a restraint named by its target alone holds, as a schema 3 mandate writes it
DEFAULT_RESTRAINED = "heavy"


class Restraint(_Strict):
    """Atoms held in place at their reference positions: those of ``target`` (a component,
    a group or a selection) the atom filter keeps. ``atoms`` unset is a schema 2 file's
    word: whatever the topology's restraint switches hold of the target."""

    target: str
    atoms: RestraintAtoms | None = None
    #: the force constant of restraints generated where the system's switches hold none;
    #: unset, the one the system's own switches agree on
    k_kj_mol_nm2: float | None = Field(default=None, gt=0)


def restraint_key(restraints: list, schema: int = SCHEMA) -> str:
    """One stage's restraints as one key, whatever their order or spelling: what the
    system's facts are read for (``ligand:heavy + protein:heavy``)."""
    items = [r if isinstance(r, Restraint) else Restraint.model_validate(
        r if isinstance(r, dict) else {"target": r}) for r in restraints]
    return " + ".join(sorted(
        f"{r.target}:{r.atoms or (DEFAULT_RESTRAINED if schema >= 3 else '')}"
        + (f":{r.k_kj_mol_nm2:g}" if r.k_kj_mol_nm2 else "") for r in items))


def _as_restraints(value: Any) -> Any:
    """Restraints as a model may write them: targets as words, or ``{target, atoms}``."""
    return [{"target": item} if isinstance(item, str) else item for item in _as_list(value)]


Restraints = Annotated[list[Restraint], BeforeValidator(_as_restraints), WithJsonSchema(
    {"anyOf": [{"type": "array", "items": {"anyOf": [
        {"type": "string"},
        {"type": "object", "properties": {"target": {"type": "string"}, "atoms": {
            "enum": ["all", "heavy", "backbone"]}, "k_kj_mol_nm2": {"type": "number"}},
         "required": ["target"]}]}},
        {"type": "string"}, {"type": "null"}]})]


class SuppliedFile(_Strict):
    """One file the researcher supplied, pinned by its bytes, and where the run reads it."""

    source: str
    destination: str
    role: str = Field(min_length=1)
    pin: Pin | None = None

    @model_validator(mode="after")
    def _destination(self) -> SuppliedFile:
        if (self.destination.startswith("/") or "\\" in self.destination
                or any(part in ("", ".", "..") for part in self.destination.split("/"))):
            raise ValueError("a supplied file's destination is a relative file path "
                             "without empty/dot components")
        return self


#: the engine files a seed may supply, by their file kind: a deck a stage's file is compiled
#: on (mdp, cpmd_input), or a compiled run input (tpr) that takes the mdp's place
SEED_ROLES = ("mdp", "cpmd_input", "tpr")


class StageSeed(_Strict):
    """A researcher's own engine files for a stage, each pinned: a deck (role ``mdp`` or
    ``cpmd_input``, at most one each) the stage's file is compiled on, the harness still
    partitioning the QM region and compiling the run input; a compiled run input (``tpr``, in
    the mdp's place), with which the seed is a compiled system (``compiled``) the harness
    transports, a CPMD input beside it complete with its atoms and coupling; a file of role
    ``companion`` (an index, a reference structure, a PLUMED input) is placed beside the run
    under its destination."""

    files: list[SuppliedFile] = Field(min_length=1)

    @model_validator(mode="after")
    def _roles(self) -> StageSeed:
        roles = [file.role for file in self.files]
        if any(role not in (*SEED_ROLES, "companion") for role in roles):
            raise ValueError(f"a seed's files are {', '.join(SEED_ROLES)} or companion")
        if any(roles.count(role) > 1 for role in SEED_ROLES):
            raise ValueError("a seed holds at most one deck of each engine")
        if "mdp" in roles and "tpr" in roles:
            raise ValueError("a seed's tpr is compiled from an mdp: supply one or the other")
        names = [file.destination for file in self.files]
        if len(set(names)) != len(names) or any(
                other.startswith(name + "/") for name in names for other in names):
            raise ValueError("seed destinations collide with a file or its parent")
        return self

    def deck(self, role: str) -> SuppliedFile | None:
        return next((file for file in self.files if file.role == role), None)

    @staticmethod
    def key(file: SuppliedFile) -> str:
        """A supplied file's role among a stage's prepared files and run inputs: its deck
        kind, or ``companion:<destination>``."""
        return file.role if file.role != "companion" else f"companion:{file.destination}"

    @property
    def compiled(self) -> bool:
        """Whether the seed carries its own compiled system: a tpr, transported as approved."""
        return self.deck("tpr") is not None

    @property
    def companions(self) -> list[SuppliedFile]:
        return [file for file in self.files if file.role == "companion"]


class Stage(_Strict):
    """One physical transition of the system, in physical terms only; what an engine reads
    for it is compiled from these and the system (execution/stage.py)."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    kind: Annotated[StageKind, BeforeValidator(canonical_kind)]
    #: the kind as the file spells it, where an older study spells it another way: what its
    #: digest was approved over
    _kind_as_written: str | None = PrivateAttr(default=None)
    #: the researcher's own decks and companion files the stage is compiled on
    seed: StageSeed | None = Field(default=None, exclude_if=lambda v: v is None)
    regime: Regime = "mm"
    #: the stage whose collected run this one continues from: unset, the stage before it; an
    #: earlier one when stages branch; itself to extend a finished run
    starts_from: str = ""
    ensemble: Ensemble | None = None
    temperature_k: float | Ramp | None = None
    pressure_bar: float | None = None
    duration_ps: float | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, ge=0)
    restraints: Restraints = Field(default_factory=list)  # what is held in place
    sampling_ps: float | None = Field(default=None, gt=0)
    qm_region: QMRegion | None = None
    scan: Scan | None = None
    converge: Converge | None = None
    #: a parameter fit's parameters that move: the charges, the bonded terms, or both; unset,
    #: what its run is asked
    fit_mode: Literal["both", "charges", "bonded"] | None = None
    #: the parameter set this stage runs on: an earlier force_matching stage, whose collected
    #: run's topology it is, or the path of a system file of kind topology; unset, the system's
    parameters_from: str = ""

    @model_validator(mode="wrap")
    @classmethod
    def _as_written(cls, data, handler) -> Stage:
        stage = handler(data)
        written = data.get("kind") if isinstance(data, dict) else None
        if written in LEGACY_KINDS:
            stage._kind_as_written = written
        return stage

    @model_validator(mode="after")
    def _physical(self) -> Stage:
        said = []
        if self.name in LOCKABLE:
            said.append(f"a stage is not named after a field ({self.name})")
        if self.kind == "task" and (self.seed is None or not any(
                self.seed.deck(role) for role in SEED_ROLES)):
            said.append("a task states its engine operation in a seed's deck (mdp or "
                        "cpmd_input)")
        if self.seed and self.seed.compiled:
            if self.starts_from or self.parameters_from:
                said.append("a compiled seed carries its own initialization and parameters")
            if self.qm_region is not None:
                said.append("a compiled seed's QM region is its own CPMD input's")
            coupled = self.seed.deck("cpmd_input") is not None
            if coupled != (self.regime != "mm"):
                said.append("a compiled seed is coupled exactly when it carries a CPMD input "
                            f"beside its tpr; this one is {self.regime}")
            stated = [k for k in COMPILED_TERMS if getattr(self, k) is not None]
            if stated or self.restraints:
                said.append("a compiled seed states its operation in its own files: "
                            f"{', '.join(stated or ['restraints'])} cannot be held to it")
        if self.kind == "molecular_dynamics":
            if self.ensemble is None:
                said.append("molecular_dynamics runs in an ensemble: NVE, NVT or NPT")
            if self.duration_ps is None and self.steps is None:
                said.append("molecular_dynamics has a length: duration_ps or steps")
        if self.duration_ps is not None and self.steps is not None:
            said.append("a length is duration_ps or steps, not both")
        if self.ensemble in ("NVT", "NPT") and self.temperature_k is None:
            said.append(f"{self.ensemble} holds a temperature: temperature_k")
        if self.ensemble == "NPT" and self.pressure_bar is None:
            said.append("NPT holds a pressure: pressure_bar")
        if (self.regime in ("qmmm", "qm") and self.qm_region is None
                and not (self.seed and self.seed.compiled)):
            said.append(f"a {self.regime} stage names its QM region: qm_region")
        if self.fit_mode is not None and self.kind != "force_matching":
            said.append("fit_mode says what a force_matching stage moves")
        if said:
            raise ValueError(f"stage {self.name}: " + "; ".join(said))
        return self


#: the stage terms a compiled seed's own files state, which no harness reading holds them to
COMPILED_TERMS = ("ensemble", "temperature_k", "pressure_bar", "duration_ps", "steps",
                  "sampling_ps", "scan", "converge", "fit_mode")


#: the stage fields a decision may lock
LOCKABLE = ("kind", "regime", "ensemble", "temperature_k", "pressure_bar", "duration_ps",
            "steps", "restraints", "sampling_ps", "qm_region", "scan", "converge", "fit_mode")


class Method(_Strict):
    protocol: str = ""
    stages: list[Stage] = Field(default_factory=list)

    @model_validator(mode="after")
    def _named_once(self) -> Method:
        names = [s.name for s in self.stages]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"stage name(s) {', '.join(twice)} used twice: name each "
                             "stage once and run it as often as needed")
        for i, stage in enumerate(self.stages):
            if stage.starts_from and stage.starts_from not in [*names[:i], stage.name]:
                raise ValueError(f"stage {stage.name} starts from {stage.starts_from!r}, which "
                                 "is no earlier stage")
            ramp = stage.temperature_k
            if isinstance(ramp, Ramp) and ramp.start_k is None and i == 0:
                raise ValueError(f"stage {stage.name} ramps from where the stage before it "
                                 "ended, and no stage comes before it: state the ramp's start_k")
        return self

    def stage(self, name: str | None) -> Stage | None:
        return next((s for s in self.stages if s.name == name), None)

    def starts_from(self, stage: Stage | str) -> Stage | None:
        """The stage whose collected run this one continues from: the one it names, else the
        one before it; None for the first stage."""
        name = stage if isinstance(stage, str) else stage.name
        names = [s.name for s in self.stages]
        if name not in names:
            return None
        found = self.stages[names.index(name)]
        if found.starts_from:
            return self.stage(found.starts_from)
        at = names.index(name)
        return self.stages[at - 1] if at else None


class Decision(_Strict):
    """What the researcher decided, in their words (``said``), and what it locks: stage
    fields by path in ``locks`` (``production.duration_ps``, ``nvt.restraints``, or
    ``*.temperature_k`` / ``temperature_k`` for every stage), or engine keys on a target in
    ``keys`` (a tool's parameter, the backend's booking, ``*`` for every parameter file).
    A constraint is a scalar (equal), a list (one of; a list field's value as a whole) or
    ``{min, max}`` (within)."""

    said: str
    locks: Locks = Field(default_factory=dict)
    target: str = "*"
    keys: dict[str, Any] = Field(default_factory=dict)
    preparations: list[Proposal] = Field(default_factory=list, description=
        "set by the harness: prepared forms held by this decision")


class Proposal(_Strict):
    """What the model proposes on the researcher's behalf, with where it comes from. A
    choice derived from a recorded call (``derived_choice``) names that call's ``event``;
    its ``source`` is the basis the call was given and ``references`` what it rests on."""

    what: str
    derived: bool | None = None  # the harness recomputes this proposal from the current mandate
    # what the proposal would fix, as a decision would lock it: stage fields by path, or
    # keys on a target
    locks: Locks = Field(default_factory=dict)
    target: str = "*"
    keys: dict[str, Any] = Field(default_factory=dict)
    source: str = ""
    event: str = Field(default="", description="set by the harness: the recorded call a "
                       "derived choice comes from, one per molecule a call prepared")
    references: list[Reference] = Field(default_factory=list)
    comments: list[str] = Field(default_factory=list)


Decision.model_rebuild()


def derived_choice(event: ProvenanceEvent, form: PreparedForm) -> Proposal:
    """The state a recorded call prepared a molecule in, as an approval reads it: its
    hydrogens and net charge, who chose it and in which words, and the basis the call was
    given. The mandate associates this record with a locking decision or a proposal."""
    keys = {"net_charge": form.net_charge, **({"ph": form.ph} if form.ph is not None else {})}
    charge = "0" if form.net_charge == 0 else f"{form.net_charge:+d}"
    what = f"{form.molecule}: {form.hydrogens} hydrogens at net charge {charge}" + (
        f' (reported from the researcher: "{form.said}")' if form.by == "researcher" else "")
    return Proposal(
        what=what, target=event.tool, keys=keys, source=form.basis.says if form.basis else "",
        event=event.event_id, references=list(form.basis.references) if form.basis else [])


class Decisions(_Strict):
    yours: list[Decision] = Field(default_factory=list)
    proposed: list[Proposal] = Field(default_factory=list)


#: what a proposal sets that the researcher reads first: a charge, a protonation, a force field
_READ_FIRST = re.compile(r"charge|proton|force[ _-]?field", re.IGNORECASE)


def choices(decisions: Decisions) -> list[str]:
    """The proposed decisions as an approval lists them: their count, then one line each
    with its source, those whose words or the fields they set name a charge, a protonation
    or a force field first. Empty when none was proposed."""
    def first(p: Proposal) -> bool:
        return bool(_READ_FIRST.search(" ".join([p.what, *p.locks, *p.keys])))

    held = [line for d in decisions.yours if d.preparations
            for line in [f'Prepared forms held by your decision: "{d.said}"',
                         *(line for p in d.preparations for line in proposal_lines(p))]]
    ordered = sorted(decisions.proposed, key=lambda p: not first(p))
    if not ordered:
        return held
    n = len(ordered)
    return [*held, f"{n} choice{'' if n == 1 else 's'} made for you:"] + [
        line for p in ordered for line in proposal_lines(p)]



#: how a reference of each kind is shown: checked to exist in the study, or as stated
_AS = {"event": "resolved", "file": "resolved", "knowledge": "loaded version",
       "source": "as cited",
       "researcher": "the researcher's words, as the model reports them"}


def proposal_lines(p: Proposal, indent: str = "  ") -> list[str]:
    """One proposal as an approval shows it: its words and its source; a choice derived from
    a recorded call with its basis, or the words "no basis stated", and each reference it
    rests on, as resolved in the study or as cited."""
    if not p.event:
        return [f"{indent}{p.what}" + (f"  ({p.source})" if p.source else ""),
                *(f"{indent}  rests on {r.kind} {r.ref} ({_AS[r.kind]}): {r.claim}"
                  for r in p.references)]
    return [f"{indent}{p.what}",
            f"{indent}  basis: {p.source}" if p.source else f"{indent}  no basis stated",
            *(f"{indent}  rests on {r.kind} {r.ref} ({_AS[r.kind]}): {r.claim}"
              for r in p.references),
            *(f"{indent}  model comment: {comment}" for comment in p.comments)]


class Deliverable(_Strict):
    """A number the report will contain: in physical terms, an observable (``property``)
    of a ``target`` subsystem — against a ``reference`` subsystem for a relation between
    two —, its atoms filtered alike on every side, superposed on ``align_to`` from
    ``reference_frame``, summarised over the run of stage ``over`` by ``statistics``; or the
    measuring ``tool`` and the ``params`` that define it."""

    name: str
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

    def observable(self, mandate: Mandate | None = None) -> Observable:
        """The Observable the deliverable names, its reference state read against
        ``mandate``'s stages (StateRef.parse); ValueError when that state is none of them."""
        return Observable(
            property=self.property, target=self.target, reference=self.reference,
            atoms=self.atoms, align_to=self.align_to, over=self.over,
            statistics=list(self.statistics), pairs=self.pairs, window=self.window,
            reference_state=StateRef.parse(self.reference_frame, mandate, self.over))


class Cost(_Strict):
    estimate_core_h: float = 0.0
    ceiling_core_h: float = 0.0
    #: stages the estimate leaves out: not priced yet (each one's reason is in the render)
    unpriced: list[str] = Field(default_factory=list)


def estimate_words(cost: Cost) -> str:
    """The estimate as every approval says it, with the stages it leaves out; "" for a
    mandate nothing prices at all."""
    left = ", ".join(cost.unpriced)
    if cost.estimate_core_h:
        return (f"estimated {cost.estimate_core_h:g} core-h"
                + (f" without {left}, which nothing prices yet" if left else ""))
    return f"not estimated: {left} not priced yet" if left else ""


class Spend(NamedTuple):
    """What a study's jobs hold against its ceiling: ``used``, what its ended jobs were
    billed (an ended job's booking while its billing is not known), and ``in_flight``, the
    bookings of the jobs that have not ended."""

    used: float = 0.0
    in_flight: float = 0.0

    @property
    def total(self) -> float:
        return round(self.used + self.in_flight, 3)


def cost_words(cost: Cost, spent: Spend) -> str:
    """The cost as every approval says it: the estimate, the ceiling the approval allows at
    most, then what the study's jobs used and hold in flight."""
    return (f"{estimate_words(cost) or 'not priced'}; at most {cost.ceiling_core_h:g} "
            f"core-h; {spent.used:g} core-h used, {spent.in_flight:g} in flight")


class Recovery(_Strict):
    reruns: int = 1
    model_fixes: int = 2
    deadline_h: float | None = None


class Mandate(_Strict):
    model_config = ConfigDict(populate_by_name=True)

    schema_version: int = Field(default=SCHEMA, alias="schema")
    question: str
    system: System = Field(default_factory=System)
    method: Method = Field(default_factory=Method)
    decisions: Decisions = Field(default_factory=Decisions)
    deliverables: list[Deliverable] = Field(default_factory=list)
    cost: Cost = Field(default_factory=Cost)
    recovery: Recovery = Field(default_factory=Recovery)
    status: Literal["ready", "needs_input"] = "needs_input"
    questions: list[str] = Field(default_factory=list, max_length=MAX_QUESTIONS)
    revision: int = 1
    #: why this revision was written, when it revises an earlier one
    reason: str = ""
    digest: str = ""

    @field_validator("schema_version")
    @classmethod
    def _supported(cls, value: int) -> int:
        if value < 2:  # the oldest schema read: 2
            raise PydanticCustomError(
                "MANDATE_SCHEMA_UNSUPPORTED",
                "a schema {schema} mandate is not read: a new study writes its own",
                {"schema": value})
        return value

    @model_validator(mode="after")
    def _restrained_atoms(self) -> Mandate:
        """A schema 3 restraint named by its target alone holds its heavy atoms, written out;
        a schema 2 file's word keeps what its topology's switches held."""
        if self.schema_version >= 3:
            for stage in self.method.stages:
                stage.restraints = [r if r.atoms else r.model_copy(
                    update={"atoms": DEFAULT_RESTRAINED}) for r in stage.restraints]
        return self

    @model_validator(mode="after")
    def _parameter_sets(self) -> Mandate:
        """Each stage runs on a parameter set the researcher can read in the mandate: an
        earlier parameter fit's, or a topology among the system's files."""
        fits: list[str] = []  # the parameter fits before the stage
        topologies = {f.path for f in self.system.files if f.kind == "topology"}
        for stage in self.method.stages:
            named = stage.parameters_from
            if named and named not in topologies and named not in fits:
                raise ValueError(
                    f"stage {stage.name} runs on parameters from {named!r}, which is neither "
                    f"an earlier force_matching stage ({', '.join(fits) or 'none'}) nor a system "
                    f"file of kind topology ({', '.join(sorted(topologies)) or 'none'})")
            if stage.kind == "force_matching":
                fits.append(stage.name)
        return self

    def pins(self) -> list[Pin]:
        """Every auxiliary or supplied content pin; system roots are held separately."""
        return [*self.system.pins(), *(file.pin for stage in self.method.stages
                                     for file in _supplied(stage) if file.pin is not None)]

    def body(self) -> dict:
        """The file's fields without the digest, in the order the file has them. What a
        field leaves unset is left out, so the file says only what was stated, and a
        mandate written before a field existed holds the digest it was approved with."""
        body = self.model_dump(mode="json", by_alias=True, exclude={"digest"})
        for stage, dumped in zip(self.method.stages, body["method"]["stages"], strict=True):
            dumped["kind"] = stage._kind_as_written or dumped["kind"]
        if self.schema_version >= 3:
            return _pruned(body)
        for key in ("manifest", "selections", "resolved"):
            body["system"].pop(key, None)
        # a schema 2 file is hashed as it was written: restraints as words, a region's
        # subsystems
        for stage in body["method"]["stages"]:
            stage["restraints"] = [r["target"] for r in stage["restraints"]]
            if stage.get("qm_region"):
                region = stage["qm_region"]
                stage["qm_region"] = {"subsystems": region.pop("components"), **region}
        return _pruned(body)


#: fields a mandate keeps even when empty: the file's own shape
_KEPT = {"questions", "files", "stages", "deliverables", "yours", "proposed", "restraints",
         "reason", "protocol", "description"}


def _pruned(value, key: str = ""):
    """``value`` without the None and empty fields nobody stated; what a decision locks is
    stated, empty or not."""
    if key in ("locks", "keys"):
        return value
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = _pruned(v, k)
            if v is None or (v in ({}, [], "") and k not in _KEPT):
                continue
            out[k] = v
        return out
    if isinstance(value, list):
        return [_pruned(v) for v in value]
    return value


def lock_path(path: str) -> tuple[str, str]:
    """(stage name or ``*``, field path) of a lock's path: ``production.duration_ps``,
    ``*.temperature_k``, ``temperature_k``, ``nvt.qm_region.charge``."""
    head, _, rest = path.partition(".")
    if head in LOCKABLE:
        return "*", path
    return head, rest


def field_value(stage: Stage | dict, field: str):
    """A stage's value at a field path, as JSON: ``qm_region.charge``, ``restraints``."""
    value: Any = stage.model_dump(mode="json") if isinstance(stage, Stage) else stage
    for part in field.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def holds(value, constraint) -> bool:
    """Whether a stage's value meets a lock: a range on a number, the same items for a list
    field, every stated item for a mapping, one of a list for a scalar, else equal."""
    if isinstance(constraint, dict) and constraint and set(constraint) <= {"min", "max"}:
        if not isinstance(value, int | float) or isinstance(value, bool):
            return False
        lo, hi = constraint.get("min"), constraint.get("max")
        return (lo is None or value >= lo) and (hi is None or value <= hi)
    if isinstance(constraint, dict):
        return isinstance(value, dict) and all(holds(value.get(k), c)
                                               for k, c in constraint.items())
    if isinstance(value, list):
        return isinstance(constraint, list) and sorted(map(_item, value)) == sorted(
            _item(c, value) for c in constraint)
    if isinstance(constraint, list):
        return any(holds(value, c) for c in constraint)
    if isinstance(value, int | float) and isinstance(constraint, int | float):
        return abs(value - constraint) <= 1e-9 * max(1.0, abs(constraint))
    return value == constraint


def _item(item, among: list | None = None) -> str:
    """A list item as a lock compares it: a restraint by its target, and by its atoms when
    the lock states them (``[protein]`` holds a stage restraining protein's heavy atoms)."""
    if isinstance(item, dict) and "target" in item:
        return json.dumps({k: v for k, v in item.items() if v is not None}, sort_keys=True)
    if among is not None and any(isinstance(v, dict) and "target" in v for v in among):
        found = next((v for v in among if isinstance(v, dict) and v.get("target") == item),
                     None)
        return _item(found) if found is not None else str(item)
    return str(item)


def locks_on(mandate: Mandate, stage: str | None) -> list[tuple[str, Any, str]]:
    """(field, constraint, said) of every lock on ``stage``: its own and every stage's
    (``*``); for a stage the method does not name, every stage's only."""
    named = mandate.method.stage(stage) is not None
    out = []
    for decision in mandate.decisions.yours:
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            if on == "*" or (named and on == stage):
                out.append((field, constraint, decision.said))
    return out


def charge_lock(decisions: list, stage: str):
    """The QM region charge the researcher's decisions lock for ``stage``: a lock on its
    ``qm_region.charge`` or every stage's (``*.qm_region.charge``, ``qm_region.charge``), or
    on its ``qm_region`` with a charge among the fields it states; None when none does."""
    for decision in decisions:
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            if on not in ("*", stage):
                continue
            if field == "qm_region.charge":
                return constraint
            if field == "qm_region" and isinstance(constraint, dict) and "charge" in constraint:
                return constraint["charge"]
    return None


def lock_findings(mandate: Mandate) -> list[str]:
    """What keeps the decisions' locks from binding the method as written: a stage the
    method does not name, a field a stage does not have, a stage whose value breaks a lock
    on it."""
    stages = {s.name: s for s in mandate.method.stages}
    out = []
    for decision in mandate.decisions.yours:
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            root = field.split(".")[0]
            if on != "*" and on not in stages:
                out.append(f"\"{decision.said}\" locks {path}: no stage {on!r} in the "
                           f"method (stages: {', '.join(stages) or 'none'})")
                continue
            if root not in LOCKABLE:
                out.append(f"\"{decision.said}\" locks {path}: a stage has no field "
                           f"{root!r} (fields: {', '.join(LOCKABLE)})")
                continue
            for stage in ([stages[on]] if on != "*" else stages.values()):
                value = field_value(stage, field)
                if on == "*" and value is None:
                    continue  # every stage's lock binds the stages that have the field
                if not holds(value, constraint):
                    out.append(f"\"{decision.said}\" locks {path} to {_constraint(constraint)}"
                               f", and stage {stage.name} has {value}: make them agree")
    return out


def _file(ws, path: str) -> Path:
    return ws.resolve(path)


def file_hash(ws, path: str) -> str | None:
    """A system file's sha256 now; None when it is gone."""
    try:
        return sha256_cached(_file(ws, path))
    except OSError:
        return None


def compute_digest(ws, mandate: Mandate) -> str:
    """sha256 over the file without its digest and the current contents of every system
    file and every pinned file, by their own hashes, in the order the file lists them."""
    h = hashlib.sha256(json.dumps(mandate.body(), sort_keys=True).encode())
    for f in mandate.system.files:
        h.update(f"\n{f.path}\0{file_hash(ws, f.path) or 'missing'}".encode())
    for pin in mandate.pins():
        h.update(f"\n{pin.path}\0{file_hash(ws, pin.path) or 'missing'}".encode())
    return h.hexdigest()


def pinned_changes(ws, mandate: Mandate) -> list[str]:
    """Each pinned file whose bytes are not the ones the mandate binds, or that is gone."""
    return [pin.path for pin in mandate.pins() if file_hash(ws, pin.path) != pin.sha256]


def pinned_manifest(ws, mandate: Mandate) -> Manifest | None:
    """The manifest the mandate pins, read only when its bytes and its payload are the
    ones pinned; None otherwise, or when it pins none."""
    pin = mandate.system.manifest
    if pin is None or file_hash(ws, pin.path) != pin.sha256:
        return None
    found = read_manifest(_file(ws, pin.path))
    return found if found is not None and found.digest == pin.digest else None


def pinned_selection(ws, mandate: Mandate, reference: str) -> ResolvedSelection | None:
    """The atoms a reference the mandate makes resolved to, read only when the file's
    bytes are the ones pinned; None otherwise, or when it pins none for it."""
    pin = mandate.system.resolved.get(reference)
    if pin is None or file_hash(ws, pin.path) != pin.sha256:
        return None
    try:
        return ResolvedSelection.model_validate_json(_file(ws, pin.path).read_text())
    except (OSError, ValueError):
        return None


def pin_file(ws, name: str, content: bytes) -> Pin:
    """``content`` kept under the study's ``system/`` as ``name``, written once: a file
    there of the same name is never overwritten, and one whose bytes differ is kept apart."""
    sha = hashlib.sha256(content).hexdigest()
    where = ws.root / PINNED_DIR
    where.mkdir(exist_ok=True)
    path = where / name
    if path.is_file() and sha256_cached(path) != sha:
        path = where / f"{sha[:16]}-{name}"
    if not path.is_file():
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(content)
        tmp.replace(path)
    return Pin(path=ws.relpath(path), sha256=sha)


def pin_manifest(ws, manifest: Manifest) -> Pin:
    """The manifest, kept as ``system/<digest>.system.json`` and pinned by both its bytes
    and its payload digest."""
    pin = pin_file(ws, f"{manifest.digest}.system.json",
                   manifest.model_dump_json(indent=1).encode())
    return pin.model_copy(update={"digest": manifest.digest})


def pin_selection(ws, selection: ResolvedSelection) -> Pin:
    """A resolved selection, kept as ``system/<sha256>.selection.json``, its identity the
    SHA-256 of its canonical bytes."""
    pin = pin_file(ws, f"{selection.digest}.selection.json", selection.canonical())
    return pin.model_copy(update={"atoms": len(selection.atoms()),
                                  "charge": selection.charge})


def read_mandate(ws) -> Mandate | None:
    """The mandate on disk; None when the study has none or it does not parse."""
    if ws is None:
        return None
    path = ws.root / MANDATE_FILE
    if not path.is_file():
        return None
    try:
        return Mandate.model_validate(yaml.load(path.read_text(), Loader=YAML_LOADER) or {})
    except (OSError, ValueError, yaml.YAMLError):
        return None


def schema_refusal(ws) -> Precondition | None:
    """The study's mandate file, when its schema is older than 3, as the refusal that says
    so: schema 1 is not read, schema 2 is read as history and never written over, revised
    or booked under. None for schema 3, or no file. The file's own ``schema`` key decides,
    so a file :func:`read_mandate` cannot validate is still named for what it is."""
    path = ws.root / MANDATE_FILE if ws is not None else None
    try:
        schema = (yaml.load(path.read_text(), Loader=YAML_LOADER) or {}).get("schema")
    except (AttributeError, OSError, yaml.YAMLError):
        return None
    if not isinstance(schema, int) or schema >= SCHEMA:
        return None
    return Precondition(
        id="MANDATE_SCHEMA_UNSUPPORTED" if schema < 2 else "MANDATE_SCHEMA_FROZEN",
        message=f"{MANDATE_FILE} is a schema {schema} mandate, "
        + ("which is not read" if schema < 2 else
           "read as history: never written over, revised or booked under"),
        suggestion="study_create a new study, which writes its own mandate")


def write_mandate(ws, mandate: Mandate) -> Mandate:
    """Hash the system files, compute the digest, write `mandate.yaml`, and keep a copy of
    the revision under the study's state directory."""
    files = [f.model_copy(update={"sha256": file_hash(ws, f.path) or ""})
             for f in mandate.system.files]
    mandate = mandate.model_copy(update={
        "system": mandate.system.model_copy(update={"files": files})})
    mandate = mandate.model_copy(update={"digest": compute_digest(ws, mandate)})
    text = yaml.safe_dump({**mandate.body(), "digest": mandate.digest}, sort_keys=False,
                          allow_unicode=True)
    (ws.root / MANDATE_FILE).write_text(text)
    archive = ws.state_dir / ARCHIVE_DIR
    archive.mkdir(exist_ok=True)
    (archive / f"r{mandate.revision}-{mandate.digest[:12]}.yaml").write_text(text)
    return mandate


class MandateApproval(BaseModel):
    event_id: str
    digest: str
    approver: str
    via: str = ""
    timestamp: datetime | None = None


def approvals(ws) -> list[MandateApproval]:
    """Every approval of a mandate this study's ledger records, oldest first."""
    if ws is None:
        return []
    return [MandateApproval(event_id=ev.event_id, digest=str(ev.params.get("digest", "")),
                            approver=str(ev.params.get("approver", "")),
                            via=str(ev.params.get("via", "")), timestamp=ev.timestamp)
            for ev in ws.ledger.events()
            if ev.tool == APPROVE_EVENT and ev.ok and ev.kind == "call"]


def approved_digests(ws) -> set[str]:
    return {a.digest for a in approvals(ws)}


def holding(ws) -> Mandate | None:
    """The mandate on disk when an approval of exactly it holds: it is ready, its digest is
    the one computed now from the file and the system files, and that digest was approved."""
    mandate = read_mandate(ws)
    if mandate is None or mandate.status != "ready" or not mandate.digest:
        return None
    if compute_digest(ws, mandate) != mandate.digest:
        return None
    return mandate if mandate.digest in approved_digests(ws) else None


def why_not_holding(ws) -> str:
    """Why no mandate holds, in one sentence; "" when one does."""
    if (old := schema_refusal(ws)) is not None:
        return old.message
    mandate = read_mandate(ws)
    if mandate is None:
        if ws is not None and (ws.root / MANDATE_FILE).is_file():
            return f"{MANDATE_FILE} does not parse: write it again with mandate_write"
        return "this study has no mandate: mandate_write, then the researcher approves it"
    if mandate.status != "ready":
        return "the mandate waits on the researcher's answers to its questions"
    # an approved mandate changes by a revision; a draft is simply written again
    rewrite = ("mandate_write with revise=true and the reason, which the researcher "
               "approves" if mandate.digest in approved_digests(ws) else "mandate_write")
    changed = [f.path for f in mandate.system.files if file_hash(ws, f.path) != f.sha256]
    if changed:
        return (f"the system file(s) {', '.join(changed)} changed since the mandate was "
                f"written: write it again over the system as it is ({rewrite})")
    moved = pinned_changes(ws, mandate)
    if moved:
        return (f"the pinned file(s) {', '.join(moved)} are gone or changed since the mandate "
                f"was written: write it again ({rewrite})")
    if compute_digest(ws, mandate) != mandate.digest:
        return f"{MANDATE_FILE} was edited by hand: write it with {rewrite}"
    if mandate.digest not in approved_digests(ws):
        return (f"mandate revision {mandate.revision} ({mandate.digest[:12]}) is not "
                "approved yet: the researcher approves it")
    return ""


def record_approval(ws, mandate: Mandate, *, approver: str, via: str, origin: str = "",
                    myrmidon_version: str = "") -> str:
    """The researcher's yes, in the ledger: the mandate file and every system file, hashed,
    under the digest they read. Returns the event id."""
    inputs = [ArtifactRef.from_path(ws.root / MANDATE_FILE, MANDATE_ROLE, ws.root)]
    for f in mandate.system.files:
        path = _file(ws, f.path)
        inputs.append(ArtifactRef(path=f.path, role=f.kind, sha256=f.sha256,
                                  size_bytes=path.stat().st_size if path.is_file() else 0))
    for pin in mandate.pins():
        path = _file(ws, pin.path)
        role = next((file.role for stage in mandate.method.stages
                     for file in _supplied(stage) if file.pin == pin),
                    "manifest" if pin.digest else "selection")
        inputs.append(ArtifactRef(path=pin.path, role=role,
                                  sha256=pin.sha256,
                                  size_bytes=path.stat().st_size if path.is_file() else 0))
    event = ProvenanceEvent(
        tool=APPROVE_EVENT,
        params={"digest": mandate.digest, "approver": approver, "via": via,
                "origin": origin, "revision": mandate.revision,
                "ceiling_core_h": mandate.cost.ceiling_core_h},
        inputs=inputs, myrmidon_version=myrmidon_version, kind="call", ok=True,
        timestamp=datetime.now(UTC), mandate=mandate.digest)
    return ws.ledger.append(event)


def _constraint(value: Any) -> str:
    if isinstance(value, dict) and set(value) <= {"min", "max"}:
        lo, hi = value.get("min"), value.get("max")
        return (f"between {lo} and {hi}" if lo is not None and hi is not None
                else f"at least {lo}" if lo is not None else f"at most {hi}")
    if value == []:
        return "none"
    if isinstance(value, list):
        return "one of " + ", ".join(str(v) for v in value)
    return str(value)


def _keys(keys: dict[str, Any]) -> str:
    return ", ".join(f"{k} {_constraint(v)}" for k, v in keys.items())


def _on(target: str) -> str:
    return "" if target in ("", "*") else f" ({target})"


def deliverable_findings(ws, tool: str, params: dict) -> list[Finding]:
    """What a call may measure otherwise than a deliverable of the holding mandate states:
    the deliverables of this tool whose first parameter the call shares and whose other
    parameters it sets otherwise — said only when the call matches none of them wholly,
    since a call can measure one deliverable exactly and another one never."""
    mandate = read_mandate(ws) if ws is not None else None
    if mandate is None:
        return []
    return [*_measured_otherwise(ws, mandate, tool, params),
            *_measured_on(ws, mandate, tool, params)]


def _matches(d: Deliverable, tool: str, params: dict) -> bool:
    """Whether a call measures ``d``: its tool, with every parameter that defines it."""
    return (d.tool.split()[0:1] == [tool] and bool(d.params)
            and all(params.get(k) == v for k, v in d.params.items()))


def _measured_on(ws, mandate: Mandate, tool: str, params: dict) -> list[Finding]:
    """A deliverable over a stage the method names, measured on a run's output that no run
    of that stage wrote: an ad-hoc run, or another stage's, does not stand in for it."""
    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.core.lineage import lineage

    mine = [d for d in mandate.deliverables
            if d.over and mandate.method.stage(d.over) is not None and _matches(d, tool, params)]
    if not mine or holding(ws) is None:
        return []
    lin = lineage(ws)
    runs = [(ref.path, lin.stages_behind(ref.sha256))
            for ref in consumed_inputs(params, ws.root, ws.origin)
            if any(ev.event_id in lin.submissions for ev in lin.writers.get(ref.sha256, ()))]
    out = []
    for d in mine:
        for path, stages in runs:
            if d.over in stages:
                continue
            made = (f"the run of stage {', '.join(sorted(stages))}" if stages
                    else "a run of no stage the mandate names")
            out.append(Finding(
                id="DELIVERABLE_STAGE_MISMATCH",
                message=f"if this call measures {d.name!r}, it measures it on {path}, which "
                f"{made} wrote, not stage {d.over}",
                suggestion=f"stage_prepare stage={d.over} writes its run input; run it with "
                f"stage_run stage={d.over} and measure its output"))
    return out


def _measured_otherwise(ws, mandate: Mandate, tool: str, params: dict) -> list[Finding]:
    mine = [d for d in mandate.deliverables if d.params and d.tool.split()[0:1] == [tool]]
    if not mine:
        return []
    same = [d for d in mine if params.get(next(iter(d.params))) == next(iter(d.params.values()))]
    if not same or any(all(params.get(k) == v for k, v in d.params.items()) for d in same):
        return []
    if holding(ws) is None:  # what an unapproved mandate states binds nothing yet
        return []
    out: list[Finding] = []
    for d in same:
        differ = [f"{k} {params.get(k)!r}, not {v!r}" for k, v in d.params.items()
                  if params.get(k) != v]
        out.append(Finding(
            id="DELIVERABLE_MEASURED_OTHERWISE",
            message=f"if this call measures {d.name!r}, it measures it otherwise than the "
            "approved mandate states: " + "; ".join(differ),
            suggestion="measure it as the mandate states, or revise the mandate with the "
            "reason; a different measurement needs nothing"))
    return out


def _supplied(stage: Stage) -> list[SuppliedFile]:
    """The files the researcher supplied for a stage: its seed's."""
    return list(stage.seed.files) if stage.seed else []


def stage_words(stage: Stage) -> str:
    """A stage in physical words: ``dynamics NPT, 300 K, 1 bar, 1000 ps, restrained:
    protein, ligand``."""
    bits = [f"{stage.kind}" + (f" {stage.ensemble}" if stage.ensemble else "")
            + (f" ({stage.regime})" if stage.regime != "mm" else "")
            + (" seeded from " + ", ".join(f"{f.destination} ({f.role})"
                                           for f in stage.seed.files) if stage.seed else "")]
    temp = stage.temperature_k
    if isinstance(temp, Ramp):
        begins = stage.starts_from or "the stage before it"
        bits.append(f"from where {begins} ends to {temp.to_k:g} K")
    elif temp is not None:
        bits.append(f"{temp:g} K")
    if stage.pressure_bar is not None:
        bits.append(f"{stage.pressure_bar:g} bar")
    if stage.duration_ps is not None:
        bits.append(f"{stage.duration_ps:g} ps")
    if stage.steps is not None:
        bits.append(f"{stage.steps} steps")
    if stage.sampling_ps is not None:
        bits.append(f"a frame every {stage.sampling_ps:g} ps")
    bits.append("restrained: " + ", ".join(restraint_words(r) for r in stage.restraints)
                if stage.restraints else "unrestrained")
    if stage.qm_region is not None:
        q = stage.qm_region
        names = [c if isinstance(c, str) else selection_words(c) for c in q.components]
        bits.append(f"QM: {', '.join(names)}, charge {q.charge}"
                    + (f", multiplicity {q.multiplicity}" if q.multiplicity is not None else "")
                    + (f", padding {q.padding_nm:g} nm" if q.padding_nm is not None else ""))
    if stage.scan is not None:
        bits.append(f"scanning {stage.scan.parameter} over "
                    + ", ".join(str(v) for v in stage.scan.values))
    if stage.converge is not None:
        bits.append(f"converged on {stage.converge.observable} to "
                    f"{stage.converge.tolerance:g}")
    return ", ".join(bits)


def selection_words(d: SelectionDefinition) -> str:
    """``residues 50-60 of protein, within 0.5 nm of ligand``."""
    bits = [(f"residues {', '.join(d.residues)}"
             + (" (deposit numbering)" if d.numbering == "deposit" else "") + " of "
             if d.residues else "") + d.of]
    if d.within is not None:
        w = d.within
        bits.append(f"{'residues' if w.include == 'residues' else 'atoms'} within "
                    f"{w.distance_nm:g} nm of {w.of} on {w.coordinates}"
                    + (f" frame {w.frame}" if w.frame is not None else "")
                    + ("" if w.periodic else ", not periodic"))
    if d.atoms:
        bits.append(f"{d.atoms} atoms")
    return ", ".join(bits)


def restraint_words(r: Restraint) -> str:
    """``protein (heavy atoms)``; a schema 2 word as it was written."""
    if not r.atoms:
        return r.target
    return f"{r.target} ({r.atoms} atoms" + (
        f", {r.k_kj_mol_nm2:g} kJ/mol/nm²)" if r.k_kj_mol_nm2 else ")")


def deliverable_words(d: Deliverable, sampled: str = "") -> str:
    """A deliverable in physical words: ``rmsd of ligand (heavy atoms), superposed on
    protein (backbone) from the stage's first frame, over production: mean, max``, and
    what its stage writes for it (``sampled``: ``101 trajectory frames, one every 2 ps``)."""
    if d.pairs:
        pairs = [f"{label}: " + " to ".join(str(a) if isinstance(a, int) else a.words()
                                           for a in pair) for label, pair in d.pairs.items()]
        bits = [f"{d.property} of " + "; ".join(pairs)]
    elif not d.target:  # a property of the run as a whole
        bits = [d.property]
    else:
        atoms = d.atoms or "heavy"
        what = f"{d.property} of {d.target}" + (f" to {d.reference}" if d.reference else "")
        bits = [f"{what} ({atoms} atoms)" if atoms != "all" else what]
    start = d.reference_frame or "stage_start"
    if d.align_to is not None:
        bits.append(f"superposed on {d.align_to.subsystem} ({d.align_to.atoms} atoms)")
    if d.align_to is not None or start != "stage_start":
        bits.append("from " + ("the stage's first frame" if start == "stage_start"
                               else start))
    said = "; ".join(x for x in (", ".join(d.statistics), sampled) if x)
    return ", ".join(bits) + (f", over {d.over}" if d.over else "") + (
        f": {said}" if said else "")


def render(mandate: Mandate, spent: Spend | None = None,
           compiled: dict[str, list[str]] | None = None,
           priced: dict[str, str] | None = None,
           measured: dict[str, str] | None = None, detail: bool = False,
           core_h: dict[str, float | None] | None = None,
           sampled: dict[str, str] | None = None, decided: list | None = None) -> str:
    """The mandate as the researcher reads it: the question, the system, the stages in
    physical words with their prices (``core_h``), the decisions in the researcher's words and
    those the study's ledger records (``decided``, each a ``StudyDecision``), the
    deliverables with what their stages write for them (``sampled``), the cost against the
    ceiling with what the study's jobs used and hold in flight (``spent``), and the revision
    and short digest the approval binds to. ``detail`` adds what the model and an auditor
    read: the system's files, what the engines are told per stage (``compiled``), each
    stage's price basis (``priced``), the locks each decision sets, the call that measures
    each deliverable (``measured``), the recovery terms and the full digest, as the caller
    compiled them."""
    pad = " " * 14
    priced = priced or {}
    lines = [f"QUESTION      {mandate.question}", ""]
    lines.append(f"SYSTEM        {mandate.system.description or '(no description)'}")
    if detail and mandate.system.files:
        lines.append(pad + "files: " + "  ".join(
            f"{f.source or f.path} [{f.kind}]" for f in mandate.system.files))
    for name, sub in mandate.system.subsystems.items():
        lines.append(f"{pad}{name}: {sub.kind}, " + (", ".join(sub.names()) or "unnamed")
                     + (f", charge {sub.charge:g}" if sub.charge is not None else ""))
    for name, pin in mandate.system.resolved.items():
        defined = mandate.system.selections.get(name)
        lines.append(f"{pad}{name}: {pin.atoms} atoms"
                     + (f", charge {pin.charge:g}" if pin.charge is not None else "")
                     + (f" ({selection_words(defined)})" if defined else ""))
    if detail and mandate.system.manifest:
        lines.append(f"{pad}manifest: {mandate.system.manifest.path}")
    ham = mandate.system.hamiltonian
    if ham.mm or ham.qm or ham.coupling:
        lines.append(pad + "energy: " + "; ".join(x for x in (
            f"MM {ham.mm}" if ham.mm else "",
            f"QM {ham.qm.describe()}" if ham.qm else "",
            f"coupled by {ham.coupling.scheme}" if ham.coupling else "") if x))
    lines.extend(pad + line for line in ham.evidence)
    lines.append("")
    method = mandate.method.protocol or "(no published protocol named)"
    lines.append(f"METHOD        {method}")
    for stage in mandate.method.stages:
        price = ("" if detail or (core_h or {}).get(stage.name) is None
                 else f"  [{core_h[stage.name]:g} core-h]")
        lines.append(f"{pad}{stage.name}: {stage_words(stage)}{price}")
        for line in (compiled or {}).get(stage.name, []) if detail else []:
            lines.append(f"{pad}    → {line}")
    lines.append("")
    yours = mandate.decisions.yours
    proposed = mandate.decisions.proposed
    lines.append("DECISIONS     yours" + ("" if yours else "      (none recorded)"))
    for d in yours:
        locked = _keys({**d.locks, **d.keys})
        lines.append(f"{pad}  \"{d.said}\""
                     + (f"  →  {locked or 'nothing locked'}" + (_on(d.target) if d.keys
                                                                 else "") if detail else ""))
    if detail:
        for d in yours:
            if d.preparations:
                lines.append(f'{pad}  prepared under "{d.said}"')
                lines += [pad + line for p in d.preparations for line in proposal_lines(p)]
        lines.append(pad + "proposed" + ("" if proposed else "   (none)"))
        for p in proposed:
            source = f"  ({p.source})" if p.source and not p.event else ""
            said = "".join(x for x in (f"  →  would lock {_keys(p.locks)}" if p.locks else "",
                                       f"  →  {_keys(p.keys)}" if p.keys else ""))
            lines.append(f"{pad}  {p.what}{said}{_on(p.target)}{source}")
            lines += [pad + line for line in proposal_lines(p)[1:]]
    else:
        lines += [pad + line for line in choices(mandate.decisions)] or [
            pad + "no choices made for you"]
    if decided:
        lines.append(pad + "recorded in the study")
    for d in decided or []:
        who = f'you: "{d.said}"' if d.by == "researcher" else d.by
        lines.append(f"{pad}  {d.category}, {d.subject}: {d.choice} ({who})")
    lines.append("")
    lines.append("DELIVERABLES  " + ("" if mandate.deliverables else "(none named)"))
    for d in mandate.deliverables:
        if d.property:
            lines.append(f"{pad}{d.name}: "
                         + deliverable_words(d, (sampled or {}).get(d.name, "")))
        else:
            how = ", ".join(x for x in (f"by {d.tool}" if d.tool and detail else "",
                                        f"over {d.over}" if d.over else "") if x)
            lines.append(f"{pad}{d.name}" + (f" ({how})" if how else ""))
        if detail and d.params:
            lines.append(f"{pad}  measured as "
                         + ", ".join(f"{k} {json.dumps(v)}" for k, v in d.params.items()))
        if (detail or d.pairs) and (measured or {}).get(d.name):
            lines.append(f"{pad}    → {measured[d.name]}")
    lines.append("")
    lines.append(f"COST          {cost_words(mandate.cost, spent or Spend())}.")
    for name, basis in priced.items():
        if detail or name in mandate.cost.unpriced:
            lines.append(f"{pad}{name}: {basis}")
    if detail:
        r = mandate.recovery
        deadline = f"stop and ask after {r.deadline_h:g} h or at the ceiling" \
            if r.deadline_h else "stop and ask at the ceiling"
        lines += ["", f"RECOVERY      {r.reruns} identical rerun(s) of a failed job; up to "
                  f"{r.model_fixes} change(s) by the model outside your decisions; {deadline}."]
    if mandate.status == "needs_input":
        lines += ["", "QUESTIONS     " + (mandate.questions[0] if mandate.questions else "")]
        lines += [pad + q for q in mandate.questions[1:]]
    lines += ["", f"revision {mandate.revision} · digest "
              + (mandate.digest if detail else mandate.digest[:12])
              + (f" · {mandate.reason}" if mandate.reason else "")]
    return "\n".join(lines)


def view(ws, mandate: Mandate | None, spent: Spend | None = None,
         compiled: dict[str, list[str]] | None = None,
         priced: dict[str, str] | None = None,
         measured: dict[str, str] | None = None, detail: bool = False,
         core_h: dict[str, float | None] | None = None,
         sampled: dict[str, str] | None = None) -> dict:
    """What an approval surface shows and checks: the rendering (the researcher's, or with
    ``detail`` the model's and an auditor's), the numbers, the digest, and what keeps it
    from being approved now ("" when nothing does)."""
    blocked = ""
    spent = spent or Spend()
    if mandate is None:
        why = why_not_holding(ws)
        return {"kind": "mandate", "study": str(ws.root), "text": why, "digest": "",
                "blocked": why}
    if (old := schema_refusal(ws)) is not None:
        blocked = old.message
    elif mandate.status != "ready":
        blocked = "it waits on the researcher's answers: " + " ".join(mandate.questions)
    elif compute_digest(ws, mandate) != mandate.digest:
        blocked = why_not_holding(ws)
    return {
        "kind": "mandate",
        "study": str(ws.root),
        "question": mandate.question,
        "text": render(mandate, spent, compiled, priced, measured, detail=detail,
                       core_h=core_h, sampled=sampled,
                       decided=[d for _, d in study_decisions(ws.ledger.events(),
                                                              forms=False)]),
        "digest": mandate.digest,
        "revision": mandate.revision,
        "status": mandate.status,
        "questions": mandate.questions,
        "estimate_core_h": mandate.cost.estimate_core_h,
        "estimate": estimate_words(mandate.cost),
        "ceiling_core_h": mandate.cost.ceiling_core_h,
        "spent_core_h": spent.total,
        "used_core_h": spent.used,
        "in_flight_core_h": spent.in_flight,
        "cost": cost_words(mandate.cost, spent),
        "choices": choices(mandate.decisions),
        "approved": mandate.digest in approved_digests(ws),
        "blocked": blocked,
    }


def solvent_findings(mandate: Mandate, manifest: Manifest | None) -> list[Finding]:
    """A system with replacement solvent starts with a classical stage."""
    replacement = manifest.solvent_replacement if manifest else None
    stages = mandate.method.stages
    if replacement and not replacement.equilibrated and stages and stages[0].regime != "mm":
        return [Precondition(
            id="SYSTEM_SOLVENT_NOT_EQUILIBRATED",
            message="the replacement solvent has not been equilibrated",
            suggestion="start this system with classical equilibration before coupled stages")]
    return []
