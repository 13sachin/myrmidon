"""The simulation protocol: what is simulated and how, in physical terms only.

One document per study, ``protocol.yaml``: the system (its files, the manifest every
reference resolves against, its named selections and the atoms each resolved to), the
Hamiltonian, the stages as a graph each stage of which starts from an earlier one, the
named observables the study measures, the comparisons it draws between arms run from
matched starts, stated before they run, and, for a guided active-site study, the design
that says which declared measurement answers its question, and, for a guided force-field
calibration, the endpoint, bounds and reference split it is held to. Every stage compiles into
engine input files (execution/stage.py); every observable resolves to atoms and files
(analysis/resolve.py).

The protocol holds no approval: what a researcher bounds an unattended run by is the
mandate's (core/mandate.py), which this module never reads. A study written before the
protocol had a file of its own states it inside its ``mandate.yaml`` (schema 2 or 3), and
:func:`read_protocol` reads it from there.

Nothing here knows an engine: a file's kind is the contracts' (core/contracts.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    model_validator,
)

from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.contracts import canonical
from myrmidon.core.fitting import FitStage, SplitRole
from myrmidon.core.manifest import (
    Manifest,
    NamedAtom,
    ResolvedSelection,
    SelectionDefinition,
    read_manifest,
    selection_key,
)
from myrmidon.core.observable import AtomEndpoint, Observable, StateRef
from myrmidon.core.workspace import MANDATE_FILE, PROTOCOL_FILE
from myrmidon.text import YAML_LOADER

#: where a protocol's pinned manifest and resolved selections are kept, never overwritten
PINNED_DIR = "system"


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
    molecules: list[str] = Field(default_factory=list)  # moleculetype names
    resnames: list[str] = Field(default_factory=list)
    chains: list[str] = Field(default_factory=list)
    # residue numbers as the built structure numbers them; a range is "first-last"
    resid: list[int | str] = Field(default_factory=list)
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
        def _val(v: Any) -> str:
            return ", ".join(f"{el}={x}" for el, x in v.items()) if isinstance(v, dict) else str(v)

        stated = self.model_dump(exclude={"method", "cutoff_ry"}, exclude_none=True)
        return " ".join([*filter(None, [self.method]), *(
            f"{k.removeprefix('pseudopotential_')} {_val(v)}" for k, v in stated.items() if v)]) + (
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
    #: Evidence read by the tool when it writes the protocol, shown beside the energy.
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
    """A file bound by its contents: its path in the study and the SHA-256 of its bytes; a
    manifest's also by its payload digest (core/manifest.py)."""

    path: str
    sha256: str
    digest: str = ""
    #: what a selection's file holds, as the researcher reads it beside its name
    atoms: int | None = None
    charge: float | None = None



class SystemSpec(_Strict):
    """The system simulated: the files that are it, and its parts as the manifest names them."""

    description: str = ""
    files: list[SystemFile] = Field(default_factory=list)
    #: a schema 2 mandate's parts; a later study names the manifest's
    subsystems: dict[str, Subsystem] = Field(default_factory=dict)
    #: the manifest every reference is resolved against
    manifest: Pin | None = None
    #: scientific subsets, as intent: name -> definition over components, groups, selections
    selections: dict[str, SelectionDefinition] = Field(default_factory=dict)
    #: every reference the protocol makes -> the file of the atoms it resolved to
    resolved: dict[str, Pin] = Field(default_factory=dict)

    def pins(self) -> list[Pin]:
        """Every file the protocol binds by its contents besides its system files."""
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

    components: list[str | SelectionDefinition] = Field(
        min_length=1, validation_alias=AliasChoices("components", "subsystems"))
    #: unset, the sum of its atoms' topology charges, which protocol_write reads and records
    #: as a default; a sum that is no integer is the researcher's to state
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
    """One value of ``parameter`` per point. Only ``frames`` is run (a stage over snapshots);
    protocol_write refuses any other parameter, which is one stage per value."""

    parameter: str
    values: list[Any] = Field(min_length=1)


class Converge(_Strict):
    observable: str
    tolerance: float
    reference: Any = None


RestraintAtoms = Literal["all", "heavy", "backbone"]
#: the atoms a restraint named by its target alone holds, written out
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

    @model_validator(mode="before")
    @classmethod
    def _target_alone(cls, data: Any) -> Any:
        """A restraint written as its target's name alone (``- protein``)."""
        return {"target": data} if isinstance(data, str) else data


def restraint_key(restraints: list, default: str = DEFAULT_RESTRAINED) -> str:
    """One stage's restraints as one key, whatever their order or spelling: what the
    system's facts are read for (``ligand:heavy + protein:heavy``); a restraint that names its
    target alone holds ``default`` (a schema 2 mandate's, "": what the topology's switches
    hold)."""
    items = [r if isinstance(r, Restraint) else Restraint.model_validate(
        r if isinstance(r, dict) else {"target": r}) for r in restraints]
    return " + ".join(sorted(
        f"{r.target}:{r.atoms or default}"
        + (f":{r.k_kj_mol_nm2:g}" if r.k_kj_mol_nm2 else "") for r in items))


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


#: a QM program's input as a seed supplies it: ``qm_input``, which the QM engine declares
#: the kind it reads as (core/contracts.py::declare_alias), or that engine's own kind
QM_DECKS = ("qm_input", "cpmd_input")
#: the engine files a seed may supply, by their file kind: a deck a stage's file is compiled
#: on (mdp, a QM input), or a compiled run input (tpr) that takes the mdp's place
SEED_ROLES = ("mdp", *QM_DECKS, "tpr")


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
        if (any(roles.count(role) > 1 for role in SEED_ROLES)
                or sum(role in QM_DECKS for role in roles) > 1):
            raise ValueError("a seed holds at most one deck of each engine")
        if "mdp" in roles and "tpr" in roles:
            raise ValueError("a seed's tpr is compiled from an mdp: supply one or the other")
        names = [file.destination for file in self.files]
        if len(set(names)) != len(names) or any(
                other.startswith(name + "/") for name in names for other in names):
            raise ValueError("seed destinations collide with a file or its parent")
        return self

    def deck(self, role: str) -> SuppliedFile | None:
        """The deck of a kind, supplied under it or under a role read as it."""
        return next((file for file in self.files if canonical(file.role) == canonical(role)),
                    None)

    @staticmethod
    def key(file: SuppliedFile) -> str:
        """A supplied file's role among a stage's prepared files and run inputs: its deck
        kind, or ``companion:<destination>``."""
        return (canonical(file.role) if file.role != "companion"
                else f"companion:{file.destination}")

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
    parallel_group: str | None = Field(default=None, min_length=1, exclude_if=_unset)
    ensemble: Ensemble | None = None
    #: simulated annealing: the factor the ionic velocities are scaled by every step of a
    #: dynamics stage, which then holds no ensemble; the temperature, where one is stated,
    #: is the one its velocities start at
    annealing_factor: float | None = Field(default=None, gt=0, lt=1, exclude_if=_unset)
    temperature_k: float | Ramp | None = None
    pressure_bar: float | None = None
    duration_ps: float | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, ge=0)
    restraints: list[Restraint] = Field(default_factory=list)  # what is held in place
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
            said.append("a task states its engine operation in a seed's deck (mdp or a "
                        "QM input)")
        if self.seed and self.seed.compiled:
            if self.starts_from or self.parameters_from:
                said.append("a compiled seed carries its own initialization and parameters")
            if self.qm_region is not None:
                said.append("a compiled seed's QM region is its own CPMD input's")
            coupled = any(self.seed.deck(role) is not None for role in QM_DECKS)
            if coupled != (self.regime != "mm"):
                said.append("a compiled seed is coupled exactly when it carries a CPMD input "
                            f"beside its tpr; this one is {self.regime}")
            stated = [k for k in COMPILED_TERMS if getattr(self, k) is not None]
            if stated or self.restraints:
                said.append("a compiled seed states its operation in its own files: "
                            f"{', '.join(stated or ['restraints'])} cannot be held to it")
        if self.annealing_factor is not None and (self.kind != "molecular_dynamics"
                                                  or self.ensemble is not None):
            said.append("annealing_factor scales the velocities of a molecular_dynamics "
                        "stage, which then holds no ensemble")
        if self.kind == "molecular_dynamics":
            if self.ensemble is None and self.annealing_factor is None:
                said.append("molecular_dynamics runs in an ensemble (NVE, NVT or NPT) or "
                            "anneals: annealing_factor")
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

    @property
    def holds_temperature(self) -> bool:
        """Whether the stage's dynamics hold one stated temperature: a thermostatted run at a
        constant target, not a ramp towards one."""
        return (self.kind == "molecular_dynamics" and self.ensemble in ("NVT", "NPT")
                and isinstance(self.temperature_k, int | float)
                and not isinstance(self.temperature_k, bool))


#: the stage terms a compiled seed's own files state, which no harness reading holds them to
COMPILED_TERMS = ("ensemble", "annealing_factor", "temperature_k", "pressure_bar",
                  "duration_ps", "steps", "sampling_ps", "scan", "converge", "fit_mode")


#: the stage fields a researcher's lock may hold
LOCKABLE = ("kind", "regime", "ensemble", "annealing_factor", "temperature_k", "pressure_bar",
            "duration_ps", "steps", "restraints", "sampling_ps", "qm_region", "scan", "converge",
            "fit_mode")



def stage_graph_problems(stages: list[Stage]) -> list[str]:
    """What keeps stages from being one graph: a name used twice, a stage starting from no
    earlier one, a first stage ramping from a temperature nothing before it ends at."""
    names = [s.name for s in stages]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        return [f"stage name(s) {', '.join(twice)} used twice: name each stage once and run "
                "it as often as needed"]
    out = []
    for i, stage in enumerate(stages):
        if stage.starts_from and stage.starts_from not in [*names[:i], stage.name]:
            out.append(f"stage {stage.name} starts from {stage.starts_from!r}, which is no "
                       "earlier stage")
        ramp = stage.temperature_k
        if isinstance(ramp, Ramp) and ramp.start_k is None and i == 0:
            out.append(f"stage {stage.name} ramps from where the stage before it ended, and "
                       "no stage comes before it: state the ramp's start_k")
    return out


def parameter_set_problems(stages: list[Stage], files: list[SystemFile]) -> list[str]:
    """Each stage that runs on a parameter set the protocol does not hold: neither an earlier
    force_matching stage nor a system file of kind topology."""
    fits: list[str] = []  # the parameter fits before the stage
    topologies = {f.path for f in files if f.kind == "topology"}
    out = []
    for stage in stages:
        named = stage.parameters_from
        if named and named not in topologies and named not in fits:
            out.append(
                f"stage {stage.name} runs on parameters from {named!r}, which is neither an "
                f"earlier force_matching stage ({', '.join(fits) or 'none'}) nor a system file "
                f"of kind topology ({', '.join(sorted(topologies)) or 'none'})")
        if stage.kind == "force_matching":
            fits.append(stage.name)
    return out


class ReactionRoleSpec(_Strict):
    """The atoms that react, by their role: the donor and the acceptor of a hydride or a
    proton, or the nucleophile (``donor``) and the electrophile (``acceptor``) of an attack.
    ``proton`` names the hydrogen transferred where the donor carries several; unset, the
    hydrogens the donor may give are read from its covalent bonds."""

    kind: Literal["hydride_transfer", "proton_transfer", "nucleophilic_attack"]
    donor: AtomEndpoint
    acceptor: AtomEndpoint
    proton: AtomEndpoint | None = None

    @model_validator(mode="after")
    def _transfers(self) -> ReactionRoleSpec:
        if self.kind == "nucleophilic_attack" and self.proton is not None:
            raise ValueError("a nucleophilic attack transfers no proton to name")
        return self


class MatchedStartSpec(_Strict):
    """One starting configuration every arm of a comparison is run from: the stage each arm
    samples from it and how independent it is of the other starts."""

    id: str = Field(min_length=1)
    independence: Literal["independent_conformer", "velocity_seed", "shared_start"]
    #: arm -> the stage that samples it from this start
    stages: dict[str, str]
    #: the allowed follow-up this start is taken under, which a start added once the
    #: comparison's runs had begun states; "" for a start of the design as first run
    followup: str = ""


class FollowupSpec(_Strict):
    """One follow-up a comparison may take once its first runs are read: its name and
    the result that calls for it."""

    id: str = Field(min_length=1)
    trigger: str = Field(min_length=1)


class ComparisonSpec(_Strict):
    """A comparison between arms of one study, stated before it is run: the hypothesis and
    the explanation that competes with it, the observable each arm is measured by, the
    reacting atoms, the arms, the matched starts each arm is run from, the contrast taken
    between two arms (``<arm>_minus_<arm>``; unset, the first arm minus the second), the
    sign expected of it, the smallest effect that matters and the follow-ups it may take."""

    hypothesis: str = Field(min_length=1)
    competing_explanation: str = Field(min_length=1)
    #: the measurement each arm is read by: over an arm's stage of a start, a deliverable
    #: or recorded measurement named ``<observable>`` or ``<observable>_<arm>_<start>``
    observable: str = Field(min_length=1)
    roles: ReactionRoleSpec | None = None
    arms: list[str] = Field(min_length=2)
    contrast: str = ""
    matched_starts: list[MatchedStartSpec] = Field(min_length=1)
    #: the sign expected of the contrast, stated before any arm runs
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)
    allowed_followups: list[FollowupSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _design(self) -> ComparisonSpec:
        said = []
        if len(set(self.arms)) != len(self.arms):
            said.append("each arm is named once")
        self.contrast = self.contrast or f"{self.arms[0]}_minus_{self.arms[1]}"
        if self.contrast_arms() is None:
            said.append(f"contrast {self.contrast!r} is <arm>_minus_<arm> over two of "
                        f"{', '.join(self.arms)}")
        ids = [start.id for start in self.matched_starts]
        if len(set(ids)) != len(ids):
            said.append("each matched start is named once")
        followups = {f.id for f in self.allowed_followups}
        for start in self.matched_starts:
            if set(start.stages) != set(self.arms):
                said.append(f"matched start {start.id} names a stage for each arm "
                            f"({', '.join(self.arms)}), not for "
                            f"{', '.join(start.stages) or 'none'}")
            elif len(set(start.stages.values())) != len(start.stages):
                said.append(f"matched start {start.id} runs two arms on one stage")
            if start.followup and start.followup not in followups:
                said.append(f"matched start {start.id} is of follow-up {start.followup!r}, "
                            "which the comparison does not allow")
        if said:
            raise ValueError("comparison: " + "; ".join(said))
        return self

    def contrast_arms(self) -> tuple[str, str] | None:
        """The two arms the contrast is taken between, the first minus the second; None
        where it names no two of the comparison's arms."""
        return next(((a, b) for a in self.arms for b in self.arms
                     if a != b and self.contrast == f"{a}_minus_{b}"), None)


class PrimaryBinding(_Strict):
    """Where a design's primary observable is measured: a deliverable the protocol
    declares, the stage whose run it is measured over, the quantity of it that is read and
    that quantity's unit. ``quantity`` unset is the one quantity the deliverable states; a
    measurement a script records states its quantity here."""

    stage: str = Field(min_length=1)
    deliverable: str = Field(min_length=1)
    quantity: str = ""
    unit: str = ""


class SingleStateDesign(_Strict):
    """One chemical state characterized by itself: its label, the production stages that
    sample it, the primary deliverables measured over each, and the reacting atoms where
    the question names a reaction. It draws no comparison."""

    kind: Literal["single_state"]
    state: str = Field(min_length=1)
    production: list[str] = Field(min_length=1)
    primary: list[PrimaryBinding] = Field(min_length=1)
    roles: ReactionRoleSpec | None = None


class ComparisonDesign(_Strict):
    """A signed effect between two arms of a comparison the protocol states: two chemical
    states both sampled with the coupled Hamiltonian (``chemical_state_comparison``), or
    one state sampled with the coupled and with the classical Hamiltonian
    (``classical_baseline_comparison``). Each matched start binds each arm to the
    deliverable its primary observable is measured by; the sign expected of the contrast
    and the smallest effect that matters are stated before any arm runs."""

    kind: Literal["chemical_state_comparison", "classical_baseline_comparison"]
    #: the protocol comparison whose arms, matched starts and contrast this design measures
    comparison: str = Field(min_length=1)
    #: matched start -> arm -> where that arm's primary observable is measured
    bindings: dict[str, dict[str, PrimaryBinding]]
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)


#: the evidence design a guided active-site study selects, by its ``kind``
ActiveSiteDesign = Annotated[SingleStateDesign | ComparisonDesign, Field(discriminator="kind")]


class ForceEndpoint(_Strict):
    """The primary force endpoint a calibration is judged by, fixed before any candidate is
    fitted: the QM atoms it is taken over (the fitted molecules' heavy atoms, or every QM
    atom), the error measured (RMS(F_QM/MM - F_MM), or that over RMS(F_QM/MM)) in kJ mol^-1
    nm^-1, its frames weighted alike, and the fractional reduction against the parent force
    field a candidate must reach on the selection groups."""

    atoms: Literal["target_heavy", "all_qm"]
    metric: Literal["force_rmse", "relative_force_rmse"]
    unit: Literal["kJ/mol/nm"] = "kJ/mol/nm"
    weighting: Literal["uniform"] = "uniform"
    required_improvement: float = Field(gt=0, lt=1)


class NonRegressionBound(_Strict):
    """How far a protocol observable, measured in paired classical molecular dynamics of the
    parent and the candidate topology, may move before the candidate is a regression: by
    ``max_change`` in ``unit``, as a loss (a decrease), a gain or either."""

    observable: str = Field(min_length=1)
    max_change: float = Field(ge=0)
    direction: Literal["loss", "gain", "either"] = "either"
    unit: str = ""


class SplitGroup(_Strict):
    """One group of reference configurations and the role it plays: fitted (``training``),
    the candidates compared on (``selection``) or held sealed until one candidate is frozen
    (``final``). Groups sampled from one parent conformer name it alike, and stay in one
    role."""

    role: SplitRole
    conformer: str = ""


class GroupedSplit(_Strict):
    """The reference groups by name, each source of a dataset naming its group; blocks of
    one trajectory in two roles are at least ``block_separation_frames`` apart, which a
    split of one trajectory states."""

    groups: dict[str, SplitGroup] = Field(min_length=1)
    block_separation_frames: int = Field(default=0, ge=0)


class ForceMatchingDesign(_Strict):
    """The design a guided force-field calibration is held to, stated before any candidate
    is fitted: the fitted molecules (topology moleculetypes), their net charge in the parent
    topology and the spin multiplicity of the reference calculation, the chemistry the
    candidate claims to describe (one bonding and coordination topology), the primary force
    endpoint, the parameter stages a candidate may fit, in order, the protocol observables
    paired classical molecular dynamics must keep within bounds, and the grouped split of
    the references; without a split, a dataset holds out the trailing frames of each
    source."""

    targets: list[str] = Field(min_length=1)
    net_charge: int
    multiplicity: int = Field(default=1, ge=1)
    applicability: str = Field(min_length=1)
    endpoint: ForceEndpoint
    stages: list[FitStage] = Field(min_length=1)
    non_regression: list[NonRegressionBound] = Field(default_factory=list)
    split: GroupedSplit | None = None

    @model_validator(mode="after")
    def _once(self) -> ForceMatchingDesign:
        named = [b.observable for b in self.non_regression]
        if len(set(self.stages)) != len(self.stages) or len(set(named)) != len(named):
            raise ValueError("force_matching: each fit stage and each non-regression "
                             "observable is named once")
        return self


class PoseCandidate(_Strict):
    """One supplied ligand pose: the stages that prepare it (``prepare``, in order), the
    density-guided stage that refines it into the map (``refine``) and the unrestrained
    continuations from it with the density forces off that release it (``release``), each
    an independent start."""

    prepare: list[str] = Field(default_factory=list, exclude_if=_unset)
    refine: str = Field(min_length=1)
    release: list[str] = Field(min_length=1)

    def upstream(self, stage: str) -> list[str]:
        """The stages of this candidate a stage of it continues from, in order."""
        chain = [*self.prepare, self.refine]
        return chain if stage in self.release else chain[:chain.index(stage)] \
            if stage in chain else []


#: what each stage of a candidate stands at, from its latest run's state (``collected``,
#: ``failed``, ``live`` for one submitted and not yet collected, None for none): ``waiting``
#: and ``running`` are not terminal, ``missing`` is a stage a failure before it left unrun
STAGE_TERMINAL = {"collected": "completed", "failed": "failed", "live": "running"}


def posix_path(path: Any) -> Any:
    """A workspace path spelled one way (``./maps/half_2.mrc`` as ``maps/half_2.mrc``)."""
    return str(PurePosixPath(path)) if isinstance(path, str) and path else path


class CryoEMPoseDesign(_Strict):
    """The candidate placements of one ligand against a cryo-EM map, stated before any
    candidate is refined: the ligand and the pocket atoms (selections, where a protocol
    names them), each candidate's stages, and the maps: two independent half-maps, every
    candidate refined against the work map and the reserved one opened only once every
    candidate has a terminal status, or the full map alone, whose scores are in-sample. How
    the candidates are judged is the evaluation block its workflow freezes at approval."""

    ligand: str = Field(default="", exclude_if=_unset)
    pocket: str = Field(default="", exclude_if=_unset)
    candidates: dict[str, PoseCandidate] = Field(min_length=2)
    maps: Literal["half_maps", "full_map"]
    work_map: Annotated[str, BeforeValidator(posix_path)] = Field(min_length=1)
    reserved_map: Annotated[str, BeforeValidator(posix_path)] = ""

    @model_validator(mode="after")
    def _maps(self) -> CryoEMPoseDesign:
        said = []
        if (self.maps == "half_maps") != bool(self.reserved_map):
            said.append("half_maps name a reserved_map; a full_map names none")
        elif self.reserved_map == self.work_map:
            said.append("the reserved half-map is another file than the work map")
        stages = self.stages()
        if len(set(stages)) != len(stages):
            said.append("each candidate's stages are its own, each named once")
        if said:
            raise ValueError("cryoem_pose: " + "; ".join(said))
        return self

    def stages(self) -> list[str]:
        """Every candidate's preparation, refinement and release stages, in the order
        stated."""
        return [name for c in self.candidates.values()
                for name in (*c.prepare, c.refine, *c.release)]

    def candidate_of(self, stage: str) -> PoseCandidate | None:
        return next((c for c in self.candidates.values()
                     if stage in (*c.prepare, c.refine, *c.release)), None)

    def terminal(self, states: dict[str, str | None]) -> dict[str, dict]:
        """Each candidate's status and each of its stages' (``STAGE_TERMINAL``), from the
        state of each stage's latest run: a stage with no run is ``missing`` where a stage
        it continues from failed, else ``waiting``. A candidate is ``running`` while a
        stage of it runs or waits, else ``completed`` where every stage completed and
        ``failed`` where one failed; a failure is kept, never dropped."""
        out = {}
        for name, candidate in self.candidates.items():
            held = {}
            for stage in (*candidate.prepare, candidate.refine, *candidate.release):
                state = states.get(stage)
                broken = any(states.get(up) == "failed" for up in candidate.upstream(stage))
                held[stage] = STAGE_TERMINAL.get(state or "", "missing" if broken else
                                                 "waiting")
            status = ("running" if {"running", "waiting"} & set(held.values()) else
                      "completed" if set(held.values()) == {"completed"} else "failed")
            out[name] = {"status": status, "stages": held}
        return out


class CriterionScope(_Strict):
    """What a criterion governs, as its set declares it: the claims whose evidence is of a
    kind it names (``within_state``, ``contrast``), and the stages each of whose named fields
    or properties holds one of the values listed for it."""

    claims: list[str] = Field(default_factory=list, exclude_if=_unset)
    stages: dict[str, list[Any]] = Field(default_factory=dict, exclude_if=_unset)

    def words(self) -> str:
        """What it governs, in words."""
        return "; ".join(filter(None, [
            "claims of " + ", ".join(self.claims) + " evidence" if self.claims else "",
            "stages where " + " and ".join(f"{name} is {' or '.join(map(str, values))}"
                                           for name, values in self.stages.items())
            if self.stages else ""]))

    def holds(self, stage: Stage | None = None, claim: str = "") -> bool:
        """Whether it governs a claim of evidence kind ``claim``, or one over ``stage``."""
        return claim in self.claims or (stage is not None and bool(self.stages) and all(
            getattr(stage, name, None) in values for name, values in self.stages.items()))


class Criterion(_Strict):
    """One criterion of what counts as evidence for a claim: its value (None: left for the
    researcher to decide), what it governs, what it means, and whether the study changed it
    from its set."""

    value: Any = None
    governs: CriterionScope
    means: str = ""
    origin: Literal["set", "researcher"] = Field(default="set",
                                                 exclude_if=lambda v: v == "set")


class CriteriaSet(_Strict):
    """The named, versioned criteria set a study is judged against, as its spec resolves it:
    the set's criteria with the study's own values in place, and the digest of them."""

    name: str = Field(min_length=1)
    version: int = Field(ge=1)
    title: str = ""
    criteria: dict[str, Criterion] = Field(default_factory=dict)
    digest: str = ""

    def computed_digest(self) -> str:
        """The SHA-256 of the set's name, version and every criterion as resolved."""
        body = self.model_dump(mode="json", exclude={"digest", "title"})
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def governing(self, stage: Stage | None = None, claim: str = "") -> dict[str, Criterion]:
        """The criteria that govern a claim of evidence kind ``claim`` over ``stage``."""
        return {name: c for name, c in self.criteria.items() if c.governs.holds(stage, claim)}


class SimulationSpec(_Strict):
    """What is simulated and how: the system, its Hamiltonian, the stage graph and the
    observables measured over it, named."""

    #: the published sequence the stages follow, as ``<id>@v<N>``
    protocol: str = ""
    #: the researcher's question the study answers, verbatim; not part of what is simulated
    question: str = ""
    system: SystemSpec = Field(default_factory=SystemSpec)
    hamiltonian: Hamiltonian = Field(default_factory=Hamiltonian)
    stages: list[Stage] = Field(default_factory=list)
    observables: dict[str, Observable] = Field(default_factory=dict)
    #: the comparisons between arms the study states before it runs them, by name
    comparisons: dict[str, ComparisonSpec] = Field(default_factory=dict, exclude_if=_unset)
    #: the design a guided active-site study answers its question by; unset for a protocol
    #: a researcher composes freely, and for every protocol written before it was stated
    active_site: ActiveSiteDesign | None = Field(default=None, exclude_if=_unset)
    #: the design a guided force-field calibration is held to; unset otherwise
    force_matching: ForceMatchingDesign | None = Field(default=None, exclude_if=_unset)
    #: the design a screen of ligand poses against a cryo-EM map is held to; unset otherwise
    cryoem_pose: CryoEMPoseDesign | None = Field(default=None, exclude_if=_unset)
    #: the criteria set the study's claims are judged against, resolved from its spec at
    #: approval; unset for a study that names none
    criteria: CriteriaSet | None = Field(default=None, exclude_if=_unset)
    #: what a restraint named by its target alone holds: "" for a schema 2 mandate's stages,
    #: which keep what the topology's switches held
    _restrained: str = PrivateAttr(default=DEFAULT_RESTRAINED)

    @model_validator(mode="after")
    def _graph(self, info: ValidationInfo) -> SimulationSpec:
        names = {s.name for s in self.stages}
        said = [*stage_graph_problems(self.stages),
                *parameter_set_problems(self.stages, self.system.files),
                *(f"comparison {cid}: matched start {start.id} runs arm {arm} on "
                  f"{stage!r}, which is no stage"
                  for cid, comp in self.comparisons.items() for start in comp.matched_starts
                  for arm, stage in start.stages.items() if stage not in names),
                *self._pose_problems(names)]
        if said:
            raise ValueError(said[0])
        if (info.context or {}).get("schema", 4) < 3:
            self._restrained = ""
        for stage in self.stages if self._restrained else []:
            stage.restraints = [r if r.atoms else r.model_copy(
                update={"atoms": self._restrained}) for r in stage.restraints]
        return self

    def _pose_problems(self, names: set[str]) -> list[str]:
        """What a pose screen's candidates ask of the stage graph: each stage there, each
        release continuing from its candidate's refinement and holding no atom in place."""
        design = self.cryoem_pose
        if design is None:
            return []
        said = [f"cryoem_pose: {stage!r} is no stage" for stage in design.stages()
                if stage not in names]
        for name, candidate in design.candidates.items() if not said else ():
            for release in candidate.release:
                came = self.starts_from(release)
                if came is None or came.name != candidate.refine:
                    said.append(f"cryoem_pose: candidate {name}'s release {release} starts "
                                f"from its refinement {candidate.refine}")
                if self.stage(release).restraints:
                    said.append(f"cryoem_pose: candidate {name}'s release {release} holds "
                                "atoms in place; a release restrains nothing")
        return said

    @property
    def default_restrained(self) -> str:
        """The atoms a restraint that names its target alone holds (``restraint_key``)."""
        return self._restrained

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

    def checks_annealing(self, stage: Stage | str) -> Stage | None:
        """The annealing an NVE stage checks: the stage it starts from, where that one
        anneals; None for any other stage."""
        name = stage if isinstance(stage, str) else stage.name
        found, begins = self.stage(name), self.starts_from(name)
        if (found is None or found.ensemble != "NVE" or begins is None
                or begins.annealing_factor is None):
            return None
        return begins

    def pins(self) -> list[Pin]:
        """Every auxiliary or supplied content pin; system roots are held separately."""
        return [*self.system.pins(), *(file.pin for stage in self.stages
                                     for file in _supplied(stage) if file.pin is not None)]

    def stage_references(self) -> list[str | SelectionDefinition]:
        """Every reference to atoms the stages make, in order: their restraint targets, QM
        components and QM boundary atoms."""
        out: list[str | SelectionDefinition] = [r.target for s in self.stages
                                                for r in s.restraints]
        out += [c for s in self.stages if s.qm_region for c in s.qm_region.components]
        out += [endpoint.selection() for s in self.stages if s.qm_region
                for pair in s.qm_region.boundaries for endpoint in (pair.core, pair.cap)]
        return out

    def parallel_groups(self) -> dict[str, list[str]]:
        """Explicit sibling groups in declaration order, as fixed by approval."""
        groups = {}
        for stage in self.stages:
            if stage.parallel_group:
                groups.setdefault(stage.parallel_group, []).append(stage.name)
        return groups

    def guided_design(self) -> dict | None:
        """The guided design as an approval keeps it: the active-site design as stated and
        the comparison it references, the force-matching design and the pose screen, each
        without what it leaves unset; None for a protocol that states none."""
        if self.active_site is None and self.force_matching is None and self.cryoem_pose is None:
            return None
        compared = self.comparisons.get(getattr(self.active_site, "comparison", ""))
        return pruned({"design": self.active_site.model_dump(mode="json")
                       if self.active_site else None,
                       "force_matching": self.force_matching.model_dump(mode="json")
                       if self.force_matching else None,
                       "comparison": compared.model_dump(mode="json") if compared else None,
                       "cryoem_pose": self.cryoem_pose.model_dump(mode="json")
                       if self.cryoem_pose else None})

    def simulation_digest(self) -> str:
        """The SHA-256 of what is simulated: the system's files, the Hamiltonian, the stages,
        the selections the stages name and the atoms they resolved to, and the observables
        over a stage that states no ``sampling_ps``, whose frames are written as often as
        what they read asks (execution/stage.py::unstated_sampling). An observable over a
        stage that states its sampling, or a selection only an observable names, leaves it
        unchanged: what is measured there is not what is run."""
        stated = {selection_key(ref) for ref in self.stage_references()}
        unsampled = {s.name for s in self.stages if s.sampling_ps is None}
        body = {"sampled_for": sorted({(o.over, o.property) for o in self.observables.values()
                                       if o.over in unsampled}),
                "selections": {k: v.model_dump(mode="json")
                               for k, v in self.system.selections.items() if k in stated},
                "files": [f.model_dump(mode="json") for f in self.system.files],
                "subsystems": {k: v.model_dump(mode="json")
                               for k, v in self.system.subsystems.items()},
                "resolved": {k: pin.sha256 for k, pin in self.system.resolved.items()
                             if k in stated},
                "hamiltonian": self.hamiltonian.model_dump(mode="json"),
                "stages": [stage.model_dump(mode="json") for stage in self.stages]}
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def comparison_facts(spec: SimulationSpec) -> list[dict]:
    """What each comparison of the protocol plans, as stated before any arm runs:
    ``starts``, its matched starts by how independent each is; ``planned``, per start and
    arm the stage and the length it is set to sample (``length`` in ``unit``, ps or steps;
    None where the stage states neither); ``shorter_over_longer``, per start the shortest
    planned length over the longest, None where the arms' lengths are not in one unit;
    ``competing_explanation``; and ``expected_sign`` and ``meaningful_effect``, each as
    declared, None where the comparison declares none."""
    facts = []
    for name, c in spec.comparisons.items():
        starts: dict[str, list[str]] = {}
        planned, ratios = [], {}
        for start in c.matched_starts:
            starts.setdefault(start.independence, []).append(start.id)
            rows = []
            for arm in c.arms:
                stage = spec.stage(start.stages[arm])
                length, unit = ((stage.duration_ps, "ps") if stage.duration_ps is not None
                                else (stage.steps, "steps") if stage.steps is not None
                                else (None, None))
                rows.append({"start": start.id, "arm": arm, "stage": stage.name,
                             "length": length, "unit": unit})
            lengths = [row["length"] for row in rows]
            ratios[start.id] = (min(lengths) / max(lengths) if None not in lengths
                                and len({row["unit"] for row in rows}) == 1 and max(lengths)
                                else None)
            planned += rows
        facts.append({"comparison": name, "starts": starts, "planned": planned,
                      "shorter_over_longer": ratios, "expected_sign": c.expected_sign,
                      "meaningful_effect": c.meaningful_effect,
                      "competing_explanation": c.competing_explanation})
    return facts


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


def _canonical(item):
    """An item with every mapping's keys in order, its unset values left out and a whole
    number as an integer, so two spellings of one thing compare equal."""
    if isinstance(item, dict):
        return {k: _canonical(v) for k, v in sorted(item.items()) if v is not None}
    if isinstance(item, list):
        return [_canonical(v) for v in item]
    if isinstance(item, float) and item.is_integer():
        return int(item)
    return item


def _item(item, among: list | None = None) -> str:
    """A list item as a lock compares it: a mapping by its canonical form, a restraint by its
    target, and by its atoms when the lock states them (``[protein]`` holds a stage
    restraining protein's heavy atoms)."""
    if isinstance(item, dict):
        return json.dumps(_canonical(item), sort_keys=True)
    if among is not None and any(isinstance(v, dict) and "target" in v for v in among):
        found = next((v for v in among if isinstance(v, dict) and v.get("target") == item),
                     None)
        return _item(found) if found is not None else str(_canonical(item))
    return str(_canonical(item))


def locks_on(spec: SimulationSpec | None, rules: list, stage: str | None
             ) -> list[tuple[str, Any, str]]:
    """(field, constraint, said) of every lock on ``stage`` among ``rules`` (each a
    researcher's words and the stage fields they lock: core/mandate.py's): its own and every
    stage's (``*``); for a stage the protocol does not name, every stage's only."""
    named = spec is not None and spec.stage(stage) is not None
    out = []
    for decision in rules:
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            if on == "*" or (named and on == stage):
                out.append((field, constraint, decision.said))
    return out


def bound_locks(spec: SimulationSpec | None, rules: list, stage: str | None
                ) -> list[tuple[str, Any, str]]:
    """``locks_on`` those that bind ``stage``: on a stage the protocol names, the locks on a
    field it states (every stage's lock binds the stages that have the field; a lock naming
    a stage on a field it lacks is lock_findings'); on one it does not name, every stage's."""
    named = spec.stage(stage) if spec is not None else None
    view = named.model_dump(mode="json") if named is not None else None
    return [(field, constraint, said) for field, constraint, said in locks_on(spec, rules, stage)
            if view is None or field_value(view, field) is not None]


def charge_lock(rules: list, stage: str):
    """The QM region charge the researcher's lock ``rules`` hold for ``stage``: a lock on its
    ``qm_region.charge`` or every stage's (``*.qm_region.charge``, ``qm_region.charge``), or
    on its ``qm_region`` with a charge among the fields it states; None when none does."""
    for decision in rules:
        for path, constraint in decision.locks.items():
            on, field = lock_path(path)
            if on not in ("*", stage):
                continue
            if field == "qm_region.charge":
                return constraint
            if field == "qm_region" and isinstance(constraint, dict) and "charge" in constraint:
                return constraint["charge"]
    return None


def _file(ws, path: str) -> Path:
    return ws.resolve(path)


def file_hash(ws, path: str) -> str | None:
    """A system file's sha256 now; None when it is gone."""
    try:
        return sha256_cached(_file(ws, path))
    except OSError:
        return None


def pinned_manifest(ws, spec: SimulationSpec) -> Manifest | None:
    """The manifest the protocol pins, read only when its bytes and its payload are the
    ones pinned; None otherwise, or when it pins none."""
    pin = spec.system.manifest
    if pin is None or file_hash(ws, pin.path) != pin.sha256:
        return None
    found = read_manifest(_file(ws, pin.path))
    return found if found is not None and found.digest == pin.digest else None


def pinned_selection(ws, spec: SimulationSpec, reference: str) -> ResolvedSelection | None:
    """The atoms a reference the protocol makes resolved to, read only when the file's
    bytes are the ones pinned; None otherwise, or when it pins none for it."""
    pin = spec.system.resolved.get(reference)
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


#: the stage fields whose value is a list: a lock on one states the list, not a choice
LISTED = ("restraints", "qm_region.boundaries", "qm_region.components")


def constraint_words(value: Any, field: str = "") -> str:
    """A lock's constraint as the researcher reads it: ``between 1 and 2``, ``one of a, b``
    for a scalar field's choices, ``[a, b]`` for the list a list field (``field``) holds."""
    if isinstance(value, dict) and set(value) <= {"min", "max"}:
        lo, hi = value.get("min"), value.get("max")
        return (f"between {lo} and {hi}" if lo is not None and hi is not None
                else f"at least {lo}" if lo is not None else f"at most {hi}")
    if value == []:
        return "none"
    if isinstance(value, list):
        listed = field in LISTED or any(isinstance(v, dict) for v in value)
        words = ", ".join(json.dumps(_canonical(v)) if isinstance(v, dict) else str(v)
                          for v in value)
        return f"[{words}]" if listed else "one of " + words
    return str(value)


def _supplied(stage: Stage) -> list[SuppliedFile]:
    """The files the researcher supplied for a stage: its seed's."""
    return list(stage.seed.files) if stage.seed else []


def stage_words(stage: Stage, *, same_qm: bool = False) -> str:
    """A stage in physical words: ``dynamics NPT, 300 K, 1 bar, 1000 ps, restrained:
    protein, ligand``."""
    bits = [f"{stage.kind}" + (f" {stage.ensemble}" if stage.ensemble else "")
            + (f" annealed by {stage.annealing_factor:g} a step"
               if stage.annealing_factor is not None else "")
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
        if same_qm:
            bits.append("same QM region")
        else:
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


def observable_words(o: Observable, sampled: str = "") -> str:
    """An observable in physical words: ``rmsd of ligand (heavy atoms), superposed on
    protein (backbone) from the stage's first frame, over production: mean, max``, and
    what its stage writes for it (``sampled``: ``101 trajectory frames, one every 2 ps``);
    one a tool measures by its parameters, by that tool."""
    if not o.property:
        return (f"by {o.tool}" if o.tool else "") + (f", over {o.over}" if o.over else "")
    tuples = o.pairs or o.angles or o.dihedrals
    if tuples:
        sep = " to " if o.pairs else " - "
        items = [f"{label}: " + sep.join(str(a) if isinstance(a, int) else a.words()
                                         for a in group) for label, group in tuples.items()]
        bits = [f"{o.property} of " + "; ".join(items)]
    elif not o.target:  # a property of the run as a whole
        bits = [o.property]
    else:
        atoms = o.atoms or "heavy"
        what = f"{o.property} of {o.target}" + (f" to {o.reference}" if o.reference else "")
        bits = [f"{what} ({atoms} atoms)" if atoms != "all" else what]
    start = o.reference_state
    if o.align_to is not None:
        bits.append(f"superposed on {o.align_to.subsystem} ({o.align_to.atoms} atoms)")
    if o.align_to is not None or (start is not None and start.kind != "stage_start"):
        bits.append("from " + (start.words() if start is not None
                               else "the stage's first frame"))
    said = "; ".join(x for x in (", ".join(o.statistics), sampled) if x)
    return ", ".join(bits) + (f", over {o.over}" if o.over else "") + (
        f": {said}" if said else "")


# --- reading and writing ------------------------------------------------------------------


#: fields a protocol keeps even when empty: the file's own shape
_KEPT = {"files", "stages", "restraints", "protocol", "description", "observables"}


def pruned(value, key: str = "", kept: frozenset | set = frozenset(_KEPT)):
    """``value`` without the None and empty fields nobody stated, but those in ``kept``;
    what a lock locks is stated, empty or not."""
    if key in ("locks", "keys"):
        return value
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = pruned(v, k, kept)
            if v is None or (v in ({}, [], "") and k not in kept):
                continue
            out[k] = v
        return out
    if isinstance(value, list):
        return [pruned(v, "", kept) for v in value]
    return value


def observable_of(stated: dict, spec: SimulationSpec) -> Observable:
    """An observable as a deliverable states it — its name, the Observable's fields, and the
    ``reference_frame`` it is measured from — as the Observable it names, its reference frame
    read against the protocol's stages (StateRef.parse); ValueError when that state is none
    of them."""
    fields = {k: v for k, v in stated.items() if k not in ("name", "reference_frame")}
    return Observable.model_validate({**fields, "reference_state": StateRef.parse(
        stated.get("reference_frame"), spec, str(stated.get("over") or ""))})


def spec_of_mandate(data: dict) -> SimulationSpec:
    """The protocol a schema 2 or 3 ``mandate.yaml`` states inside it: its system, the
    Hamiltonian among its system's fields, its method's stages and its deliverables, each
    by its name. ValueError when it does not validate."""
    system = dict(data.get("system") or {})
    hamiltonian = system.pop("hamiltonian", None) or {}
    method = data.get("method") or {}
    spec = SimulationSpec.model_validate(
        {"protocol": method.get("protocol", ""), "system": system,
         "hamiltonian": hamiltonian, "stages": method.get("stages") or []},
        context={"schema": data.get("schema", 3)})
    spec.observables = {str(d.get("name", "")): observable_of(d, spec)
                        for d in data.get("deliverables") or [] if isinstance(d, dict)}
    return spec


def _loaded(path: Path) -> dict | None:
    try:
        data = yaml.load(path.read_text(), Loader=YAML_LOADER)
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def protocol_digest(ws) -> str:
    """What a stage's preparation is made under: the study's protocol's
    ``simulation_digest``, so a stage prepared before what it simulates changed is prepared
    again, and a mandate revised or written later leaves it standing; "" without a
    protocol."""
    spec = read_protocol(ws)
    return spec.simulation_digest() if spec is not None else ""


def read_protocol(ws) -> SimulationSpec | None:
    """The study's protocol: ``protocol.yaml``, or where a study written before it had a file
    of its own, what its schema 2 or 3 ``mandate.yaml`` states; None when it has neither or
    it does not parse."""
    if ws is None:
        return None
    own = ws.root / PROTOCOL_FILE
    try:
        if own.is_file():
            data = _loaded(own)
            return SimulationSpec.model_validate(data) if data is not None else None
        data = _loaded(ws.root / MANDATE_FILE)
        if data is None or not isinstance(data.get("schema"), int) or data["schema"] < 2 \
                or data["schema"] > 3:
            return None
        return spec_of_mandate(data)
    except ValueError:
        return None


def _protocol_body(spec: SimulationSpec) -> dict:
    """The protocol as its file states it: what a field leaves unset is left out."""
    body = spec.model_dump(mode="json")
    for stage, dumped in zip(spec.stages, body["stages"], strict=True):
        dumped["kind"] = stage._kind_as_written or dumped["kind"]
    return pruned(body)


def write_protocol(ws, spec: SimulationSpec) -> SimulationSpec:
    """Hash the system files and write ``protocol.yaml``."""
    files = [f.model_copy(update={"sha256": file_hash(ws, f.path) or ""})
             for f in spec.system.files]
    spec = spec.model_copy(update={"system": spec.system.model_copy(update={"files": files})})
    text = yaml.safe_dump(_protocol_body(spec), sort_keys=False, allow_unicode=True)
    tmp = ws.root / f".{PROTOCOL_FILE}.{os.getpid()}.tmp"
    tmp.write_text(text)
    tmp.replace(ws.root / PROTOCOL_FILE)
    return spec
