"""A study spec (``spec.yaml``): what one study asks and what was decided for it, as typed
values a biochemist states. It sits above the protocol: compiling it writes the protocol and
the mandate (orchestration/spec.py), and the revision the researcher approves is pinned
among the mandate's files.

Prose is allowed in the aim, a lock's words, and a comparison's hypothesis and competing
explanation; nothing reads any of them to decide what is built, run or measured
(``scientific_digest``)."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from myrmidon.errors import MyrmidonError
from myrmidon.text import YAML_LOADER

SPEC_FILE = "spec.yaml"

#: a residue as the deposit labels it: its chain, its name and number, an insertion code
#: kept (``A:ASP57``, ``A:MG130``, ``B:HIS184A``)
Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9]{1,4}:[A-Za-z0-9]{1,4}?-?\d+[A-Za-z]?$")]
#: one atom: of a residue by its label (``A:ASP189:OD1``), or of a component by its residue
#: name (``BEN:N2``)
Atom = Annotated[str, Field(pattern=r"^([A-Za-z0-9]{1,4}:[A-Za-z0-9]{1,4}?-?\d+[A-Za-z]?"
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

    pdb: str | None = Field(default=None, pattern=r"^[0-9][A-Za-z0-9]{3}$")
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

    form: str | None = Field(default=None, pattern=r"^[A-Z0-9]{2,4}$")
    #: the heavy atom that carries the proton of a neutral acid's form (``OD1`` of ``ASH``),
    #: by the atom's name in the deposit; unstated, the force field's own place
    proton_on: str | None = Field(default=None, pattern=r"^[A-Z0-9']{1,4}$")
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
    source: Source
    keep: Keep | None = None
    states: dict[Stated, State] = Field(default_factory=dict)
    model: Model | None = None
    conditions: Conditions


class Site(_Spec):
    metal: Label | None = None
    ligand: Label | None = None
    residues: list[Label] = Field(min_length=1)


class Roles(_Spec):
    """The atoms a reaction at the site moves between: its donor and acceptor, and for a
    proton or hydride transfer the atom transferred."""

    kind: Literal["hydride_transfer", "proton_transfer", "nucleophilic_attack"]
    donor: Atom
    acceptor: Atom
    proton: Atom | None = None


class Arm(_Spec):
    """One chemical state of a comparison: the states it sets over the system's."""

    states: dict[Stated, State] = Field(min_length=1)


#: an arm's name, as it names the arm's stages
ArmName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*$")]
#: the arms a classical baseline compares: the coupled Hamiltonian and the classical one
BASELINE_ARMS = ("qmmm", "mm")


class Design(_Spec):
    """What the study is designed to answer, read from the measurement ``primary`` (a name
    under ``measure``): for a ``site``, one chemical state of a site; for a ``comparison``,
    the contrast between two arms (``mode``): the coupled Hamiltonian against the classical
    one on the same system (``classical_baseline``), or two chemical states of the system
    (``chemical_state``), each sampled from ``starts`` independent starts, a further start
    left to the agent to add when the first leaves the contrast unclear
    (``allow_followup_start``). A kind a workflow package answers is validated by that
    workflow's own spec (``workflow``), not by this design."""

    kind: Literal["site", "comparison", "calibration", "ligand_placement"]
    primary: str
    state: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    site: Site | None = None
    roles: Roles | None = None
    mode: Literal["classical_baseline", "chemical_state"] | None = None
    arms: list[ArmName] | dict[ArmName, Arm] | None = None
    contrast: str = ""
    expected_sign: Literal["positive", "negative"] | None = None
    meaningful_effect: float | None = Field(default=None, gt=0)
    starts: int = Field(default=1, ge=1)
    allow_followup_start: bool = True
    hypothesis: str = ""
    competing_explanation: str = ""

    @model_validator(mode="after")
    def _of_kind(self) -> Design:
        compared = {"mode", "arms", "contrast", "expected_sign", "meaningful_effect", "starts",
                    "allow_followup_start", "hypothesis",
                    "competing_explanation"} & self.model_fields_set
        if self.kind == "site":
            if self.state is None or self.site is None:
                raise ValueError("a site design names its state and its site")
            if compared:
                raise ValueError(f"a site design compares nothing: {', '.join(sorted(compared))}")
        if self.kind != "comparison":
            return self
        if self.mode is None or self.arms is None:
            raise ValueError("a comparison states its mode and its arms")
        if not (self.hypothesis.strip() and self.competing_explanation.strip()):
            raise ValueError("a comparison states its hypothesis and the competing explanation")
        names = list(self.arms)
        if self.mode == "classical_baseline" and (
                not isinstance(self.arms, list) or sorted(names) != sorted(BASELINE_ARMS)
                or len(names) != 2):
            raise ValueError("a classical baseline's arms are qmmm and mm")
        if self.mode == "chemical_state" and (not isinstance(self.arms, dict) or len(names) < 2):
            raise ValueError("a chemical-state comparison states two or more arms, each by "
                             "its states")
        if self.mode == "chemical_state" and len({json.dumps(arm.model_dump(
                mode="json", exclude_unset=True), sort_keys=True)
                for arm in self.arms.values()}) < len(names):
            raise ValueError("two arms state the same chemical state")
        if self.contrast and self.contrast_arms() is None:
            raise ValueError(f"contrast {self.contrast!r} is no '<arm>_minus_<arm>' of two "
                             f"arms of {', '.join(names)}")
        return self

    def contrast_arms(self) -> tuple[str, str] | None:
        """The two arms the contrast takes, minuend first: the first arm minus the second
        where none is stated."""
        names = list(self.arms or [])
        if not self.contrast:
            return (names[0], names[1]) if len(names) >= 2 else None
        for first in names:
            second = self.contrast.removeprefix(f"{first}_minus_")
            if second != self.contrast and second in names and second != first:
                return first, second
        return None


class Region(_Spec):
    """The QM region, always as an explicit list: residues, ligands, crystal waters and
    hetero groups by their deposited labels, its charge and spin multiplicity, and where a
    residue is cut (``sidechain``: at its C-alpha to C-beta bond, the C-alpha the capped
    boundary atom)."""

    residues: list[Label] = Field(default_factory=list)
    ligands: list[Label] = Field(default_factory=list)
    waters: list[Label] = Field(default_factory=list)
    hetero: list[Label] = Field(default_factory=list)
    cuts: Literal["sidechain"] | None = None
    #: the region's total charge; unset, derived from the topology and the states stated
    charge: int | None = None
    multiplicity: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _some(self) -> Region:
        if not (self.residues or self.ligands or self.waters or self.hetero):
            raise ValueError("a QM region names at least one residue, ligand, water or hetero "
                             "group")
        if self.residues and self.cuts is None:
            raise ValueError("a region holding residues states where they are cut (cuts)")
        return self


class Pseudopotential(_Spec):
    """An element's pseudopotential file, as installed, and the angular channels it runs."""

    file: str = Field(min_length=1)
    lmax: Literal["S", "P", "D", "F"]


class Method(_Spec):
    """The QM method of a coupled design: a published preset (knowledge/methods), its
    plane-wave cutoff where it differs, a pseudopotential file per element the preset does
    not cover, and the region."""

    preset: str = Field(min_length=1)
    cutoff_ry: float | None = Field(default=None, gt=0)
    pseudopotentials: dict[str, Pseudopotential] = Field(default_factory=dict)
    region: Region


class Classical(_Spec):
    """The classical sampling's lengths in ps: the equilibration, which holds nothing in
    place, and before it the two phases that hold the protein's heavy atoms where they
    start, at constant volume (``restrained_nvt_ps``) and then at constant pressure
    (``restrained_npt_ps``); a phase not stated keeps the protocol's length."""

    equilibration_ps: float = Field(gt=0)
    restrained_nvt_ps: float | None = Field(default=None, gt=0)
    restrained_npt_ps: float | None = Field(default=None, gt=0)
    #: the classical arm's production, for a classical baseline
    production_ps: float | None = Field(default=None, gt=0)
    timestep_fs: float | None = Field(default=None, gt=0)


class StageLength(_Spec):
    """What a coupled stage's setting states: its length, in steps or in simulated time (one
    of them), and for an annealing stage the factor its velocities are scaled by a step
    (``annealing_factor``), each kept at the protocol's where not stated."""

    steps: int | None = Field(default=None, ge=1)
    duration_ps: float | None = Field(default=None, gt=0)
    annealing_factor: float | None = Field(default=None, gt=0, lt=1)

    @model_validator(mode="after")
    def _one(self) -> StageLength:
        if self.steps is not None and self.duration_ps is not None:
            raise ValueError("give one of steps or duration_ps")
        if not self.model_fields_set:
            raise ValueError("give steps, duration_ps or annealing_factor")
        return self


class Coupled(_Spec):
    production_ps: float = Field(gt=0)
    timestep_fs: float | None = Field(default=None, gt=0)
    #: frames of the coupled production whose QM/MM forces a reference calculation writes,
    #: spread evenly over it, for a later force-matching calibration
    reference_frames: int | None = Field(default=None, ge=1)
    #: the length of each coupled stage before the production, by the protocol's name for
    #: it (``anneal``, ``nve_check``), and an annealing stage's factor; what is not stated
    #: keeps the protocol's
    stages: dict[str, StageLength] = Field(default_factory=dict)


class Sampling(_Spec):
    """Lengths in ps; each stage's step count is derived from its length and its step."""

    classical: Classical | None = None
    coupled: Coupled | None = None


class Candidates(_Spec):
    element: str | None = Field(default=None, pattern=r"^[A-Z][a-z]?$")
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


class Measure(_Spec):
    """One measurement, defined before the run, over a stage (``over``: a stage, or a role
    the design gives stages, ``coupled_production``, ``each_arm``): the distance of named atom
    pairs, or at each frame the first of two pairs' distance less the second's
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
    pairs: dict[str, tuple[Atom, Atom]] = Field(default_factory=dict)
    #: the pairs of an arm of a chemical-state comparison that has its own (the hydrogen a
    #: proton's residue holds differs by arm), in place of ``pairs`` for that arm
    arm_pairs: dict[ArmName, dict[str, tuple[Atom, Atom]]] = Field(default_factory=dict)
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

    set_: str | None = Field(default=None, alias="set", pattern=r"^[a-z][a-z0-9-]*@\d+$")
    overrides: dict[str, Any] = Field(default_factory=dict)


class StudySpec(_Spec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal[1] = Field(alias="schema")
    aim: str = ""
    system: SystemPart
    design: Design
    method: Method | None = None
    sampling: Sampling | None = None
    measure: dict[str, Measure] = Field(default_factory=dict)
    #: engine keys on a named stage, passed through as written
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    budget: Budget | None = None
    locks: list[SpecLock] = Field(default_factory=list)
    criteria: Criteria | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _bound(self) -> StudySpec:
        if isinstance(self.design, Design):
            self._measured()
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

    def _measured(self) -> None:
        """What a framework design asks of the measurements: its primary one defined, and
        pairs per arm only of the arms of a chemical-state comparison, for each of them."""
        if self.design.primary not in self.measure:
            raise ValueError(f"design.primary: {self.design.primary!r} is no measure the "
                             "spec defines")
        arms = list(self.design.arms or [])
        for name, measure in self.measure.items():
            stray = sorted(set(measure.arm_pairs) - set(arms))
            if measure.arm_pairs and (self.design.mode != "chemical_state" or stray):
                raise ValueError(f"measure.{name}.arm_pairs: pairs per arm are of the arms of a "
                                 "chemical-state comparison"
                                 + (f"; {', '.join(stray)} is none" if stray else ""))
            if measure.arm_pairs and not measure.pairs and set(measure.arm_pairs) != set(arms):
                raise ValueError(f"measure.{name}: states no pairs for arm "
                                 f"{', '.join(sorted(set(arms) - set(measure.arm_pairs)))}")


#: the package whose subpackages are the workflows, each named by the design kind it answers
WORKFLOWS = "myrmidon.workflows"


@cache
def workflow(kind: str) -> ModuleType | None:
    """The workflow package that answers a design kind (``myrmidon.workflows.<kind>``),
    loaded by its name as the engine registry loads an engine, so no framework module
    imports a workflow; None for a kind the framework answers itself. The package provides
    what ``myrmidon/workflows/__init__.py`` lists."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", kind):
        return None
    name = f"{WORKFLOWS}.{kind}"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


def spec_model(data: Any) -> type[StudySpec]:
    """The spec model data is validated by: the workflow's of the design kind it states,
    else the framework's."""
    design = data.get("design") if isinstance(data, dict) else None
    kind = design.get("kind") if isinstance(design, dict) else None
    held = workflow(kind) if isinstance(kind, str) else None
    return held.SPEC if held is not None else StudySpec


def resname(label: str) -> str:
    """The residue name of a label (``A:BEN246`` -> ``BEN``)."""
    return re.sub(r"-?\d+[A-Za-z]?$", "", label.split(":", 1)[1])


def value_at(spec: StudySpec, path: str) -> Any:
    """The value at a dotted field path (``sampling.coupled.production_ps``); None where the
    spec states none."""
    node: Any = spec.model_dump(mode="json", by_alias=True)
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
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
    if held is not None:
        return out + held.undecided(spec)
    if spec.sampling is None or spec.sampling.classical is None:
        out.append("sampling.classical")
    if spec.design.kind in ("site", "comparison"):
        if spec.method is None:
            out.append("method")
        if spec.sampling is None or spec.sampling.coupled is None:
            out.append("sampling.coupled")
    if spec.design.mode == "classical_baseline" and (
            spec.sampling is None or spec.sampling.classical is None
            or spec.sampling.classical.production_ps is None):
        out.append("sampling.classical.production_ps")
    return out


def spec_errors(data: Any) -> list[str]:
    """Each field the data states wrongly, by its dotted path, with the cause; none for a
    valid spec."""
    try:
        spec_model(data).model_validate(data)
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


#: the spec's prose: what it asks and argues, which nothing built, run or measured reads
PROSE = {"aim": True, "design": {"hypothesis", "competing_explanation"}}


def scientific_digest(spec: StudySpec) -> str:
    """The digest of what the spec decides, its prose aside: the aim, a comparison's
    hypothesis and competing explanation, and the words of each lock change no built atom,
    engine input, measurement or budget."""
    body = spec.model_dump(mode="json", by_alias=True, exclude=PROSE)
    body["locks"] = sorted(lock["field"] for lock in body["locks"])
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
