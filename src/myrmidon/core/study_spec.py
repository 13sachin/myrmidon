"""A study spec (``spec.yaml``): what one study asks and what was decided for it, as typed
values a biochemist states. It sits above the protocol: compiling it writes the protocol and
the mandate (orchestration/spec.py), and the revision the researcher approves is pinned
among the mandate's files.

Prose is allowed in two places, the aim and a lock's words; nothing reads either to decide
what is built, run or measured (``scientific_digest``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from myrmidon.errors import MyrmidonError
from myrmidon.text import YAML_LOADER

SPEC_FILE = "spec.yaml"

#: a residue as the deposit labels it: its chain, its name and number, an insertion code
#: kept (``A:ASP57``, ``A:MG130``, ``B:HIS184A``)
Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9]{1,4}:[A-Za-z0-9]{1,4}?-?\d+[A-Za-z]?$")]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Spec):
    """Where the system comes from: a deposit's id, or files the researcher supplies by
    their kind (``structure``, ``topology``)."""

    pdb: str | None = Field(default=None, pattern=r"^[0-9][A-Za-z0-9]{3}$")
    files: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one(self) -> Source:
        if (self.pdb is None) == (not self.files):
            raise ValueError("give exactly one of pdb or files")
        if self.files and not {"structure", "topology"} <= set(self.files):
            raise ValueError("supplied files are a structure and a topology")
        return self


class Keep(_Spec):
    """What of the deposit the system keeps: the chains' polymer, and these hetero groups and
    crystal waters by their labels; everything else is discarded."""

    chains: list[str] = Field(min_length=1)
    hetero: list[Label] = Field(default_factory=list)
    waters: list[Label] = Field(default_factory=list)


class State(_Spec):
    """A residue's chemical state: its protonation form by the force field's residue name
    (``ASP``, ``ASH``, ``HIE``), or a hetero group's charge and spin multiplicity."""

    form: str | None = Field(default=None, pattern=r"^[A-Z0-9]{2,4}$")
    charge: int | None = None
    multiplicity: int | None = Field(default=None, ge=1)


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
    ph: float | None = Field(default=None, ge=0, le=14)


class SystemPart(_Spec):
    source: Source
    keep: Keep | None = None
    states: dict[Label, State] = Field(default_factory=dict)
    model: Model | None = None
    conditions: Conditions


class Site(_Spec):
    metal: Label | None = None
    residues: list[Label] = Field(min_length=1)


class Design(_Spec):
    """What the study is designed to answer: for a ``site``, one chemical state of a site
    and the measurement (``primary``, a name under ``measure``) its answer is read from."""

    kind: Literal["site", "comparison", "calibration", "pose_screen"]
    state: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    site: Site | None = None
    primary: str


class Region(_Spec):
    """The QM region, always as an explicit list: residues, crystal waters and hetero groups
    by their deposited labels, and where a residue is cut (``sidechain``: at its C-alpha to
    C-beta bond, the C-alpha the capped boundary atom)."""

    residues: list[Label] = Field(default_factory=list)
    waters: list[Label] = Field(default_factory=list)
    hetero: list[Label] = Field(default_factory=list)
    cuts: Literal["sidechain"] | None = None

    @model_validator(mode="after")
    def _some(self) -> Region:
        if not (self.residues or self.waters or self.hetero):
            raise ValueError("a QM region names at least one residue, water or hetero group")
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
    equilibration_ps: float = Field(gt=0)
    timestep_fs: float | None = Field(default=None, gt=0)


class Coupled(_Spec):
    production_ps: float = Field(gt=0)
    timestep_fs: float | None = Field(default=None, gt=0)


class Sampling(_Spec):
    """Lengths in ps; each stage's step count is derived from its length and its step."""

    classical: Classical | None = None
    coupled: Coupled | None = None


class ClassicalCriteria(_Spec):
    temperature_within_k: float | None = Field(default=None, gt=0)
    density_drift_percent: float | None = Field(default=None, gt=0)
    backbone_rmsd_max_angstrom: float | None = Field(default=None, gt=0)
    on_fail: Literal["report", "hold"] = "report"


class CoupledCriteria(_Spec):
    nve_drift_ha_per_ps: float | None = Field(default=None, gt=0)
    qm_temperature: float | Literal["default"] = "default"
    on_fail: Literal["report", "hold"] = "report"


class Criteria(_Spec):
    """The researcher's own limits on a run, stated before it."""

    classical: ClassicalCriteria | None = None
    coupled: CoupledCriteria | None = None


class Candidates(_Spec):
    element: str | None = Field(default=None, pattern=r"^[A-Z][a-z]?$")
    groups: list[str] = Field(min_length=1)


class Frames(_Spec):
    window: Literal["entire_stage"] = "entire_stage"
    stride: int = Field(default=1, ge=1)


class Distance(_Spec):
    cutoff_angstrom: float = Field(gt=0)
    boundary: Literal["minimum_image"] = "minimum_image"


class Measure(_Spec):
    """One measurement, defined before the run: a quantity of ``of`` against ``candidates``
    within a cutoff, over a stage (``over``, a stage the design names), counted per atom or
    per residue (``identity``)."""

    quantity: str = Field(min_length=1)
    of: Label
    candidates: Candidates
    identity: Literal["atom", "residue"] = "residue"
    over: str = Field(min_length=1)
    frames: Frames = Field(default_factory=Frames)
    distance: Distance
    unit: str | None = None


class Budget(_Spec):
    ceiling_core_h: float = Field(gt=0)


class SpecLock(_Spec):
    """A field the researcher locks (``field``, its dotted path), in their words: it holds
    for every run, and changing it needs a new approval."""

    field: str = Field(min_length=1)
    said: str = Field(min_length=1)


class StudySpec(_Spec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal[1] = Field(alias="schema")
    aim: str = ""
    system: SystemPart
    design: Design
    method: Method | None = None
    sampling: Sampling | None = None
    criteria: Criteria | None = None
    measure: dict[str, Measure] = Field(default_factory=dict)
    #: engine keys on a named stage, passed through as written
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    budget: Budget | None = None
    locks: list[SpecLock] = Field(default_factory=list)
    amendments: list[dict] = Field(default_factory=list)

    @model_validator(mode="after")
    def _bound(self) -> StudySpec:
        if self.design.primary not in self.measure:
            raise ValueError(f"design.primary: {self.design.primary!r} is no measure the "
                             "spec defines")
        if self.design.kind == "site" and self.design.site is None:
            raise ValueError("design.site: a site design names its site")
        unread = [lock.field for lock in self.locks if value_at(self, lock.field) is None]
        if unread:
            raise ValueError(f"locks: {', '.join(unread)} holds no value to lock")
        return self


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
    """The fields nobody has chosen that the design needs before it can be approved."""
    out = []
    if spec.budget is None:
        out.append("budget.ceiling_core_h")
    if spec.system.source.pdb and spec.system.keep is None:
        out.append("system.keep")
    if spec.system.source.pdb:
        model = spec.system.model
        out += [f"system.model.{name}" for name in ("force_field", "water", "box")
                if model is None or getattr(model, name) is None]
    if spec.sampling is None or spec.sampling.classical is None:
        out.append("sampling.classical")
    if spec.design.kind == "site":
        if spec.method is None:
            out.append("method")
        if spec.sampling is None or spec.sampling.coupled is None:
            out.append("sampling.coupled")
    return out


def spec_errors(data: Any) -> list[str]:
    """Each field the data states wrongly, by its dotted path, with the cause; none for a
    valid spec."""
    try:
        StudySpec.model_validate(data)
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
    return StudySpec.model_validate(data)


def scientific_digest(spec: StudySpec) -> str:
    """The digest of what the spec decides, its prose aside: the aim and the words of each
    lock change no built atom, engine input, measurement or budget."""
    body = spec.model_dump(mode="json", by_alias=True, exclude={"aim"})
    body["locks"] = sorted(lock["field"] for lock in body["locks"])
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
