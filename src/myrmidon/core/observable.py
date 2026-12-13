"""What is measured, in physical terms, and a measurement of it as evidence.

An :class:`Observable` is the scientific question a number answers: a property of a target
subsystem, against a reference subsystem for a relation between two, its atoms filtered
alike on every side, superposed on ``align_to`` from a reference state, summarised over the
run of stage ``over``; or the measuring ``tool`` and the ``params`` that define it. A
deliverable is an Observable the protocol names (core/simulation.py); an ad-hoc measurement
is an unnamed one. A :class:`StateRef` is one configuration of the system a superposition
starts from. A :class:`Measurement` is an Observable measured: its quantities, the atoms
each side resolved to and the files it read. Two measurements compare when their
Observables' digests match.

Types only: what resolves an Observable to atoms and files is analysis/resolve.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.evidence import CoverageSpan
from myrmidon.core.manifest import NamedAtom, SelectionDefinition, selection_key
from myrmidon.core.observation import Result
from myrmidon.core.validation import Finding

if TYPE_CHECKING:
    from myrmidon.core.simulation import SimulationSpec

AtomFilter = Literal["heavy", "backbone", "ca", "all"]
#: how a series is summarised in numbers (analysis/series.py states each one's meaning), and
#: what a profile over distance states (its declaration in analysis/observables.py)
Statistic = Literal["mean", "sd", "min", "max", "final", "drift", "standard_error",
                    "effective_samples", "circular_concentration", "peak_position_a",
                    "peak_height"]
#: one atom of a pair, an angle or a dihedral: named in the manifest, or a 1-based serial
AtomEndpoint = NamedAtom | PositiveInt
AtomPair = tuple[AtomEndpoint, AtomEndpoint]
#: an angle's atoms, its vertex the middle one
AtomTriple = tuple[AtomEndpoint, AtomEndpoint, AtomEndpoint]
#: a dihedral's atoms, about the bond of the middle two
AtomQuad = tuple[AtomEndpoint, AtomEndpoint, AtomEndpoint, AtomEndpoint]
#: each atom filter as the researcher reads it
ATOM_WORDS = {"heavy": "heavy atoms", "backbone": "backbone", "ca": "alpha carbons",
              "all": "all atoms"}


def pair_references(tuples: dict[str, tuple]) -> dict[str, SelectionDefinition | int]:
    """Every endpoint of named atom tuples as a selection reference, keyed for the existing
    pin store."""
    refs = [atom.selection() if isinstance(atom, NamedAtom) else atom
            for atoms in tuples.values() for atom in atoms]
    return {selection_key(ref): ref for ref in refs}


def tuple_references(observable: Observable) -> dict[str, SelectionDefinition | int]:
    """Every atom an Observable's pairs, angles and dihedrals name, as selection references."""
    o = observable
    return pair_references(dict(enumerate([*o.pairs.values(), *o.angles.values(),
                                           *o.dihedrals.values()])))

#: how a protocol spells the end of the latest minimisation before the measured stage
MINIMISED = ("minimised", "minimized")
#: the spelling of the measured stage's own first frame
STAGE_START = "stage_start"
#: a stage's name as the protocol allows it; anything else is read as a path
_STAGE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Align(_Strict):
    """The atoms every frame is superposed on before a fluctuation is measured."""

    subsystem: str
    atoms: AtomFilter = "backbone"


class StateRef(_Strict):
    """One configuration of the system: the first frame of a stage's run (``stage_start``),
    the structure a collected stage ended in (``stage_end``), or a structure file with the
    manifest's atom layout (``structure``)."""

    kind: Literal["stage_start", "stage_end", "structure"]
    stage: str = ""
    path: str = ""

    @classmethod
    def parse(cls, text: str | None, spec: SimulationSpec | None, over: str) -> StateRef:
        """The state a ``reference_frame`` names for a measurement over stage
        ``over``: unset or ``stage_start`` is that stage's first frame; a stage's name is
        where that stage ended; ``minimised`` is where the latest classical minimisation
        before ``over`` ended, else the latest minimisation of any regime; anything else is a
        structure file. ValueError when the stage is unknown, comes after ``over``, or no
        minimisation precedes it."""
        said = (text or STAGE_START).strip()
        if said == STAGE_START:
            return cls(kind="stage_start", stage=over)
        if not _STAGE_NAME.match(said):
            return cls(kind="structure", path=said)
        stages = list(spec.stages) if spec is not None else []
        names = [s.name for s in stages]
        until = names.index(over) + 1 if over in names else len(names)
        if said.lower() in MINIMISED:
            if spec is None:
                raise ValueError(f"{said!r} names the latest minimisation, and no protocol "
                                 "states the stages")
            minimised = [s for s in stages[:until] if s.kind == "energy_minimization"]
            found = [s.name for s in minimised if s.regime == "mm"] or [
                s.name for s in minimised]
            if not found:
                raise ValueError(f"{said!r} names the latest minimisation before {over}, and "
                                 "the protocol has none")
            return cls(kind="stage_end", stage=found[-1])
        if spec is not None:
            if said not in names:
                raise ValueError(f"{said!r} is no stage of the protocol; stages: "
                                 + ", ".join(names))
            if names.index(said) >= until:
                raise ValueError(f"stage {said} comes after {over}, so where it ends is no "
                                 f"state of {over}'s run to measure from")
        return cls(kind="stage_end", stage=said)

    def words(self) -> str:
        """The state as the researcher reads it."""
        if self.kind == "stage_start":
            return "the stage's first frame"
        if self.kind == "stage_end":
            return f"the end of {self.stage}"
        return self.path


class Window(_Strict):
    """The part of a stage's run a series is summarised over: its closing ``last_ps``, or
    everything from ``from_ps``; one of the two."""

    last_ps: float | None = Field(default=None, gt=0, allow_inf_nan=False,
                                 description="duration in ps counted back from the last sample")
    from_ps: float | None = Field(default=None, ge=0, allow_inf_nan=False,
                                 description="include samples at or after this time in ps")

    @model_validator(mode="after")
    def _one(self) -> Window:
        if (self.last_ps is None) == (self.from_ps is None):
            raise ValueError("a window states last_ps or from_ps, one of them")
        return self

    def words(self) -> str:
        return (f"over the last {self.last_ps:g} ps" if self.last_ps is not None
                else f"from {self.from_ps:g} ps")


class Series(_Strict):
    """One quantity over a run: the time of each value (ps), the values, and where each
    continuous run of them begins (``segments``: the index of each segment's first value;
    a segment's step count starts afresh)."""

    time_ps: list[float]
    values: list[float]
    segments: list[int] = Field(default_factory=lambda: [0])


class BlockSummary(_Strict):
    """One contiguous block of a series: when it starts and ends (ps), its mean, and its
    spread when it holds two values or more."""

    start_ps: float
    end_ps: float
    mean: float
    sd: float | None = None


class SeriesProgress(_Strict):
    """How a series moved over the part of the run summarised: how many values, when they
    start and end, the first and final value, the extremes and when each fell, and the
    mean of each contiguous block (analysis/series.py::series_progress)."""

    points: int
    start_ps: float
    end_ps: float
    first: float
    final: float
    min: float
    min_at_ps: float
    max: float
    max_at_ps: float
    blocks: list[BlockSummary] = Field(default_factory=list)


class Observable(_Strict):
    """What is measured, in physical terms; or, for a number a tool of its own measures, that
    ``tool`` and the ``params`` that define it."""

    property: str = ""
    target: str = ""
    reference: str = ""  # second subsystem, for a relation between two
    atoms: AtomFilter | None = None  # heavy, unless stated
    align_to: Align | None = None
    reference_state: StateRef | None = None
    over: str = ""  # the stage whose run is measured
    statistics: list[Statistic] = Field(default_factory=list)
    pairs: dict[str, AtomPair] = Field(default_factory=dict, exclude_if=lambda v: not v)
    angles: dict[str, AtomTriple] = Field(default_factory=dict, exclude_if=lambda v: not v)
    dihedrals: dict[str, AtomQuad] = Field(default_factory=dict, exclude_if=lambda v: not v)
    #: the distance (Å) and, for a hydrogen bond, the D–H···A angle (deg) that define the
    #: number, where the property's own are not taken
    cutoff_angstrom: float | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    angle_cutoff_deg: float | None = Field(default=None, gt=0, le=180,
                                           exclude_if=lambda v: v is None)
    #: a donor occupancy's candidate donors: the reference's atoms of this element (its
    #: polar atoms, unset), each atom one donor or each residue copy one (atom, unset)
    element: str | None = Field(default=None, min_length=1, exclude_if=lambda v: v is None)
    identity: Literal["atom", "residue"] | None = Field(default=None,
                                                        exclude_if=lambda v: v is None)
    #: the part of the stage's run summarised; the whole run when unset
    window: Window | None = Field(default=None, exclude_if=lambda v: v is None)
    tool: str = Field(default="", exclude_if=lambda v: not v)
    params: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)

    def digest(self) -> str:
        """The SHA-256 of what is measured, whatever stage it is measured over: equal for
        two measurements of one question, which a comparison sets side by side, the stage
        being what the comparison varies. A reference state that is the measured stage's
        own first frame is that, whichever stage it is."""
        stated = self.model_dump(mode="json", exclude={"over"})
        if self.reference_state is not None and self.reference_state.kind == "stage_start":
            stated["reference_state"] = {"kind": "stage_start"}
        body = json.dumps(stated, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()

    def words(self) -> str:
        """The definition as the researcher reads it: the property of its subsystems and
        their atoms, what it is superposed on and from which state, the stage and the part
        of its run, the statistics asked."""
        atoms = f" ({ATOM_WORDS[self.atoms or 'heavy']})" if self.target else ""
        said = self.property
        if self.target and self.reference:
            said += f" between {self.target} and {self.reference}{atoms}"
        elif self.target:
            said += f" of {self.target}{atoms}"
        if labels := [*self.pairs, *self.angles, *self.dihedrals]:
            said += " of " + ", ".join(labels)
        parts = [said]
        if self.cutoff_angstrom is not None:
            parts.append(f"within {self.cutoff_angstrom:g} Å")
        if self.angle_cutoff_deg is not None:
            parts.append(f"at an angle of {self.angle_cutoff_deg:g}° or more")
        if self.element is not None or self.identity is not None:
            kind = self.element or "polar"
            parts.append(f"each residue's {kind} atoms one donor" if self.identity == "residue"
                         else f"each {kind} atom a donor")
        if self.align_to is not None:
            parts.append(f"superposed on {self.align_to.subsystem} "
                         f"({ATOM_WORDS[self.align_to.atoms]})")
        if self.reference_state is not None:
            parts.append(f"from {self.reference_state.words()}")
        if self.window is not None:
            parts.append(self.window.words() + (f" of {self.over}" if self.over else ""))
        elif self.over:
            parts.append(f"over {self.over}")
        if self.statistics:
            parts.append("stating " + ", ".join(self.statistics))
        return ", ".join(parts)


class Quantity(_Strict):
    """One physical quantity a measurement states: its name, its unit, its statistics, the
    series file they summarise, and what the engine called it where an engine stated it
    (``read_as``). Built from the observable's declaration alone
    (``analysis/observables.py::build_quantities``)."""

    name: str
    unit: str = ""
    statistics: dict[str, float | int] = Field(default_factory=dict)
    series: str = Field(default="", exclude_if=lambda v: not v)
    read_as: str = Field(default="", exclude_if=lambda v: not v)
    #: the unit of each statistic stated in another unit than the quantity's (a drift per a
    #: time, a count of samples in none)
    units: dict[str, str] = Field(default_factory=dict, exclude_if=lambda v: not v)
    #: how the series moved over the part of the run summarised; a series' quantity only
    progress: SeriesProgress | None = Field(default=None, exclude_if=lambda v: v is None)

    def words(self) -> str:
        """The quantity as a line: its statistics and its unit."""
        said = ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                         for k, v in self.statistics.items())
        return f"{self.name} {said}" + (f" {self.unit}" if self.unit else "")


class Extracted(_Strict):
    """What an extractor or an engine's reader read of a run, before it is named: the
    quantity's ``series`` over the run (one per label; "" the quantity itself), or its one
    number (``value``), or a profile's summary over atoms or distance (``profile``), and
    other named numbers beside it (``values``); the file they come from and what it
    noticed. A metric's own fields are declared on its subclass; ``ok`` False with
    ``summary`` the reason when nothing could be read."""

    ok: bool = True
    summary: str = ""
    #: the refusal's code, where the extractor states one of its own
    code: str = ""
    series: dict[str, Series] = Field(default_factory=dict)
    value: float | None = None
    profile: dict[str, float] = Field(default_factory=dict)
    values: dict[str, float] = Field(default_factory=dict)
    series_file: str = ""
    notes: list[Finding] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    command: list[str] | None = None
    log_tail: str | None = None
    #: how many frames of a trajectory, or rows of a series, the quantities are over
    frames: int | None = None

    def data(self) -> dict:
        """The fields the metric declares of its own that state something, as a model reads
        them beside the quantities."""
        own = set(type(self).model_fields) - set(Extracted.model_fields)
        dump = self.model_dump(mode="json", include=own, exclude_none=True)
        return {k: v for k, v in dump.items() if v not in ([], {}, "")}


class MeasurementContext(_Strict):
    """How a measurement was taken, as resolved: the run and the manifest its atoms are,
    the reference bytes and frame the others were superposed to, the transformations asked
    and applied, the window covered, and who vouches for it. Two measurements of one
    Observable over different references have different ``context_digest``."""

    run_id: str = ""
    manifest_digest: str = ""
    reference_artifact: ArtifactRef | None = None
    reference_frame: int | None = None
    reference_time_ps: float | None = None
    requested_transforms: list[str] = Field(default_factory=list)
    applied_transforms: list[str] = Field(default_factory=list)
    coverage: CoverageSpan | None = None
    provenance: Literal["tool_verified", "script_declared", "legacy_unverified"] = (
        "tool_verified")
    context_digest: str = ""

    def digest(self) -> str:
        """SHA-256 of the resolved context in Observable.digest()'s canonical form: the run,
        the manifest, the reference's bytes and frame, the transformations applied and the
        window; not who vouches for it nor what was asked."""
        cover = self.coverage
        held = {"run_id": self.run_id, "manifest_digest": self.manifest_digest,
                "reference_sha256": (self.reference_artifact.sha256
                                     if self.reference_artifact is not None else None),
                "reference_frame": self.reference_frame,
                "reference_time_ps": self.reference_time_ps,
                "applied_transforms": self.applied_transforms,
                "observed_start_ps": cover.observed_start_ps if cover else None,
                "observed_end_ps": cover.observed_end_ps if cover else None,
                "frames": cover.frames if cover else None}
        return hashlib.sha256(json.dumps(held, sort_keys=True, separators=(",", ":"))
                              .encode()).hexdigest()

    def resolved(self) -> MeasurementContext:
        """This context with its digest taken."""
        return self.model_copy(update={"context_digest": self.digest()})

    @classmethod
    def of_measured(cls, measured: dict) -> MeasurementContext:
        """The context a ledger event's ``measured`` record holds; a record made before
        contexts were kept is ``legacy_unverified``, every other field empty."""
        held = measured.get("context")
        if not held:
            return cls(provenance="legacy_unverified")
        return cls.model_validate(held)


class Measurement(Result):
    """A measured Observable, as evidence."""

    model_config = ConfigDict(extra="forbid")

    result_type: Literal["measurement"] = "measurement"
    observable: Observable
    observable_digest: str
    #: the deliverable it measures, where the mandate names one
    deliverable: str = ""
    quantities: list[Quantity] = Field(default_factory=list)
    #: the file the quantities summarise
    file: str = ""
    #: side -> the SHA-256 of the atoms it resolved to, and the manifest they were resolved in
    selections: dict[str, str] = Field(default_factory=dict)
    manifest: str = ""
    #: the trajectory, the run input, the reference structure
    inputs: list[ArtifactRef] = Field(default_factory=list)
    frames: int | None = None
    #: what its extractor states beside the quantities
    data: dict[str, Any] = Field(default_factory=dict)
    #: how it was taken, as resolved
    context: MeasurementContext | None = None

    @classmethod
    def of(cls, observable: Observable, **stated) -> Measurement:
        return cls(observable=observable, observable_digest=observable.digest(), **stated)

    def measured(self) -> dict:
        """What the ledger event of the measuring call keeps: the deliverable or stage and
        property measured, the file read, each quantity, the atoms each side resolved to."""
        return {"deliverable": self.deliverable, "stage": self.observable.over,
                "property": self.observable.property, "file": self.file,
                "quantities": [q.model_dump(mode="json", exclude={"series"})
                               for q in self.quantities],
                "observable_digest": self.observable_digest,
                **({"frames": self.frames} if self.frames is not None else {}),
                **({"context": self.context.model_dump(mode="json")}
                   if self.context is not None else {}),
                **({"selections": {name: {"sha256": sha, "manifest": self.manifest}
                                   for name, sha in self.selections.items()}}
                   if self.selections else {})}

    def shown(self) -> dict:
        """The numbers as a model reads them: what was measured, in words; what the
        extractor states; the quantities, each with its progress over the run and the file
        holding its whole series; and what identifies the measurement."""
        return {"measured": self.observable.words(), **self.data,
                "quantities": [q.model_dump(mode="json") for q in self.quantities],
                "observable_digest": self.observable_digest,
                **({"deliverable": self.deliverable} if self.deliverable else {}),
                **({"frames": self.frames} if self.frames is not None else {})}


class ScriptMeasurements(Result):
    """The measurements a script made and the harness kept as its word (``script_declared``):
    each its name, statistics, unit, stage, sources and resolved context."""

    model_config = ConfigDict(extra="forbid")

    result_type: Literal["script_measurements"] = "script_measurements"
    measurements: list[dict] = Field(default_factory=list)

    def measured(self) -> dict:
        return {"measurements": self.measurements}

    def shown(self) -> dict:
        return {"measurements": self.measurements}


def measurement_records(measured: dict) -> list[dict]:
    """The measurements a ledger event's ``measured`` holds, each as one record: a measuring
    tool's own, or each a script declared, in the measuring tool's shape (``property``,
    ``stage``, ``quantities``, ``context``)."""
    if not measured:
        return []
    if "measurements" not in measured:
        return [measured]
    return [{"property": m.get("name", ""), "stage": m.get("stage", ""),
             "quantities": [{"name": m.get("name", ""), "unit": m.get("unit", ""),
                             "statistics": m.get("statistics", {})}],
             "context": m.get("context")} for m in measured["measurements"]]


def incomparable(first: Measurement, second: Measurement) -> str:
    """Why two measurements are not set side by side: the digests of their Observables
    differ, each definition shown. "" when they are of one question, whatever stage each
    is over. The digest is taken of each Observable as it stands, so a measurement recorded
    with another digest of the same definition compares."""
    if first.observable.digest() == second.observable.digest():
        return ""
    return (f"not compared, the two measure different things: {first.observable.words()}; "
            f"and {second.observable.words()}")
