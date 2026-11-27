"""Portable requests and results for quantum-region partitioning capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.mandate import Decision, Mandate, QMBoundary, Stage
from myrmidon.core.manifest import Manifest, SelectionDefinition
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.core.workspace import Workspace


@dataclass(frozen=True)
class SelectionEvidence:
    sha256: str
    manifest: str
    findings: list[Finding] = field(default_factory=list)


@dataclass(frozen=True)
class ResolvedBoundary:
    core: int
    cap: int


@dataclass(frozen=True)
class QMSelection:
    commands: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    evidence: dict[str, SelectionEvidence] = field(default_factory=dict)
    atoms: tuple[int, ...] = ()
    boundaries: tuple[ResolvedBoundary, ...] = ()
    manifest: Manifest | None = None


@dataclass(frozen=True)
class PartitionRequest:
    """Internal resolved request; never exposed as a client parameter model."""

    topology: str
    coords: str
    padding_nm: float
    components: list[str | SelectionDefinition] = field(default_factory=list)
    selections: list[str] = field(default_factory=list)
    resolution: QMSelection = field(default_factory=QMSelection)
    template: str | None = None
    pp_info: str | None = None
    atomtypes_map: dict[str, str] = field(default_factory=dict)
    boundaries: list[QMBoundary] = field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = None
    qm_group: str = "QMatoms"
    stage: str = "qmmm"


@dataclass(frozen=True)
class PartitionPreparation:
    mandate: Mandate
    stage: Stage
    structure: str | None
    topology: str | None
    selection: QMSelection
    previous: dict[str, QMSelection] = field(default_factory=dict)


class PartitionParameters(TypedDict, total=False):
    selections: list[str]
    topology: str
    coords: str
    components: list[str | SelectionDefinition]
    stage: str
    padding_nm: float
    pp_info: str
    boundaries: list[QMBoundary]
    charge: int | None
    multiplicity: int | None


@dataclass(frozen=True)
class PreparedPartition:
    parameters: PartitionParameters
    artifacts: list[ArtifactRef] = field(default_factory=list)


@dataclass(frozen=True)
class RegionSettings:
    padding_nm: float | None
    pp_table: str
    species: SpeciesPlan | None = None


@dataclass(frozen=True)
class RegionQuestions:
    questions: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


class QMPartitioner(Protocol):
    """One coherent capability owns selection, partition preparation and its chemistry."""

    tool: str
    requires: frozenset[str]
    kinds: tuple[str, ...]

    def partition_qm(self, ctx: ToolContext, request: PartitionRequest) -> Observation: ...

    def prepare_partition(self, ctx: ToolContext,
                          request: PartitionPreparation) -> PreparedPartition | None: ...

    def atom_selections(self, spans: list[tuple[int, int]]) -> list[str]: ...

    def region_settings(self, mandate: Mandate, stage: Stage) -> RegionSettings: ...

    def open_chemistry(self, ws: Workspace, stages: list[Stage], decisions: list[Decision],
                       selected_for: str | None = None) -> RegionQuestions: ...


@dataclass(frozen=True)
class XCAck:
    """A recorded choice to run one potential file against another functional."""

    functional: str
    pseudopotential: str
    sha256: str


@dataclass(frozen=True)
class QMChoices:
    """A QM part's effective choices, preset and mandate merged, in no engine's words."""

    functional: str | None
    family: str | None
    species: dict[str, str] = field(default_factory=dict)  # element -> file
    lmax: dict[str, str] = field(default_factory=dict)  # element -> channel letter
    loc: dict[str, str] = field(default_factory=dict)
    boundaries: dict[str, str] = field(default_factory=dict)  # cap element -> file
    cutoff_ry: float | None = None
    acknowledgements: tuple[XCAck, ...] = ()

    def elements(self) -> tuple[dict[str, int], dict[str, int]]:
        """Every element given a file or a channel, and every cap element, counted 0 and in
        the order the choices state them: the rows a table holds whatever atoms are selected."""
        return ({el: 0 for el in [*self.lmax, *self.species, *self.loc]},
                {el: 0 for el in self.boundaries})


@dataclass(frozen=True)
class SpeciesRow:
    """One element's potential as a run names and reads it."""

    element: str
    role: Literal["core", "boundary"]
    name: str
    source: str  # which choice named the file
    path: str | None = None
    sha256: str | None = None
    valence: int | None = None
    lmax: str | None = None  # what the engine runs it with
    loc: str | None = None
    xc_code: int | None = None  # the functional code the file was generated with
    xc_alpha: float | None = None
    hard: Literal["semicore", "goedecker"] | None = None  # a cutoff to calibrate


@dataclass(frozen=True)
class SpeciesPlan:
    """Every element's potential for a region, what refuses it before any spend, and what is
    said about it; ``library`` is the directory the files were resolved in."""

    library: str | None
    rows: tuple[SpeciesRow, ...] = ()
    refusals: tuple[Finding, ...] = ()
    findings: tuple[Finding, ...] = ()

    def valence(self, core: Mapping[str, int], caps: Mapping[str, int]) -> int | None:
        """Sum of each atom's potential valence; None when any atom's is unknown."""
        by = {(r.role, r.element): r.valence for r in self.rows}
        total = 0
        for role, counts in (("core", core), ("boundary", caps)):
            for element, count in counts.items():
                valence = by.get((role, element))
                if valence is None:
                    return None
                total += count * valence
        return total


class QMSpecies(Protocol):
    """Resolve a region's species from the QM choices against the run's library."""

    def resolve_species(self, ctx: ToolContext, choices: QMChoices, core: Mapping[str, int],
                        caps: Mapping[str, int], *, regions_known: bool = True
                        ) -> SpeciesPlan: ...


@dataclass(frozen=True)
class QMScience:
    """What one QM step's cost is keyed on: the functional, the electrons (potential
    valences less the charge), the QM cell's volume in bohr³ and the plane-wave cutoff in Ry;
    ``extent_bohr`` is the QM atoms' extent, from which a padding scan's cells follow. Any of
    them unknown is None, never estimated from atom counts."""

    functional: str | None
    n_electrons: int | None
    volume_bohr3: float | None
    cutoff_ry: float | None
    extent_bohr: tuple[float, float, float] | None = None
    basis: str = ""  # where the electrons and the volume were read
