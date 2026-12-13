"""Portable requests and results for quantum-region partitioning capabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, Field, PrivateAttr

from myrmidon.config import ComputeDefaults
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.manifest import Manifest, SelectionDefinition
from myrmidon.core.observation import Observation
from myrmidon.core.simulation import QMBoundary, SimulationSpec, Stage
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.core.workspace import Workspace

#: the role of a frame a partition made whole across the periodic box and prepared its
#: region from in place of the frame it was given; the stage's run input is compiled on it
WHOLE_STRUCTURE = "whole_structure"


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


class PartitionRequest(BaseModel):
    """A QM region selected and partitioned: the atoms named, the cell around them, the
    charge and spin they carry."""

    components: list[str | SelectionDefinition] = Field(default_factory=list, description=(
        "components, groups, named selections or inline definitions: "
        "{of: protein, residues: ['A:42A'], atoms: sidechain}; residue labels use the "
        "deposit's numbering. Each adds exactly its resolved atoms before raw selections"))
    boundaries: list[QMBoundary] = Field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = Field(default=None, ge=1)
    topology: str = Field(description="GROMACS topology (.top)")
    coords: str = Field(description="coordinate file (.gro)")
    selections: list[str] = Field(default_factory=list, description="MiMiCPy selection "
                                  "commands, applied after the components' atoms")
    padding_nm: float = Field(gt=0, description="vacuum between the QM atoms and the QM cell "
                              "wall, per side (nm)")
    template: str | None = Field(default=None, description="CPMD input the system's input is "
                                 "built on")
    pp_info: str | None = Field(default=None, description="pseudopotential table (element, "
                                "file, ..., LMAX)")
    atomtypes_map: dict[str, str] = Field(default_factory=dict, description="atom type -> "
                                          "element, where the topology's is misread")
    qm_group: str = Field(default="QMatoms", description="index group name for the QM atoms")
    stage: str = Field(default="qmmm", description="the coupled runs' stage (its &MIMIC PATHS)")
    #: the atoms the components resolved to (execution/qm_region.py::resolved)
    _resolution: QMSelection = PrivateAttr(default_factory=QMSelection)

    @property
    def resolution(self) -> QMSelection:
        return self._resolution


@dataclass(frozen=True)
class PartitionPreparation:
    spec: SimulationSpec
    stage: Stage
    structure: str | None
    topology: str | None
    selection: QMSelection
    previous: dict[str, QMSelection] = field(default_factory=dict)
    #: the researcher's locks the partition is held to
    rules: tuple = ()


@dataclass(frozen=True)
class PreparedPartition:
    request: PartitionRequest
    artifacts: list[ArtifactRef] = field(default_factory=list)


@dataclass(frozen=True)
class RegionSettings:
    padding_nm: float | None
    pp_table: str
    refusals: tuple[Finding, ...] = ()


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

    def compile_structure(self, ctx: ToolContext, spec: SimulationSpec, stage: Stage,
                          structure: str | None) -> tuple[str | None, list[Finding]]: ...

    def region_settings(self, ctx: ToolContext, spec: SimulationSpec, stage: Stage,
                        selection: QMSelection | None = None) -> RegionSettings: ...

    def open_chemistry(self, ws: Workspace, stages: list[Stage], rules: list,
                       selected_for: str | None = None) -> RegionQuestions: ...


@dataclass(frozen=True)
class QMEvidence:
    """What the QM part's potentials are for a protocol's regions, before any spend: what
    refuses it, and whether every region's potentials resolve (``compatible``,
    ``incompatible`` or ``unknown``) over which elements."""

    refusals: tuple[Finding, ...] = ()
    verdict: str = "unknown"
    elements: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class PricedSteps:
    minutes: float
    basis: str
    measured: bool


class QMStepPricer(Protocol):
    """What a QM stage's steps take here, its regions and the machine's measured paces bound
    by the engine that runs them."""

    def price(self, stage: Stage, steps: int, cores: int, compute: ComputeDefaults,
              margin: float) -> PricedSteps: ...


class QMMethod(Protocol):
    """A QM engine's account of a protocol's QM part: its potentials' evidence, and the
    pricer of its stages (with no study, the engine's reference alone)."""

    def evidence(self, ctx: ToolContext, spec: SimulationSpec, manifest: Manifest | None,
                 rules: Sequence = ()) -> QMEvidence: ...

    def pricer(self, ctx: ToolContext | None, spec: SimulationSpec,
               manifest: Manifest | None, rules: Sequence = ()) -> QMStepPricer: ...
