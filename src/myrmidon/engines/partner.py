"""Portable contracts for the classical partner of a coupled engine."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from myrmidon.config import GPUProfile
from myrmidon.core.manifest import Context
from myrmidon.core.observation import JobState, Observation
from myrmidon.core.tool import ToolContext
from myrmidon.engines.reading import Reading


@dataclass(frozen=True)
class PartnerCommandRequest:
    """The compiled input and output prefix of a partner process."""

    run_input: Path
    prefix: str


@dataclass(frozen=True)
class PartnerCommand:
    """Engine arguments and output names, before execution adds MPI placement."""

    argv: tuple[str, ...]
    stdout: str
    stderr: str


@dataclass(frozen=True)
class PartnerResources:
    """The resource facts needed to read a partner's measured pace."""

    ntasks: int
    cpus_per_task: int
    walltime_min: int
    partition: str | None
    gpus: int = 0
    gpu: GPUProfile | None = None


@dataclass(frozen=True)
class PartnerCollectionRequest:
    """Recorded execution facts needed to collect a partner, without a scheduler object."""

    cwd: Path
    job_id: str
    label: str | None
    state: JobState
    exit_code: int | None
    resources: PartnerResources
    stderr: str
    argv: tuple[str, ...]
    companions: tuple[PartnerCommand, ...]
    prefix: str | None = None
    started_at: int | None = None
    input_hashes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PartnerCollection:
    """Partner outputs and their actual engine-resolved prefix."""

    observation: Observation
    prefix: str


@dataclass(frozen=True)
class PartnerFacts:
    """Compiled partner facts for coupled execution validation: its integrator, and the
    steps between the position and the force frames its trajectory holds (0 for none, None
    where its compile did not state them)."""

    integrator: str | None
    position_steps: int | None = None
    force_steps: int | None = None


@dataclass(frozen=True)
class TopologyGraph:
    """Global atom identities and complete supported covalent edges from source topology."""

    names: tuple[str, ...]
    charges: tuple[float, ...]
    edges: frozenset[tuple[int, int]]
    source_sha256: str
    #: the edges that are chemical bonds, as GROMACS builds molecules from them: every edge
    #: but those only a ``bonds`` row of type 6 (harmonic potential) or 10 (restraint
    #: potential) or a ``constraints`` row of type 2 (no connection) joins; None, all of them
    chemical: frozenset[tuple[int, int]] | None = None


@dataclass(frozen=True)
class RerunRequest:
    """A classical rerun of recorded frames: forces recomputed under ``topology`` with the
    interactions of the coupled run's own parameter file (``coupled_input``), nothing
    integrated."""

    topology: Path
    structure: Path
    trajectory: Path
    coupled_input: Path
    directory: Path
    name: str


@dataclass(frozen=True)
class IsolationRequest:
    """One copy of a molecule moved to a moleculetype of its own: the copy holding ``atoms``
    (1-based over the system), named ``name``, with clones of the atom types of
    ``clone_atoms``; held to forces equal to the parent topology's on ``structure`` within
    ``tolerance`` (relative to the largest force) under ``coupled_input``'s interactions."""

    topology: Path
    structure: Path
    coupled_input: Path
    atoms: tuple[int, ...]
    name: str
    directory: Path
    tolerance: float
    clone_atoms: tuple[int, ...] = ()


@dataclass(frozen=True)
class IsolatedTopology:
    """A derived topology holding one copy of ``molecule`` as a moleculetype of its own, and
    what it changed: the copy's number in its row, atom type -> clone, and the largest
    force difference from the parent's, relative to the largest force."""

    topology: Path
    written: tuple[Path, ...]
    molecule: str
    copy: int
    atomtypes: dict[str, str]
    force_difference: float


class PartnerEngine(Protocol):
    """Launch, collection and compiled-input reading for a coupled partner, and the classical
    reruns, topology derivations and portable topology bundles a fit of its parameters
    takes."""

    def topology_graph(self, ctx: ToolContext, topology: Path, structure: Path,
                       context: Context) -> Reading[TopologyGraph | None]: ...

    def index_atoms(self, path: Path, group: str) -> Reading[tuple[int, ...]]: ...

    def command(self, ctx: ToolContext, request: PartnerCommandRequest) -> PartnerCommand: ...

    def collect(self, ctx: ToolContext,
                request: PartnerCollectionRequest) -> PartnerCollection: ...

    def facts(self, ctx: ToolContext, run_input: Path) -> Reading[PartnerFacts]: ...

    def rerun_input(self, coupled_input: Path, destination: Path) -> Path: ...

    def relocate_topology(self, ctx: ToolContext, topology: Path, directory: Path) -> Path: ...

    def rerun_forces(self, ctx: ToolContext, request: RerunRequest) -> Path: ...

    def isolate_moleculetype(self, ctx: ToolContext,
                             request: IsolationRequest) -> IsolatedTopology: ...

    def bundle_topology(self, ctx: ToolContext, topology: Path,
                        directory: Path) -> tuple[Path, tuple[Path, ...]]:
        """The topology and every file it includes from beside it staged in ``directory``,
        portable: (the bundle's topology, every file in it)."""
