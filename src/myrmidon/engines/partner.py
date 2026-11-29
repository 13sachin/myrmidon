"""Portable contracts for the classical partner of a coupled engine."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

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


class PartnerEngine(Protocol):
    """Launch, collection and compiled-input reading for a coupled partner."""

    def topology_graph(self, ctx: ToolContext, topology: Path, structure: Path,
                       context: Context) -> Reading[TopologyGraph | None]: ...

    def index_atoms(self, path: Path, group: str) -> Reading[tuple[int, ...]]: ...

    def command(self, ctx: ToolContext, request: PartnerCommandRequest) -> PartnerCommand: ...

    def collect(self, ctx: ToolContext,
                request: PartnerCollectionRequest) -> PartnerCollection: ...

    def facts(self, ctx: ToolContext, run_input: Path) -> Reading[PartnerFacts]: ...
