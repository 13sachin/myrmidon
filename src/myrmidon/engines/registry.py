"""The engines the harness drives, one adapter each.

An adapter is everything engine-blind code asks of an engine: what a system's files of its
kinds hold, how many ranks and threads a run of it takes, what its log states, how a stage
becomes a job and what a finished run wrote. A new engine brings its own package under
``engines/``, its data under ``knowledge/``, and one row in :data:`BUILT_IN`, or as a
distribution of its own one entry point of the group :data:`ENGINES`; nothing above this
layer names it.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Protocol

from myrmidon import registered
from myrmidon.config import PartitionCompute
from myrmidon.core.artifacts import Splice
from myrmidon.core.contracts import canonical
from myrmidon.core.manifest import Context, Manifest
from myrmidon.core.observable import Extracted, Series
from myrmidon.core.observation import Observation, RunProgress
from myrmidon.core.simulation import COMPILED_TERMS, Stage
from myrmidon.core.stage_run import declare_role
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.fitting import ForceMatcher
from myrmidon.engines.partner import PartnerEngine
from myrmidon.engines.process import Completed
from myrmidon.engines.qm import QMMethod, QMPartitioner
from myrmidon.engines.reading import Reading, Unread

# the roles of a run every tool asks for, by how the engines' collectors record them: the
# compressed trajectory to measure on, the one that carries forces, a coupled run's main
# program's log before its partner's, the run input and topology it was submitted on
declare_role("trajectory", "outputs", ("trajectory",), ".xtc")
declare_role("forces", "outputs", ("trajectory",), ".trr")
declare_role("energy", "outputs", ("energy",))
declare_role("log", "outputs", ("qm_log", "log"))
declare_role("structure", "outputs", ("structure",))
declare_role("run_input", "inputs", ("tpr",))
declare_role("topology", "inputs", ("topology",))

#: the entry-point group an engine's adapter is registered under, each
#: ``<engine> = "<module>:ADAPTER"``
ENGINES = "myrmidon.engines"
#: the engines that ship with the harness, each registered as an entry point of the group
#: states it; a coupled run's main program comes before its partner, so the run's account is
#: read from the main program's log
BUILT_IN = {
    "cpmd": "myrmidon.engines.mimic.adapter:ADAPTER",
    "gromacs": "myrmidon.engines.gromacs.adapter:ADAPTER",
}


@dataclass(frozen=True)
class Layout:
    """How a run divides the cores it is given: MPI ranks and threads per rank of its main
    program, ranks of a coupled partner, and why it is so."""

    ntasks: int
    cpus_per_task: int = 1
    partner_ntasks: int = 0
    why: str = ""
    findings: tuple[Finding, ...] = ()

    @property
    def cores(self) -> int:
        return (self.ntasks + self.partner_ntasks) * self.cpus_per_task


@dataclass
class StageJob:
    """A stage as its engine runs it: the job, the collector that reads it when it ends, and
    what the call that submits it records."""

    spec: object  # execution/backend.JobSpec
    kind: str
    label: str
    summary: str = ""
    meta: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


@dataclass(frozen=True)
class ObservableReader:
    """How an engine states a physical quantity of a run of its own: what of the run it
    reads, the engine's own term for it (provenance, never a name a caller writes), its unit,
    the time unit its drift is per, and (the context, the measuring call) -> what it found:
    the quantity's series over the run, or its one number (``core/observable.py::Extracted``).
    The observable registry's ``build_quantities`` names and summarises it."""

    #: what of the run it reads: its energy file, its log, its trajectory
    reads: str
    term: str
    unit: str
    series: Callable[..., Extracted]
    drift_per: str = ""
    #: whether the files of a run's segments, one after another, state it as one file does:
    #: a slope over a step count each segment starts afresh does not
    over_segments: bool = True
    #: whether it states the quantity of the stage's quantum region alone (a target named
    #: is that region, or no target)
    of_region: bool = False


@dataclass
class InputCheck:
    """What an engine says of one of its input files as it is on disk."""

    kind: str  # the kind file_check reports it as
    label: str  # how a summary names the check
    findings: list
    checked: list[str]


@dataclass
class StageRender:
    """A protocol stage's compiled values on their way into the file its engine reads."""

    stage: object  # the protocol's Stage
    values: dict
    origin: dict
    header: list[str]
    #: what the system holds, by file kind
    system: dict[str, Path] = field(default_factory=dict)


@dataclass
class StageText:
    """What a stage's file holds, what its sidecar adds, and what was noticed writing it."""

    text: str
    sidecar: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)


#: the record beside an engine's view of the system: what it was derived from, what it
#: changed and the checks that held it to the rest
VIEW_RECORD = "view.json"
#: a view's change of the ``[ atoms ]`` residue column: a residue number in it is the view's
#: own, not the deposit's
RESIDUE_NUMBERS = "resnr"


@dataclass(frozen=True)
class SystemView:
    """The system as one engine's programs read it: the approved topology (``source``), the
    file they read in its place (``topology``, the source itself when nothing needed
    changing), the columns the derivation changed and the record that states it. Atom order
    is never changed, so an atom index names the same atom in the source and the view."""

    source: Path
    topology: Path
    record: Path
    changed: tuple[str, ...] = ()
    #: the files this call wrote; empty when the view of the same topology was reused
    written: tuple[Path, ...] = ()


class ViewFailed(Exception):
    """An engine's view of the system could not be derived: the harness's fault, its message
    the engine's own cause."""


#: the error of a call that could not derive the form of the system its engine reads:
#: Myrmidon's fault, which nothing the researcher or the model says repairs
HARNESS_CONVERSION_FAILED = "HARNESS_CONVERSION_FAILED"


def view_changes(topology: Path) -> tuple[str, ...]:
    """What an engine's view changed of the system, for a file that is a view's topology (its
    record beside it names it); () for any other file."""
    import json

    record = topology.parent / VIEW_RECORD
    try:
        held = json.loads(record.read_text())
    except (OSError, ValueError):  # No data lost: a file with no readable record is no view
        return ()
    view = held.get("view") if isinstance(held, dict) else None
    if not isinstance(view, dict) or view.get("path") != topology.name:
        return ()
    return tuple(held.get("changed") or ())


#: a selection word that names residues by a topology's residue column: MDAnalysis's
#: ``resid`` and ``resnum``, MiMiCPy's ``resid``
_RESIDUE_NUMBER_WORDS = re.compile(r"\b(resid|resnum)\b", re.IGNORECASE)


def residue_number_selections(selections: list[str]) -> list[str]:
    """The selections that name residues by number: on a view whose residue column was
    numbered anew (``RESIDUE_NUMBERS`` among its changes) each names the view's residue, not
    the deposit's, and one deposit number can name two residues (``184`` and ``184A``, or two
    chains), so none is ever translated."""
    return [s for s in selections if s and _RESIDUE_NUMBER_WORDS.search(s)]


def renumbered_message(topology: str, raw: list[str]) -> str:
    """Why residue-number selections cannot be read against a renumbered view, and what
    names the same atoms on every engine."""
    return (f"{topology} numbers the system's residues anew for its engine, so the residue "
            f"numbers in {', '.join(repr(s) for s in raw)} are not the deposit's: name the "
            "residue by its deposit label (A:SER195), a subsystem or a pair, which the "
            "manifest resolves to the same atoms on every engine, or the atoms by id")


@dataclass
class EnergySeries:
    """Terms of an energy file over the run, as the engine read them: each series by the
    label it was asked by (``series``, empty when none could be read), the unit its value
    axis states ("" when none, or the terms differ in unit), the terms the file offers when
    it holds none of those asked (``available_terms``), the file the engine wrote them into
    (None when it wrote none), the process that wrote it, and the rows of it left unread."""

    series: dict[str, Series]
    proc: Completed
    unit: str = ""
    available_terms: list[str] = field(default_factory=list)
    path: Path | None = None
    unread: list[Unread] = field(default_factory=list)


@dataclass(frozen=True)
class SpliceResult:
    """A caller's engine keys set in a supplied deck as byte splices, and what the engine's
    catalog says of the keys; ``refused`` names why a key has no single place in it."""

    splices: tuple[Splice, ...] = ()
    findings: tuple[Finding, ...] = ()
    refused: str = ""


class DeckSplicer(Protocol):
    """An engine's own grammar for setting keys in a supplied deck (of file kind ``kind``)
    without touching any other byte of it."""

    kind: str

    def splice(self, content: bytes, overrides: Mapping[str, object]) -> SpliceResult: ...


@dataclass
class ProgressLog:
    """An engine's incremental parser state for one log stream."""

    value: RunProgress
    fields: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    pending: dict[str, Any] = field(default_factory=dict)
    needs_boundary: bool = False
    contiguous: bool = True
    generation: int = 0

    def begin(self, offset: int) -> None:
        """An engine header identifies a new segment of the stream."""
        self.reset()
        self.value.start_offset = offset
        self.needs_boundary = False
        self.contiguous = True

    def reset(self) -> None:
        old = self.value
        previous = old.previous
        if old.availability == "measured" or old.ns_per_day is not None:
            previous = old.model_copy(update={
                "availability": "historical", "previous": None, "attempt_id": None,
                "source": None, "projected_additional_steps": None,
            })
        self.value = RunProgress(
            attempt_id=old.attempt_id, source=old.source, segment=old.segment,
            start_offset=old.start_offset, sample_gap=old.sample_gap, previous=previous,
        )
        self.fields.clear()
        self.pending.clear()
        self.needs_boundary = True
        self.contiguous = False
        self.generation += 1


class _SystemManifest(Protocol):
    def __call__(
        self,
        ctx: ToolContext,
        files: Mapping[str, Path],
        data_dir: Path | None,
        context: Context | None,
        out: Path,
        residue_map: tuple[Path, Reading[dict[int, str]]] | None = None,
        *,
        cached_only: bool = False,
    ) -> Manifest | None: ...


@dataclass(frozen=True)
class EngineAdapter:
    """One engine as engine-blind code sees it. A capability it does not have stays None."""

    name: str
    #: job kind -> (job record, provenance label) -> measured pace and findings
    pace_readers: Mapping[str, Callable[..., tuple]] = field(default_factory=dict)
    #: the file kinds of a system this engine reads
    file_kinds: tuple[str, ...] = ()
    #: (ctx, the system's files by kind) -> the system as this engine's programs read it
    #: (:class:`SystemView`), derived and recorded once per topology; raises
    #: :class:`ViewFailed` when it cannot be derived. None: the engine reads the system's
    #: files as they are
    system_view: Callable[..., SystemView] | None = None
    #: (ctx, a ligand_parametrize call) -> what stops it before anything runs
    ligand_findings: Callable[..., list] | None = None
    #: (ctx, a ligand_parametrize call) -> (minutes, why) its charge calculation is booked for
    charge_walltime: Callable[..., tuple[int, str]] | None = None
    #: a file's suffix -> the kind a tool reads such a file of this engine's as
    input_suffixes: Mapping[str, str] = field(default_factory=dict)
    #: (files by kind, the engine's data directory, the rules to keep) -> facts by engine key
    system_facts: Callable[
        [Mapping[str, Path], Path | None, set[str] | None], Reading[dict]] | None = None
    #: (ctx, files by kind, the engine's data directory, the interpretation context or None
    #: to adopt the recorded one, where the manifest lives, (the deposit's residue map, its
    #: labels) or None) -> the system's manifest (core/manifest.py), reused while it holds
    system_manifest: _SystemManifest | None = None
    #: renderer name -> (artifact kind, filename suffix)
    renders: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    #: (values, origin of each, header lines) -> the file's text
    render: Callable[[dict, dict, list[str]], str] | None = None
    #: a file it renders -> its values, keyed as the input set keys them; an engine that
    #: reads its files back states key_form too
    read_values: Callable[[Path], dict[str, str]] | None = None
    #: a key as written -> the key as the engine reads it
    key_form: Callable[[str], str] | None = None
    #: a key its read_values gives -> the section of its input the key is in ("" for a key
    #: of a flat input); None: every key of its input is flat
    key_section: Callable[[str], str] | None = None
    #: a stage's values -> its file, where the engine adds to them what the system holds
    stage_text: Callable[[StageRender], StageText] | None = None
    #: an engine key as a caller spells it -> whether this engine reads it
    reads_key: Callable[[str], bool] | None = None
    #: (ctx, the rendered file, the system's files by kind, the stage's directory, the stage's
    #: name, warnings allowed, system identity to check or None) -> an observation holding
    #: the compiled run input, or None when a required system file is missing
    compile_run_input: Callable[
        [ToolContext, Path, dict[str, Path], Path, str, int, dict | None],
        Observation | None] | None = None
    #: the fixed names its logs go by: a run that died before its banner says so nowhere else
    log_names: tuple[str, ...] = ()
    #: the files its log's reader takes from beside the log, by name
    log_companions: tuple[str, ...] = ()
    #: a log it wrote -> (the report values read from the files beside it, with what was
    #: not read; the file they came from, None when there is none)
    companion_values: Callable[[Path], tuple] | None = None
    #: a log's text -> whether this engine wrote it
    is_log_text: Callable[[str], bool] | None = None
    #: a file -> whether it is this engine's log, read from its head
    is_log: Callable[[Path], bool] | None = None
    #: a log's text -> what it states, by fact key
    run_facts: Callable[[str], Reading[dict]] | None = None
    #: a log it wrote -> run_facts with what the files beside it add (the system's atom
    #: count, say); run_facts of its text where unset
    log_facts: Callable[[Path], Reading[dict]] | None = None
    #: fact key -> (how a report labels it, its unit), in the order a report states them
    fact_labels: Mapping[str, tuple[str, str]] | None = None
    #: "<stage kind> <ensemble>" or "<stage kind>" -> the fact keys a report states first of
    #: such a run: what says whether it did what its stage asks
    headline: Mapping[str, tuple[str, ...]] | None = None
    #: "ps" | "steps" -> the fact keys that state how far a run got, in that unit
    progress: Mapping[str, tuple[str, ...]] | None = None
    #: a job record -> the file its run wrote its account into; None when there is none
    run_log: Callable[[object], Path | None] | None = None
    pace_slowdown: Callable[[Mapping], float] | None = None
    gpu_layout: Callable[[Stage, PartitionCompute, Mapping], Layout] | None = None
    #: (cores, system facts) -> the ranks and threads a run takes on them
    resolve_layout: Callable[[int, Mapping[str, object]], Layout] | None = None
    #: (ctx, request) -> matched snapshots cut from a run this engine's stage left
    cut_snapshots: Callable[..., object] | None = None
    #: Read the submitted binary, its compile inputs and the log independently of sidecars.
    run_records: Callable[[ToolContext, Mapping[str, Path]], Reading[dict]] | None = None
    #: (ctx, compiled input) -> actual numeric atom identity and box, with unread evidence
    compiled_atom_identity: Callable[..., Reading[dict | None]] | None = None
    #: additional source-role inputs required and accepted by the snapshot reader
    snapshot_inputs: tuple[str, ...] = ()
    #: companion parameter names required to extract one matched configuration
    snapshot_files: tuple[str, ...] = ()
    #: executable input artifact kinds that identify this engine in a recorded submission
    run_input_kinds: tuple[str, ...] = ()
    #: a compiled run input a seed may supply in place of its source deck
    compiled_input_kind: str = ""
    #: additional names the engine accepts for a seed's input role
    seed_aliases: tuple[str, ...] = ()
    #: the keys of its run input that state how long a run goes, as its catalog spells them:
    #: a lock on one locks the stage's length
    length_keys: tuple[str, ...] = ()
    #: trajectory formats that store physical timestamps without an external clock
    stored_time_suffixes: tuple[str, ...] = ()
    #: (a stage's inputs by kind, the stage) -> the facts its layout is resolved from
    layout_facts: Callable[..., Reading[dict]] | None = None
    #: (ctx, spec, stage, the inputs prepared for it, a run asked to continue?) -> what else
    #: its run reads, by kind, from the run it starts from and the system
    stage_inputs: Callable[..., tuple[dict, list[Finding]]] | None = None
    #: (ctx, stage, inputs by kind, walltime, extend_ps, continuing, rules=the researcher's
    #: locks) -> what stops or is worth saying of the run
    job_findings: Callable[..., list] | None = None
    #: (ctx, stage, inputs, layout, cores, extend_ps, continuing, frames) -> (minutes, why)
    #: its run is booked for
    size_walltime: Callable[..., tuple] | None = None
    #: (ctx, stage, inputs by kind, layout, run request) -> the job, single, coupled or batch
    build_job: Callable[..., StageJob] | None = None
    #: (ctx, a log it wrote) -> its log read into typed facts, with whether the run is clean
    diagnose: Callable[[ToolContext, Path], Observation] | None = None
    #: (ctx, trajectories in order, the joined file, continuous) -> the finished process
    #: that joined them. The default for continuous depends on the engine.
    join_trajectories: Callable[[ToolContext, list[Path], Path, bool], Completed] | None = None
    #: (a trajectory it wrote) -> each frame's time in ps on the run's clock, for an engine
    #: whose frames are not stamped with the run's time; such a stage's trajectory is read
    #: through join_trajectories even when it has one segment. None: the stamps are the time
    frame_times: Callable[[Path], Reading[list[float] | None]] | None = None
    #: (ctx, a run input, a structure of its atoms, the .pdb to write) -> that structure with
    #: the run input's bonds, for a reader that cannot take the run input; None when not written
    bonded_structure: Callable[..., Reading[Path | None]] | None = None
    #: (ctx, a stage's run) -> the file analysis reads the stage's atoms, bonds and charges
    #: from: its run input, or the system's topology where the run input holds them altered;
    #: None, with the reason unread, when the engine cannot name it
    analysis_topology: Callable[..., Reading[Path | None]] | None = None
    #: a file's suffix -> the format MDAnalysis reads such a file of this engine's in as a
    #: topology, where MDAnalysis takes the suffix for another format
    topology_formats: Mapping[str, str] = field(default_factory=dict)
    #: (ctx, an energy file, its terms by label, the directory to write in) -> those terms'
    #: series, read from the file the engine wrote them into
    energy_series: Callable[..., EnergySeries] | None = None
    #: (ctx, an energy file) -> the labels of the terms it holds, in the engine's order, with
    #: what could not be read
    energy_terms: Callable[..., Reading[list[str]]] | None = None
    #: (a log it wrote) -> each per-step series its log, and the files its reader takes
    #: beside it, state: name -> (the series, its unit)
    log_series: Callable[[Path], dict[str, tuple[Series, str]]] | None = None
    #: recorded job kind -> reader of the attempt's bounded complete log lines
    live_histories: Mapping[str, Callable[..., dict]] = field(default_factory=dict)
    #: recorded submission -> declared log, coordinate streams, input and supported quantities
    live_sources: Callable[..., dict] | None = None
    #: By suffix, a bounded buffer -> record starts, exclusive end and coordinate frames
    #: (record index, step, stored time in ps, positions and box vectors in nm).
    live_frames: Mapping[str, Callable[..., tuple[list[int], int, Iterator[tuple]]]] = field(
        default_factory=dict)
    #: (ctx, an input file as the call named it, the file, the run input it pairs with, the
    #: researcher's locks) -> what the engine says of it as it is on disk; None for a file
    #: that is not its own
    input_findings: Callable[..., InputCheck | None] | None = None
    #: (a topology) -> the force field it includes, as a system fact; None when it names none
    forcefield: Callable[[Path], object] | None = None
    #: every finding its checks of an input as it is on disk can raise, with its sources
    checks: tuple = ()
    #: the file kinds a stage's run of this engine reads
    run_reads: tuple[str, ...] = ()
    #: Typed quantum-region partitioning, absent for engines without that capability.
    qm: QMPartitioner | None = None
    partner: PartnerEngine | None = None
    #: Typed force matching: reference datasets and parameter fits against them.
    force_matcher: ForceMatcher | None = None
    #: the QM part's potentials evidence and its stages' pricer
    qm_method: QMMethod | None = None
    #: (ctx) -> the potentials installed where this engine's launches look for them, each as
    #: its file states it: {library_path, entries, unread}
    list_pseudopotentials: Callable[[Any], dict[str, Any]] | None = None
    #: (ctx, query) -> the force fields installed beside this engine and, for one named, its
    #: residue and terminus entries: {forcefields, forcefield, residues, n_termini, c_termini,
    #: unread}
    list_forcefields: Callable[..., dict[str, Any]] | None = None
    #: (system index or None, partition index, output path) -> the derived stage index
    stage_index: Callable[..., Path] | None = None
    #: (regime, system facts) -> requirements this engine cannot execute without
    system_requirements: Callable[..., list] | None = None
    #: (ctx, stage, frames asked) -> the frames a run of a scan stage computes; None for a
    #: stage that is no scan
    scan_frames: Callable[..., tuple[list | None, list[Finding]]] | None = None
    #: (a manifest, the restraint requests: (label, atoms asked or None, target's atoms, the
    #: force constant stated or None)) -> the switches and generated rows that hold exactly them
    restraint_plan: Callable[..., object] | None = None
    #: (topology, include search paths, the plan, the stage directory, name) -> ([a topology
    #: derived to include the plan's generated rows, the files of those rows], why none)
    write_restraints: Callable[..., tuple] | None = None
    #: (ctx, spec, stage, the structure it starts from, the researcher's locks) -> what stops
    #: the stage's render
    prepare_findings: Callable[..., list] | None = None
    #: how this engine sets a caller's keys in a supplied deck by recorded splices
    splicer: DeckSplicer | None = None
    #: (ctx, ligand_parametrize's parameters) -> a small molecule as this engine reads it: its
    #: coordinates, molecule file, topology and heavy-atom restraints
    parametrize_ligand: Callable[..., object] | None = None
    #: (ctx, system_build's parameters) -> a system built from a structure and its
    #: components: topology, box, solvent, ions and index, every completed step's files
    #: returned when a later one fails
    build_system: Callable[..., object] | None = None
    #: an observable's property -> how a run of this engine states it; None for a property
    #: its runs state nowhere of their own
    observable_reader: Callable[[str], ObservableReader | None] | None = None
    #: (a job, its outcome: execution/simulated.py) -> the exit code of a run with that
    #: outcome, its files written where the engine's collectors read them, marked
    #: synthetic; None for a job that is not this engine's
    simulate: Callable[..., int | None] | None = None

    @property
    def seed_roles(self) -> tuple[str, ...]:
        """The names a supplied file can use for an executable input of this engine."""
        return (*self.seed_aliases, *self.run_input_kinds)


@cache
def adapters() -> tuple[EngineAdapter, ...]:
    """Every registered engine's adapter: those that ship with the harness in the table's
    order, then each an installed distribution registers, in name order."""
    return tuple(entry.load() for entry in registered(ENGINES, BUILT_IN).values())


def adapter(engine: str) -> EngineAdapter:
    """The adapter of the engine named; KeyError for one this harness does not drive."""
    return registered(ENGINES, BUILT_IN)[engine].load()


def compiled_seed(stage: Stage) -> bool:
    """Whether an engine reads a compiled input that the stage supplies."""
    return stage.seed is not None and any(
        engine.compiled_input_kind and stage.seed.deck(engine.compiled_input_kind) is not None
        for engine in adapters())


def seed_problem(stage: Stage) -> str:
    """Why the stage cannot use its supplied files, or an empty string when it can."""
    if stage.seed is None:
        return ""
    roles = [file.role for file in stage.seed.files if file.role != "companion"]
    engines = adapters()
    compiled = tuple(engine.compiled_input_kind for engine in engines
                     if engine.compiled_input_kind)
    if set(roles) - {role for engine in engines for role in engine.seed_roles}:
        ordered = sorted(engines, key=lambda engine: not engine.compiled_input_kind)
        decks = [role for engine in ordered for role in engine.seed_roles if role not in compiled]
        return f"a seed's files are {', '.join((*decks, *compiled))} or companion"
    if not roles and stage.kind == "task":
        deck = next((role for engine in engines if engine.compiled_input_kind
                     for role in engine.run_input_kinds if role != engine.compiled_input_kind), "")
        detail = f" ({deck} or a QM input)" if deck else ""
        return f"stage {stage.name}: a task states its engine operation in a seed's deck{detail}"
    if len(roles) != len(set(roles)):
        return "a seed holds at most one deck of each engine"
    for engine in engines:
        supplied = [role for role in roles if role in engine.seed_roles]
        if len(supplied) > 1:
            if engine.compiled_input_kind in supplied:
                deck = next(role for role in supplied if role != engine.compiled_input_kind)
                return (f"a seed's {engine.compiled_input_kind} is compiled from an {deck}: "
                        "supply one or the other")
            return "a seed holds at most one deck of each engine"
    kind = next((canonical(role) for role in roles if canonical(role) in compiled), "")
    if not kind:
        if stage.regime != "mm" and stage.qm_region is None:
            return f"stage {stage.name}: a {stage.regime} stage names its QM region: qm_region"
        return ""
    said = []
    if stage.starts_from or stage.parameters_from:
        said.append("a compiled seed carries its own initialization and parameters")
    quantum = [engine for engine in engines if engine.qm is not None and engine.seed_roles]
    qm_input = f"{quantum[0].name.upper()} input" if len(quantum) == 1 else "quantum input"
    if stage.qm_region is not None:
        said.append(f"a compiled seed's QM region is its own {qm_input}'s")
    coupled = any(role in engine.seed_roles for engine in quantum for role in roles)
    if coupled != (stage.regime != "mm"):
        said.append(f"a compiled seed is coupled exactly when it carries a {qm_input} "
                    f"beside its {kind}; this one is {stage.regime}")
    stated = [key for key in COMPILED_TERMS if getattr(stage, key) is not None]
    if stated or stage.restraints:
        said.append("a compiled seed states its operation in its own files: "
                    f"{', '.join(stated or ['restraints'])} cannot be held to it")
    return f"stage {stage.name}: " + "; ".join(said) if said else ""


def validate_stage_seed(stage: Stage) -> Stage:
    """Hold stage input to the supplied-file roles the registered engines can read."""
    if problem := seed_problem(stage):
        raise ValueError(problem)
    return stage


def rendered_files() -> dict[str, tuple[str, str]]:
    """The artifact kind and suffix each registered renderer writes."""
    return {name: output for a in adapters() for name, output in a.renders.items()}


def adapter_rendering(renders: str) -> EngineAdapter | None:
    """The adapter that renders this kind of input file; None for a kind none renders."""
    return next((a for a in adapters() if renders in a.renders), None)


def renderer_of(path: Path) -> str | None:
    """The renderer whose files carry this file's suffix; None for a suffix no engine
    renders."""
    return next((name for a in adapters() for name, (_, suffix) in a.renders.items()
                 if suffix == path.suffix), None)


def adapter_running(engines: list[str]) -> EngineAdapter | None:
    """The adapter that runs a stage told to these engines: a coupled stage's main program."""
    return next((a for a in adapters() if a.name in engines and a.build_job), None)


def live_sources(record) -> dict:
    """Declare the sources of this submitted command before any output needs to exist."""
    kind = record.meta.get("kind")
    for engine in adapters():
        if isinstance(kind, str) and kind in engine.live_histories and engine.live_sources:
            return engine.live_sources(record)
    return {}


def live_history(record, *, log_text: str, header: str, offset: int) -> dict:
    """Read pinned complete log lines from one verified submission."""
    kind = record.meta.get("kind")
    for engine in adapters():
        if isinstance(kind, str) and (read := engine.live_histories.get(kind)):
            return read(record, log_text=log_text, header=header, offset=offset)
    return {"available": False, "reason": "This job kind has no live log reader.",
            "step_ps": None, "frame_clock": None, "series": {}, "inner": None, "warnings": {}}


def adapters_reading(kinds: set[str] | Mapping[str, object]) -> Iterator[EngineAdapter]:
    """The adapters that read at least one of these file kinds."""
    return (a for a in adapters() if set(a.file_kinds) & set(kinds))


def kind_of_input(path: Path) -> str | None:
    """The kind a tool reads this file as, by the suffix an engine reads it under; None for a
    file no engine reads by its suffix."""
    return next((a.input_suffixes[path.suffix.lower()] for a in adapters()
                 if path.suffix.lower() in a.input_suffixes), None)


def topology_format(path: Path) -> str | None:
    """The format MDAnalysis reads this file in as a topology, as the engine that writes such
    files declares it; None where MDAnalysis's own choice by the suffix stands."""
    return next((a.topology_formats[path.suffix.lower()] for a in adapters()
                 if path.suffix.lower() in a.topology_formats), None)


def adapter_owning(path: Path) -> EngineAdapter | None:
    """The adapter whose engine reads files of this suffix, for a file no stage's run names;
    None for a suffix no engine reads."""
    return next((a for a in adapters() if path.suffix.lower() in a.input_suffixes), None)


def adapter_of_log(text: str) -> EngineAdapter | None:
    """The adapter whose engine wrote this log text; None for a log no engine claims."""
    return next((a for a in adapters() if a.is_log_text and a.is_log_text(text)), None)


def adapter_of_file(path: Path) -> EngineAdapter | None:
    """The adapter whose engine wrote this file, by its name or what it says; None for a file
    no engine claims."""
    named = next((a for a in adapters() if path.name in a.log_names), None)
    return named or adapter_of_log(path.read_text(errors="replace"))


def adapter_with(capability: str) -> EngineAdapter | None:
    """The first adapter that has this capability (a field of :class:`EngineAdapter`); None
    where no engine here has it."""
    return next((a for a in adapters() if getattr(a, capability)), None)


def observable_reader(name: str, engine: EngineAdapter | None, reads: str
                      ) -> ObservableReader | None:
    """How a run of ``engine`` states the property ``name``; with no engine named, how the
    first engine that reads it from ``reads`` does. None where no engine states it of such a
    run."""
    if engine is not None:
        return engine.observable_reader(name) if engine.observable_reader else None
    return next((r for a in adapters() if a.observable_reader
                 and (r := a.observable_reader(name)) is not None and r.reads == reads), None)


def run_kinds() -> frozenset[str]:
    """The file kinds a stage's run reads, under any engine: what its preparation wrote
    that no run reads (sidecars, provenance) is no input of it."""
    return frozenset(k for a in adapters() for k in a.run_reads)


def qm_partitioner() -> QMPartitioner | None:
    """The available quantum-region capability, without string-based member dispatch."""
    return next((engine.qm for engine in adapters() if engine.qm is not None), None)


def force_matcher() -> ForceMatcher | None:
    """The available force-matching capability, found by its type."""
    return next((engine.force_matcher for engine in adapters()
                 if engine.force_matcher is not None), None)
