"""A QM region before its run: public QM-region requests resolved into trusted engine
capability inputs, the chemistry the generated stages leave open, the region's extent, and
each coupled stage's QM charge derived from its atoms' topology charges (never inferred for a
region cut by a covalent boundary); and the reference dataset a force-matching fit trains
against, collected from a QM/MM stage's runs."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.lineage import stage_runs
from myrmidon.core.manifest import SelectionDefinition, selection_key
from myrmidon.core.observation import Observation, failed
from myrmidon.core.simulation import (
    QMBoundary,
    SimulationSpec,
    Stage,
    charge_lock,
    read_protocol,
    selection_words,
)
from myrmidon.core.tool import ToolContext, precheck, recorded
from myrmidon.core.workspace import Workspace
from myrmidon.engines.facts import system_facts, system_requirements
from myrmidon.engines.inputs import resolve_in_ws, system_file
from myrmidon.engines.qm import (
    PartitionPreparation,
    PartitionRequest,
    QMSelection,
    RegionQuestions,
    ResolvedBoundary,
    SelectionEvidence,
)
from myrmidon.engines.registry import DatasetRequest, fit_adapter, qm_partitioner


def resolved(request: PartitionRequest, resolution: QMSelection) -> PartitionRequest:
    """A request bound to the atoms its components resolved to: their selection commands
    before its own raw ones, the rest of the request as stated."""
    out = request.model_copy(update={"selections": [*resolution.commands,
                                                    *request.selections]})
    out._resolution = resolution
    return out


def region_selections(ctx: ToolContext, topology: str, coords: str,
                      names: list[str | SelectionDefinition],
                      boundaries: list[QMBoundary] = ()
                      ) -> QMSelection:
    """(the selection commands the named atoms come to, why a name does not resolve, what
    each name resolved to): the atoms the protocol pinned for each name, else the ones the
    manifest of these files resolves it to, held to these files' own layout and taken in by
    their ordinals, in the partitioning engine's words."""
    from myrmidon.analysis.selection import (
        SelectionFinding,
        protocol_manifest,
        protocol_selection,
        resolve,
        same_layout,
        union,
    )
    from myrmidon.engines.facts import system_manifest

    names = [SelectionDefinition.model_validate(n) if isinstance(n, dict) else n for n in names]
    if not names:
        return QMSelection()
    engine = qm_partitioner()
    if engine is None:
        return QMSelection(unresolved=[f"{n}: no engine here selects a QM region" for n in names])
    files = {"topology": resolve_in_ws(ctx, topology), "structure": resolve_in_ws(ctx, coords)}
    here = system_manifest(ctx, files)
    spec = read_protocol(ctx.workspace)
    manifest = protocol_manifest(ctx, spec) if spec is not None else here
    if manifest is None or here is None:
        return QMSelection(unresolved=[f"{n}: no manifest of these files to resolve it in"
                                       for n in names])
    if not same_layout(manifest, here):
        return QMSelection(unresolved=[f"{n}: {topology} does not lay its atoms out as the "
                                       "system's manifest does" for n in names])
    unresolved, found_all, resolved = [], [], {}
    for name in names:
        found = (protocol_selection(ctx, spec, name, manifest) if spec is not None
                 else resolve(manifest, name, ws=ctx.workspace))
        if isinstance(found, SelectionFinding):
            unresolved.append(f"{name}: {found.message}")
            continue
        found_all.append(found)
        resolved[selection_key(name)] = SelectionEvidence(
            found.digest, found.manifest, list(found.findings))
    # each atom once: prepqm takes an atom added twice into the region twice
    spans = (union(manifest, found_all, "+".join(selection_key(n) for n in names)).spans
             if found_all else [])
    pairs = []
    for boundary in boundaries:
        endpoints = []
        for endpoint in (boundary.core, boundary.cap):
            name = endpoint.selection()
            found = (protocol_selection(ctx, spec, name, manifest) if spec is not None
                     else resolve(manifest, name, ws=ctx.workspace))
            if isinstance(found, SelectionFinding) or sum(b - a + 1 for a, b in found.spans) != 1:
                unresolved.append(f"{endpoint.words()}: boundary endpoint must resolve to one atom")
                continue
            endpoints.append(found.spans[0][0])
            resolved[selection_key(name)] = SelectionEvidence(
                found.digest, found.manifest, list(found.findings))
        if len(endpoints) == 2:
            pairs.append(ResolvedBoundary(*endpoints))
    atoms = tuple(i for a, b in spans for i in range(a, b + 1))
    return QMSelection(engine.atom_selections(spans), unresolved, resolved,
                       atoms, tuple(pairs), manifest)


@recorded("qm_region", requires=lambda: qm_partitioner().requires if qm_partitioner()
          else frozenset(),
          contract=Contract(consumes={"topology": "topology", "coords": "structure",
                                      "template": "cpmd_input", "pp_info": "pp_info"},
                            upstream="template",
                            produces=(Produces("cpmd_input"), Produces("index"),
                                      Produces("qm_selection"))))
def partition_region(ctx: ToolContext, request: PartitionRequest) -> Observation:
    """The QM region a request names partitioned by the engine that selects one: its
    components resolved against the system's manifest first, the system's facts checked."""
    engine = qm_partitioner()
    selection = region_selections(ctx, request.topology, request.coords, request.components,
                                  request.boundaries)
    if selection.unresolved:
        return failed("QM_COMPONENT_UNRESOLVED",
                      f"cannot select {'; '.join(selection.unresolved)}",
                      "name those atoms in selections, or give components the system's "
                      "manifest names",
                      summary=f"cannot select {'; '.join(selection.unresolved)}: name those "
                      "atoms as selections")
    if engine is None:
        return failed("QM_PARTITION_UNAVAILABLE", "no engine here partitions a QM region")
    facts = system_facts({"structure": resolve_in_ws(ctx, request.coords)})
    precheck(ctx, [*facts.findings("system"), *system_requirements("qmmm", facts.value)])
    return engine.partition_qm(ctx, resolved(request, selection))


def preparation_request(ctx: ToolContext, spec: SimulationSpec, stage: Stage,
                        structure: str | None, topology: str | None,
                        rules: Iterable = ()) -> PartitionPreparation:
    """Resolve current and prior semantic selections before engine preparation chooses reuse."""
    engine = qm_partitioner()
    if not structure or not topology or stage.qm_region is None or engine is None:
        return PartitionPreparation(spec, stage, structure, topology, QMSelection(),
                                    rules=tuple(rules))
    selection = region_selections(ctx, topology, structure, stage.qm_region.components,
                                  stage.qm_region.boundaries)
    previous = {}
    for event in ctx.workspace.ledger.events():
        if event.tool == engine.tool and event.ok and event.kind == "call":
            previous[event.event_id] = region_selections(
                ctx, topology, structure, event.params.get("components") or [],
                [QMBoundary.model_validate(b) for b in event.params.get("boundaries", [])])
    return PartitionPreparation(spec, stage, structure, topology, selection, previous,
                                tuple(rules))


def open_chemistry(ws: Workspace, stages: list[Stage], rules: list,
                   selected_for: str | None = None) -> RegionQuestions:
    """Ask the partition capability about chemistry the generated stages and the researcher's
    lock ``rules`` leave open."""
    engine = qm_partitioner()
    generated = [stage for stage in stages if not (stage.seed and stage.seed.compiled)]
    return (engine.open_chemistry(ws, generated, rules, selected_for)
            if engine else RegionQuestions())


def atoms_extent_bohr(structure: Path, ordinals: Iterable[int]
                      ) -> tuple[float, float, float] | None:
    """The extent along x, y and z, in bohr, of these 1-based atoms of a coordinate file
    (MDAnalysis reads it); None when it cannot be read or holds none of them."""
    import MDAnalysis as mda
    import numpy as np

    atoms = sorted(set(ordinals))
    try:
        positions = mda.Universe(str(structure)).atoms.positions
    except (OSError, ValueError, IndexError):
        return None
    if not atoms or atoms[-1] > len(positions):
        return None
    span = np.ptp(positions[np.array(atoms) - 1], axis=0) / 0.529177210903  # Å per bohr
    return float(span[0]), float(span[1]), float(span[2])


def region_charges(ctx: ToolContext, spec: SimulationSpec, rules: list,
                   derived: dict[str, int]) -> tuple[list[str], dict[str, tuple[int, str]]]:
    """Each coupled stage's QM region charge the stage leaves unstated, as the sum of the
    topology charges of the atoms its components resolved to (each atom once), set on the
    stage: (the questions for a region whose sum is unknown or no integer, a region that cuts
    a molecule's charge distribution; each charge derived, by its path, with its words). A
    charge an earlier derivation set (``derived``, by its path) is derived again from the
    system as it is now, unless the researcher's ``rules`` lock one: a revision keeps no
    charge an older topology gave."""
    from myrmidon.analysis.selection import protocol_manifest, protocol_selection, union
    from myrmidon.core.manifest import ResolvedSelection

    manifest = protocol_manifest(ctx, spec)

    def charge(names: list[str]) -> float | None:
        if manifest is None:
            return None
        found = [protocol_selection(ctx, spec, n, manifest) for n in names]
        if not all(isinstance(f, ResolvedSelection) for f in found):
            return None  # a name that resolves to no atoms: the question is asked
        return union(manifest, found, "+".join(selection_key(n) for n in names)).charge

    asked: list[str] = []
    made: dict[str, tuple[int, str]] = {}
    for stage in spec.stages:
        if stage.seed and stage.seed.compiled:  # its QM region is its own CPMD input's
            continue
        region = stage.qm_region
        path = f"{stage.name}.qm_region.charge"
        if region is None:
            continue
        locked = charge_lock(rules, stage.name)
        # a derived charge is read again when the stage still holds it, and gone when the
        # stage states a charge of its own or the researcher locks one
        if path in derived and (derived[path] == region.charge or locked is not None):
            region.charge = None
        if region.charge is None and isinstance(locked, int):
            region.charge = locked  # the researcher's
        if region.boundaries:
            if region.charge is None:
                asked.append(f"What is stage {stage.name}'s physical QM charge "
                             "for its explicit covalent boundary?")
            if region.multiplicity is None:
                asked.append(f"What is stage {stage.name}'s physical spin multiplicity "
                             "for its explicit covalent boundary?")
            continue
        if region.charge is not None:
            continue
        total = charge(list(region.components))
        if total is None or abs(total - round(total)) > 1e-3:
            asked.append(f"What is stage {stage.name}'s QM region charge? (its atoms' "
                         "topology charges " + ("sum to no integer" if total is not None
                                                else "are not all read") + ")")
            continue
        region.charge = round(total)
        names = [n if isinstance(n, str) else selection_words(n)
                 for n in region.components]
        made[path] = (region.charge, f"stage {stage.name}'s QM region carries charge "
                      f"{region.charge}, the sum of the topology charges of {', '.join(names)}")
    return asked, made


class DatasetCollectRequest(BaseModel):
    """The reference dataset a force-matching fit trains against."""

    stage: str = Field(default="", description="the reference stage: its collected runs' reference "
                       "data and trajectories, merged when there are several")
    fmdata: list[str] = Field(default_factory=list, description="reference force files in place "
                              "of a stage's, in order")
    trajectory: list[str] = Field(default_factory=list, description="the matching trajectories, "
                                  "in the same order")
    topology: str | None = Field(default=None, description="default: the system's")
    coords: str | None = Field(default=None, description="default: the system's structure")
    selection: str | None = Field(default=None, description="the QM selection file; default: "
                                  "the one qm_region wrote")
    check_frames: int = Field(default=20, ge=1, description="frames to spot-check for alignment")
    align_if_desynced: bool = Field(default=True, description="when frames and forces have "
                                    "drifted apart, register an index-aligned pair instead: the "
                                    "fit refuses a pair that is not")
    monitor_pairs: dict[str, list[int]] = Field(
        default_factory=dict, description="named atom pairs to track per frame, by global atom "
        "id as the dataset stores them; distances in Å. A reprocessed or aligned dataset stores "
        "its QM atoms in its own record order, so a first-shell pair reading 8-13 Å names the "
        "wrong atoms")
    cpmd_logs: list[str] = Field(default_factory=list, description="logs of the generating runs, "
                                 "for temperature and SCF health per segment; default: the "
                                 "stage's")
    duplicate_rmsd_a: float = Field(default=0.05, gt=0, description="QM RMSD (Å) below which "
                                    "consecutive frames count as near-duplicates")
    output_stage: str = Field(default="fm", description="where the dataset is written")

    def sized(self, ctx: ToolContext) -> DatasetCollectRequest:
        """The call with what it left to the ledger named: the stage's runs' files and the
        system's, so each is recorded as what the dataset was collected from."""
        spec = read_protocol(ctx.workspace)
        runs = stage_runs(ctx.workspace, self.stage) if self.stage else []

        def of_runs(role: str) -> list[str]:
            return [a.path for outputs, _ in runs for a in outputs if a.role == role]

        def system(kind: str, given: str | None) -> str | None:
            return given or (system_file(ctx, spec, kind, self.stage or None)
                             if spec is not None else None)

        return self.model_copy(update={
            "fmdata": self.fmdata or of_runs("fm_reference"),
            "trajectory": self.trajectory or of_runs("trajectory"),
            "cpmd_logs": self.cpmd_logs or of_runs("qm_log"),
            "topology": system("topology", self.topology),
            "coords": system("structure", self.coords),
            "selection": system("qm_selection", self.selection)})


@recorded("dataset_collect", contract=Contract(
    consumes={"fmdata": ("fm_reference", "reference_dataset"), "trajectory": "trajectory",
              "topology": "topology", "coords": "structure", "selection": "qm_selection"},
    produces=(Produces("reference_dataset"),)))
def collect_dataset(ctx: ToolContext, params: DatasetCollectRequest) -> Observation:
    """The reference dataset a force_matching stage reads, collected from a stage's runs (or
    the files named) by the engine that fits: merged when several, aligned with their
    trajectories, frames counted, force outliers and near-duplicates summarised."""
    if params.stage and not stage_runs(ctx.workspace, params.stage):
        return failed("STAGE_RUN_NOT_COLLECTED", f"no run of stage {params.stage} has been "
                      "collected", "fmdata and trajectory in place of the stage's runs")
    missing = [name for name, value in (("fmdata", params.fmdata),
                                        ("trajectory", params.trajectory),
                                        ("topology", params.topology), ("coords", params.coords),
                                        ("selection", params.selection)) if not value]
    if missing:
        return failed("DATASET_INPUT_MISSING", f"a dataset needs its {', '.join(missing)}",
                      f"{', '.join(missing)}, or stage: the stage whose runs wrote them")
    return fit_adapter().collect_dataset(ctx, DatasetRequest(
        reference_files=params.fmdata, trajectory=params.trajectory, topology=params.topology,
        coords=params.coords, selection=params.selection, stage=params.output_stage,
        check_frames=params.check_frames, align_if_desynced=params.align_if_desynced,
        monitor_pairs=params.monitor_pairs, run_logs=params.cpmd_logs,
        duplicate_rmsd_a=params.duplicate_rmsd_a))
