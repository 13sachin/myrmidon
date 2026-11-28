"""The QM/MM tools: select the QM region, and collect the reference dataset a force-matching
fit trains against.

Bind the public QM-region tool to trusted library resolution and engine partitioning.

The reference dataset a parameter fit trains against, collected from a stage's runs.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.lineage import stage_runs
from myrmidon.core.manifest import SelectionDefinition
from myrmidon.core.observation import Observation, failed
from myrmidon.core.simulation import QMBoundary, read_protocol
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.inputs import system_file
from myrmidon.engines.qm import PartitionRequest
from myrmidon.engines.registry import DatasetRequest, fit_adapter, qm_partitioner
from myrmidon.execution.qm_region import partition_region


class QMRegionParams(BaseModel):
    components: list[str | SelectionDefinition] = Field(default_factory=list, description=(
        "components, groups, named selections or inline definitions: "
        "{of: protein, residues: ['A:42A'], atoms: sidechain}; residue labels use the "
        "deposit's numbering. Each adds exactly its resolved atoms before raw selections"))
    boundaries: list[QMBoundary] = Field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = Field(default=None, ge=1)
    topology: str = Field(description="GROMACS topology (.top)")
    coords: str = Field(description="coordinate file (.gro)")
    selections: list[str] = Field(default_factory=list, description=(
        "expert MiMiCPy commands: 'add SEL', 'add-bound SEL', 'delete SEL', 'clear'. "
        "SEL uses 'KEYWORD is VALUE' (resname, resid, name, id) joined by and/or. "
        "resid reads the topology's residue column and is refused where the system's "
        "residue numbers are not plain integers (insertion codes): name residues by deposit "
        "label in components"))
    padding_nm: float = Field(gt=0, description=(
        "vacuum between the QM atoms and the QM cell wall, per side (nm); prepqm's default of 0 "
        "crashes CPMD; 0.3-0.5 nm is typical for an isolated-molecule Poisson solver"))
    template: str | None = Field(default=None, description="CPMD template input — prepqm -inp")
    pp_info: str | None = Field(default=None, description=(
        "pseudopotential table (element, file, ..., LMAX) — prepqm -pp, its files in CPMD's "
        "PP_LIBRARY_PATH; without it every species gets LMAX=S"))
    atomtypes_map: dict[str, str] = Field(default_factory=dict, description=(
        "atom type -> element, for a type guessed_elements shows misread — prepqm -nsa"))
    qm_group: str = Field(default="QMatoms", description="index group name for the QM atoms")
    stage: str = Field(default="qmmm", description="the coupled runs' stage (its &MIMIC PATHS)")

    @model_validator(mode="after")
    def _names_atoms(self) -> QMRegionParams:
        if not (self.selections or self.components):
            raise ValueError("name the region's atoms: selections, components or both")
        if self.boundaries and self.selections:
            raise ValueError("explicit boundaries require semantic core components "
                             "without raw commands")
        return self

    def request(self) -> PartitionRequest:
        """The call as the library's request, its components not yet resolved."""
        return PartitionRequest(topology=self.topology, coords=self.coords,
            padding_nm=self.padding_nm, components=self.components,
            selections=list(self.selections), template=self.template, pp_info=self.pp_info,
            atomtypes_map=self.atomtypes_map, boundaries=self.boundaries, charge=self.charge,
            multiplicity=self.multiplicity, qm_group=self.qm_group, stage=self.stage)


@tool(
    "qm_region",
    report_params=('coords', 'components', 'boundaries', 'charge', 'multiplicity',
                   'selections', 'padding_nm', 'template'),
    description="Select the QM region; writes the system's CPMD input, the QM index group and "
    "the selection file, and says the charge, multiplicity and electrons the selection leaves "
    "and the elements guessed for atom types the topology gives no atomic number for.",
    tags={"qmmm"}, requires=(qm_partitioner().requires if qm_partitioner() else frozenset()),
    contract=Contract(consumes={"topology": "topology", "coords": "structure",
                                "template": "cpmd_input", "pp_info": "pp_info"},
                      upstream="template",
                      produces=(Produces("cpmd_input"), Produces("index"),
                                Produces("qm_selection"))),
)
def qm_region(ctx: ToolContext, params: QMRegionParams) -> Observation:
    return partition_region(ctx, params.request())


class DatasetCollectParams(BaseModel):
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

    def sized(self, ctx: ToolContext) -> DatasetCollectParams:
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


@tool(
    "dataset_collect",
    report_params=('stage', 'fmdata', 'trajectory'),
    description="Collect the reference dataset a force_matching stage reads from a stage's "
    "runs: merged when several, aligned with their trajectories, frames counted, force "
    "outliers and near-duplicates summarised, both files hashed.",
    tags={"qmmm", "fm"},
    contract=Contract(consumes={"fmdata": ("fm_reference", "reference_dataset"),
                                "trajectory": "trajectory", "topology": "topology",
                                "coords": "structure", "selection": "qm_selection"},
                      produces=(Produces("reference_dataset"),)),
)
def dataset_collect(ctx: ToolContext, params: DatasetCollectParams) -> Observation:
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
