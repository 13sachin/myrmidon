"""Every observable through one verb: a deliverable as the mandate states it, or an
Observable the call states (a property, its subsystems, the stage), resolved and measured on
the files that stage's run wrote (analysis/measure.py)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from myrmidon.analysis.measure import execute_measurement, resolve_measurement
from myrmidon.analysis.observables import schema_words
from myrmidon.analysis.series import DEFAULT_STATISTICS
from myrmidon.core.contracts import Contract
from myrmidon.core.observable import Align, AtomFilter, Observable, Statistic, Window
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.registry import ObservableReader


class MeasureParams(BaseModel):
    """One measurement in physical terms: a deliverable the mandate names, or a property of
    the subsystems named over a stage's run or over the files named. A field the schema does
    not have is refused, never measured without: a superposition or a second subsystem
    left out is another number."""

    model_config = ConfigDict(extra="forbid")

    deliverable: str | None = Field(
        default=None, description="a deliverable the mandate names: measured as approved — "
        "its subsystems, superposition and statistics from the mandate, over the files its "
        "stage's run wrote, found in the ledger")
    stage: str = Field(default="", description="the stage whose run is measured (with property); "
                       "a deliverable's is its own")
    property: str = Field(default="", description="what to measure: " + schema_words())
    target: str = Field(default="", description="the subsystem measured: a component, group or "
                        "selection of the system's manifest, resolved as a deliverable's is")
    reference_subsystem: str = Field(default="", description="the second subsystem of a "
                                     "relation between two (min_distance, contacts, rdf)")
    atoms: AtomFilter | None = Field(default=None, description="the atoms of every subsystem "
                                     "measured: heavy (default), backbone, ca, all")
    align_to: Align | None = Field(default=None, description="rmsd, rmsf: the subsystem and "
                                   "atoms every frame is superposed on")
    reference_state: str = Field(default="", description="rmsd, rmsf: the state superposed "
                                 "to: stage_start, a stage's name, minimised, or a structure "
                                 "file")
    pairs: dict[str, tuple[int, int]] = Field(
        default_factory=dict, description="pair_distance: label -> (atom, atom), 1-based "
        "serials as in the structure file, e.g. {'C1-O1': [1, 2]}")
    cutoff_angstrom: float = Field(default=4.0, gt=0.0, description="contacts: the heavy-atom "
                                   "or atom-pair distance cutoff in Å")
    statistics: list[Statistic] = Field(default_factory=list, description="how its series "
                                        "is summarised, as a deliverable's are; unset: "
                                        + ", ".join(DEFAULT_STATISTICS))
    window: Window | None = Field(default=None, description="the part of the stage's run "
                                  "summarised: {last_ps} or {from_ps}; unset: the whole run")
    selection: str = Field(default="", description="a file with no manifest of its own: the "
                           "MDAnalysis selection measured (e.g. 'resname LIG and not name "
                           "H*'); a system's subsystems are named by target")
    structure: str | None = Field(default=None, description="topology-bearing file "
                                  "(.tpr/.gro/.pdb); a stage's is its run's .tpr")
    trajectory: str | None = Field(default=None, description="trajectory file (.xtc/.trr); "
                                   "a stage's is what its run wrote")
    reference_structure: str | None = Field(
        default=None, description="rmsd, rmsf over files named: a structure of the same atoms "
        "the frames are superposed to and measured from")
    reference: str | None = Field(
        default=None, description="pair_distance: a second trajectory of the same atoms (a "
        "reference ensemble); each pair's mean there, the difference, and the mean absolute "
        "difference over the pairs are reported beside this trajectory's")
    energy_file: str | None = Field(default=None, description="a quantity a run's energy "
                                    "file states: that file; a stage's is what its run wrote")
    topology: str | None = Field(default=None, description="force_rmse: the topology whose "
                                 "forces are compared; a stage's is what it ran on")
    forces: str | None = Field(default=None, description="force_rmse: the rerun trajectory "
                               "carrying those forces; a stage's is what its run wrote")
    fmdata: str | None = Field(default=None, description="force_rmse: the reference dataset; "
                               "default: the latest collected")
    qm_selection: str | None = Field(default=None, description="force_rmse: the QM selection "
                                     "file; default: the system's")
    frames: list[int] = Field(default_factory=list, description="force_rmse: the dataset "
                              "configuration each rerun frame is; empty: frame k is k")
    label: str = Field(default="", description="force_rmse: the topology's name in tables")
    log_file: str | None = Field(default=None, description="a quantity a coupled run's QM "
                                 "log states: that log; a stage's is what its run wrote")
    #: what was set aside, the statistics asked for, the files found, or why it cannot be
    _said: list = PrivateAttr(default_factory=list)
    _statistics: list = PrivateAttr(default_factory=list)
    #: the part of the stage's run the statistics summarise, the Observable's
    _window: Window | None = PrivateAttr(default=None)
    _read: list = PrivateAttr(default_factory=list)
    #: what the call joined of a stage's segments to read it: the file it wrote, how its
    #: event names the segments, and an energy file's term joined as one series
    _wrote: list = PrivateAttr(default_factory=list)
    _refs: list = PrivateAttr(default_factory=list)
    _series: str = PrivateAttr(default="")
    #: the Observable the call resolved to
    _observable: Observable | None = PrivateAttr(default=None)
    #: why the call cannot be measured as made, when it cannot
    _refusal: ToolError | None = PrivateAttr(default=None)
    #: what of the run the property is measured from, and the stage measured
    _reads: str = PrivateAttr(default="")
    _over: str = PrivateAttr(default="")
    #: how the engine that ran the stage states the property, where it states it itself
    _reader: ObservableReader | None = PrivateAttr(default=None)
    #: each side's reference -> the SHA-256 of the atoms it resolved to, and their manifest
    _selections: dict = PrivateAttr(default_factory=dict)
    #: what the extractor is asked beside the files: the selections the subsystems resolved
    #: to, the superposition, the reference frame (analysis/trajectory.py)
    _request: dict = PrivateAttr(default_factory=dict)

    def sized(self, ctx: ToolContext) -> MeasureParams:
        """The call as what it measures is measured (analysis/measure.py)."""
        return resolve_measurement(ctx, self)


@tool(
    "observable_measure",
    report_params=('deliverable',
     'property',
     'stage',
     'selection',
     'pairs',
     'topology'),
    description="Measure any observable: deliverable=<name> as the mandate states it, or "
    "stage=<name> property=<name> on that stage's latest run, its subsystems named as a "
    "deliverable's (target, ...), or over files you name. Harness-computed statistics, kept on "
    "the ledger with the file read: the report states them.",
    tags={"analysis"},
    contract=Contract(consumes={"structure": ("structure", "tpr"), "trajectory": "trajectory",
                                "reference_structure": "structure",
                                "reference": "trajectory", "energy_file": "energy",
                                "topology": "topology",
                                "forces": "trajectory", "fmdata": "reference_dataset",
                                "qm_selection": "qm_selection", "log_file": "qm_log"}),
)
def observable_measure(ctx: ToolContext, params: MeasureParams) -> Observation:
    return execute_measurement(ctx, params)
