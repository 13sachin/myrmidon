"""The QM/MM tools: select the QM region (its step in ``execution/qm_region.py``), fit a
topology to QM/MM reference forces, and score the selected revision once on the sealed final
references (``execution/fitting.py``)."""

from __future__ import annotations

from pydantic import Field, model_validator

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.qm import PartitionRequest
from myrmidon.execution.fitting import (
    DatasetCall,
    EvaluationCall,
    FitCall,
    assemble_dataset,
    evaluate_frozen,
    fit_revision,
)
from myrmidon.execution.qm_region import partition_region


class QMRegionParams(PartitionRequest):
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
        "path to a pseudopotential table — prepqm -pp, its files in CPMD's PP_LIBRARY_PATH; "
        "six columns per row: element pp_name pp_bound_name labels lmax loc, '-' for an unused "
        "pp_bound_name or loc ('C C_MT_BLYP C_CAP_BLYP_KOMIN KLEINMAN-BYLANDER P -'); "
        "without it every species gets LMAX=S"))
    atomtypes_map: dict[str, str] = Field(default_factory=dict, description=(
        "atom type -> element, for a type guessed_elements shows misread — prepqm -nsa"))

    @model_validator(mode="after")
    def _names_atoms(self) -> QMRegionParams:
        if not (self.selections or self.components):
            raise ValueError("name the region's atoms: selections, components or both")
        if self.boundaries and self.selections:
            raise ValueError("explicit boundaries require semantic core components "
                             "without raw commands")
        return self


@tool(
    partition_region,
    report_params=('coords', 'components', 'boundaries', 'charge', 'multiplicity',
                   'selections', 'padding_nm', 'template'),
    description="Select the QM region; writes the system's CPMD input, the QM index group and "
    "the selection file, and says the charge, multiplicity and electrons the selection leaves "
    "and the elements guessed for atom types the topology gives no atomic number for.",
    tags={"qmmm"},
)
def qm_region(ctx: ToolContext, params: QMRegionParams) -> Observation:
    return partition_region(ctx, params)


class DatasetParams(DatasetCall):
    pass


@tool(
    assemble_dataset,
    report_params=("name", "sources", "held_out_fraction", "target"),
    description="Assemble a force-matching reference dataset from coupled runs' reference "
    "forces: pooled, checked for frame alignment, SCF convergence and force sign, split "
    "into training and held-out frames, with the parent force field's errors and the QM "
    "atoms' least distance from the cell wall.",
    tags={"qmmm"},
)
def force_matching_dataset(ctx: ToolContext, params: DatasetParams) -> Observation:
    return assemble_dataset(ctx, params)


class FitParams(FitCall):
    pass


@tool(
    fit_revision,
    report_params=("dataset", "stage", "parent_fit", "settings", "grid"),
    description="Fit one candidate revision of the topology against a force-matching dataset: "
    "charges, bonded terms or Lennard-Jones repulsion, from the parent topology or a parent "
    "revision; returns its force closure, training and held-out force errors by group and "
    "the parameters it moved.",
    tags={"qmmm"},
)
def force_matching_fit(ctx: ToolContext, params: FitParams) -> Observation:
    return fit_revision(ctx, params)


class EvaluateParams(EvaluationCall):
    pass


@tool(
    evaluate_frozen,
    report_params=("dataset", "selected_fit", "prior_access", "freeze_only"),
    description="Freeze the selected revision as a portable topology bundle (freeze_only: "
    "that alone, final groups sealed) and score it once beside the parent on the sealed "
    "final groups: force errors by group and the largest rise of a group's error. "
    "Once opened, the final groups score no other.",
    tags={"qmmm"},
)
def force_matching_evaluate(ctx: ToolContext, params: EvaluateParams) -> Observation:
    return evaluate_frozen(ctx, params)
