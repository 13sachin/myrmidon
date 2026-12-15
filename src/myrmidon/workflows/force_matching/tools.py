"""Tools to assemble a reference dataset, fit a topology and score a frozen revision."""

from __future__ import annotations

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.execution.fitting import (
    DatasetCall,
    EvaluationCall,
    FitCall,
    assemble_dataset,
    evaluate_frozen,
    fit_revision,
)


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
