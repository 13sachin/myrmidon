"""The analysis tools: inspect a stage's run, measure an observable, pick snapshots, join a
run's segments, and drive the viewer.

stage_inspect: what a stage's run left, read as a researcher reads it after the run
(analysis/inspection.py).

Every observable through one verb: a deliverable as the protocol states it, or an
Observable the call states (a property, its subsystems, the stage), resolved and measured on
the files that stage's run wrote (analysis/measure.py).

Starting configurations picked from what an earlier stage left, for a stage to start from: by
temperature in the second half of its run, evenly spaced, by index, or displaced along a pair.

A stage's run as one trajectory: the segments a continued run wrote into directories of
their own, joined in order as a recorded call whose inputs are each segment's trajectory.

Visualization tools: drive a live ChimeraX session, render grounded figures.

The protocol is a feedback loop, not a one-shot script: ``viz_open`` loads a
structure and reports what is actually in it (atoms, chains, ligands — parsed
from ChimeraX, never assumed), ``viz_command`` iterates on the scene with a
quick draft snapshot after every batch so the agent can look at what it did,
and ``viz_command`` with an ``output`` renders the final high-resolution figure
with a style preset. Every snapshot is an artifact in the ledger; the camera matrix is
recorded so the exact view can be restored.
"""

from __future__ import annotations

from myrmidon.analysis.inspection import RunInspectRequest, inspect_run
from myrmidon.analysis.measure import (
    MeasurementSpec,
    execute_measurement,
)
from myrmidon.analysis.segments import TrajectoryJoinRequest, join_trajectory
from myrmidon.analysis.snapshots import SnapshotSelectRequest, select_snapshots
from myrmidon.analysis.viz.session import (
    VizCommandRequest,
    VizOpenRequest,
    open_viz,
    run_viz_command,
)
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool


class StageInspectParams(RunInspectRequest):
    pass


@tool(
    inspect_run,
    report_params=('stage', 'log', 'run', 'detail'),
    description="Inspect a stage's ended run: its log as facts (finished, steps, targets, "
    "warnings, drift), which run it is and what it covers, its system, settings changed from "
    "the stage before, its measurements. ok=False when it did not finish. detail='full': "
    "trajectory frames and spans, every energy term.",
    tags={"analysis"},
)
def stage_inspect(ctx: ToolContext, params: StageInspectParams) -> Observation:
    return inspect_run(ctx, params)


class MeasureParams(MeasurementSpec):
    """The measurement as the model states it (analysis/measure.py::MeasurementSpec)."""


@tool(
    execute_measurement,
    report_params=('deliverable', 'property', 'stage', 'selection', 'pairs', 'topology'),
    description="Measure any observable: deliverable=<name> as the protocol states it, or "
    "stage=<name> property=<name> on that stage's latest run, its subsystems named as a "
    "deliverable's (target, ...), or over files you name. Harness-computed statistics, kept on "
    "the ledger with the file read: the report states them.",
    tags={"analysis"},
)
def observable_measure(ctx: ToolContext, params: MeasureParams) -> Observation:
    return execute_measurement(ctx, params)


class SnapshotSelectParams(SnapshotSelectRequest):
    pass


@tool(
    select_snapshots,
    report_params=('stage', 'run', 'segment', 'time_ps', 'target_temperature_k',
                   'n_frames', 'frames'),
    description="Pick starting configurations from a stage's run or a trajectory: the frame "
    "nearest a temperature in the second half of the run, evenly spaced frames or indices, "
    "or a pair displaced to target distances. A coupled stage's come as a matched GEOMETRY "
    "and .gro.",
    tags={"analysis"},
)
def snapshot_select(ctx: ToolContext, params: SnapshotSelectParams) -> Observation:
    return select_snapshots(ctx, params)


class TrajectoryJoinParams(TrajectoryJoinRequest):
    pass


@tool(
    join_trajectory,
    description="Join a stage's run into one trajectory: a continued run's segments one after "
    "another, every frame each wrote kept. observable_measure joins a stage it measures itself.",
    tags={"analysis"},
)
def trajectory_join(ctx: ToolContext, params: TrajectoryJoinParams) -> Observation:
    return join_trajectory(ctx, params)


class VizOpenParams(VizOpenRequest):
    pass


@tool(
    open_viz,
    description="Open structures in the live ChimeraX session: a file, several, or frames of "
    "a stage's trajectory, superposed on the first. Reports atom count, chains and "
    "non-polymer residues parsed from the files, plus a draft snapshot; build all "
    "selections from these reported identifiers.",
    tags={"viz"},
)
def viz_open(ctx: ToolContext, params: VizOpenParams) -> Observation:
    return open_viz(ctx, params)


class VizCommandParams(VizCommandRequest):
    pass


@tool(
    run_viz_command,
    description="Drive the live ChimeraX session: run commands in order and return a draft "
                "snapshot (stops at the first failing command); with output=, render a publication"
                " figure with its camera recorded; close_session=true closes it.",
    tags={"viz"},
)
def viz_command(ctx: ToolContext, params: VizCommandParams) -> Observation:
    return run_viz_command(ctx, params)
