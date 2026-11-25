"""stage_inspect: what a stage's run left, read as a researcher reads it after the run
(analysis/inspection.py)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from myrmidon.analysis.inspection import inspect_run
from myrmidon.core.contracts import Contract
from myrmidon.core.observation import Observation
from myrmidon.core.tool import FileReader, ToolContext, tool
from myrmidon.engines.facts import is_run_log


class StageInspectParams(BaseModel):
    stage: str = Field(default="", description="a stage: its latest run, as the ledger knows it, "
                       "else the latest log under its directory")
    log: str = Field(default="", description="a run's log to read, in place of a stage's")
    run: str = Field(default="", description="exact run_id (<stage>@<event_id>); unset: latest")
    detail: Literal["brief", "full"] = Field(default="brief", description="'brief' or 'full'")


@tool(
    "stage_inspect",
    report_params=('stage', 'log', 'run', 'detail'),
    description="Inspect a stage's ended run: its log as facts (finished, steps, targets, "
    "warnings, drift), which run it is and what it covers, its system, settings changed from "
    "the stage before, its measurements. ok=False when it did not finish. detail='full': "
    "trajectory frames and spans, every energy term.",
    tags={"analysis"},
    contract=Contract(consumes={"log": "log"}),
    reads=(FileReader("log", is_run_log, "a run's log"),),
)
def stage_inspect(ctx: ToolContext, params: StageInspectParams) -> Observation:
    return inspect_run(ctx, stage=params.stage, run=params.run, log=params.log,
                       detail=params.detail)
