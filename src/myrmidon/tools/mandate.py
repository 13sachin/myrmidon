"""The mandate tools: write the study's mandate for the researcher, show it, and preview a
published protocol's stages (orchestration/mandate_compile.py does each).
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.orchestration.mandate_compile import (
    MandateWriteParams,
    preview_protocol,
    show_mandate,
    write_mandate,
)


@tool(
    "mandate_write",
    description="Write the mandate for the researcher to approve: question, system and "
                "its named selections, stages in physical terms, their decisions with the "
                "stage fields they lock, deliverables, their ceiling. Compiles and prices "
                "each stage. Returns `ready` with a digest, or `needs_input` with their questions.",
    tags={"mandate"},
)
def mandate_write(ctx: ToolContext, params: MandateWriteParams) -> Observation:
    return write_mandate(ctx, params)


class MandateShowParams(BaseModel):
    pass


@tool(
    "mandate_show",
    description="The study's mandate as the researcher reads it, whether an approval of it "
    "holds, and what its jobs used and hold in flight against the ceiling.",
    tags={"mandate"},
    navigation=True,
)
def mandate_show(ctx: ToolContext, params: MandateShowParams) -> Observation:
    return show_mandate(ctx)


class ProtocolPreviewParams(BaseModel):
    protocol: str = Field(description="a published protocol, as <id> or <id>@v<N>")
    structure: str | None = Field(default=None, description="the built system's structure: "
                                  "with the topology, each stage is rendered and built on it")
    topology: str | None = Field(default=None, description="the built system's topology")
    index: str | None = Field(default=None, description="the built system's index, when the "
                              "stages' groups need one")
    overrides: dict[str, dict] = Field(default_factory=dict, description="step name (a "
                                       "_prep step) -> the engine keys the study sets "
                                       "differently from its stage, e.g. a length: priced "
                                       "and built as set")


@tool(
    "protocol_preview",
    description="Price a published protocol's stages for the mandate and, given the built "
    "system, render and build each on it (grompp, nothing run, nothing recorded): what "
    "mandate_write takes as the stages and the estimate.",
    tags={"mandate"},
    navigation=True,
    needs_workspace=False,
)
def protocol_preview(ctx: ToolContext, params: ProtocolPreviewParams) -> Observation:
    return preview_protocol(ctx, params)
