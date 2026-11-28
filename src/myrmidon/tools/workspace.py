"""The workspace tools: read, write and check a study's files, and run a research script as a
recorded call.

The file tools dispatch to ``execution/files.py`` (reading and writing a study's files) and
``engines/file_origin.py`` (checking an engine input); ``script_run`` to
``execution/scripts.py``, which places, confines, runs and collects a script.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, precheck, tool
from myrmidon.engines.file_origin import check_file
from myrmidon.execution.files import read_file, write_file, written_kind
from myrmidon.execution.scripts import ScriptRequest, run_script, script_gate


class FileWriteParams(BaseModel):
    path: str = Field(description="workspace-relative path, e.g. '02_run/em.mdp'")
    content: str = Field(description="full file content")
    materialize: bool = Field(
        default=False,
        description="if the path goes through a symlink, replace that link with a private "
        "real copy before writing (never write through a link into shared files)",
    )


@tool(
    "file_write",
    report_params=('path',),
    description="Write a text file inside the active workspace (e.g. an .mdp you "
    "authored). The file is hashed into provenance. Paths outside the workspace are "
    "refused.",
    tags={"workspace", "files"},
    contract=Contract(produces=(Produces(
        kind_of=lambda ctx, params: written_kind(str(params.get("path", "")))),)),
)
def file_write(ctx: ToolContext, params: FileWriteParams) -> Observation:
    return write_file(ctx, params.path, params.content, materialize=params.materialize)


class FileReadParams(BaseModel):
    path: str = Field(
        description="the path as the researcher gave it: relative to the study or to "
        "the project directory it was made from, or absolute inside either, or "
        "<study>/<path> in another study of the project; a directory "
        "lists what is in it, and an empty path lists the study")
    max_chars: int = Field(default=8000, ge=1, le=100_000)
    offset: int = Field(default=0, ge=0, description='character offset for the next page of a file')


@tool(
    "file_read",
    navigation=True,
    description="Read a text file (inputs, mdps, small logs), truncated at max_chars, or list a "
                "directory. A relative path is looked up in the study, then in the project "
                "directory it was made from, then as <study>/<path> in the project's other "
                "studies. Read-only.",
    tags={"workspace", "files"},
)
def file_read(ctx: ToolContext, params: FileReadParams) -> Observation:
    return read_file(ctx, params.path, params.max_chars, params.offset)


class FileCheckParams(BaseModel):
    path: str = Field(description="the engine input file (.mdp, a CPMD input, or any file "
                      "an input set rendered): relative to the study or its project "
                      "directory, or absolute")
    tpr: str = Field(default="", description="for a CPMD/MiMiC input: the .tpr it will run "
                     "with, so the QM/MM coupling can be checked against it")


@tool(
    "file_check",
    counts_as_work=False,
    description="Check one engine input file without running it: what its engine says, where "
                "every value came from, and what changed by hand since it was rendered. Use before"
                " running an edited file, or to answer 'where did this number come from'. A look, "
                "not a step.",
    tags={"files", "validation", "knowledge"},
)
def file_check(ctx: ToolContext, params: FileCheckParams) -> Observation:
    return check_file(ctx, params.path, params.tpr, researcher_locks(ctx.workspace))


class ScriptRunParams(ScriptRequest):
    code: str = Field(default="", description="a Python program to run as it stands, kept "
                      "as analysis.py in the call's own directory; with "
                      "`import myrmidon_study as study; s = study.open()` it reads the "
                      "study: s.universe(stage), s.select(u, name), s.energy(stage, terms), "
                      "s.qm_series(stage), s.decisions(), s.stage_settings(stage), "
                      "s.record(**values), s.save_figure(fig)")
    studies: list[str] = Field(default_factory=list, description="other studies of the "
                               "project, by directory name, a study script reads beside this "
                               "one (s.studies()); each run's files hashed as inputs")


@tool(
    "script_run",
    report_params=('script', 'args', 'walltime_min', 'ntasks'),
    description="Run Python `code`, or a script file, with provenance: the program and every "
                "study file it is handed hashed before the run, its outputs after. In Python, "
                "`import myrmidon_study` reads the study. Inside the session envelope it runs "
                "at once; above it, it books a job under the mandate.",
    tags={"jobs", "scripts"},
    expensive=True,
)
def script_run(ctx: ToolContext, params: ScriptRunParams) -> Observation:
    precheck(ctx, script_gate(ctx, params)[0])
    return run_script(ctx, params)
