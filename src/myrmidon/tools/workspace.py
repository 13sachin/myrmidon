"""The workspace tools: read, write and check a study's files, and run a research script as a
recorded call.

The file tools dispatch to ``execution/files.py`` (reading and writing a study's files) and
``engines/file_origin.py`` (checking an engine input); ``script_run`` to
``execution/scripts.py``, which places, confines, runs and collects a script.
"""

from __future__ import annotations

from pydantic import Field

from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import Observation
from myrmidon.core.tool import ToolContext, tool
from myrmidon.engines.file_origin import FileCheckRequest, check_file
from myrmidon.execution.files import FileReadRequest, FileWriteRequest, read_file, write_file
from myrmidon.execution.scripts import ScriptRequest, run_script


class FileWriteParams(FileWriteRequest):
    pass


@tool(
    write_file,
    report_params=('path',),
    description="Write a text file inside the active workspace (e.g. an .mdp you "
    "authored). The file is hashed into provenance. Paths outside the workspace are "
    "refused.",
    tags={"workspace", "files"},
)
def file_write(ctx: ToolContext, params: FileWriteParams) -> Observation:
    return write_file(ctx, params)


class FileReadParams(FileReadRequest):
    pass


@tool(
    read_file,
    description="Read a text file (inputs, mdps, small logs), truncated at max_chars, or list a "
                "directory. A relative path is looked up in the study, then in the project "
                "directory it was made from, then as <study>/<path> in the project's other "
                "studies. Read-only.",
    tags={"workspace", "files"},
)
def file_read(ctx: ToolContext, params: FileReadParams) -> Observation:
    return read_file(ctx, params)


class FileCheckParams(FileCheckRequest):
    pass


@tool(
    check_file,
    description="Check one engine input file without running it: what its engine says, where "
                "every value came from, and what changed by hand since it was rendered. Use before"
                " running an edited file, or to answer 'where did this number come from'. A look, "
                "not a step.",
    tags={"files", "validation", "knowledge"},
)
def file_check(ctx: ToolContext, params: FileCheckParams) -> Observation:
    return check_file(ctx, params, rules=researcher_locks(ctx.workspace))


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
    run_script,
    report_params=('script', 'args', 'walltime_min', 'ntasks'),
    description="Run Python `code`, or a script file, with provenance: the program and every "
                "study file it is handed hashed before the run, its outputs after. In Python, "
                "`import myrmidon_study` reads the study. Inside the session envelope it runs "
                "at once; above it, it books a job under the mandate.",
    tags={"jobs", "scripts"},
)
def script_run(ctx: ToolContext, params: ScriptRunParams) -> Observation:
    return run_script(ctx, params)
