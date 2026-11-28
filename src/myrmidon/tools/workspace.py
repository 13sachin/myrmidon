"""The workspace tools: read, write and check a study's files, and run a research script as a
recorded call.

The file tools dispatch to ``engines/inputs.py`` (reading and writing a study's files) and
``engines/file_origin.py`` (checking an engine input); ``script_run`` to
``execution/scripts.py``, which places, confines, runs and collects a script.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.mandate import researcher_locks
from myrmidon.core.observation import Observation
from myrmidon.core.tool import PREVIEW_HELP, ToolContext, precheck, tool
from myrmidon.engines.file_origin import check_file
from myrmidon.engines.inputs import read_file, write_file, written_kind
from myrmidon.execution.backend import Resources
from myrmidon.execution.scripts import (
    DEFAULT_WALLTIME_MIN,
    run_script,
    script_gate,
    script_resources,
)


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


class ScriptRunParams(BaseModel):
    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("ntasks", "cpus_per_task", "walltime_min")

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    #: a call whose resources fit the session envelope runs in the session, not as a job
    SESSION_OK: ClassVar[bool] = True

    script: str = Field(default="", description="script path: workspace-relative or "
                        "absolute (e.g. a file in the research repo); or give `code`")
    code: str = Field(default="", description="a Python program to run as it stands, kept "
                      "as analysis.py in the call's own directory; with "
                      "`import myrmidon_study as study; s = study.open()` it reads the "
                      "study: s.universe(stage), s.select(u, name), s.energy(stage, terms), "
                      "s.qm_series(stage), s.decisions(), s.stage_settings(stage), "
                      "s.record(**values), s.save_figure(fig)")
    kind: Literal["glue", "analysis", "physics"] = Field(
        default="analysis",
        description="what the script is. 'glue': turns files into files and claims no "
        "number (declare `outputs`). 'analysis': computes numbers and writes them to "
        "`results`, a JSON object of name → value the harness reads back as the script's "
        "values, never as an engine's measurement. 'physics': computes what an engine "
        "computes, so its numbers are the script's author's and the report says so",
    )
    results: str | None = Field(
        default=None,
        description="an analysis script's results file, relative to cwd (by default the "
        "call's own run directory), where the script writes it: a JSON object of name → "
        "value, hashed and read into the observation's `results`",
    )
    args: list[str] = Field(default_factory=list, description="command-line arguments")
    interpreter: str | None = Field(
        default=None,
        description="'python' (default for .py — the harness's own interpreter), 'sh', "
        "'bash', or a path; null for an executable script",
    )
    inputs: list[str] = Field(
        default_factory=list,
        description="files the script reads, relative to cwd or to the study root (hashed "
        "into provenance; must exist)",
    )
    outputs: list[str] = Field(
        default_factory=list,
        description="files or globs the script must produce, relative to cwd (by default "
        "the call's own run directory), where the script may write and they are collected; "
        "hashed at collection, a missing one fails the job",
    )
    cwd: str | None = Field(
        default=None,
        description="working directory (default: the call's own run directory in its "
        "stage); outside the workspace is allowed but flagged",
    )
    stage: str = Field(default="scripts", description="workspace stage for logs/outputs")
    studies: list[str] = Field(default_factory=list, description="other studies of the "
                               "project, by directory name, a study script reads beside this "
                               "one (s.studies()); each run's files hashed as inputs")
    env: dict[str, str] = Field(default_factory=dict)
    ntasks: int = Field(
        default=1, ge=1,
        description="scheduler tasks; the script runs once PER TASK (srun replicates it). "
        "A wrapper that starts its own MPI engine keeps ntasks=1 with cpus_per_task set "
        "to the cores it needs, unsets PMI_*/PMIX_* and step-scoped SLURM_* variables, "
        "and starts the engine with `srun --overlap -n <ranks>` — a nested srun otherwise "
        "attaches the ranks to the outer one-task step",
    )
    cpus_per_task: int = Field(default=1, ge=1)
    gpus: int = Field(default=0, ge=0)
    walltime_min: int | None = Field(
        default=None, ge=1,
        description="minutes the script may run. Within the machine's session envelope "
        "(cores × minutes) it runs in the session and books nothing; above it, it is a job. "
        "Unset: a glue or analysis script gets the session's minutes, a physics one 30",
    )
    partition: str | None = None
    account: str | None = Field(
        default=None,
        description="Slurm account to bill instead of the machine default "
        "(e.g. a second project's budget)",
    )
    after: list[str] = Field(
        default_factory=list, description="tracked job ids that must complete OK first"
    )
    wait_seconds: int = Field(
        default=0, ge=0, le=600,
        description="block up to this long and return collected results if the script "
        "finishes (short analyses: one call instead of three)",
    )
    label: str | None = None

    def resources(self) -> Resources:
        """What this submission books. The study approval prices a node through this;
        a tool that submits without it would show a person 0.0 core-h for work that
        costs."""
        return script_resources(self)

    def sized(self, ctx: ToolContext) -> ScriptRunParams:
        """A walltime for a script that states none: glue and analysis that fit the
        session's cores run there, for as long as it allows; anything else books the
        default."""
        if self.walltime_min is not None:
            return self
        fits = self.ntasks * self.cpus_per_task <= ctx.config.session.max_cores and not self.gpus
        minutes = (ctx.config.session.max_minutes
                   if self.kind in ("glue", "analysis") and fits else DEFAULT_WALLTIME_MIN)
        return self.model_copy(update={"walltime_min": minutes})


def _governed(ws) -> dict:
    """What the study's mandate states that a script reads: its question, its digest and the
    researcher's locks on the protocol (``locks``). Read here, since nothing below the tools
    but the submission gate reads the mandate."""
    from myrmidon.core.mandate import read_mandate

    mandate = read_mandate(ws)
    if mandate is None:
        return {}
    return {"question": mandate.question, "mandate": mandate.digest,
            "decisions": {"locks": [rule.model_dump(mode="json") for rule in mandate.locks]}}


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
    return run_script(ctx, params, _governed(ctx.workspace))
