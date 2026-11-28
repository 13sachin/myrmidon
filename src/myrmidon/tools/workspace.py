"""The workspace tools: read, write and check a study's files, and run a research script as a
recorded call.

File tools: read, write and check files in a study or its project.

``script_run``: research scripts as first-class, provenance-bearing calls.

Most of the science in a campaign runs through hand-written scripts, which without a tool
of their own would bypass the ledger and the core-hour gate. ``script_run`` runs *any*
script through the harness and records what the tool-per-step approach records for engine
runs:

- the script, hashed, plus the git commit (and dirty flag) of the repo it
  lives in, so "which version of the analysis produced this" has an answer;
- declared inputs hashed before the run, declared outputs hashed after it
  (missing outputs fail the run even when the exit code is 0);
- its ``kind``: glue turns files into files, an analysis writes its numbers to a
  ``results`` file the harness reads back as the script's values, physics computes what an
  engine computes and the report says so;
- its placement: a script whose resources fit the machine's session envelope runs in the
  session and books nothing; one that does not is a job, with a core-hour estimate that
  the researcher's approved mandate covers and that is refused
  above ``compute.block_core_h``, optional ``after`` dependencies (afterok on tracked job
  ids) and an optional bounded wait so a short job returns its results in one call.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from myrmidon.core.access import Operation, SessionPolicy, authorize, is_record
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.contracts import Contract, Produces
from myrmidon.core.observation import Observation, failed, refused
from myrmidon.core.tool import PREVIEW_HELP, Refused, ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition, decide
from myrmidon.core.workspace import MANDATE_FILE, META_FILENAME, STATE_DIRNAME, sibling_file
from myrmidon.engines import process
from myrmidon.engines.inputs import materialize_symlink, symlink_component
from myrmidon.engines.registry import InputCheck, adapters
from myrmidon.errors import JobNotFoundError
from myrmidon.execution.access import allowlist, script_writes, sdk_root, software_reads
from myrmidon.execution.backend import JobSpec, JobState, Resources, confined
from myrmidon.execution.collect import collector
from myrmidon.execution.jobs import refresh, submit_job
from myrmidon.execution.jobstore import open_jobstore
from myrmidon.execution.placement import Placement, place
from myrmidon.execution.scripts import (
    collect_outputs,
    collect_script_job,
    declared_path,
    git_state,
    link_inputs,
    script_observation,
)
from myrmidon.execution.study_context import CONTEXT, write_study_context
from myrmidon_study import CONTEXT_ENV


class FileWriteParams(BaseModel):
    path: str = Field(description="workspace-relative path, e.g. '02_run/em.mdp'")
    content: str = Field(description="full file content")
    materialize: bool = Field(
        default=False,
        description="if the path goes through a symlink, replace that link with a private "
        "real copy before writing (never write through a link into shared files)",
    )


def _written_kind(ctx, params: dict) -> str:
    return "mdp" if str(params.get("path", "")).endswith(".mdp") else "file"


@tool(
    "file_write",
    report_params=('path',),
    description="Write a text file inside the active workspace (e.g. an .mdp you "
    "authored). The file is hashed into provenance. Paths outside the workspace are "
    "refused.",
    tags={"workspace", "files"},
    contract=Contract(produces=(Produces(kind_of=_written_kind),)),
)
def file_write(ctx: ToolContext, params: FileWriteParams) -> Observation:
    root = ctx.workspace.root
    target = (root / params.path).resolve()
    if not str(target).startswith(str(root) + "/"):
        return failed("FILE_OUTSIDE_STUDY", f"'{params.path}' escapes the study",
                      "path: one inside the study")
    if target == (root / MANDATE_FILE).resolve():
        return failed("FILE_IS_MANDATE", f"{MANDATE_FILE} is written only by mandate_write, "
                      "whose digest the researcher's approval is bound to", "mandate_write")
    if is_record(root, target):
        return failed("FILE_IS_RECORD", f"'{params.path}' is one of the study's records or "
                      "views (manifest, ledger, inbox, job store, status page, "
                      "result details), which the harness alone writes",
                      "path: a file in a stage or in workspace/")
    link = symlink_component(root, params.path)
    if link is not None:
        real = link.resolve()
        if not params.materialize:
            return failed(
                "FILE_THROUGH_SYMLINK",
                f"'{params.path}' goes through the symlink {ctx.workspace.relpath(link)} -> "
                f"{real}; writing would change the shared target for everything that links it "
                "(a force-field itp zeroed this way invalidates every fit that links it)",
                "materialize=true replaces the link with a private copy first")
        materialized = materialize_symlink(link)
        target = (root / params.path).resolve()
    else:
        materialized = None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(params.content)
    role = "mdp" if target.suffix == ".mdp" else "file"
    note = (
        f" (replaced symlink {ctx.workspace.relpath(link)} with a private copy of "
        f"{materialized})" if materialized else ""
    )
    return Observation(
        ok=True,
        summary=f"Wrote {ctx.workspace.relpath(target)} "
        f"({len(params.content)} chars){note}",
        artifacts=[ArtifactRef.from_path(target, role, root=root)],
    )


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
    root = ctx.workspace.root
    # what is read goes to the model's server, and the machine's secrets are files too:
    # the session's policy decides what it may read
    target = authorize(SessionPolicy.of(ctx), ctx.workspace.resolve(params.path), "read",
                       named=params.path)
    where = _where(ctx, target)
    if target.is_dir():
        # A directory is the question "what is in here"; an agent with no listing guesses
        # file names, or writes a script instead of calling the tool it needs. Listing is
        # a look, like reading.
        entries = sorted(target.iterdir(), key=lambda q: (q.is_dir(), q.name))
        lines = [f"{q.name}/" if q.is_dir() else f"{q.name}  ({q.stat().st_size} bytes)"
                 for q in entries]
        rel = (params.path.rstrip("/") or ".") + where
        parsers = _parsers_for(entries, root.resolve(), ctx.workspace.ledger)
        return Observation(
            ok=True, kind="observe",
            summary=(f"{rel}/ holds {len(lines)} entr{'y' if len(lines) == 1 else 'ies'}:\n"
                     + "\n".join(lines) if lines else f"{rel}/ is empty")
            + ("".join(f"\n{line}" for line in parsers) if parsers else ""),
        )
    if not target.is_file():
        return failed("FILE_NOT_FOUND", f"file not found: {params.path} (looked in "
                      f"{_searched(ctx)})", "file_read on the directory that should hold it "
                      "lists what is there")
    text = target.read_text(errors="replace")
    end = min(len(text), params.offset + params.max_chars)
    page = text[params.offset:end]
    truncated = params.offset > 0 or end < len(text)
    return Observation(
        ok=True,
        summary=(f"{target}{where}:\n" if where else "")
        + ("[truncated]\n" if truncated else "") + page,
        read_window={'offset': params.offset, 'returned_chars': len(page),
                     'total_chars': len(text), 'next_offset': end, 'complete': end == len(text)},
        # a look at a file, like file_check: it consumes nothing and produces nothing,
        # so it is an observation and never a step of the study
        kind="observe",
    )


def _where(ctx: ToolContext, target: Path) -> str:
    """Said beside a path that is not in the study, so the model passes on a path that
    resolves (the absolute one) rather than the one that found it."""
    if target.is_relative_to(ctx.workspace.root.resolve()):
        return ""
    beside = ctx.workspace.sibling_path(target)
    if beside:
        return f" (in the study {Path(beside).parts[0]} of this project, not in this study)"
    return f" (in the project directory {ctx.workspace.origin}, not in the study)"


def _searched(ctx: ToolContext) -> str:
    origin = ctx.workspace.origin
    return (f"the study {ctx.workspace.root} and the project directory {origin}"
            if origin else f"the study {ctx.workspace.root}")


def _parsers_for(entries: list[Path], root: Path, ledger=None,
                 limit: int = 5) -> list[str]:
    """For each listed file some registered tool parses, the call that parses it, as a
    line — unless
    the ledger shows that tool already read these very bytes. A stale offer is a loop: a
    model that has diagnosed a log and lists its directory again is offered the same call
    again."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.tool import REGISTRY

    read = set()  # (tool, sha256) of every file a tool has consumed in this study
    if ledger is not None:
        read = {(ev.tool, ref.sha256) for ev in ledger.events() for ref in ev.inputs}
    actions = []
    for path in entries:
        if not path.is_file():
            continue
        for tool_name, reader in REGISTRY.readers(path):
            if read and (tool_name, sha256_file(path)) in read:
                continue
            # a file outside the study is offered by its absolute path, which resolves
            # the same for every tool
            rel = (str(path.relative_to(root)) if path.is_relative_to(root)
                   else str(path))
            actions.append(f"{path.name} is {reader.what}: {tool_name} "
                           f"{reader.param}={rel} parses it")
            if len(actions) >= limit:
                return actions
    return actions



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
    from myrmidon.engines.file_origin import file_origin
    from myrmidon.engines.file_origin import render as render_origin
    from myrmidon.engines.inputs import resolve_in_ws

    # what the session may not read is refused whether or not it exists
    if not authorize(SessionPolicy.of(ctx), ctx.workspace.resolve(params.path), "read",
                     named=params.path).is_file():
        return failed("FILE_NOT_FOUND", f"no file at {params.path} in {_searched(ctx)}",
                      "file_read on the directory that should hold it lists what is there",
                      path=params.path)
    real = resolve_in_ws(ctx, params.path)
    # the engine whose input it is says what it makes of it
    check = next((found for engine in adapters() if engine.input_findings
                  and (found := engine.input_findings(ctx, params.path, real, params.tpr))),
                 InputCheck("other", "file", [], []))
    kind, warnings, checked = check.kind, list(check.findings), list(check.checked)
    origin = file_origin(ctx, params.path)
    known = {w.id for w in warnings}
    warnings += [w for w in origin.findings if w.id not in known]
    checked = [*checked, "parameter_source"]
    decision = decide(warnings)
    label = check.label
    obs = Observation(
        ok=not decision.blocking,
        summary=f"{label} check of {params.path}: {len(decision.blocking)} blocking, "
        f"{len(decision.advisory)} advisory across: {', '.join(checked)}\n"
        + render_origin(origin),
        path=params.path,
        file_kind=kind,
        findings=[*decision.blocking, *decision.unapproved, *decision.advisory],
        provenance=origin.provenance,
        sourced=origin.sourced,
        inputset=origin.inputset,
        keys=[k.model_dump() for k in origin.keys],
        yours=[k.key for k in origin.yours],
        edited=origin.edited,
    )
    if decision.blocking:  # the first blocking finding is what the file is refused for
        obs.error = refused(decision.blocking).error
    obs.kind = "observe"  # a look at a file: counted apart from the work, never a node
    return obs


_INTERPRETERS = {".py": "python", ".sh": "sh", ".bash": "bash"}
#: the file a call's inline code is kept in, in the call's own directory
INLINE = "analysis.py"
#: the module a script imports to read the study
SDK_MODULE = "myrmidon_study"


def _study_env(study: Path, mpl: Path, path: str) -> dict[str, str]:
    """What a Python script needs to read the study: the context file, the installed SDK's
    directory first on its import path (``path``, the one it had, after it), no bytecode
    written, and matplotlib drawing to files with its cache where it may write."""
    mpl.mkdir(parents=True, exist_ok=True)
    return {CONTEXT_ENV: str(study / CONTEXT),
            "PYTHONPATH": os.pathsep.join(p for p in (str(sdk_root()), path) if p),
            "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(mpl)}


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


def is_inside(root: Path, path: Path) -> bool:
    return path == root or str(path).startswith(str(root) + "/")


def script_interpreter(params: ScriptRunParams, script: Path) -> str | None:
    name = params.interpreter
    if name is None:
        name = _INTERPRETERS.get(script.suffix)
    if name == "python":
        return sys.executable  # the harness env; same filesystem on the compute nodes
    return name


#: what a script that states no walltime, and is not glue or analysis, books
DEFAULT_WALLTIME_MIN = 30


def script_resources(params: ScriptRunParams) -> Resources:
    return Resources(
        ntasks=params.ntasks,
        cpus_per_task=params.cpus_per_task,
        gpus=params.gpus,
        walltime_min=params.walltime_min or DEFAULT_WALLTIME_MIN,
        partition=params.partition,
        account=params.account,
    )


def _resolve(ctx: ToolContext, path: str, operation: Operation = "read") -> Path:
    """A path the call names, under the study when relative, held to what the session may
    ``operation`` (``core/access.py``)."""
    return authorize(SessionPolicy.of(ctx), ctx.workspace.root / Path(path).expanduser(),
                     operation, named=path)


def _handed_context(inputs: list[ArtifactRef]) -> str:
    """The sha256 of the study context the script was handed, as its call hashed it."""
    return next((a.sha256 for a in inputs if a.role == "study_context"), "")


def _siblings(ctx: ToolContext, names: list[str]) -> dict[str, Path]:
    """Each study named, as another study of this one's project beside it
    (core/workspace.py::sibling_file); a name that resolves to none refuses the call."""
    ws = ctx.workspace
    found = {}
    for name in names:
        held = sibling_file(ws.root, ws.origin, Path(name) / META_FILENAME)
        if held is None:
            raise Refused([Precondition(
                id="SCRIPT_STUDY_UNKNOWN", message=f"{name} is no other study of this "
                "study's project beside it", suggestion="name a study directory beside this "
                "one, made from the same project", needs=["studies"])])
        found[name] = held.parent
    return found


def _resolve_input(ctx: ToolContext, path: str, cwd: str | None) -> Path:
    """An input, looked for under the script's cwd and then under the study root — the two
    places a path in a study is written relative to, in the order its outputs are looked
    for (`execution.scripts`): what the script reads is what sits where it runs."""
    at_root = _resolve(ctx, path)
    if cwd is None:
        return at_root
    at_cwd = _resolve(ctx, str(_resolve(ctx, cwd) / path))
    return at_cwd if at_cwd.exists() else at_root


def _placement(ctx: ToolContext, params: ScriptRunParams) -> Placement:
    return place(script_resources(params), ctx.config.session, after=bool(params.after))


def _enforced(ctx: ToolContext) -> bool:
    return ctx.config.sandbox.mode == "enforce"


def _script_writes(ctx: ToolContext, params: ScriptRunParams, cwd: Path,
                   stage: Path, token: str) -> tuple[Path, ...]:
    """What a script may write: its working directory, the directories of its declared
    outputs and results, and a temporary directory in its stage (not the directory the
    study's context was written to, which it reads as it was hashed), each held to the call's
    stage and the session's workspace (``execution/access.py::script_writes``)."""
    named = [*params.outputs, *([params.results] if params.results else [])]
    return script_writes(SessionPolicy.of(ctx), [cwd, stage / f".tmp-{token}", *(
        declared_path(cwd, n).parent for n in named)], stage)


def _script_policy(ctx: ToolContext, params: ScriptRunParams, cwd: Path, stage: Path,
                   token: str) -> str:
    """The allowlist a script runs confined to, written to the study's state directory: what
    the session reads, the software it runs on and the study SDK, its process-shared memory,
    and as its only writable paths those of ``_script_writes``. No network."""
    from myrmidon.execution.sandbox import SYSTEM, Allowlist

    ws = ctx.workspace
    write = _script_writes(ctx, params, cwd, stage, token)
    for w in write:
        w.mkdir(parents=True, exist_ok=True)
    allow = SYSTEM | allowlist(SessionPolicy.of(ctx)) | Allowlist(
        read=(*software_reads(ctx.engines), sdk_root()), write=(*write, Path("/dev/shm")))
    path = ws.state_dir / f"sandbox-{token}.json"
    path.write_text(allow.to_json())
    return str(path)


def script_gate(ctx: ToolContext, params: ScriptRunParams):
    warnings: list[Finding] = []
    checked = ["script", "kind", "inputs", "interpreter", "dependencies", "cwd"]
    if params.kind == "glue" and not params.outputs:
        warnings.append(Precondition(
            id="SCRIPT_GLUE_NO_OUTPUT",
            message="a glue script turns files into files, and this one declares none",
            suggestion="what it writes, in `outputs`",
            needs=["outputs"],
        ))
    if not params.script and not params.code:
        return [Precondition(
            id="SCRIPT_SOURCE_MISSING", message="name the script to run, or give its code",
            suggestion="set script to a file in the study, or code to the program",
            needs=["script", "code"])], checked
    if params.script and params.code:
        return [Precondition(
            id="SCRIPT_SOURCE_CONFLICT", message="a call runs one program: it names a "
            "script and gives code", suggestion="keep script or code, not both",
            needs=["script", "code"])], checked
    if params.kind == "analysis" and not params.results and not params.code:
        warnings.append(Precondition(
            id="SCRIPT_ANALYSIS_NO_RESULTS",
            message="an analysis script's numbers exist only in its `results` file, and "
            "this one names none: whatever it prints is not read",
            suggestion="a JSON file of name → value, named in `results`",
            needs=["results"],
        ))
    if params.kind == "physics":
        warnings.append(Finding(
            id="SCRIPT_IS_PHYSICS",
            message="this script computes what an engine computes: its numbers are its "
            "author's, not an engine's, and the report will say so",
        ))
    if "\n" in params.script or len(params.script) > 4096 or \
            any(len(part) > 255 for part in Path(params.script).parts):
        # a whole program passed as the path: stat() on it raises "File name too long",
        # an OSError that would take the session down instead of being a finding
        return [Precondition(
            id="SCRIPT_NOT_A_PATH",
            message="script is a program's text, not a path to one: script_run runs a "
            "file in the study, so what it ran is kept on record",
            suggestion="pass the program as `code`, which runs it and keeps it on record",
            needs=["code"],
        )], checked
    if params.code:
        return _gated(ctx, params, warnings), checked
    script = _resolve(ctx, params.script, "execute")
    if not script.is_file():
        warnings.append(Precondition(
            id="SCRIPT_MISSING", message=f"script not found: {params.script}",
            needs=["script"],
        ))
    interp = script_interpreter(params, script)
    if interp is not None and shutil.which(interp) is None and not Path(interp).is_file():
        warnings.append(Precondition(
            id="INTERPRETER_MISSING",
            message=f"interpreter '{interp}' not found anywhere on this machine",
            needs=["interpreter"],
        ))
    elif interp is None and script.is_file() and not (script.stat().st_mode & 0o111):
        warnings.append(Precondition(
            id="SCRIPT_NOT_EXECUTABLE",
            message=f"{params.script} is not executable and no interpreter was given",
            needs=["interpreter"],
        ))
    return _gated(ctx, params, warnings), checked


def _gated(ctx: ToolContext, params: ScriptRunParams, warnings: list) -> list:
    """What holds of a call whatever program it runs: its inputs, its dependencies, the
    sandbox it runs in, its working directory."""
    for i, path in enumerate(params.inputs):
        at_root = _resolve(ctx, path)
        at_cwd = _resolve(ctx, str(_resolve(ctx, params.cwd) / path)) if params.cwd else None
        if (at_cwd is not None and at_cwd.is_file() and at_root.is_file()
                and not at_cwd.samefile(at_root)):
            warnings.append(Precondition(
                id=f"SCRIPT_INPUT_NAME_TAKEN_{i}",
                message=f"input {path} names two files: {ctx.workspace.relpath(at_cwd)} under "
                f"cwd and {ctx.workspace.relpath(at_root)} at the study root",
                suggestion="name the input by a path that reaches one of them alone",
                needs=["inputs"]))
        if not _resolve_input(ctx, path, params.cwd).exists():
            looked = " and ".join(dict.fromkeys(
                ([params.cwd] if params.cwd else []) + ["the study root"]))
            warnings.append(Precondition(
                id=f"INPUT_MISSING_{i}",
                message=f"input not found: {path}, looked for under {looked}",
                needs=["inputs"],
            ))
    if params.after:
        store = open_jobstore(ctx.workspace)
        for job_id in params.after:
            try:
                store.get(job_id)
            except JobNotFoundError:
                warnings.append(Precondition(
                    id="AFTER_UNKNOWN_JOB",
                    message=f"dependency job '{job_id}' is not tracked in this workspace",
                    needs=["after"],
                ))

    if _enforced(ctx):
        from myrmidon.core.tool import Refused
        from myrmidon.execution import sandbox

        # the directory this call will make, which no existing path can be: a check makes
        # nothing
        stage = ctx.workspace.root / STATE_DIRNAME / f"script-run-{uuid.uuid4().hex}"
        try:
            _script_writes(ctx, params, _resolve(ctx, params.cwd) if params.cwd else stage,
                           stage, "gate")
        except Refused as refused:
            warnings += refused.findings
        placement = _placement(ctx, params)
        if params.ntasks > 1:
            return [Precondition(
                id="SCRIPT_TASKS_UNCONFINED",
                message="a model-written script of several tasks needs the scheduler's "
                "process sockets, which the sandbox refuses; it does not run unconfined",
                suggestion="run it as one task (cpus_per_task for its threads), or run the "
                "work as an engine stage",
                needs=["ntasks"])]
        if not placement.in_session \
                and ctx.config.sandbox.script_jobs == "refused":
            return [Precondition(
                id="SCRIPT_JOB_UNCONFINED",
                message="this script would be a job, and this machine's nodes cannot run a "
                "model-written script confined ([sandbox] script_jobs = \"refused\")",
                suggestion="fit it in the session envelope (cores and walltime_min), where it "
                "runs confined; or run the work as an engine stage",
                needs=["walltime_min", "ntasks", "cpus_per_task"])]
        if placement.in_session and sandbox.abi() < sandbox.NEEDED_ABI:
            return [Precondition(
                id=sandbox.CODE,
                message="this kernel cannot confine a model-written script, and the "
                "session's sandbox is enforced: it does not run unconfined",
                suggestion="the researcher sets [sandbox] mode = \"off\" to run scripts "
                "unconfined, a choice the ledger records")]
    if params.cwd is not None and not is_inside(ctx.workspace.root, _resolve(ctx, params.cwd)):
        warnings.append(Finding(
            id="CWD_OUTSIDE_WORKSPACE",
            message=f"cwd {params.cwd} is outside the workspace: outputs will be hashed "
            "but recorded with absolute paths, and the workspace does not own them",
        ))
    return warnings


def _run_in_session(ctx: ToolContext, params: ScriptRunParams, spec: JobSpec, argv: list,
                    inputs: list[ArtifactRef], placement: Placement,
                    **common) -> Observation:
    """The script run here and now, bounded by the envelope's minutes, with no job record:
    the ledger event is its whole record."""
    ws = ctx.workspace
    cwd = Path(spec.cwd)
    limit = ctx.config.session.max_minutes
    killed = None
    try:  # the researcher's program, run through the process port as an engine's is
        proc = process.run(ctx, "script", confined(spec), cwd, env={**os.environ, **spec.env},
                           timeout=limit * 60)
        (cwd / spec.stdout).write_text(proc.stdout)
        (cwd / spec.stderr).write_text(proc.stderr)
        exit_code = proc.returncode
        state = JobState.COMPLETED if exit_code == 0 else JobState.FAILED
    except process.TimeoutExpired as exc:  # what it wrote before it was killed is its log
        for name, written in ((spec.stdout, exc.stdout), (spec.stderr, exc.stderr)):
            text = written.decode(errors="replace") if isinstance(written, bytes) else written
            (cwd / name).write_text(text or "")
        exit_code, state = None, JobState.FAILED
        killed = (f"killed at the session envelope's {limit} min: work of that size is a "
                  "job — state walltime_min above the envelope and it is submitted")
    collected = collect_outputs(cwd, params.outputs, spec.stdout, spec.stderr, exit_code,
                                ws.root, results=params.results, links=common.pop("links"),
                                study=CONTEXT_ENV in spec.env,
                                context=Path(spec.env[CONTEXT_ENV]) if CONTEXT_ENV in spec.env
                                else None, context_sha=_handed_context(inputs))
    if killed:
        collected.diagnosis, collected.timed_out = killed, True
        collected.hint = "set walltime_min above the session envelope's minutes"
    label = common.pop("label")
    collected.artifacts = [*collected.artifacts, *common.pop("wrote")]
    return script_observation(
        label, state, exit_code, collected,
        f"{label} ran in the session: {len(collected.artifacts)} output artifact(s) in "
        f"{ws.relpath(cwd)}; booked nothing ({placement.reason}).",
        job_id="", state=state.value, exit_code=exit_code, command=argv, inputs=inputs,
        core_h_estimate=0.0, placement="session", **common)


def _governed(ws) -> dict:
    """What the study's mandate states that a script reads: its question, its digest and the
    researcher's locks on the protocol (``locks``)."""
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
    ws = ctx.workspace
    token = uuid.uuid4().hex[:6]
    stem = Path(params.script).stem if params.script else INLINE.removesuffix(".py")
    stage = ws.stage(params.stage)
    if _enforced(ctx) or params.code:  # a directory of its own call alone
        stage = ws.run_dir(stage, f"{stem}-{token}")
    cwd = _resolve(ctx, params.cwd) if params.cwd else stage
    cwd.mkdir(parents=True, exist_ok=True)
    if params.code:
        script = cwd / INLINE
        script.write_text(params.code)
    else:
        script = _resolve(ctx, params.script, "execute")
    interp = sys.executable if params.code else script_interpreter(params, script)
    # a Python program that imports the study's SDK is handed the study; any other, nothing
    siblings = _siblings(ctx, params.studies)
    reads_study = interp == sys.executable and (bool(siblings) or SDK_MODULE in (
        params.code or script.read_text(errors="replace")))
    # every file the study context names is an input, hashed before the run; what the
    # harness writes for the script, in a directory of the call's own, is its output too
    study = stage / f".study-{token}"
    handed = (write_study_context(ctx, study, sdk_root() / SDK_MODULE / "__init__.py",
                                  siblings, _governed(ws)) if reads_study else [])
    wrote = [a for a in handed if (ws.root / a.path).resolve().is_relative_to(study.resolve())]
    if params.code:  # the program the call was given, kept as the file it ran
        wrote.insert(0, ArtifactRef.from_path(script, "script", root=ws.root))
    argv = ([interp] if interp else []) + [str(script), *params.args]
    tmp = stage / f".tmp-{token}"
    spec = JobSpec(
        argv=argv,
        cwd=cwd,
        env={**params.env, **({"TMPDIR": str(tmp)} if _enforced(ctx) else {}),
             **(_study_env(study, tmp, params.env.get("PYTHONPATH")
                           or os.environ.get("PYTHONPATH", "")) if reads_study else {})},
        stdout=f"{script.stem}-{token}.out",
        stderr=f"{script.stem}-{token}.err",
        resources=script_resources(params),
        sandbox=_script_policy(ctx, params, cwd, stage, token) if _enforced(ctx) else None,
    )
    commit, dirty = git_state(ctx, script)
    named = {p: _resolve_input(ctx, p, params.cwd) for p in params.inputs}
    inputs = [ArtifactRef.from_path(script, "script", root=ws.root)] + [
        ArtifactRef.from_path(path, "input", root=ws.root) for path in named.values()]
    # each declared input opens by the name it was declared with, from where the script runs
    links = link_inputs(cwd, named)
    inputs = list({a.path: a for a in [*inputs, *handed]}.values())
    label = params.label or f"script:{stem}"
    identity = dict(
        script=params.script or ws.relpath(script), interpreter=interp, git_commit=commit,
        git_dirty=dirty,
        outputs_expected=params.outputs, script_kind=params.kind,
    )
    placement = _placement(ctx, params)
    if placement.in_session:
        return _run_in_session(ctx, params, spec, argv, inputs, placement, label=label,
                               wrote=wrote, links=links, **identity)

    job_id, est = submit_job(
        ctx, spec, kind="script", label=label, after=params.after,
        meta={
            "script_kind": params.kind, "script": str(script),
            "outputs": params.outputs, "results": params.results,
            "study": reads_study, "context_sha256": _handed_context(inputs),
            "git_commit": commit, "git_dirty": dirty, "input_links": links,
        },
    )

    state = JobState.QUEUED
    exit_code = None
    if params.wait_seconds:
        deadline = time.monotonic() + params.wait_seconds
        interval = 0.2  # first look soon, then back off to every 2 s (as job_status does)
        while True:
            _, state, exit_code, _ = refresh(ctx, job_id)
            if state.terminal or time.monotonic() >= deadline:
                break
            time.sleep(min(interval, max(0.1, deadline - time.monotonic())))
            interval = min(2.0, interval * 2)

    where = ws.relpath(cwd)
    version = f" @ {commit}{'+dirty' if dirty else ''}" if commit else ""
    common = dict(
        job_id=job_id, state=state.value, exit_code=exit_code, command=argv,
        inputs=inputs, core_h_estimate=est, placement="job", **identity,
    )
    if not state.terminal:
        return Observation(
            ok=True, artifacts=wrote,
            summary=f"{label} submitted via {ctx.backend.name} as {job_id}{version}; "
            f"est. {est} core-h; cwd {where}. Poll with job_status; once it has ended the "
            "same call collects the declared outputs.",
            **common,
        )
    store = open_jobstore(ws)
    collected = collect_script_job(store.get(job_id), ws.root)
    collected.artifacts = [*collected.artifacts, *wrote]
    # collected here, with this call's ledger event: job_status will not collect it again
    store.set_meta(job_id, collected=True)
    return script_observation(
        label, state, exit_code, collected,
        f"{label} completed{version}: {len(collected.artifacts)} output artifact(s) in "
        f"{where}; est. {est} core-h.", **common)


@collector("script")
def _collect_script(ctx: ToolContext, record, state: JobState, exit_code: int | None):
    """A script job that has ended: its declared outputs hashed and its results read."""
    record = open_jobstore(ctx.workspace).get(record.job_id)  # state and exit code stored
    collected = collect_script_job(record, ctx.workspace.root)
    meta = record.meta
    label = record.label or record.job_id
    return script_observation(
        label, state, exit_code, collected,
        f"{label} completed: {len(collected.artifacts)} declared output artifact(s) hashed.",
        job_id=record.job_id, state=state.value, exit_code=exit_code,
        core_h_estimate=meta.get("core_h_estimate"), script=meta.get("script", ""),
        git_commit=meta.get("git_commit"), git_dirty=meta.get("git_dirty"),
        outputs_expected=meta.get("outputs", []), script_kind=meta.get("script_kind", ""),
        placement="job",
    )
