"""``script_run``: research scripts as first-class, provenance-bearing calls.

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
  ids) and an optional bounded wait so a short job returns its results in one call."""

from __future__ import annotations

import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from myrmidon.analysis.study import CONTEXT, write_study_context
from myrmidon.core.access import Operation, SessionPolicy, authorize
from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation
from myrmidon.core.tool import PREVIEW_HELP, Refused, ToolContext, precheck, tool
from myrmidon.core.validation import Finding, Precondition
from myrmidon.core.workspace import META_FILENAME, STATE_DIRNAME, sibling_file
from myrmidon.engines import process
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
from myrmidon_study import CONTEXT_ENV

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
        "computes, so its numbers are the script's author's and the report says so — "
        "catalog_lookup kind=tool first",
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
        "the call's own run directory), where the script is granted to write them and where "
        "they are collected; hashed at collection, missing ones fail the job and the refusal "
        "names where it looked; a name outside what the script may write is refused before "
        "it runs",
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
            suggestion="declare what it writes in `outputs`; a script that computes numbers "
            "is `analysis` with a `results` file",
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
            suggestion="have the script write a JSON object of name → value and name that "
            "file in `results`",
            needs=["results"],
        ))
    if params.kind == "physics":
        warnings.append(Finding(
            id="SCRIPT_IS_PHYSICS",
            message="this script computes what an engine computes: its numbers are its "
            "author's, not an engine's, and the report will say so",
            suggestion="catalog_lookup kind=tool for the engine that computes this, and say in the "
            "report why the script is the source",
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
                                  siblings) if reads_study else [])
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
