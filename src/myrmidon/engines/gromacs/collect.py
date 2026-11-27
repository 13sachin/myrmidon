"""A GROMACS run as a job: the prefix its outputs carry, what it shows while it runs, and
what it returns once it has ended."""

from __future__ import annotations

import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation, RunProgress, failed
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Theirs
from myrmidon.engines.gromacs.parse import (
    ROLE_BY_SUFFIX,
    TIME_LIMIT,
    parse_nsteps,
    parse_progress,
    run_facts,
    walltime_diagnosis,
    warning_counts,
)
from myrmidon.engines.partner import PartnerCollectionRequest, PartnerCommand, PartnerResources
from myrmidon.execution.backend import JobState
from myrmidon.execution.jobstore import JobRecord
from myrmidon.text import ERROR_TAIL_LINES, LOG_TAIL_LINES, cut_at_line, tail

# the lines GROMACS heads its error block with, before its own words
_BLOCK_HEAD = ("Program:", "Source file:", "MPI rank:", "Function:")
_DASHES = re.compile(r"^-{10,}\s*$")


def error_block(stderr: str) -> str | None:
    """GROMACS's own words in the first error block of ``stderr`` (the text between two
    lines of dashes that holds ``Program:``): from the line after its ``Program:``,
    ``Source file:``, ``MPI rank:`` and ``Function:`` lines to the line before "For more
    information", at most :data:`myrmidon.text.ERROR_CHARS`; None when no such block is present
    (tests/fixtures/gromacs/mdrun_settle_crash.err)."""
    lines = stderr.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("Program:")), None)
    if start is None:
        return None
    body = []
    for line in lines[start:]:
        if line.startswith("For more information") or _DASHES.match(line):
            break
        if not body and (line.startswith(_BLOCK_HEAD) or not line.strip()):
            continue
        body.append(line)
    text = "\n".join(body).strip()
    return cut_at_line(text) if text else None


def spec_deffnm(record: JobRecord) -> str:
    """The prefix this run's output files carry.

    What the submitting tool recorded comes first. A coupled MiMiC launch puts CPMD in
    `spec.argv` and GROMACS in a partner command, so the argv holds no `-deffnm`; the
    partner's own argv is checked before the default, or collection would report success
    having found none of the MM outputs.
    """
    prefix = record.meta.get("deffnm")
    return _prefix(str(prefix) if prefix else None, tuple(record.spec.argv),
                   tuple(tuple(p.argv) for p in record.spec.coupled or []))


def partner_prefix(request: PartnerCollectionRequest) -> str:
    """Recorded prefix first, then the engine arguments, including coupled commands."""
    return _prefix(request.prefix, request.argv, tuple(p.argv for p in request.companions))


def _prefix(prefix: str | None, argv: tuple[str, ...],
            companion_argv: tuple[tuple[str, ...], ...]) -> str:
    """The engine's output prefix from recorded command evidence."""
    if prefix:
        return prefix
    for command in (argv, *companion_argv):
        if "-deffnm" in command:
            return command[command.index("-deffnm") + 1]
    return "md"


def _partner_stderr(request: PartnerCollectionRequest) -> str:
    """The recorded mdrun stream; the primary stream for a standalone process."""
    if "mdrun" in request.argv:
        return request.stderr
    return next((p.stderr for p in request.companions if "mdrun" in p.argv), request.stderr)



def collection_request(record: JobRecord, state: JobState,
                       exit_code: int | None) -> PartnerCollectionRequest:
    """Read the portable facts of a scheduler record for this engine's collector."""
    resources = record.spec.resources
    prefix = record.meta.get("deffnm")
    return PartnerCollectionRequest(
        cwd=Path(record.spec.cwd), job_id=record.job_id, label=record.label,
        state=state, exit_code=exit_code, stderr=record.spec.stderr,
        argv=tuple(record.spec.argv),
        companions=tuple(PartnerCommand(tuple(p.argv), p.stdout, p.stderr)
                         for p in record.spec.coupled or []),
        prefix=str(prefix) if prefix else None,
        resources=PartnerResources(resources.ntasks, resources.cpus_per_task,
                                   resources.walltime_min, resources.partition))


def diagnose_log(ctx: ToolContext, path: Path) -> Observation:
    """An mdrun log's own account: how far it got and whether it finished, with the LINCS
    warnings of the stderr mdrun wrote beside it (``<name>.stderr``, as a stage runs it);
    where a dynamics run has no such file, ``warnings_unread`` says so, rather than a
    count."""
    from myrmidon.engines.gromacs.run import grompp_errors

    text = path.read_text(errors="replace")
    reading = run_facts(text)
    facts = reading.value
    findings = reading.findings(str(path))
    stderr = path.with_suffix(".stderr")
    if stderr.is_file() and "md_steps_completed" in facts:
        facts["lincs_warnings"] = warning_counts(
            stderr.read_text(errors="replace"))["lincs_warnings"]
    elif "md_steps_completed" in facts:
        facts["warnings_unread"] = {"lincs_warnings": f"no {stderr.name} beside the log"}
    ok = bool(facts.get("finished_normally"))
    summary = (("Run finished normally: " if ok else "Run NOT clean: ")
               + ", ".join(f"{k} {v}" for k, v in facts.items()
                           if k not in ("finished_normally", "warnings_unread")))
    if ok:
        return Observation(ok=True, summary=summary, findings=findings, **facts)
    # mdrun's own words when it stopped on a fatal error; the log's tail holds the rest
    said = grompp_errors(text)
    return failed("GMX_MDRUN_NOT_FINISHED", said[0].message if said else summary,
                  summary=summary, log_tail=tail(text, LOG_TAIL_LINES), findings=findings, **facts)


def run_progress(record: JobRecord) -> tuple[RunProgress | None, str]:
    """mdrun's own counter for a run in flight, and the line that says it."""
    log = Path(record.spec.cwd) / f"{spec_deffnm(record)}.log"
    progress = parse_progress(log)
    if progress is None:
        return None, ""
    bits = []
    if progress.step is not None:
        asked = parse_nsteps(log.read_text(errors="replace"))
        bits.append(f"step {progress.step}" + (f" of {asked}" if asked else ""))
    if progress.time_ps is not None:
        bits.append(f"{progress.time_ps} ps")
    if progress.ns_per_day is not None:
        bits.append(f"{progress.ns_per_day} ns/day")
    return progress, " · ".join(bits)


def collect_run(ctx: ToolContext, record: JobRecord, state: JobState,
                exit_code: int | None) -> Observation:
    """Collect a scheduler record through the same portable partner request."""
    return collect_partner(ctx, collection_request(record, state, exit_code))


def collect_partner(ctx: ToolContext, request: PartnerCollectionRequest) -> Observation:
    """A GROMACS run that has ended: its output files by role, or, when it failed, the
    tail of its log and stderr for the reader to diagnose, and the scheduler's word when
    it was a walltime kill."""
    state = request.state
    cwd = request.cwd
    deffnm = partner_prefix(request)
    outputs = sorted(cwd.glob(f"{deffnm}*"))
    artifacts = [
        ArtifactRef.from_path(p, ROLE_BY_SUFFIX[p.suffix], root=ctx.workspace.root)
        for p in outputs
        if p.suffix in ROLE_BY_SUFFIX
    ]
    log_text = ""
    log_path = cwd / f"{deffnm}.log"
    if log_path.exists():
        log_text += log_path.read_text(errors="replace")
    engine_log = log_text
    stderr_path = cwd / _partner_stderr(request)
    stderr = stderr_path.read_text(errors="replace") if stderr_path.exists() else ""
    if stderr:
        log_text += "\n" + stderr

    if state is JobState.COMPLETED:
        return _completed(ctx, request, artifacts, log_path, engine_log)
    return _failed(ctx, request, artifacts, log_path, engine_log, stderr_path, stderr, log_text)


def _completed(ctx: ToolContext, request: PartnerCollectionRequest,
               artifacts: list[ArtifactRef], log_path: Path, engine_log: str) -> Observation:
    """Completed engine work, including zero-step and unconverged minimisation evidence."""
    job_id, state, exit_code = request.job_id, request.state, request.exit_code
    ran = run_facts(engine_log).value if engine_log else {}
    if ran.get("minimisation_steps") == 0 and ran.get("minimisation_converged") is False:
        return failed(
            "MINIMISATION_DID_NOT_RUN",
            f"{job_id} took no minimisation step and did not converge: its run input's "
            f"step limit is nsteps = {parse_nsteps(engine_log)}, the largest force "
            f"{ran.get('final_max_force_kj_mol_nm')} kJ/mol/nm",
            "the step limit is the stage's steps: state them (mandate_write with "
            "revise=true), or stage_prepare the stage with an nsteps override",
            summary=f"{job_id} completed without minimising: 0 steps, not converged",
            job_id=job_id, state=state.value, exit_code=exit_code, artifacts=artifacts,
            log_tail=tail(engine_log, ERROR_TAIL_LINES))
    progress = parse_progress(log_path)
    from myrmidon.engines.gromacs.pace import gromacs_pace
    from myrmidon.execution.pace import record_pace

    pace, findings = gromacs_pace(log_path, request.resources,
                        f"{ctx.workspace.root.name} {request.label or job_id}")
    if pace is not None:
        record_pace(ctx.config.studies_root, pace)
    if ran.get("minimisation_converged") is False:
        tolerance = re.search(r"^\s*emtol\s*=\s*(\S+)", engine_log, re.MULTILINE)
        findings = [*findings, Theirs(
            id="MINIMISATION_NOT_CONVERGED",
            message=f"the minimisation stopped after {ran.get('minimisation_steps')} steps "
            f"without converging: largest force {ran.get('final_max_force_kj_mol_nm')} "
            f"kJ/mol/nm against the tolerance emtol = "
            f"{tolerance.group(1) if tolerance else 'unread'}",
            suggestion="go on from what it left: stage_run with stage and through set "
            "to the next stage; or minimise further: more steps for this stage "
            "(mandate_write with revise=true)",
            details={"steps": ran.get("minimisation_steps"),
                     "final_max_force_kj_mol_nm": ran.get("final_max_force_kj_mol_nm"),
                     "emtol": float(tolerance.group(1)) if tolerance else None})]
    return Observation(
        ok=True,
        summary=f"{job_id} completed: {len(artifacts)} output artifact(s). "
        "Analyze with observable_measure; do not report values not present in its "
        "observations.",
        job_id=job_id,
        state=state.value,
        exit_code=exit_code,
        progress=progress,
        findings=findings,
        artifacts=artifacts,
    )


def _failed(ctx: ToolContext, request: PartnerCollectionRequest, artifacts: list[ArtifactRef],
            log_path: Path, engine_log: str, stderr_path: Path, stderr: str,
            log_text: str) -> Observation:
    """Scheduler and engine failure evidence with measured timeout pace."""
    job_id, state, exit_code = request.job_id, request.state, request.exit_code
    findings = run_facts(log_path.read_text(errors="replace")).findings(str(log_path)) \
        if log_path.is_file() else []
    diagnosis = None
    if state is JobState.TIMEOUT:
        from myrmidon.engines.gromacs.pace import stopped_pace
        from myrmidon.execution.pace import record_pace

        pace, findings = stopped_pace(log_path, request.resources,
                            f"{ctx.workspace.root.name} {request.label or job_id}")
        if pace is not None:
            record_pace(ctx.config.studies_root, pace)
    if state is JobState.TIMEOUT or re.search(TIME_LIMIT, log_text):
        diagnosis = walltime_diagnosis(log_path, log_text)
    # the stderr's last lines, then the log's: where the engine's words and its last step are
    tail_lines = "\n".join(part for part in (
        tail(stderr, ERROR_TAIL_LINES) if stderr else "",
        tail(engine_log, ERROR_TAIL_LINES) if engine_log else "") if part) or None
    block = error_block(stderr)
    where = ctx.workspace.relpath(stderr_path)
    hint = ""
    if diagnosis:
        code, message = "RUN_WALLTIME_REACHED", diagnosis
    elif state is JobState.CANCELLED:
        code, message = "JOB_CANCELLED", f"{job_id} cancelled"
    elif block:
        code, message = "GMX_MDRUN_FAILED", block
    else:
        code, message = "GMX_MDRUN_FAILED", (
            f"{job_id} {state.value.lower()} (exit {exit_code}); its stderr {where} holds no "
            "GROMACS error block")
        hint = f"file_read path={where}"
    in_tail = bool(block and tail_lines and block.splitlines()[-1] in tail_lines)
    return failed(
        code, message, hint,
        summary=f"{job_id} {state.value.lower()}"
        + (f": {diagnosis}" if diagnosis
           else ": GROMACS's error is in error.message"
           + ("; its own words end log_tail" if in_tail else "") if block
           else f": no GROMACS error block in {where}" if tail_lines
           else " and left no log"),
        job_id=job_id,
        state=state.value,
        exit_code=exit_code,
        diagnosis=diagnosis,
        findings=findings,
        artifacts=artifacts,
        log_tail=tail_lines,
    )
