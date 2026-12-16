"""A GROMACS run as a job: the prefix its outputs carry, what it shows while it runs, and
what it returns once it has ended."""

from __future__ import annotations

import re
from pathlib import Path

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observation import Observation, RunProgress, failed
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.gromacs.parse import (
    ROLE_BY_SUFFIX,
    TIME_LIMIT,
    apply_progress_restart,
    dynamics_end,
    dynamics_parameters,
    has_energy_frame,
    is_gromacs_text,
    parse_nsteps,
    parse_progress,
    read_progress_lines,
    run_facts,
    walltime_diagnosis,
    warning_counts,
)
from myrmidon.engines.partner import PartnerCollectionRequest, PartnerCommand, PartnerResources
from myrmidon.execution.backend import JobState
from myrmidon.execution.collect import (
    attempt_started,
    output_issue,
    progress,
    progress_start_evidence,
    read_progress,
)
from myrmidon.execution.jobstore import JobRecord
from myrmidon.execution.receipt import changed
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
        prefix=str(prefix) if prefix else None, started_at=attempt_started(record),
        input_hashes=record.meta.get("input_hashes", {}),
        resources=PartnerResources(resources.ntasks, resources.cpus_per_task,
                                   resources.walltime_min, resources.partition,
                                   resources.gpus, resources.gpu))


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


@progress("gromacs", sources=lambda record: (f"{spec_deffnm(record)}.log", record.spec.stderr))
def run_progress(record: JobRecord) -> tuple[RunProgress, str]:
    """Sample mdrun's current segment and report the last printed step."""
    def consume(log, lines):
        read_progress_lines(log, lines)
        if (log.fields.get("checkpoint") and "resumed" not in log.fields
                and not log.value.sample_gap and log.value.previous is None):
            apply_progress_restart(log, progress_start_evidence(record, record.spec.stderr))

    value = read_progress(record, f"{spec_deffnm(record)}.log", consume)
    bits = []
    if value.step is not None:
        bits.append(f"last printed step {value.step}")
    if value.steps_completed is not None and value.steps_requested is not None:
        bits.append(f"{value.steps_completed} of {value.steps_requested} steps this attempt "
                    "at that log entry")
    if value.steps_completed == 0:
        bits.append(value.facts["current_step"].unavailable_reason)
    if value.time_ps is not None:
        bits.append(f"{value.time_ps} ps")
    if value.ns_per_day is not None:
        bits.append(f"{value.ns_per_day} ns/day (historical)")
    return value, " · ".join(bits)


def collect_run(ctx: ToolContext, record: JobRecord, state: JobState,
                exit_code: int | None) -> Observation:
    """Collect a scheduler record through the same portable partner request."""
    return collect_partner(ctx, collection_request(record, state, exit_code), record=record)


def collect_partner(ctx: ToolContext, request: PartnerCollectionRequest, *,
                    record: JobRecord | None = None) -> Observation:
    """A GROMACS run that has ended: its output files by role, or, when it failed, the
    tail of its log and stderr for the reader to diagnose, and the scheduler's word when
    it was a walltime kill."""
    state = request.state
    cwd = request.cwd
    deffnm = partner_prefix(request)
    log_path = _output_path(request, "-g", ".log")
    engine_log = log_path.read_text(errors="replace") if log_path.is_file() else ""
    stderr_path = cwd / _partner_stderr(request)
    stderr = stderr_path.read_text(errors="replace") if stderr_path.is_file() else ""

    standalone = not request.companions and "mdrun" in request.argv
    spec_receipt = record.spec.receipt if record else None
    execution = {}
    if state is JobState.COMPLETED and standalone and spec_receipt:
        _, execution = changed(spec_receipt, record.meta.get("input_hashes", {}))
    program_exit = execution.get("exit_code") if isinstance(execution, dict) else None
    coupled = bool(request.companions)
    if coupled and state is JobState.COMPLETED and request.exit_code in (0, None):
        partners = [p for p in request.companions if "mdrun" in p.argv]
        if len(partners) != 1:
            return failed("MM_PARTNER_UNVERIFIED", "the launch names no unique mdrun force partner")
        prefix = _argument(partners[0].argv, "-deffnm", "md")
        if request.prefix and request.prefix != prefix:
            return failed("MM_PARTNER_UNVERIFIED", "the recorded MM prefix differs from mdrun's",
                          recorded_prefix=request.prefix, submitted_prefix=prefix)
        return _collect_force_partner(ctx, request, log_path, engine_log)
    integrator = ""
    mode_log = engine_log
    successful = (state is JobState.COMPLETED and request.exit_code in (0, None)
                  and program_exit in (0, None))
    if (state is JobState.COMPLETED and standalone
            and output_issue(log_path, cwd, request.started_at)):
        mode_log = ""
    if successful and standalone and "-rerun" in request.argv:
        params, _ = _run_parameters(request, mode_log)
        expected = [log_path, _output_path(request, "-e", ".edr")]
        # In a rerun -o names the trajectory, but mdrun skips opening it when
        # all three uncompressed output intervals are known to be zero.
        if any(key not in params or int(params[key]) != 0 for key in _TRR_INTERVALS):
            expected.append(_output_path(request, "-o", ".trr"))
        artifacts, missing = _collect_outputs(ctx, request, expected, set())
        if not is_gromacs_text(engine_log):
            missing.setdefault(ctx.workspace.relpath(log_path), "not an mdrun log")
        if missing:
            return _missing_outputs(request, "rerun", artifacts, missing)
        return _completed(ctx, request, artifacts, log_path, engine_log)
    if state is JobState.COMPLETED and standalone and "-rerun" not in request.argv:
        params, source = _run_parameters(request, mode_log)
        integrator = params.get("integrator", "").lower()
        if (integrator in _DYNAMICS and params.get("nsteps") != "0"
                or not integrator and "-s" in request.argv):
            return _complete_dynamics(ctx, request, record, params, source, engine_log, stderr,
                                      program_exit)

    artifacts = []
    checkpoint = _output_path(request, "-cpo", ".cpt")
    partner_outputs = {_output_path(request, flag, suffix) for flag, suffix in
                       (("-g", ".log"), ("-e", ".edr"), ("-o", ".trr"),
                        ("-x", ".xtc"), ("-c", ".gro"))} if coupled else set()
    outputs = partner_outputs if coupled else set(cwd.glob(f"{deffnm}*"))
    if standalone:
        outputs.update((checkpoint, log_path, _output_path(request, "-c", ".gro")))
    for path in sorted(outputs):
        if path.suffix not in ROLE_BY_SUFFIX or not path.is_file():
            continue
        if (coupled and request.started_at is not None
                and output_issue(path, cwd, request.started_at)):
            continue
        if standalone and state is JobState.COMPLETED and output_issue(
                path, cwd, request.started_at):
            continue
        if standalone and path.suffix == ".cpt" and (
                path != checkpoint or output_issue(path, cwd, request.started_at)):
            continue
        artifacts.append(ArtifactRef.from_path(path, ROLE_BY_SUFFIX[path.suffix],
                                               root=ctx.workspace.root))
    if successful:
        from myrmidon.engines.gromacs.run import EM_INTEGRATORS

        return _completed(ctx, request, artifacts, log_path, mode_log,
                          minimisation=integrator in EM_INTEGRATORS)
    if state is JobState.COMPLETED:
        return failed("GMX_MDRUN_FAILED",
                      f"scheduler exit {request.exit_code}, program exit {program_exit}",
                      job_id=request.job_id, state=state.value, exit_code=request.exit_code,
                      program_exit_code=program_exit,
                      artifacts=artifacts, log_tail=tail(engine_log + "\n" + stderr,
                                                        ERROR_TAIL_LINES))
    return _failed(ctx, request, artifacts, log_path, engine_log, stderr_path, stderr,
                   engine_log + "\n" + stderr)


_TRR_INTERVALS = ("nstxout", "nstvout", "nstfout")
_DYNAMICS = frozenset({"md", "md-vv", "md-vv-avek", "sd", "sd1", "bd"})


def _argument(argv: tuple[str, ...], flag: str, default: str) -> str:
    return argv[argv.index(flag) + 1] if flag in argv else default


def _mdrun_argv(request: PartnerCollectionRequest) -> tuple[str, ...]:
    return next((p.argv for p in request.companions if "mdrun" in p.argv), request.argv)


def _output_path(request: PartnerCollectionRequest, flag: str, suffix: str) -> Path:
    """The file mdrun wrote for ``flag``; under -noappend, the latest of its numbered parts
    (``md.part0002.log``), which holds this attempt's segment."""
    argv = _mdrun_argv(request)
    path = request.cwd / _argument(argv, flag, f"{partner_prefix(request)}{suffix}")
    if "-noappend" in argv and not path.exists():
        parts = sorted(path.parent.glob(f"{path.stem}.part[0-9][0-9][0-9][0-9]{path.suffix}"))
        if parts:
            return parts[-1]
    return path


def _run_parameters(request: PartnerCollectionRequest, log: str) -> tuple[dict[str, str], Path]:
    """Prefer the submitted run input's parameters over mdrun's log copy."""
    from myrmidon.engines.gromacs.run import run_input_held

    log_path = _output_path(request, "-g", ".log")
    parameters = dynamics_parameters(log)
    argv = _mdrun_argv(request)
    tpr = request.cwd / _argument(argv, "-s", f"{partner_prefix(request)}.tpr")
    if tpr.is_file():
        held = run_input_held(tpr).value
        expected = request.input_hashes.get(str(tpr.resolve()))
        if held and (expected is None or held.get("sha256") == expected):
            parameters.update(held)
            log_path = tpr
    override = _argument(argv, "-nsteps", "-2")
    if override != "-2":
        parameters["nsteps"] = override
    return parameters, log_path


def _expected_outputs(request: PartnerCollectionRequest, parameters: dict, *,
                      structure: bool = True) -> list[Path]:
    """The mdrun outputs enabled by its command and compiled output intervals."""
    outputs = [("-g", ".log")]
    if structure and "-noconfout" not in _mdrun_argv(request):
        outputs.append(("-c", ".gro"))
    if int(parameters.get("nstenergy", 1000)) > 0:
        outputs.append(("-e", ".edr"))
    if int(parameters.get("nstxout-compressed", 0)) > 0:
        outputs.append(("-x", ".xtc"))
    if any(int(parameters.get(k, 0)) > 0 for k in _TRR_INTERVALS):
        outputs.append(("-o", ".trr"))
    return [_output_path(request, flag, suffix) for flag, suffix in outputs]


def _read_output(path: Path) -> None:
    """Check declared output files with bounded reads, without invoking the engine."""
    from myrmidon.engines.gromacs.common import read_gro_info
    from myrmidon.engines.synthetic import written

    if path.suffix == ".gro":
        atoms, box = read_gro_info(path)
        if atoms <= 0 or box is None:
            raise ValueError("the final structure has no atoms or box")
    elif path.suffix in (".xtc", ".trr"):
        from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

        with (XTCFile if path.suffix == ".xtc" else TRRFile)(str(path)) as frames:
            frames.read()
    elif path.suffix == ".edr":
        synthetic = written(path)
        if not (synthetic.get("terms") and synthetic.get("time_ps") if synthetic is not None
                else has_energy_frame(path)):
            raise ValueError("the energy file has no complete readable energy frame")


def _collect_outputs(ctx: ToolContext, request: PartnerCollectionRequest, expected: list[Path],
                     optional: set[Path]) -> tuple[list[ArtifactRef], dict[str, str]]:
    """Read declared role files drawn from exact names in the command."""
    missing = {}
    artifacts = []
    for path in dict.fromkeys([*expected, *sorted(optional)]):
        try:
            issue = output_issue(path, request.cwd, request.started_at)
            if not issue:
                _read_output(path)
                artifacts.append(ArtifactRef.from_path(path, ROLE_BY_SUFFIX[path.suffix],
                                                       root=ctx.workspace.root))
        except (OSError, ValueError, EOFError, StopIteration, KeyError) as exc:
            # No data lost: Declared outputs are reported below by path; optional files are omitted.
            issue = str(exc) or "unreadable"
        if issue and path in expected:
            missing[ctx.workspace.relpath(path)] = issue
    return artifacts, missing


def _collect_force_partner(ctx: ToolContext, request: PartnerCollectionRequest, log_path: Path,
                           log: str) -> Observation:
    """Read the force partner's output roles. CPMD accounts for completed dynamics."""
    if output_issue(log_path, request.cwd, request.started_at) is not None:
        log = ""
    parameters, _ = _run_parameters(request, log)
    expected = _expected_outputs(request, parameters, structure=False)
    optional = {_output_path(request, flag, suffix) for flag, suffix in
                (("-o", ".trr"), ("-x", ".xtc"), ("-e", ".edr"), ("-c", ".gro"))}
    artifacts, missing = _collect_outputs(ctx, request, expected, optional)
    if log and not is_gromacs_text(log):
        log_name = ctx.workspace.relpath(log_path)
        missing.setdefault(log_name, "not an mdrun log")
        artifacts = [a for a in artifacts if a.path != log_name]
    if missing:
        message = "Missing or unreadable MM outputs: " + ", ".join(missing)
        return failed("MM_OUTPUTS_NOT_FOUND", message,
                      f"job_status job_id={request.job_id} when its files are available",
                      collection_pending=True, artifacts=artifacts, findings=[Finding(
                          id="MM_OUTPUTS_NOT_FOUND", message="MM output evidence is incomplete",
                          details={"missing_outputs": missing})], missing_outputs=missing)
    return _completed(ctx, request, artifacts, log_path, log)


def _complete_dynamics(ctx: ToolContext, request: PartnerCollectionRequest,
                       record: JobRecord | None, parameters: dict, input_source: Path,
                       log: str, stderr: str, program_exit: int | None) -> Observation:
    """Verify standalone dynamics in absolute steps, using current-attempt outputs."""
    spec_receipt = record.spec.receipt if record else None
    log_path = _output_path(request, "-g", ".log")
    normal, logged, resumed, statistics = dynamics_end(log, stderr)
    init = int(parameters.get("init-step", 0))
    requested = int(parameters["nsteps"]) if "nsteps" in parameters else None
    target = init + requested if requested is not None and requested >= 0 else None
    start = resumed if "-cpi" in request.argv else init
    expected = _expected_outputs(request, parameters)
    checkpoint = _output_path(request, "-cpo", ".cpt")
    # Preserve the restart artifact for the restart preflight, which reads its output names.
    optional = {checkpoint, _output_path(request, "-o", ".trr"),
                _output_path(request, "-x", ".xtc"), _output_path(request, "-e", ".edr")}
    artifacts, missing = _collect_outputs(ctx, request, expected, optional)
    restart_candidate = next((a.path for a in artifacts if a.role == "checkpoint"), None)
    current_log = ctx.workspace.relpath(log_path) not in missing
    observed = logged if current_log else None
    # The closing nsteps_sim includes each step from init, even those without energy
    # samples. A continuation can restore this counter from an earlier segment.
    counted = (init + statistics - 1 if statistics and "-cpi" not in request.argv
               and resumed is None and normal and current_log else None)
    conflict = counted is not None and logged is not None and counted < logged
    counted_end = counted is not None and not conflict
    if counted_end:
        observed = counted
    verified = not conflict and observed is not None and (observed == target or counted_end)
    remaining = max(0, target - observed) if target is not None and verified else None
    facts = dict(
        program_exit_code=program_exit, requested_steps=requested,
        input_source=ctx.workspace.relpath(input_source), start_step=start, target_step=target,
        observed_step=observed, remaining_steps=remaining,
        step_source=ctx.workspace.relpath(log_path) if observed is not None else None,
        step_evidence=("closing_statistics" if counted_end else
                       "last_logged_step" if observed is not None else None),
        completed_steps=observed - start if verified and start is not None else None,
        missing_outputs=missing, restart_candidate=restart_candidate,
    )
    evidence = Finding(id="GMX_DYNAMICS_COMPLETION",
                       message=f"mdrun recorded step {observed}; submitted target step {target}",
                       details=facts)
    reason = None
    pending = False
    code = "GMX_MDRUN_UNVERIFIED"
    if request.exit_code not in (0, None) or program_exit not in (0, None):
        code = "GMX_MDRUN_FAILED"
        reason = f"scheduler exit {request.exit_code}, program exit {program_exit}"
    elif spec_receipt and type(program_exit) is not int:
        reason = "missing the program exit in the execution receipt"
        pending = True
    elif not current_log or not normal or requested is None or not parameters.get("integrator"):
        reason = "missing current mdrun completion, integrator or run length"
        pending = True
    elif conflict:
        code = "GMX_MDRUN_CONFLICT"
        reason = f"closing statistics end at step {counted}, before the last logged step {logged}"
    elif start is not None and (start < init or (target is not None and start > target)):
        reason = f"start step {start} is outside the submitted segment"
    elif target is not None and observed != target:
        if observed is not None and observed < target and counted_end:
            code = "GMX_MDRUN_SHORT"
            reason = f"mdrun counted work through step {observed} of {target}"
        else:
            reason = f"target step {target} cannot be verified from observed step {observed}"
            pending = observed is None or observed < target
    elif missing:
        code = "GMX_MDRUN_OUTPUTS_MISSING"
        reason = "missing or unreadable outputs: " + ", ".join(missing)
        pending = True
    if reason:
        hint = (f"job_status job_id={request.job_id} to re-collect when the evidence is available"
                if pending else "stage_inspect the partial or conflicting run evidence")
        return failed(code, reason, hint, collection_pending=pending,
                      log_tail=tail(log, ERROR_TAIL_LINES), job_id=request.job_id,
                      state=request.state.value, exit_code=request.exit_code, artifacts=artifacts,
                      findings=[evidence], **facts)
    outcome = _completed(ctx, request, artifacts, log_path, log)
    outcome.findings.append(evidence)
    for key, value in facts.items():
        setattr(outcome, key, value)
    outcome.quiet.update(facts)
    return outcome


def _missing_outputs(request: PartnerCollectionRequest, mode: str,
                     artifacts: list[ArtifactRef], missing: dict[str, str]) -> Observation:
    return failed("GMX_MDRUN_OUTPUTS_MISSING",
                  f"missing or unreadable {mode} outputs: " + ", ".join(missing),
                  f"job_status job_id={request.job_id} when its files are available",
                  job_id=request.job_id, state=request.state.value, exit_code=request.exit_code,
                  artifacts=artifacts, missing_outputs=missing, collection_pending=True,
                  findings=[Finding(id="GMX_MDRUN_OUTPUTS_MISSING",
                                    message=f"{mode.capitalize()} output evidence is incomplete",
                                    details={"missing_outputs": missing})])


def _completed(ctx: ToolContext, request: PartnerCollectionRequest,
               artifacts: list[ArtifactRef], log_path: Path, engine_log: str, *,
               minimisation: bool = False) -> Observation:
    """Completed engine work, including zero-step and unconverged minimisation evidence."""
    job_id, state, exit_code = request.job_id, request.state, request.exit_code
    ran = run_facts(engine_log).value if engine_log else {}
    if ran.get("minimisation_steps") == 0 and ran.get("minimisation_converged") is False:
        return failed(
            "MINIMISATION_DID_NOT_RUN",
            f"{job_id} took no minimisation step and did not converge: its run input's "
            f"step limit is nsteps = {parse_nsteps(engine_log)}, the largest force "
            f"{ran.get('final_max_force_kj_mol_nm')} kJ/mol/nm",
            "the step limit is the stage's steps: state them (protocol_write), or "
            "stage_prepare the stage with an nsteps override",
            summary=f"{job_id} completed without minimising: 0 steps, not converged",
            job_id=job_id, state=state.value, exit_code=exit_code, artifacts=artifacts,
            log_tail=tail(engine_log, ERROR_TAIL_LINES))
    if minimisation:
        expected = [log_path]
        if "-noconfout" not in request.argv:
            expected.append(_output_path(request, "-c", ".gro"))
        checked, missing = _collect_outputs(ctx, request, expected, set())
        paths = {ctx.workspace.relpath(path) for path in expected}
        artifacts = [a for a in artifacts if a.path not in paths] + checked
        if "minimisation_converged" not in ran and not (
                ran.get("finished_normally") and "minimisation_steps" in ran):
            missing.setdefault(ctx.workspace.relpath(log_path), "no minimisation end evidence")
        if missing:
            return _missing_outputs(request, "minimisation", artifacts, missing)
    progress = parse_progress(log_path)
    from myrmidon.engines.gromacs.pace import gromacs_pace
    from myrmidon.execution.pace import record_pace

    pace, findings = gromacs_pace(log_path, request.resources,
                        f"{ctx.workspace.root.name} {request.label or job_id}")
    if pace is not None:
        record_pace(ctx.config.pace_file, pace)
    if ran.get("minimisation_converged") is False:
        tolerance = re.search(r"^\s*emtol\s*=\s*(\S+)", engine_log, re.MULTILINE)
        findings = [*findings, Finding(
            id="MINIMISATION_NOT_CONVERGED",
            message=f"the minimisation stopped after {ran.get('minimisation_steps')} steps "
            f"without converging: largest force {ran.get('final_max_force_kj_mol_nm')} "
            f"kJ/mol/nm against the tolerance emtol = "
            f"{tolerance.group(1) if tolerance else 'unread'}",
            suggestion="stage_run through the next stage, or more steps for this one in a "
            "revised mandate",
            details={"steps": ran.get("minimisation_steps"),
                     "final_max_force_kj_mol_nm": ran.get("final_max_force_kj_mol_nm"),
                     "emtol": float(tolerance.group(1)) if tolerance else None})]
    # The coupled collector adds the driver artifacts to the partner's count.
    output_label = "output artifact(s)" if request.companions else "outputs"
    return Observation(
        ok=True,
        summary=f"{job_id} completed, {len(artifacts)} {output_label}.",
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
            record_pace(ctx.config.pace_file, pace)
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
