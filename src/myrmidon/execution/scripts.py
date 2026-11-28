"""Collect a finished script: declared outputs hashed, results read, failure diagnosed.

Shared by ``script_run`` (a script run in the session, or a job it waited for) and
``job_status`` (which collects a job the first time it sees it ended) so a script is
collected identically whichever tool the agent reaches for.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.execution.backend import JobState
from myrmidon.execution.jobstore import JobRecord
from myrmidon.text import tail

_GLOB_CHARS = set("*?[")

#: (what a failed script's log shows, what it means, the one move that changes the outcome)
_DIAGNOSES: list[tuple[str, str, str]] = [
    (r"Traceback \(most recent call last\)", "Python exception — see the last log line", ""),
    (r"DUE TO TIME LIMIT", "SLURM killed the job at its walltime — raise walltime_min",
     "raise walltime_min"),
    (r"Out Of Memory|MemoryError|oom-kill", "out of memory", ""),
    (r"command not found|No such file or directory", "missing executable or path", ""),
    (r"ModuleNotFoundError|ImportError", "Python import failed — wrong interpreter/env?",
     "set interpreter to a Python that has the module"),
]


@dataclass
class ScriptCollection:
    artifacts: list[ArtifactRef] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)  # an analysis script's numbers
    log_tail: str | None = None
    diagnosis: str | None = None
    hint: str = ""  # the one move that changes a failed script's outcome, where it is known
    timed_out: bool = False  # stopped at the session envelope's minutes
    looked_in: list[str] = field(default_factory=list)  # where the outputs were looked for
    stdout_tail: str | None = None  # the last lines a script that read the study printed
    #: the files a script that read the study says it opened, of those it was handed
    opened: list[str] | None = None
    #: the measurements a script that read the study recorded, kept as its word
    measurements: list[dict] = field(default_factory=list)
    #: why a measurement or a figure's evidence it recorded was not kept
    findings: list = field(default_factory=list)


def _tail(path: Path, n: int = 20) -> str:
    return tail(path.read_text(errors="replace"), n) if path.exists() else ""


def _read_results(cwd: Path, name: str, out: ScriptCollection, root: Path) -> None:
    """The results file an analysis script declared: a JSON object of name → value, hashed
    like an output and read into the collection, looked for where the outputs are. Missing
    or not an object, it is a missing output, since the numbers it promised do not exist."""
    found = _matches(str(declared_path(cwd, name)), cwd)
    if not found:
        out.missing.append(name)
        return
    path = found[0]
    try:
        data = json.loads(path.read_text())
    except ValueError as exc:
        out.missing.append(name)
        out.diagnosis = f"results file {name} is not JSON: {exc}"
        return
    if not isinstance(data, dict):
        out.missing.append(name)
        out.diagnosis = f"results file {name} must hold a JSON object of name → value"
        return
    out.results = data
    out.artifacts.append(ArtifactRef.from_path(path, "data", root=root))


def where(directory: Path, root: Path) -> str:
    """A directory as the study names it: relative to the study root, the root itself as
    'the study root', and one outside as it is."""
    try:
        rel = str(directory.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(directory)
    return "the study root" if rel == "." else rel


#: the line a script's stderr states its exception on (``AttributeError: …``), never a
#: launcher's own (``srun: error: …``)
_EXCEPTION = re.compile(r"^[A-Za-z_.]+(Error|Exception|Exit|Interrupt)\b")
#: the lines of a failed script's stderr its log_tail holds
SCRIPT_TAIL_LINES = 30


def exception_line(stderr: str) -> str | None:
    """The last line of ``stderr`` that states an exception, else its last ``Traceback``
    line when no exception line follows it (a traceback cut short); None when neither."""
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    raised = [i for i, ln in enumerate(lines) if _EXCEPTION.match(ln)]
    traced = [i for i, ln in enumerate(lines) if ln.startswith("Traceback")]
    if raised and not (traced and traced[-1] > raised[-1]):
        return lines[raised[-1]][:200]
    return lines[traced[-1]] if traced else None


def link_inputs(cwd: Path, named: dict[str, Path]) -> list[str]:
    """A symlink at ``cwd / name`` (parents made) to the file the call resolved and hashed,
    for each declared input name nothing under ``cwd`` holds, so the script opens the name
    it declared; the names linked, for :func:`collect_outputs` to remove."""
    linked = []
    for name, target in named.items():
        link = declared_path(cwd, name)
        if (Path(name).is_absolute() or link.exists() or link.is_symlink()
                or not link.parent.resolve().is_relative_to(cwd.resolve())):
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
        linked.append(name)
    return linked


def declared_path(cwd: Path, name: str) -> Path:
    """Where a script's declared output or results file is, relative to its working
    directory (an absolute name as given): the one place it is granted to write it and the
    one place it is collected from."""
    return cwd / name


def _matches(pattern: str, base: Path) -> list[Path]:
    if _GLOB_CHARS & set(pattern):
        # pathlib refuses an absolute glob ("Non-relative patterns are unsupported");
        # an output declared with an absolute path (a script whose cwd is outside the
        # workspace) is globbed from its own anchor instead
        pat = Path(pattern)
        if pat.is_absolute():
            base, pattern = Path(pat.anchor), str(pat.relative_to(pat.anchor))
        return sorted(p for p in base.glob(pattern) if p.is_file())
    candidate = base / pattern
    return [candidate] if candidate.is_file() else []


def collect_outputs(cwd: Path, patterns: list[str], stdout: str, stderr: str,
                    exit_code: int | None, root: Path,
                    results: str | None = None, study: bool = False,
                    context: Path | None = None, context_sha: str = "",
                    links: list[str] = ()) -> ScriptCollection:
    """The declared outputs, each looked for where :func:`declared_path` puts it, the
    place the script was granted to write it. A script handed
    the study (``study``) also leaves in its cwd the values it recorded, the figures it
    saved, the measurements it made and the files it says it opened (the ``myrmidon_study``
    package), each measurement and figure evidence held to ``context``, what it was handed;
    and what it printed is kept."""
    for name in links:  # the inputs linked for the run are never its outputs
        link = declared_path(cwd, name)
        if link.is_symlink():
            link.unlink()
    out = ScriptCollection()
    out.looked_in = [where(cwd, root)]
    for pattern in patterns:
        matches = _matches(str(declared_path(cwd, pattern)), cwd)
        if not matches:
            out.missing.append(pattern)
        out.artifacts += [ArtifactRef.from_path(p, "output", root=root) for p in matches]
    if results:
        _read_results(cwd, results, out, root)
    if study:
        _study_left(cwd, root, results, out, context, context_sha)

    stdout_tail = _tail(cwd / stdout)
    stderr_tail = _tail(cwd / stderr, SCRIPT_TAIL_LINES)
    if study:
        out.stdout_tail = stdout_tail or None
    text = stdout_tail + "\n" + stderr_tail
    if exit_code not in (0, None) or out.missing:
        out.log_tail = "\n".join(s for s in (stdout_tail, stderr_tail) if s) or None
        for pattern, diagnosis, hint in _DIAGNOSES:
            if re.search(pattern, text):
                out.diagnosis, out.hint = diagnosis, hint
                break
        raised = exception_line(stderr_tail)
        if raised:
            out.diagnosis = raised
    return out


#: why a measurement or a figure's evidence a script recorded is not kept
NOT_OF_THIS_STUDY = "SCRIPT_EVIDENCE_NOT_OF_THIS_STUDY"


def _not_handed(cited: dict, handed: dict, runs: set[str], root: Path) -> str:
    """Why what a script cites (a ``run``, a ``reference``, ``sources``) is not what it was
    handed, unchanged; "" when it is."""
    from myrmidon.core.artifacts import sha256_file

    run = cited.get("run")
    if run and run not in runs and not any(r.partition("@")[2] == run for r in runs):
        return f"run {run} is none the script was handed: {sorted(runs)}"
    for path in [*cited.get("sources", []), *([cited["reference"]]
                                              if cited.get("reference") else [])]:
        if path not in handed:
            return f"{path} is no file the script was handed"
        if not (root / path).is_file() or sha256_file(root / path) != handed[path]:
            return f"{path} is not the bytes the script was handed"
    return ""


def _evidence(cwd: Path, root: Path, context: Path | None, out: ScriptCollection,
              figures: list[Path], context_sha: str = "") -> None:
    """The measurements the script recorded and its figures' evidence, each kept where the
    run and the files it cites are the ones it was handed, unchanged; refused otherwise."""
    import myrmidon_study as study_sdk
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observable import MeasurementContext
    from myrmidon.core.validation import Finding

    try:
        held = json.loads(context.read_text()) if context is not None else {}
    except (OSError, ValueError):
        held = {}
    if context_sha and (context is None or not context.is_file()
                        or sha256_file(context) != context_sha):
        held = {}  # the script changed what it was handed: nothing it cites is held to it
    handed = held.get("handed", {})
    runs = ({s.get("run_id") for s in held.get("stages", {}).values()}
            | set(held.get("runs", {}))) - {None, ""}
    try:
        recorded = json.loads((cwd / study_sdk.MEASUREMENTS).read_text())
    except (OSError, ValueError):
        recorded = []
    for m in recorded if isinstance(recorded, list) else []:
        why = _not_handed(m, handed, runs, root)
        if why:
            out.findings.append(Finding(id=NOT_OF_THIS_STUDY, message=f"measurement "
                                        f"{m.get('name')!r} not kept: {why}"))
            continue
        reference = m.get("reference")
        run = m.get("run", "")
        run = next((r for r in runs if run and (r == run or r.partition("@")[2] == run)), run)
        context_of = MeasurementContext(
            run_id=run, provenance="script_declared",
            reference_artifact=(ArtifactRef(path=reference, role="reference",
                                            sha256=handed[reference],
                                            size_bytes=(root / reference).stat().st_size)
                                if reference else None),
            applied_transforms=m.get("transforms", [])).resolved()
        out.measurements.append({k: m.get(k) for k in ("name", "statistics", "unit", "stage",
                                                       "sources")}
                                | {"context": context_of.model_dump(mode="json")})
    for figure in figures:
        side = figure.with_name(figure.name + ".myrmidon.json")
        try:
            cited = json.loads(side.read_text()).get("evidence", {})
        except (OSError, ValueError, AttributeError):
            continue
        why = _not_handed(cited, handed, runs, root)
        if why:
            out.findings.append(Finding(id=NOT_OF_THIS_STUDY, message=f"the evidence of "
                                        f"{figure.name} not kept: {why}"))
            side.unlink(missing_ok=True)
            continue
        out.artifacts.append(ArtifactRef.from_path(side, "figure_evidence", root=root))


def _study_left(cwd: Path, root: Path, results: str | None, out: ScriptCollection,
                context: Path | None = None, context_sha: str = "") -> None:
    """What a script handed the study left in its working directory ``cwd``: the values it
    recorded, beside a declared results file's; each figure it saved, as a figure of the
    call; the measurements it made and its figures' evidence, held to what it was handed
    (``context``); the files it says it opened."""
    import myrmidon_study as study_sdk
    from myrmidon.execution.study_context import opened

    if (cwd / study_sdk.RESULTS).is_file():
        declared = dict(out.results)
        _read_results(cwd, study_sdk.RESULTS, out, root)
        # what the script recorded beside a results file it declared: the declared file's
        # values stand where both name one
        out.results = {**out.results, **declared}
    try:
        figures = json.loads((cwd / study_sdk.FIGURES).read_text())
    except (OSError, ValueError):
        figures = []
    kept = []
    for path in figures if isinstance(figures, list) else []:
        figure = Path(path)
        if figure.is_file() and figure.resolve().is_relative_to(cwd.resolve()):
            out.artifacts.append(ArtifactRef.from_path(figure, "figure", root=root))
            kept.append(figure)
    _evidence(cwd, root, context, out, kept, context_sha)
    out.opened = opened(cwd, root)


def collect_script_job(record: JobRecord, root: Path) -> ScriptCollection:
    from myrmidon_study import CONTEXT_ENV

    context = record.spec.env.get(CONTEXT_ENV)
    return collect_outputs(Path(record.spec.cwd), record.meta.get("outputs", []),
                           record.spec.stdout, record.spec.stderr, record.exit_code, root,
                           results=record.meta.get("results"),
                           study=bool(record.meta.get("study")),
                           context=Path(context) if context else None,
                           context_sha=record.meta.get("context_sha256", ""),
                           links=record.meta.get("input_links", []))


def script_observation(label: str, state: JobState, exit_code: int | None,
                       collected: ScriptCollection, done: str, /, **fields):
    """A script that has ended, as one observation: ``done`` when it completed with every
    declared output, else what failed — the same for a run in the session, for the
    submission that waited and for the job_status that collected it."""
    from myrmidon.core.observation import Observation, failed

    said = {k: v for k, v in (("stdout_tail", collected.stdout_tail),
                              ("opened", collected.opened)) if v is not None}
    if collected.findings:
        fields = {**fields, "findings": [*fields.get("findings", []), *collected.findings]}
    if state == JobState.COMPLETED and not collected.missing:
        from myrmidon.core.observable import ScriptMeasurements

        kept = (ScriptMeasurements(measurements=collected.measurements)
                if collected.measurements else None)
        return Observation(ok=True, summary=done, artifacts=collected.artifacts,
                           results=collected.results, result=kept, **said, **fields)
    why = (
        f"{state.value.lower()} (exit {exit_code})" if state != JobState.COMPLETED
        else f"completed but {len(collected.missing)} declared output(s) missing: "
        f"{collected.missing}, looked for in {' and '.join(collected.looked_in)}"
    )
    if state == JobState.COMPLETED:
        code, hint = "SCRIPT_OUTPUTS_MISSING", (
            collected.hint or "set outputs and results to the paths the script writes, "
            "relative to cwd (by default the call's own run directory)")
    elif state == JobState.TIMEOUT or collected.timed_out:
        code, hint = "RUN_WALLTIME_REACHED", collected.hint or "raise walltime_min"
    elif state == JobState.CANCELLED:
        code, hint = "JOB_CANCELLED", ""
    else:
        code, hint = "SCRIPT_FAILED", collected.hint
    return failed(
        code, f"{label} {why}" + (f" — {collected.diagnosis}" if collected.diagnosis else ""),
        hint, artifacts=collected.artifacts, outputs_missing=collected.missing,
        results=collected.results, diagnosis=collected.diagnosis, log_tail=collected.log_tail,
        **said, **fields,
    )


def git_state(ctx, path: Path) -> tuple[str | None, bool | None]:
    """(short commit, dirty) of the git repo containing ``path``, as git answers through the
    process port; (None, None) when it is not under git or git is unavailable."""
    from myrmidon.engines import process

    enclosing = [path.parent, *path.parent.parents]
    if not any((d / ".git").exists() for d in enclosing):
        return None, None
    try:
        head = process.run(ctx, "git", ["git", "-C", path.parent, "rev-parse", "--short",
                                        "HEAD"], timeout=20)
        if head.returncode != 0:
            return None, None
        status = process.run(ctx, "git", ["git", "-C", path.parent, "status", "--porcelain",
                                          "--untracked-files=no"], timeout=20)
    except (OSError, process.TimeoutExpired):
        return None, None
    return head.stdout.strip(), bool(status.stdout.strip())
