"""Research scripts as first-class, provenance-bearing calls: placed, confined, run and
collected for ``script_run``.

Most of the science in a campaign runs through hand-written scripts, which without a call
of their own would bypass the ledger and the core-hour gate. A script run through the
harness is recorded as an engine run is:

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

A finished script is collected the same for ``script_run`` (a script run in the session,
or a job it waited for) and ``job_status`` (which collects a job the first time it sees it
ended, through the ``script`` collector), whichever tool the agent reaches for.

The call's parameters arrive as ``script_run``'s own object, read by attribute.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import BaseModel, Field

from myrmidon.core.access import (
    Operation,
    SessionPolicy,
    authorize,
    file_search,
    require_unsealed,
    visible,
)
from myrmidon.core.artifacts import ArtifactRef, memory_hashes
from myrmidon.core.observation import Observation, failed
from myrmidon.core.provenance import CALL_EVENT
from myrmidon.core.tool import PREVIEW_HELP, Refused, ToolContext, precheck, recorded
from myrmidon.core.validation import Explanation, Finding, Precondition
from myrmidon.core.workspace import META_FILENAME, sibling_file
from myrmidon.engines import process
from myrmidon.errors import ConfigError, JobNotFoundError
from myrmidon.execution.access import allowlist, script_writes, sdk_root, software_reads
from myrmidon.execution.accounting import estimate_core_h, spec_booking
from myrmidon.execution.backend import (
    JobSpec,
    JobState,
    Placement,
    Resources,
    SubmissionRejected,
    confined,
    place,
    session_cpus,
)
from myrmidon.execution.collect import collector
from myrmidon.execution.gate import (
    booking_resources,
    preview_submission,
    submission_gate,
)
from myrmidon.execution.jobs import existing_jobstore, refresh, submit_job
from myrmidon.execution.jobstore import JobRecord, open_jobstore
from myrmidon.execution.study_context import (
    CONTEXT,
    atom_vectors,
    opened,
    write_study_context,
)
from myrmidon.text import tail
from myrmidon_study import CONTEXT_ENV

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


#: the most files of a run directory a missing declared output is answered with
WROTE_LISTED = 40


@dataclass
class ScriptCollection:
    artifacts: list[ArtifactRef] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    declared_results: str | None = None
    results: dict[str, Any] = field(default_factory=dict)  # an analysis script's numbers
    log_tail: str | None = None
    diagnosis: str | None = None
    hint: str = ""  # the one move that changes a failed script's outcome, where it is known
    timed_out: bool = False  # stopped at the session envelope's minutes
    looked_in: list[str] = field(default_factory=list)  # where the outputs were looked for
    #: where a declared output is missing: the files the run directory holds, by their paths
    #: in it, the first ``WROTE_LISTED`` in name order, and how many it holds in all
    wrote: list[str] = field(default_factory=list)
    wrote_total: int = 0
    stdout_tail: str | None = None  # the last lines the script printed
    stdout_file: str | None = None  # the file that holds all it printed, as the study names it
    #: the files a script that read the study says it opened, of those it was handed
    opened: list[str] | None = None
    #: the measurements a script that read the study recorded, kept as its word
    measurements: list[dict] = field(default_factory=list)
    #: why a measurement or a figure's evidence it recorded was not kept
    findings: list = field(default_factory=list)


def _tail(path: Path, n: int = 20) -> str:
    return tail(path.read_text(errors="replace"), n) if path.exists() else ""


def _read_results(cwd: Path, name: str, out: ScriptCollection, policy: SessionPolicy) -> None:
    """The results file an analysis script declared: a JSON object of name → value, hashed
    like an output and read into the collection, looked for where the outputs are. Missing
    or not an object, it is a missing output, since the numbers it promised do not exist."""
    root = policy.study
    found = _matches(str(declared_path(cwd, name)), cwd, policy)
    if not found:
        if name not in out.missing:  # also declared an output: it is missing once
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


def _matches(pattern: str, base: Path, policy: SessionPolicy) -> list[Path]:
    if _GLOB_CHARS & set(pattern):
        # pathlib refuses an absolute glob ("Non-relative patterns are unsupported");
        # an output declared with an absolute path (a script whose cwd is outside the
        # workspace) is globbed from its own anchor instead
        pat = Path(pattern)
        if pat.is_absolute():
            base, pattern = Path(pat.anchor), str(pat.relative_to(pat.anchor))
        candidates = sorted(p for p in base.glob(pattern) if p.is_file())
    else:
        candidate = base / pattern
        candidates = [candidate] if candidate.is_file() else []
    # The script can leave a link. The collector runs outside its sandbox.
    for path in candidates:
        require_unsealed(policy, path)
    return candidates


def collect_outputs(cwd: Path, patterns: list[str], stdout: str, stderr: str,
                    exit_code: int | None, policy: SessionPolicy,
                    results: str | None = None, study: bool = False,
                    context: Path | None = None, context_sha: str = "",
                    links: list[str] = ()) -> ScriptCollection:
    """The declared outputs, each looked for where :func:`declared_path` puts it, the
    place the script was granted to write it. A script handed
    the study (``study``) also leaves in its cwd the values it recorded, the figures it
    saved, the measurements it made and the files it says it opened (the ``myrmidon_study``
    package), each measurement and figure evidence held to ``context``, what it was handed.
    The last lines any script printed are kept, with the file that holds all of them."""
    root = policy.study
    for name in links:  # the inputs linked for the run are never its outputs
        link = declared_path(cwd, name)
        if link.is_symlink():
            link.unlink()
    out = ScriptCollection(declared_results=results)
    out.looked_in = [policy.display(cwd) or "cwd"] if visible(policy, cwd) else []
    for pattern in dict.fromkeys(patterns):
        matches = _matches(str(declared_path(cwd, pattern)), cwd, policy)
        if not matches:
            out.missing.append(pattern)
        out.artifacts += [ArtifactRef.from_path(p, "output", root=root) for p in matches]
    if out.missing:
        held = sorted(str(p.relative_to(cwd)) for p in cwd.rglob("*")
                      if visible(policy, p) and p.is_file())
        out.wrote, out.wrote_total = held[:WROTE_LISTED], len(held)
    if results:
        _read_results(cwd, results, out, policy)
    if study:
        _study_left(cwd, policy, out, context, context_sha)

    for name in out.missing:
        path = declared_path(cwd, name)
        out.searches.append(file_search(policy, name, path, [path.parent]))

    for log in (stdout, stderr):
        require_unsealed(policy, cwd / log)
    stdout_tail = _tail(cwd / stdout)
    stderr_tail = _tail(cwd / stderr, SCRIPT_TAIL_LINES)
    if stdout_tail:
        out.stdout_tail, out.stdout_file = stdout_tail, where(cwd / stdout, root)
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


#: a figure a script left with no evidence behind it that holds to what was measured
UNPROVENANCED = "SCRIPT_FIGURE_UNPROVENANCED"
#: the files of a script's directory that are figures
FIGURE_SUFFIXES = (".png", ".svg")


@dataclass(frozen=True)
class FigureEvidence:
    """What a figure's sidecar establishes: the figure's ``path`` and SHA-256, the evidence
    it ``cited``, the ``plot`` it states, the measured deliverables it is ``counted``
    toward (each one it names whose data it verifiably plots), and why not
    (``findings``, each ``SCRIPT_FIGURE_UNPROVENANCED`` with its ``reason`` in
    ``details``)."""

    path: str
    sha256: str = ""
    cited: dict = field(default_factory=dict)
    plot: str = ""
    counted: tuple[str, ...] = ()
    findings: tuple[Finding, ...] = ()


def _not_plotted(root: Path, cited: dict, entry: dict) -> tuple[str, str]:
    """Why a figure's evidence does not show the measured deliverable ``entry`` (of
    ``measured_deliverables``), as (a reason's name, the reason); ("", "") when it does.
    The evidence names the run and the data file measured, unchanged, and no more frames
    than were measured. Each axis it declares that is an array of the deliverable states
    that array's unit and a range of values within it. A standard trace (``time_trace``)
    declares time on ``x`` and a quantity on ``y``, each with the SHA-256 of the array
    drawn, equal to the measured array's: the same arrays on the other axes differ. Any
    other plot declares at least one axis that is an array of the deliverable."""
    import myrmidon_study as study_sdk
    from myrmidon.core.artifacts import sha256_file

    if not entry.get("available"):
        return "deliverable", entry.get("reason", "it is not measured")
    file, run = entry["file"], entry["run"]
    if cited.get("run") not in (run, run.partition("@")[2]):
        return "run", f"it cites run {cited.get('run')!r}, and the measurement is of {run}"
    if (file not in cited.get("sources", []) or not (root / file).is_file()
            or sha256_file(root / file) != entry["sha256"]):
        return "source", f"it does not cite {file} as it was measured"
    frames = cited.get("frames")
    if not isinstance(frames, int) or not 0 < frames <= (entry["frames"] or frames):
        return "frames", f"it states {frames!r} frames of the {entry['frames']} measured"
    axes = cited.get("axes") if isinstance(cited.get("axes"), dict) else {}
    standard = cited.get("plot") == "time_trace"
    named = {side: stated.get("quantity", "") if isinstance(stated, dict) else ""
             for side, stated in axes.items()}
    if standard and (entry["axis"]["key"] != "time_ps" or named.get("x") != "time_ps"
                     or named.get("y") not in entry["quantities"]):
        return "axes", "a time trace plots a quantity of a time series against time_ps"
    shown = 0
    for side, of in named.items():
        try:
            values, unit = study_sdk.deliverable_array(root / file, entry, of)
        except study_sdk.StudyError as exc:
            if exc.code:
                return "source", str(exc)
            continue  # an axis of the script's own, no array of this deliverable
        shown += 1
        stated, values = axes[side], np.asarray(values, dtype=float)
        if stated.get("unit") != unit:
            return "unit", f"{side} states {of} in {stated.get('unit')!r}, measured in {unit!r}"
        if standard and stated.get("sha256") != study_sdk.array_sha256(values):
            return "axes", f"the array drawn on {side} is not the measured {of}"
        low, high = (stated.get("range") or [None, None])[:2]
        slack = 1e-6 * max(1.0, float(np.ptp(values))) if values.size else 0.0
        if (not values.size or not all(isinstance(v, (int, float)) for v in (low, high))
                or not values.min() - slack <= low <= high <= values.max() + slack):
            return "range", f"{side} states {of} over {stated.get('range')!r}, outside its data"
    if not shown:
        return "axes", "no axis it declares is an array of the deliverable"
    return "", ""


def figure_evidence(root: Path, figure: str, deliverables: dict[str, dict],
                    context: dict | None = None) -> FigureEvidence:
    """What the sidecar of ``figure`` (its path in the study ``root``) establishes against
    the measured ``deliverables`` (``study_context.measured_deliverables``): the figure is
    counted toward each deliverable its evidence names under ``measurements`` whose data it
    plots (:func:`_not_plotted`), with a finding for each it names and does not; a
    measurement it names that is no deliverable is the script's own and is not judged. A
    figure whose ``plot`` a workflow names as its own shows the whole design as the script's
    ``context`` states it (``Workflow.plots``), or has a finding. A figure with no
    sidecar, or one that cites no source, has a finding and counts toward none. Whether the
    sources are the bytes a script was handed is its collection's check."""
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.study_spec import workflows

    path = root / figure
    sha = sha256_file(path) if path.is_file() else ""

    def refused(reason: str, why: str, **more) -> Finding:
        return Finding(id=UNPROVENANCED, message=f"{path.name} counts as no evidence: {why}",
                       details={"figure": figure, "reason": reason, **more})

    try:
        cited = json.loads(path.with_name(path.name + ".myrmidon.json").read_text())["evidence"]
    except (OSError, ValueError, KeyError, TypeError):
        cited = None
    if not isinstance(cited, dict) or not cited.get("sources"):
        return FigureEvidence(figure, sha, findings=(refused(
            "evidence_absent", "it was saved with no evidence naming its sources"),))
    counted, findings = [], []
    context = {**(context or {}), "root": str(root)}
    for held in workflows():
        answer = held.plots(cited, context) if held.plots is not None else None
        findings += [refused(*answer)] if answer is not None and answer[0] else []
    for name in cited.get("measurements") or []:
        if name not in deliverables:
            continue
        reason, why = _not_plotted(root, cited, deliverables[name])
        if reason:
            findings.append(refused(reason, f"of {name}, {why}", deliverable=name))
        else:
            counted.append(name)
    return FigureEvidence(figure, sha, cited, str(cited.get("plot", "")), tuple(counted),
                          tuple(findings))


def _evidence(cwd: Path, root: Path, context: Path | None, out: ScriptCollection,
              figures: list[Path], context_sha: str = "") -> None:
    """The measurements the script recorded and its figures' evidence, each kept where the
    run and the files it cites are the ones it was handed, unchanged, and where what it
    plots of a measured deliverable is what was measured (:func:`figure_evidence`); refused
    otherwise. A figure the script made in this call with no evidence, saved through its
    study view or by its own call, is a finding: one written before the call's context, or
    handed to it, is not the call's."""
    import myrmidon_study as study_sdk
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.observable import MeasurementContext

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
                                        f"{m.get('name')!r} not kept: {why}",
                                        details={"sources": list(m.get("sources") or [])}))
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
    since = context.stat().st_mtime_ns if context is not None and context.is_file() else None

    def made(path: Path) -> bool:
        return since is not None and path.stat().st_mtime_ns >= since

    for figure in figures:
        side = figure.with_name(figure.name + ".myrmidon.json")
        found = figure_evidence(root, where(figure, root), held.get("deliverables", {}),
                                held)
        if not found.cited:
            out.findings += found.findings if made(figure) else ()
            continue
        why = _not_handed(found.cited, handed, runs, root)
        if why or found.findings:
            out.findings += ([Finding(id=NOT_OF_THIS_STUDY, message=f"the evidence of "
                                      f"{figure.name} not kept: {why}",
                                      details={"sources": list(found.cited.get("sources")
                                                               or [])})] if why
                             else found.findings)
            side.unlink(missing_ok=True)
            continue
        out.artifacts.append(ArtifactRef.from_path(side, "figure_evidence", root=root))
    listed = {f.resolve() for f in figures}
    for path in sorted(p for p in cwd.rglob("*") if p.suffix.lower() in FIGURE_SUFFIXES):
        inside = path.relative_to(cwd)
        if (path.is_symlink() or not path.is_file() or path.resolve() in listed
                or any(part.startswith(".") for part in inside.parts) or not made(path)
                or where(path, root) in handed):
            continue
        out.findings.append(Finding(
            id=UNPROVENANCED, message=f"{inside} was written by the script and not saved "
            "through its study view: it is no figure of the call and counts as no evidence",
            suggestion="save it with the study view's save_figure and its evidence, or draw a "
            "measured deliverable with plot_deliverable",
            details={"figure": str(inside), "reason": "unregistered"}))


def _study_left(cwd: Path, policy: SessionPolicy, out: ScriptCollection,
                context: Path | None = None, context_sha: str = "") -> None:
    """What a script handed the study left in its working directory ``cwd``: the values it
    recorded, beside a declared results file's; each figure it saved, as a figure of the
    call; the measurements it made and its figures' evidence, held to what it was handed
    (``context``); the files it says it opened."""
    import myrmidon_study as study_sdk

    root = policy.study
    if (cwd / study_sdk.RESULTS).is_file():
        declared = dict(out.results)
        _read_results(cwd, study_sdk.RESULTS, out, policy)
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
    vectors, unkept = atom_vectors(cwd, root)
    out.artifacts += vectors
    out.findings += [Finding(id=NOT_OF_THIS_STUDY, message=f"the atom vectors of {name} not "
                             f"kept: {why}") for name, why in unkept.items()]
    out.opened = opened(cwd, root)


def collect_script_job(record: JobRecord, policy: SessionPolicy) -> ScriptCollection:
    context = record.spec.env.get(CONTEXT_ENV)
    return collect_outputs(Path(record.spec.cwd), record.meta.get("outputs", []),
                           record.spec.stdout, record.spec.stderr, record.exit_code, policy,
                           results=record.meta.get("results"),
                           study=bool(record.meta.get("study")),
                           context=Path(context) if context else None,
                           context_sha=record.meta.get("context_sha256", ""),
                           links=record.meta.get("input_links", []))


def script_observation(label: str, state: JobState, exit_code: int | None,
                       collected: ScriptCollection, done: str, /, **fields):
    """A script that has ended, as one observation: ``done`` when it completed with every
    declared output, else what failed — the same for a run in the session, for the
    submission that waited and for the job_status that collected it. What the script
    printed is stated once: its last lines, or within the log's tail of a failed one, and
    the file that holds all of it."""
    said = {k: v for k, v in (("stdout_tail", collected.stdout_tail),
                              ("stdout_file", collected.stdout_file),
                              ("opened", collected.opened)) if v is not None}
    if collected.findings:
        fields = {**fields, "findings": [*fields.get("findings", []), *collected.findings]}
    if collected.log_tail and collected.stdout_tail:
        del said["stdout_tail"]  # the log's tail of a failed script begins with those lines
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
            collected.hint or "outputs and results name the files the script itself writes, "
            "relative to cwd (by default the call's own run directory); a script that only "
            "prints names none")
    elif state == JobState.TIMEOUT or collected.timed_out:
        code, hint = "RUN_WALLTIME_REACHED", collected.hint or "raise walltime_min"
    elif state == JobState.CANCELLED:
        code, hint = "JOB_CANCELLED", ""
    else:
        code, hint = "SCRIPT_FAILED", collected.hint
    message = f"{label} {why}" + (f" — {collected.diagnosis}" if collected.diagnosis else "")
    if state == JobState.COMPLETED:
        kind = "analysis" if collected.declared_results in collected.missing else "glue"
        field = _WRITES[kind]
        problem = Explanation(
            id=code, message=message, means="The declared files could not all be collected.",
            suggestion="Write the missing files under cwd or correct the declarations.",
            details=dict(convention=field,
                         received=dict(missing=collected.missing, wrote=collected.wrote,
                                       diagnosis=collected.diagnosis),
                         expected=ScriptRequest.model_fields[field].description,
                         searches=collected.searches,
                         example=_example(kind)))
    else:
        problem = Explanation(
            id=code, message=message, means="The script did not complete successfully.",
            suggestion=hint or "Inspect the exit status and log tail before rerunning the script.",
            details=dict(received=dict(state=state.value, exit_code=exit_code,
                                       diagnosis=collected.diagnosis),
                         expected=JobState.COMPLETED.value))
    fields["findings"] = [problem, *fields.get("findings", [])]
    return failed(
        code, message,
        hint, artifacts=collected.artifacts, outputs_missing=collected.missing,
        **({"wrote": collected.wrote, "wrote_total": collected.wrote_total}
           if collected.missing else {}),
        results=collected.results, diagnosis=collected.diagnosis, log_tail=collected.log_tail,
        **said, **fields,
    )


def git_state(ctx, path: Path) -> tuple[str | None, bool | None]:
    """(short commit, dirty) of the git repo containing ``path``, as git answers through the
    process port; (None, None) when it is not under git or git is unavailable."""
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


_INTERPRETERS = {".py": "python", ".sh": "sh", ".bash": "bash"}
#: the file a call's inline code is kept in, in the call's own directory
INLINE = "analysis.py"
#: the module a script imports to read the study
SDK_MODULE = "myrmidon_study"
#: what a script that states no walltime, and is not glue or analysis, books
DEFAULT_WALLTIME_MIN = 30


class ScriptRequest(BaseModel):
    """A research script run with provenance: the program and every study file it is
    handed hashed before the run, its outputs after."""

    #: the fields this submission's cost is computed from
    RESOURCE_FIELDS: ClassVar[tuple[str, ...]] = ("ntasks", "cpus_per_task", "walltime_min")
    #: a call whose resources fit the session envelope runs in the session, not as a job
    SESSION_OK: ClassVar[bool] = True

    preview: bool = Field(default=False, description=PREVIEW_HELP)
    script: str = Field(default="", description="script path: study-relative or absolute "
                        "(e.g. a file in the research repository); or give `code`")
    code: str = Field(default="", description="a Python program to run as it stands, kept "
                      "as analysis.py in the call's own directory")
    kind: Literal["glue", "analysis", "physics"] = Field(
        default="analysis",
        description="what the script is. 'glue': turns files into files and claims no "
        "number. 'analysis': computes numbers; those it writes to the file named under "
        "`results` the harness reads back as the script's values, never as an engine's "
        "measurement. 'physics': computes what an engine computes, so its numbers are the "
        "script's author's and the report says so",
    )
    results: str | None = Field(
        default=None,
        description="the results file an analysis script itself writes, relative to cwd (by "
        "default the call's own run directory): a JSON object of name → value, hashed and "
        "read into the observation's `results`; a file named here that the script did not "
        "write fails the call. Unset for a script that writes no such file",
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
        description="files or globs the script itself writes, relative to cwd (by default "
        "the call's own run directory), where the script may write and they are collected; "
        "hashed at collection, and one named here that the script did not write fails the "
        "call. None for a script that only prints: the last lines it printed are returned "
        "(`stdout_tail`) and all of them are kept in the file the result names "
        "(`stdout_file`)",
    )
    cwd: str | None = Field(
        default=None,
        description="working directory (default: the call's own run directory in its "
        "stage); outside the study is allowed but flagged",
    )
    stage: str = Field(default="scripts", description="study stage for logs and outputs")
    studies: list[str] = Field(default_factory=list, description="other studies of the "
                               "project, by directory name, a study script reads beside this "
                               "one; each run's files hashed as inputs")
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
        f"Unset: a glue or analysis script gets the session's minutes, a physics one "
        f"{DEFAULT_WALLTIME_MIN}",
    )
    partition: str | None = None
    account: str | None = Field(
        default=None,
        description="Slurm account to bill instead of the machine default "
        "(e.g. a second project's budget)",
    )
    after: list[str] = Field(
        default_factory=list, description="tracked job ids that must complete OK first. "
        "Requires a backend with scheduler dependencies. For PSI/J, verify completion "
        "with job_status before submitting without after",
    )
    wait_seconds: int = Field(
        default=0, ge=0, le=600,
        description="block up to this long and return collected results if the script "
        "finishes (short analyses: one call instead of three)",
    )
    label: str | None = None

    def declared_files(self) -> list[str]:
        return [*self.outputs, *([self.results] if self.results else [])]

    def input_files_for_call(self, ctx: ToolContext) -> list[ArtifactRef]:
        """Only the program and declared files are inputs. Arguments are opaque."""
        named = [(_resolve_input(ctx, name, self.cwd), "input") for name in self.inputs]
        if self.script:
            named.insert(0, (_resolve(ctx, self.script, "execute"), "script"))
        policy = SessionPolicy.of(ctx)
        for path, _ in named:
            require_unsealed(policy, path)
        return [ArtifactRef.from_path(path, role, ctx.workspace.root)
                for path, role in named if path.is_file()]

    def resources(self) -> Resources:
        """What this submission books: the submission gate prices it, so a booking that
        states no resources is never priced as free."""
        return Resources(ntasks=self.ntasks, cpus_per_task=self.cpus_per_task, gpus=self.gpus,
                         walltime_min=self.walltime_min or DEFAULT_WALLTIME_MIN,
                         partition=self.partition, account=self.account)

    def sized(self, ctx: ToolContext) -> ScriptRequest:
        """A walltime for a script that states none: glue and analysis that fit the
        session's cores run there, for as long as it allows; anything else books the
        default."""
        if self.walltime_min is not None:
            return self
        fits = self.ntasks * self.cpus_per_task <= ctx.config.session.max_cores and not self.gpus
        minutes = (ctx.config.session.max_minutes
                   if self.kind in ("glue", "analysis") and fits else DEFAULT_WALLTIME_MIN)
        return self.model_copy(update={"walltime_min": minutes})


def _study_env(study: Path, mpl: Path, path: str) -> dict[str, str]:
    """What a Python script needs to read the study: the context file, the installed SDK's
    directory first on its import path (``path``, the one it had, after it), no bytecode
    written, and matplotlib drawing to files with its cache where it may write."""
    mpl.mkdir(parents=True, exist_ok=True)
    return {CONTEXT_ENV: str(study / CONTEXT),
            "PYTHONPATH": os.pathsep.join(p for p in (str(sdk_root()), path) if p),
            "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(mpl)}


def is_inside(root: Path, path: Path) -> bool:
    return path == root or str(path).startswith(str(root) + "/")


def script_interpreter(params: ScriptRequest, script: Path) -> str | None:
    name = params.interpreter
    if name is None:
        name = _INTERPRETERS.get(script.suffix)
    if name == "python":
        return sys.executable  # the harness env; same filesystem on the compute nodes
    return name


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
            raise Refused([Explanation.of(Precondition(
                id="SCRIPT_STUDY_UNKNOWN", message=f"{name} is no other study of this "
                "study's project beside it", suggestion="name a study directory beside this "
                "one, made from the same project", needs=["studies"]),
                "The script cannot be given this study.", received=name,
                expected=ScriptRequest.model_fields["studies"].description)])
        found[name] = held.parent
    return found


def _resolve_input(ctx: ToolContext, path: str, cwd: str | None) -> Path:
    """An input, looked for under the script's cwd and then under the study root — the two
    places a path in a study is written relative to, in the order its outputs are looked
    for (:func:`collect_outputs`): what the script reads is what sits where it runs."""
    if cwd is not None:
        local = authorize(SessionPolicy.of(ctx), _resolve(ctx, cwd) / path, "read", named=path)
        if local.exists():
            return local
    return _resolve(ctx, path)


def _placement(ctx: ToolContext, params) -> Placement:
    return place(params.resources(), ctx.config.session, after=bool(params.after))


def _enforced(ctx: ToolContext) -> bool:
    return ctx.config.sandbox.mode == "enforce" or ctx.blinded


def _script_writes(ctx: ToolContext, params, cwd: Path, stage: Path,
                   token: str, *, problems=None) -> tuple[Path, ...]:
    """What a script may write: its working directory, the directories of its declared
    outputs and results, and a temporary directory in its stage (not the directory the
    study's context was written to, which it reads as it was hashed), each held to the call's
    stage and the session's workspace (``execution/access.py::script_writes``)."""
    return script_writes(SessionPolicy.of(ctx), [cwd, stage / f".tmp-{token}", *(
        declared_path(cwd, n).parent for n in params.declared_files())], stage, problems=problems)


def _script_policy(ctx: ToolContext, params, cwd: Path, stage: Path, token: str) -> str:
    """The allowlist a script runs confined to, written to the study's state directory: what
    the session reads, the software it runs on and the study SDK, its process-shared memory,
    and as its only writable paths those of ``_script_writes``. No network."""
    from myrmidon.execution.sandbox import SYSTEM, Allowlist

    ws = ctx.workspace
    write = _script_writes(ctx, params, cwd, stage, token)
    for w in write:
        w.mkdir(parents=True, exist_ok=True)
    session = allowlist(SessionPolicy.of(ctx))
    allow = SYSTEM | session | Allowlist(
        read=(*software_reads(ctx.engines), sdk_root()), write=(*write, Path("/dev/shm")))
    path = ws.state_dir / f"sandbox-{token}.json"
    path.write_text(allow.to_json())
    return str(path)


_SOURCES = ("script", "code")
_WRITES = {"glue": "outputs", "analysis": "results"}
SOURCE_FORM = "Exactly one of " + " or ".join(
    f"{key} ({ScriptRequest.model_fields[key].description})" for key in _SOURCES)


def _example(kind):
    """Build the program and declaration from the same output name."""
    field = _WRITES[kind]
    name = f"{field}.json"
    code = f"open({name!r}, 'w').write('{{}}')"
    default = ScriptRequest.model_fields[field].get_default(call_default_factory=True)
    declaration = [name] if isinstance(default, list) else name
    request = ScriptRequest(kind=kind, code=code, **{field: declaration})
    return json.dumps(request.model_dump(exclude_unset=True), separators=(",\n ", ": "))


CONFINED_TASKS = 1
PATH_LIMIT = 4096
PART_LIMIT = 255
PATH_FORM = (f"A path without newlines, at most {PATH_LIMIT} characters and at most "
             f"{PART_LIMIT} characters per component.")


def _declaration(reason, params, convention, expected=None):
    received = {key: getattr(params, key) for key in reason.needs}
    if convention == "script":
        received = {"script": params.script}
    details = {}
    if convention in {*_WRITES.values(), "source", "script"} and params.kind in _WRITES:
        details["example"] = _example(params.kind)
    if expected is None:
        expected = ScriptRequest.model_fields[convention].description
    return Explanation.of(reason, "The program cannot run with this declaration.",
                          convention=convention, received=received, expected=expected, **details)


def _source_problems(params):
    """The runner stops at the first unreadable source. A check can continue."""
    supplied = [key for key in _SOURCES if getattr(params, key)]
    if not supplied:
        yield _declaration(Precondition(
            id="SCRIPT_SOURCE_MISSING", message="name the script to run, or give its code",
            suggestion="set script to a file in the study, or code to the program",
            needs=list(_SOURCES)), params, "source", SOURCE_FORM)
    if len(supplied) > 1:
        yield _declaration(Precondition(
            id="SCRIPT_SOURCE_CONFLICT", message="a call runs one program: it names a "
            "script and gives code", suggestion="keep script or code, not both",
            needs=list(_SOURCES)), params, "source", SOURCE_FORM)
    if "\n" in params.script or len(params.script) > PATH_LIMIT or \
            any(len(part) > PART_LIMIT for part in Path(params.script).parts):
        # a whole program passed as the path: stat() on it raises "File name too long",
        # an OSError that would take the session down instead of being a finding
        yield _declaration(Precondition(
            id="SCRIPT_NOT_A_PATH",
            message="script is a program's text, not a path to one: script_run runs a "
            "file in the study, so what it ran is kept on record",
            suggestion="pass the program as `code`, which runs it and keeps it on record",
            needs=["code"],
        ), params, "script", PATH_FORM)


def _kind_findings(params):
    warnings = []
    field = _WRITES.get(params.kind)
    missing = field and not getattr(params, field)
    if params.kind == "glue" and missing:
        warnings.append(_declaration(Precondition(
            id="SCRIPT_GLUE_NO_OUTPUT",
            message="a glue script turns files into files, and this one declares none",
            suggestion="what it writes, in `outputs`",
            needs=[field],
        ), params, field))
    if params.kind == "analysis" and missing and params.script and not params.code:
        warnings.append(_declaration(Precondition(
            id="SCRIPT_ANALYSIS_NO_RESULTS",
            message="an analysis script's numbers exist only in its `results` file, and "
            "this one names none: whatever it prints is not read",
            suggestion="a JSON file of name → value, named in `results`",
            needs=[field],
        ), params, field))
    if params.kind == "physics":
        warnings.append(Finding(
            id="SCRIPT_IS_PHYSICS",
            message="this script computes what an engine computes: its numbers are its "
            "author's, not an engine's, and the report will say so",
        ))
    return warnings


def _program(ctx, params, warnings):
    script = _resolve(ctx, params.script, "execute")
    require_unsealed(SessionPolicy.of(ctx), script)
    if not script.is_file():
        candidate = ctx.workspace.root / Path(params.script).expanduser()
        warnings.append(Explanation.of(Precondition(
            id="SCRIPT_MISSING", message=f"script not found: {params.script}", needs=["script"]),
            "There is no program to execute.", **file_search(
                SessionPolicy.of(ctx), params.script, candidate, [candidate.parent], "execute")))
    interp = script_interpreter(params, script)
    if interp is not None and shutil.which(interp) is None and not Path(interp).is_file():
        warnings.append(Explanation.of(Precondition(
            id="INTERPRETER_MISSING",
            message=f"interpreter '{interp}' not found anywhere on this machine",
            needs=["interpreter"]),
            "The program cannot be started.", received=interp,
            expected=ScriptRequest.model_fields["interpreter"].description,
            convention="interpreter"))
    elif interp is None and script.is_file() and not (script.stat().st_mode & 0o111):
        warnings.append(Explanation.of(Precondition(
            id="SCRIPT_NOT_EXECUTABLE",
            message=f"{params.script} is not executable and no interpreter was given",
            needs=["interpreter"]),
            "There is no interpreter or execute permission.", received=params.script,
            expected=ScriptRequest.model_fields["interpreter"].description,
            convention="interpreter"))
    if script.is_file() and interp == sys.executable:
        warnings.extend(_syntax(script.read_bytes(), Path(params.script).name))


def _syntax(source, name):
    """Use the interpreter's compiler, without importing or executing the program."""
    try:
        compile(source, name, "exec", dont_inherit=True)
    except SyntaxError as exc:
        yield Precondition(
            id="SCRIPT_SYNTAX", message=str(exc), means="Python cannot compile this program.",
            suggestion="Correct the indicated line and check the program again.",
            details=dict(convention="Python syntax",
                         expected=ScriptRequest.model_fields["code"].description,
                         received=dict(line=exc.lineno, column=exc.offset, text=exc.text)))


def _input(ctx, params, i, path, warnings):
    policy = SessionPolicy.of(ctx)
    at_root = policy.study / Path(path).expanduser()
    at_cwd = policy.study / params.cwd / path if params.cwd else None
    target = _resolve_input(ctx, path, params.cwd)
    require_unsealed(policy, target)
    if (at_cwd is not None and visible(policy, at_root) and visible(policy, at_cwd)
            and at_cwd.is_file() and at_root.is_file()
            and not at_cwd.samefile(at_root)):
        warnings.append(Explanation.of(Precondition(
            id=f"SCRIPT_INPUT_NAME_TAKEN_{i}",
            message=f"input {path} names two files: {policy.display(at_cwd)} under "
            f"cwd and {policy.display(at_root)} at the study root",
            suggestion="name the input by a path that reaches one of them alone",
            needs=["inputs"]), "The input is ambiguous.",
            received=[policy.display(at_cwd), policy.display(at_root)],
            expected=ScriptRequest.model_fields["inputs"].description,
            convention="inputs"))
    if not target.is_file():
        looked = " and ".join(dict.fromkeys(
            ([params.cwd] if params.cwd else []) + ["the study root"]))
        directories = ([at_cwd.parent] if at_cwd else []) + [at_root.parent]
        warnings.append(Explanation.of(Precondition(
            id=f"INPUT_MISSING_{i}",
            message=f"input not found: {path}, looked for under {looked}", needs=["inputs"]),
            "The script cannot be given this input.", **file_search(
                policy, path, at_root, directories)))


def _dependencies(ctx, params, warnings):
    backend = ctx.backend.name if ctx.backend is not None else ctx.config.backend
    if backend in ("psij-local", "psij-slurm"):
        warnings.append(_declaration(Precondition(
            id="SCRIPT_DEPENDENCIES_UNSUPPORTED",
            message=f"{backend} cannot submit scripts with scheduler dependencies",
            suggestion="verify the predecessors' completion with job_status, then submit "
            "the script without after",
            needs=["after"]), params, "after", ScriptRequest().after))
    store = existing_jobstore(ctx.workspace)
    for job_id in params.after:
        try:
            if store is None:
                raise JobNotFoundError(job_id)
            store.get(job_id)
        except JobNotFoundError:
            warnings.append(Explanation.of(Precondition(
                id="AFTER_UNKNOWN_JOB",
                message=f"dependency job '{job_id}' is not tracked in this workspace",
                needs=["after"]), "The scheduler cannot be given this dependency.",
                received=job_id, expected=ScriptRequest.model_fields["after"].description,
                repair="Use the job id recorded when the predecessor was submitted.",
                convention="after"))


def _confinement(ctx, params):
    from myrmidon.execution import sandbox

    placement = _placement(ctx, params)
    if params.ntasks > CONFINED_TASKS:
        yield _declaration(Precondition(
            id="SCRIPT_TASKS_UNCONFINED",
            message="a model-written script of several tasks needs the scheduler's "
            "process sockets, which the sandbox refuses; it does not run unconfined",
            suggestion="run it as one task (cpus_per_task for its threads), or run the "
            "work as an engine stage",
            needs=["ntasks"]), params, "ntasks", CONFINED_TASKS)
    if not placement.in_session \
            and ctx.config.sandbox.script_jobs == "refused":
        yield _declaration(Precondition(
            id="SCRIPT_JOB_UNCONFINED",
            message="this script would be a job, and this machine's nodes cannot run a "
            "model-written script confined ([sandbox] script_jobs = \"refused\")",
            suggestion="fit it in the session envelope (cores and walltime_min), where it "
            "runs confined; or run the work as an engine stage",
            needs=["walltime_min", "ntasks", "cpus_per_task"]), params, "placement",
            ctx.config.session.model_dump(include={"max_cores", "max_minutes"}))
    if placement.in_session and (abi := sandbox.abi()) < sandbox.NEEDED_ABI:
        yield Explanation.of(Precondition(
            id=sandbox.CODE,
            message="this kernel cannot confine a model-written script, and the "
            "session's sandbox is enforced: it does not run unconfined",
            suggestion="the researcher sets [sandbox] mode = \"off\" to run scripts "
            "unconfined, a choice the ledger records"),
            "The kernel lacks required confinement features.",
            received=abi, expected={"minimum": sandbox.NEEDED_ABI})


@contextmanager
def _independent(warnings, complete):
    try:
        yield
    except Refused as exc:
        if not complete:
            raise
        warnings.extend(exc.findings)
    except (OSError, ValueError, RuntimeError) as exc:
        warnings.append(Precondition(
            id="GATE_RAISED", message=type(exc).__name__,
            means="A declaration could not be checked.",
            details=dict(received=type(exc).__name__, expected="readable script paths"),
            suggestion="Check the named paths and their permissions."))


@memory_hashes()
def script_gate(ctx: ToolContext, params: ScriptRequest, *, complete: bool = False,
                input_indices: list[int] | None = None
                ) -> tuple[list[Finding], list[str]]:
    """Run the same form checks for a recorded call and a preview.

    A check can continue with unrelated fields after a refused path.
    """
    checked = ["script", "kind", "inputs", "interpreter", "dependencies", "cwd",
               "studies", "sandbox", "outputs", "results"]
    sources = list(_source_problems(params))
    if sources and not complete:
        return sources[:1], checked
    warnings = [*sources, *_kind_findings(params)]

    if params.script and not any(f.id == "SCRIPT_NOT_A_PATH" for f in sources):
        with _independent(warnings, complete):
            _program(ctx, params, warnings)
    if params.code:
        warnings.extend(_syntax(params.code, INLINE))
    for name in params.studies:
        with _independent(warnings, complete):
            _siblings(ctx, [name])
    for i, path in enumerate(params.inputs):
        with _independent(warnings, complete):
            _input(ctx, params, i if input_indices is None else input_indices[i], path, warnings)
    if params.after:
        _dependencies(ctx, params, warnings)
    with _independent(warnings, complete):
        _, stage, cwd = _directories(ctx, params, "TOKEN", create=False)
        policy = SessionPolicy.of(ctx)
        if params.code:
            with _independent(warnings, complete):
                require_unsealed(policy, cwd / INLINE)
        if _enforced(ctx):
            _script_writes(ctx, params, cwd, stage, "TOKEN", problems=warnings)
        for name in params.declared_files():
            with _independent(warnings, complete):
                path = declared_path(cwd, name)
                if visible(policy, path.parent):
                    _matches(str(path), cwd, policy)
        if params.cwd is not None and not is_inside(ctx.workspace.root, cwd):
            warnings.append(Finding(
                id="CWD_OUTSIDE_WORKSPACE",
                message=f"cwd {params.cwd} is outside the workspace: outputs will be hashed "
                "but recorded with absolute paths, and the workspace does not own them",
            ))
    if _enforced(ctx):
        warnings.extend(_confinement(ctx, params))
    return warnings, checked


def _run_in_session(ctx: ToolContext, params, spec: JobSpec, argv: list,
                    inputs: list[ArtifactRef], placement: Placement,
                    **common) -> Observation:
    """The script run here and now, bounded by the envelope's minutes and held to its
    cores, with no job record: the ledger event is its whole record, naming the envelope."""
    ws = ctx.workspace
    cwd = Path(spec.cwd)
    envelope = ctx.config.session
    limit = envelope.max_minutes
    killed = None
    started = time.monotonic()
    try:  # the researcher's program, run through the process port as an engine's is
        proc = process.run(ctx, "script", confined(spec), cwd,
                           env={**os.environ, **spec.launch_env},
                           timeout=limit * 60, cpus=session_cpus(envelope))
        logs = proc.stdout, proc.stderr
        exit_code = proc.returncode
        state = JobState.COMPLETED if exit_code == 0 else JobState.FAILED
    except process.TimeoutExpired as exc:  # what it wrote before it was killed is its log
        logs = exc.stdout, exc.stderr
        exit_code, state = None, JobState.FAILED
        killed = (f"killed at the session envelope's {limit} min: work of that size is a "
                  "job — state walltime_min above the envelope and it is submitted")
    policy = SessionPolicy.of(ctx)
    for name, written in zip((spec.stdout, spec.stderr), logs, strict=True):
        require_unsealed(policy, cwd / name)
        text = written.decode(errors="replace") if isinstance(written, bytes) else written
        (cwd / name).write_text(text or "")
    wall_s = round(time.monotonic() - started, 3)
    collected = collect_outputs(cwd, params.outputs, spec.stdout, spec.stderr, exit_code,
                                policy, results=params.results,
                                links=common.pop("links"),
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
        core_h_estimate=0.0, placement="session", wall_s=wall_s,
        session_envelope=envelope.model_dump(include={"max_cores", "max_minutes"}),
        refs=[envelope.ref()], **common)


def _directories(ctx, params, token, *, create):
    ws = ctx.workspace
    stem = Path(params.script).stem if params.script else INLINE.removesuffix(".py")
    stage = ws.stage(params.stage, create=create)
    if _enforced(ctx) or params.code:
        stage = ws.run_dir(stage, f"{stem}-{token}", create=create)
    cwd = _resolve(ctx, params.cwd) if params.cwd else stage
    return stem, stage, cwd


def _command(ctx, params, token, *, create):
    stem, stage, cwd = _directories(ctx, params, token, create=create)
    script = cwd / INLINE if params.code else _resolve(ctx, params.script, "execute")
    interp = sys.executable if params.code else script_interpreter(params, script)
    argv = ([interp] if interp else []) + [str(script), *params.args]
    return stem, stage, cwd, script, interp, argv


def script_conventions(ctx: ToolContext) -> dict:
    """Describe the declarations, interpreter selection and current session policy."""
    from myrmidon.execution import sandbox

    limits = ctx.config.session.model_dump(include={"max_cores", "max_minutes"})
    limits.update(block_core_h=ctx.config.compute.block_core_h,
                  default_walltime_min=DEFAULT_WALLTIME_MIN,
                  script_jobs=ctx.config.sandbox.script_jobs)
    access = {"confined": _enforced(ctx), "sdk": SDK_MODULE}
    if ctx.workspace:
        policy = SessionPolicy.of(ctx)
        access["program_roots"] = list(map(str, policy.roots("execute")))
        access["inputs"] = ScriptRequest.model_fields["inputs"].description
    if access["confined"]:
        limits.update(landlock_abi=sandbox.abi(), required_abi=sandbox.NEEDED_ABI,
                      max_tasks=CONFINED_TASKS)
        access.update(network=False, run_directory_writable=True,
                      exclusions="Sealed files and login files remain inaccessible.")
        if ctx.workspace:
            grants = allowlist(policy)
            access.update(read=list(map(str, grants.read)), write=list(map(str, grants.write)))
    kinds = ScriptRequest.model_json_schema()["properties"]["kind"]["enum"]
    declarations = {
        source: {kind: [field for f in _kind_findings(ScriptRequest(kind=kind, **{source: "x"}))
                        for field in f.needs or ()] for kind in kinds}
        for source in _SOURCES}
    limits["placement"] = {
        "gpus": place(Resources(gpus=1), ctx.config.session).where,
        "after": place(Resources(), ctx.config.session, after=True).where}
    return dict(limits=limits, access=access, interpreters=dict(_INTERPRETERS),
                examples=[_example(kind) for kind in _WRITES], source=SOURCE_FORM, script=PATH_FORM,
                **{field: ScriptRequest.model_fields[field].description
                   for field in _WRITES.values()},
                declarations=declarations)


@memory_hashes()
def check_script(ctx: ToolContext, params: ScriptRequest, input_indices=None, *, poll=True):
    """Check a sized program and its submission under the current approval."""
    findings, checked = script_gate(ctx, params, complete=True, input_indices=input_indices)
    with _independent(findings, complete=True):
        poll = poll and not any(f.kind == "block" for f in findings)
        submission, checks = preview_submission(ctx, params, run_script.step.name, poll=poll)
        findings.extend(submission)
        checked.extend(checks)
    # A path can be reached by several declarations and again by the submission gate.
    return list({f.model_dump_json(): f for f in findings}.values()), checked


@memory_hashes()
def preview_script(ctx: ToolContext, params: ScriptRequest) -> tuple[dict, list[Finding]]:
    """Price a sized request and check approval without making or reserving anything."""
    findings, _ = check_script(ctx, params)
    placement = _placement(ctx, params)
    values = dict(placement=placement.where, reason=placement.reason, booking=None,
                  core_h_estimate=0 if placement.in_session else "unknown")
    if any(f.kind == "block" for f in findings):
        return values, findings
    _, stage, cwd, _, _, argv = _command(ctx, params, "TOKEN", create=False)
    resources = params.resources()
    values.update(command=argv, cwd=str(cwd), stage=str(stage), resources=resources.model_dump(),
                  generated_suffix="TOKEN" if _enforced(ctx) or params.code else None,
                  outputs=[str(declared_path(cwd, n)) for n in params.outputs],
                  results=str(declared_path(cwd, params.results)) if params.results else None,
                  inputs=[str(_resolve_input(ctx, n, params.cwd)) for n in params.inputs])
    if not placement.in_session:
        backend = ctx.backend.name if ctx.backend else ctx.config.backend
        values["backend"] = backend
        try:
            resources = booking_resources(ctx, resources, backend)
            spec = JobSpec(argv=argv, cwd=cwd, resources=resources)
            values.update(booking=spec_booking(spec, ctx.config.compute),
                          resources=resources.model_dump(),
                          core_h_estimate=estimate_core_h(resources, ctx.config.compute))
        except (SubmissionRejected, ConfigError):
            pass  # the submission gate supplies the routing or tariff finding
    return values, findings


@recorded("script_run", expensive=True, gate=submission_gate)
def run_script(ctx: ToolContext, params: ScriptRequest) -> Observation:
    """A research script run with provenance: the program and every study file it is handed
    hashed, in the session when it fits the envelope, else booked as a job under the
    submission gate (and collected, when it ends within ``wait_seconds``)."""
    precheck(ctx, script_gate(ctx, params)[0])
    ws = ctx.workspace
    token = uuid.uuid4().hex[:6]
    stem, stage, cwd, script, interp, argv = _command(ctx, params, token, create=True)
    cwd.mkdir(parents=True, exist_ok=True)
    if params.code:
        require_unsealed(SessionPolicy.of(ctx), script)
        script.write_text(params.code)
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
    tmp = stage / f".tmp-{token}"
    spec = JobSpec(
        argv=argv,
        cwd=cwd,
        env={**params.env, **({"TMPDIR": str(tmp)} if _enforced(ctx) else {}),
             **(_study_env(study, tmp, params.env.get("PYTHONPATH")
                           or os.environ.get("PYTHONPATH", "")) if reads_study else {})},
        stdout=f"{script.stem}-{token}.out",
        stderr=f"{script.stem}-{token}.err",
        resources=params.resources(),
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
        ctx, spec, kind="script", label=label, after=params.after, inputs=inputs, outputs=wrote,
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
            _, state, exit_code, _ = refresh(
                ctx, job_id, timeout=max(0.001, min(60.0, deadline - time.monotonic())))
            remaining = deadline - time.monotonic()
            if state.terminal or remaining <= 0:
                break
            time.sleep(min(interval, remaining))
            interval = min(2.0, interval * 2)

    where_run = ws.relpath(cwd)
    version = f" @ {commit}{'+dirty' if dirty else ''}" if commit else ""
    common = dict(
        job_id=job_id, state=state.value, exit_code=exit_code, command=argv,
        inputs=inputs, core_h_estimate=est, placement="job", backend=ctx.backend.name, **identity,
    )
    if not state.terminal:
        return Observation(
            ok=True, artifacts=wrote,
            summary=f"{label} submitted via {ctx.backend.name} as {job_id}{version}; "
            f"est. {est} core-h; cwd {where_run}. Poll with job_status; once it has ended the "
            "same call collects the declared outputs.",
            **common,
        )
    store = open_jobstore(ws)
    collected = collect_script_job(store.get(job_id), SessionPolicy.of(ctx))
    collected.artifacts = [*collected.artifacts, *wrote]
    # collected here, with this call's ledger event: job_status will not collect it again
    store.set_meta(job_id, collected=True, collection_event=CALL_EVENT.get())
    return script_observation(
        label, state, exit_code, collected,
        f"{label} completed{version}: {len(collected.artifacts)} output artifact(s) in "
        f"{where_run}; est. {est} core-h.", **common)


@collector("script")
def _collect_script(ctx: ToolContext, record, state: JobState, exit_code: int | None):
    """A script job that has ended: its declared outputs hashed and its results read."""
    record = open_jobstore(ctx.workspace).get(record.job_id)  # state and exit code stored
    collected = collect_script_job(record, SessionPolicy.of(ctx))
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
