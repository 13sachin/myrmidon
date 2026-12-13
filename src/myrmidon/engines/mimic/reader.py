"""A coupled stage's run as its two engines wrote it, read on CPMD's clock: the one place that
knows how a MiMiC run's files read (tests/fixtures/mimic_stage/coupled_excerpt/).

CPMD drives the dynamics; GROMACS writes the frames and the MM half's energies. The MiMiC
integrator stamps each GROMACS frame and energy row with its step number as its time
(``dt`` of the mdp is not used), so a stamp is never read as a time::

    a coupled stage's directory
      cpmd.out    TIME STEP FOR IONS (a.u.), TRAJECTORIES ARE SAVED ON FILE EVERY n STEPS,
                  the step table with T(QM), T(MM) (diagnostics.log_series)
      .trr/.xtc   frames at GROMACS steps 0, n, 2n …: a frame at step k is at k × the ions'
                  time step
      .edr        the MM half's terms, a row per stamp = step
      ENERGIES    step, kinetic energy, TEMPP … (parse_energies)
      ──► frames, energy rows and log series on one clock; segments joined on the step
          count; the halves checked to agree on the steps done and the sampling interval
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from myrmidon.core.validation import Finding
from myrmidon.engines.process import Completed
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import EnergySeries

#: atomic unit of time in ps (CODATA 2018)
AU_TIME_PS = 2.4188843265857e-5
#: the log CPMD writes beside a coupled stage's other files
LOG_NAME = "cpmd.out"
#: why the two halves of a coupled run do not describe the same run
HALVES_DISAGREE = "COUPLED_HALVES_DISAGREE"

_SAVED_EVERY = re.compile(r"TRAJECTORIES ARE SAVED ON FILE EVERY\s+(\d+)\s+STEPS")


@dataclass(frozen=True)
class Clock:
    """What CPMD's log states of a run's time: the ions' time step in ps, how often its
    trajectories are saved (None where it does not say), the steps it completed, and the
    step after which it last wrote its restart (None where it wrote none)."""

    step_ps: float
    saved_every: int | None
    steps_done: int
    restart_step: int | None = None


def clock(log: Path) -> Reading[Clock | None]:
    """The clock CPMD's log ``log`` states; None, with the reason unread, where it states no
    ions' time step."""
    from myrmidon.engines.mimic.diagnostics import _step_ps, parse_cpmd_series, restart_steps

    read: Reading[Clock | None] = Reading(None)
    try:
        text = log.read_text(errors="replace")
    except OSError as exc:
        read.skip("CPMD clock", str(log), str(exc))
        return read
    timestep = _step_ps(text)
    if timestep.unread:
        read.unread.extend(timestep.unread)
        return read
    step = timestep.value
    if step is None:
        read.skip("CPMD clock", str(log), "the log states no TIME STEP FOR IONS")
        return read
    saved = _SAVED_EVERY.search(text)
    steps, restarts = parse_cpmd_series(text), restart_steps(text)
    read.value = Clock(step_ps=step,
                       saved_every=int(saved.group(1)) if saved else None,
                       steps_done=steps[-1]["nfi"] if steps else 0,
                       restart_step=restarts[-1] if restarts else None)
    return read


def input_number(sections: dict, keyword: str, reading: Reading, *,
                 integer: bool = False) -> int | float | None:
    """Read one positive submitted CPMD setting with its malformed value if present."""
    from myrmidon.engines.mimic.cpmd_deck import keyword_value

    raw = keyword_value(sections, f"&CPMD/{keyword}")
    if raw is None:
        return None
    try:
        value = float(raw.split()[0].upper().replace("D", "E"))
        if not math.isfinite(value) or value <= 0 or (integer and not value.is_integer()):
            raise ValueError
    except (ValueError, IndexError):
        reason = "expected a positive integer" if integer else "expected a positive finite number"
        reading.skip(keyword, raw[:120], reason)
        return None
    return int(value) if integer else value


def live_input_settings(record) -> dict:
    """Read settings from the exact submitted CPMD deck bytes."""
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.pace import cpmd_run_input

    reading = Reading({})
    try:
        deck = cpmd_run_input(record)
        if deck is None:
            return {}
        deck = deck.resolve()
        digest = record.meta.get("input_hashes", {}).get(str(deck))
        if not digest:
            return {}
        data = deck.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            reading.skip("CPMD input", deck.name, "the submitted input digest differs")
        else:
            sections = parse_cpmd(data.decode())
            dynamics = [" ".join(line.upper().split()) for line in sections.get("CPMD", [])]
            for key, keyword in (("timestep_au", "TIMESTEP"), ("scf_limit", "MAXITER"),
                                 ("scf_criterion", "CONVERGENCE ORBITALS")):
                value = input_number(sections, keyword, reading, integer=key == "scf_limit")
                if value is None:
                    continue
                if key != "timestep_au" or (
                    "MOLECULAR DYNAMICS BO" in dynamics and dynamics.count("TIMESTEP") == 1
                ):
                    reading.value[key] = value
    except (OSError, ValueError) as exc:
        reading.skip("CPMD input", "", f"could not read submitted deck ({type(exc).__name__})")
    if reading.unread:
        reading.value["unread"] = [asdict(issue) for issue in reading.unread]
    return reading.value


def live_clock_prefix(record, *, header: str, tail: str, offset: int) -> tuple[str | None, dict]:
    """Verify continuity to the submitted CPMD header without extending the sample window.

    Only the explicit live read checks the intervening log. Return its precise range
    and digest so the caller can verify it again after reading partner frames.
    """
    origin = record.meta.get("progress_origin") or {}
    start = origin.get("offset")
    if (origin.get("source") != LOG_NAME or origin.get("uncertain") or origin.get("partial")
            or start is None or start < 0 or offset < start):
        return None, {}
    size = offset - start
    if size == 0:
        return "", {}
    if not header or record.spec.stdout != LOG_NAME or record.state.terminal:
        return None, {}
    if "\ufffd" in header or "\ufffd" in tail:
        return None, {}
    head, sample = header.encode(), tail.encode()
    if size <= len(head):
        if head[size - 1:size] != b"\n" or not sample.startswith(head[size:]):
            return None, {}
        return head[:size].decode(), {}
    path = record.spec.cwd / LOG_NAME
    try:
        if path.is_symlink() or not path.is_file():
            return None, {}
        with path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            identity = f"{stat.st_dev}:{stat.st_ino}"
            if origin.get("identity", identity) != identity:
                return None, {}
            stream.seek(start)
            if stream.read(len(head)) != head:
                return None, {}
            # A second launch, shutdown or clock record breaks the binding to the header.
            markers = (b"PROGRAM CPMD STARTED", b"PROGRAM CPMD ENDED", b"TIME STEP FOR IONS:")
            overlap = max(map(len, markers)) - 1
            carry = b""
            digest = hashlib.sha256()
            continuous = True
            deadline = time.monotonic() + 5.0
            while stream.tell() < offset:
                if time.monotonic() >= deadline:
                    raise TimeoutError("CPMD log continuity check timed out")
                chunk = stream.read(min(256 * 1024, offset - stream.tell()))
                if not chunk:
                    raise OSError("the CPMD log was truncated during the continuity check")
                digest.update(chunk)
                block = carry + chunk
                if any(marker in block for marker in markers):
                    continuous = False
                carry = block[-overlap:]
            if (not carry.endswith(b"\n") or stream.read(len(sample)) != sample
                    or not os.path.samestat(stat, path.stat())):
                return None, {}
            coverage = {"identity": identity, "start_byte": start + len(head),
                        "end_byte": offset, "sha256": digest.hexdigest()}
            return header if continuous else None, coverage
    except TimeoutError:
        raise
    except OSError:
        # No data lost: the pinned tail retains its samples. Returning None withholds
        # the header and deck clocks, and live_step_clock reports any missing timestep.
        return None, {}


def live_step_clock(text: str, *, timestep_au: float | None) -> tuple[float | None, str | None]:
    """Resolve the live ionic timestep and reject conflicting clock evidence."""
    from myrmidon.engines.mimic.diagnostics import _step_ps

    clocks = []
    for line in text.splitlines():
        if "TIME STEP FOR IONS:" in line:
            logged = _step_ps(line)
            if logged.unread:
                return None, logged.unread[0].reason
            if logged.value is None:
                return None, "The log's ionic timestep is unreadable."
            clocks.append(logged.value)
    if timestep_au is not None:
        clocks.insert(0, timestep_au * AU_TIME_PS)
    if not clocks:
        return None, "The ionic timestep is unverified for this log window."
    # CPMD prints the clock rounded to four decimal places in atomic time units.
    if any(not math.isclose(clocks[0], tick, rel_tol=0, abs_tol=0.00005001 * AU_TIME_PS)
           for tick in clocks[1:]):
        return None, "The ionic timestep values disagree."
    return clocks[0], None



def native_frame_times(sections: dict, steps: list[int], log: Path | None) -> Reading[dict | None]:
    """Post-update native counters on a proved reset, constant-step BO clock; unknown stays so."""
    from myrmidon.engines.mimic.cpmd_deck import value_line
    from myrmidon.engines.mimic.trajectory import ATOMIC_TIME_PS

    read = Reading(None)
    if log is None:
        read.skip("native clock", "no clock log", "physical time is unavailable")
        return read
    ticks = clock(log)
    read.unread.extend(ticks.unread)
    if ticks.value is None:
        return read
    lines = [" ".join(line.upper().split()) for line in sections.get("CPMD", [])]
    restarts = [line.split() for line in lines if line.startswith("RESTART")]
    if ("MOLECULAR DYNAMICS BO" not in lines or lines.count("TIMESTEP") != 1
            or len(restarts) > 1
            or any({"ALL", "ACCUMULATORS"} & set(words) for words in restarts)):
        read.skip("native clock", " | ".join(lines),
                  "retained or unknown counter history has no established elapsed-time origin")
        return read
    try:
        given = float(value_line(sections, "CPMD", "TIMESTEP"))
        logged = ticks.value.step_ps / AU_TIME_PS
        if (not math.isfinite(given) or given <= 0 or not math.isfinite(logged)
                or not math.isclose(given, logged, rel_tol=1e-6)):
            raise ValueError("native input and actual logged ionic timestep disagree")
    except (TypeError, ValueError) as exc:
        read.skip("native clock", str(exc), "constant ionic timestep is unconfirmed")
        return read
    read.value = {"times": [s * logged * ATOMIC_TIME_PS for s in steps],
                  "origin": "segment_local_reset_counter"}
    return read


def frame_steps(trajectory: Path) -> Reading[list[int] | None]:
    """The GROMACS step of each frame of a .trr or .xtc, in order."""
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    read: Reading[list[int] | None] = Reading(None)
    opener = TRRFile if trajectory.suffix.lower() == ".trr" else XTCFile
    try:
        with opener(str(trajectory)) as frames:
            read.value = [int(frame.step) for frame in frames]
    except (OSError, RuntimeError, EOFError) as exc:
        read.skip("trajectory frames", str(trajectory), str(exc))
    return read


def frame_times(trajectory: Path) -> Reading[list[float] | None]:
    """Each frame's time in ps: its step times the ions' time step CPMD's log beside it
    states; None, with the reason unread, where either cannot be read."""
    steps, ticks = frame_steps(trajectory), clock(_log_beside(trajectory))
    read: Reading[list[float] | None] = Reading(None, [*steps.unread, *ticks.unread])
    if steps.value is not None and ticks.value is not None:
        read.value = [step * ticks.value.step_ps for step in steps.value]
    return read


def _log_beside(path: Path) -> Path:
    return path.parent / LOG_NAME


def joined_steps(segments: list[list[int]], resumed: list[int | None]
                 ) -> list[tuple[int, int, int]]:
    """(segment, frame, step on the run's count) of every frame kept, oldest first. A later
    segment whose GROMACS steps start again at 0 (as a continued coupled run's do) is counted
    on from where the one before it was resumed: ``resumed[n]``, the step of the segment
    before at which it last wrote its restart, else its last frame's; one that numbers its own
    steps keeps them. Where two segments hold a step, the later one's frame is kept."""
    kept: list[tuple[int, int, int]] = []
    offset = 0
    for n, steps in enumerate(segments):
        if not steps:
            continue
        if kept and steps[0] == 0:
            before = [k[2] for k in kept if k[0] == n - 1]
            local = resumed[n] if resumed[n] is not None else (
                before[-1] - offset if before else 0)
            offset += local
        elif steps[0] != 0:
            offset = 0
        run = [(n, i, step + offset) for i, step in enumerate(steps)]
        kept = [k for k in kept if k[2] < run[0][2]] + run
    return kept


def join_trajectories(ctx, paths: list[Path], out: Path, continuous: bool = True
                      ) -> Completed:
    """The segments' frames as one trajectory on CPMD's clock: each frame at its step on the
    run's count (:func:`joined_steps`) times the ions' time step its segment's log states;
    one segment is re-timed alone. The joined file exists only when every segment's frames
    and clock were read. ``continuous`` is the joiner's contract: a coupled run's segments
    are always one run."""
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    argv = ["join", *(str(p) for p in paths), "-o", str(out)]
    steps, clocks, unread = [], [], []
    for path in paths:
        frames, ticks = frame_steps(path), clock(_log_beside(path))
        unread += [f"{u.first_row}: {u.reason}" for u in (*frames.unread, *ticks.unread)]
        steps.append(frames.value or [])
        clocks.append(ticks.value)
    if unread or None in clocks:
        return Completed(argv, 1, "", "; ".join(unread) or "a segment's log states no clock")
    trr = out.suffix.lower() == ".trr"
    opener = TRRFile if trr else XTCFile
    wanted: dict[int, list[tuple[int, int]]] = {}
    resumed = [None, *(c.restart_step for c in clocks[:-1])]
    for n, i, step in joined_steps(steps, resumed):
        wanted.setdefault(n, []).append((i, step))
    with opener(str(out), "w") as writer:
        for n, path in enumerate(paths):
            keep = dict(wanted.get(n, []))
            with opener(str(path)) as frames:
                for i, frame in enumerate(frames):
                    if i not in keep:
                        continue
                    time = keep[i] * clocks[n].step_ps
                    if trr:
                        writer.write(frame.x if frame.hasx else None,
                                     frame.v if frame.hasv else None,
                                     frame.f if frame.hasf else None, frame.box, keep[i],
                                     time, frame.lmbda, len(frame.x))
                    else:
                        writer.write(frame.x, frame.box, keep[i], time)
    return Completed(argv, 0)


def energy_series(ctx, edr: Path, terms: list[str], where: Path) -> EnergySeries:
    """The MM half's terms of a coupled run's energy file, as the GROMACS half writes them,
    each row at its stamp (its step) times the ions' time step the log beside it states;
    none when either cannot be read."""
    from myrmidon.engines.gromacs.common import extract_energy_series, read_energy_series

    xvg, proc = extract_energy_series(ctx, edr, terms, where)
    if proc.returncode != 0 or not xvg.is_file():
        return read_energy_series(xvg, proc, terms)
    ticks = clock(_log_beside(edr))
    if ticks.value is None:
        xvg.unlink()
        return read_energy_series(xvg, Completed(list(proc.args), 1, proc.stdout, "; ".join(
            f"{u.first_row}: {u.reason}" for u in ticks.unread)), terms)
    lines = []
    for line in xvg.read_text().splitlines():
        cols = line.split()
        if cols and not line.lstrip().startswith(("#", "@")):
            line = "  ".join([f"{float(cols[0]) * ticks.value.step_ps:.9f}", *cols[1:]])
        lines.append(line)
    xvg.write_text("\n".join(lines) + "\n")
    return read_energy_series(xvg, proc, terms)


def energy_terms(ctx, edr: Path) -> Reading[list[str]]:
    """The labels of the MM half's terms the coupled run's energy file holds."""
    from myrmidon.engines.gromacs.common import energy_terms as gromacs_terms

    return gromacs_terms(ctx, edr)


def halves_agree(log: Path) -> list[Finding]:
    """What the GROMACS half's frames beside ``log`` and CPMD's log disagree on: the steps
    done (a frame past CPMD's last step, or CPMD a whole interval past the last frame) and
    the sampling interval; nothing where either half cannot be read."""
    ticks = clock(log)
    trajectories = sorted(p for p in log.parent.iterdir()
                          if p.suffix.lower() in (".trr", ".xtc"))
    if ticks.value is None or not trajectories:
        return []
    steps = frame_steps(trajectories[0]).value
    if not steps:
        return []
    said: list[str] = []
    done, every = ticks.value.steps_done, ticks.value.saved_every
    if steps[-1] > done:
        said.append(f"GROMACS wrote a frame at step {steps[-1]}, past CPMD's last step {done}")
    elif every and done - steps[-1] >= every:
        said.append(f"CPMD ran to step {done}, and GROMACS's last frame is at step "
                    f"{steps[-1]}, a whole interval of {every} before it")
    spacing = sorted({b - a for a, b in zip(steps, steps[1:], strict=False)})
    if every and spacing and spacing != [every]:
        said.append(f"CPMD saves its trajectory every {every} steps, GROMACS wrote frames "
                    f"{spacing} steps apart")
    return [Finding(id=HALVES_DISAGREE, message="; ".join(said),
                    details={"log": log.name, "trajectory": trajectories[0].name,
                             "cpmd_steps_done": done, "gromacs_last_step": steps[-1]})
            ] if said else []


def parse_energies(text: str) -> Reading[dict[int, float]]:
    """Step -> ionic temperature in K from CPMD's ENERGIES, retaining unread rows."""
    out: Reading[dict[int, float]] = Reading({})
    for line in text.splitlines():
        cols = line.split()
        if not cols:
            continue
        if len(cols) < 3:
            out.skip("ENERGIES", line, "expected step, kinetic energy and temperature")
            continue
        try:
            step, temperature = int(cols[0]), float(cols[2])
        except ValueError:
            out.skip("ENERGIES", line, "invalid step or temperature")
            continue
        if not math.isfinite(temperature):
            out.skip("ENERGIES", line, "non-finite temperature")
            continue
        out.value[step] = temperature
    return out


def _system(ctx, run) -> dict[str, Path]:
    """The topology and structure of the system a coupled stage's run read: the files its
    run recorded, else the mandate's system, as every MiMiC route finds its view."""
    from myrmidon.core.simulation import read_protocol

    spec = read_protocol(ctx.workspace)
    files = {f.kind: f.path for f in (spec.system.files if spec else [])
             if f.kind in ("topology", "structure")}
    for kind in ("topology", "structure"):
        recorded = run.file(kind)
        if recorded is not None:
            files[kind] = recorded.path
    return {kind: ctx.workspace.resolve(path) for kind, path in files.items()}


def analysis_topology(ctx, run) -> Reading[Path | None]:
    """The file a coupled stage is analysed with: the system's MiMiC view where it numbered
    the residues anew, which MDAnalysis reads where the system's own column stops it; else
    the system's classical topology as grompp preprocessed it compiling the stage's run
    input. The run input compiled for the coupled run holds the QM atoms with no charge and
    without the angles and dihedrals they make, which the QM calculation stands in for. A
    record that names no topology, or a file not on disk, is unread with that reason."""
    from myrmidon.engines.file_origin import sidecar_path
    from myrmidon.engines.mimic.view import system_view
    from myrmidon.engines.registry import ViewFailed

    read = Reading(None)
    run_input = run.file("run_input")
    if run_input is None:
        read.skip("analysis topology", run.stage, "the stage's run records no run input")
        return read
    record = sidecar_path(ctx.workspace.root, run_input.path)
    try:
        held = json.loads(record.read_text())
        named = held.get("preprocessed")
    except (OSError, ValueError, AttributeError) as exc:
        read.skip("analysis topology", str(record), f"the run input's record is unread: {exc}")
        return read
    system = _system(ctx, run)
    if "topology" in system:
        try:
            view = system_view(ctx, system)
        except ViewFailed as exc:  # No data lost: its cause is the unread reason
            read.skip("analysis topology", str(system["topology"]), f"the MiMiC view: {exc}")
            return read
        if view.changed:
            read.value = view.topology
            return read
    if not named:
        read.skip("analysis topology", run_input.path,
                  "the run input's record names no preprocessed topology")
        return read
    path = ctx.workspace.resolve(named)
    if not path.is_file():
        read.skip("analysis topology", named,
                  "the preprocessed topology the run input's record names is not on disk")
        return read
    read.value = path
    return read
