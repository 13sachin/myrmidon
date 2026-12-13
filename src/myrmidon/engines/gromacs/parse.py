"""What GROMACS writes, read: mdrun logs into progress and run facts, and a walltime kill
into how far the run got."""

from __future__ import annotations

import math
import os
import re
import struct
from itertools import zip_longest
from pathlib import Path

from myrmidon.core.observation import ProgressFact, RunProgress
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import ProgressLog

ROLE_BY_SUFFIX = {
    ".log": "log",
    ".edr": "energy",
    ".xtc": "trajectory",
    ".trr": "trajectory",
    ".gro": "structure",
    ".cpt": "checkpoint",
}

#: what SLURM writes into the job's stderr when it kills it at the walltime. The state
#: says so too (JobState.TIMEOUT), but a local run only has the text.
TIME_LIMIT = r"DUE TO TIME LIMIT|CANCELLED AT .*DUE TO TIME"


_STEP_TIME = re.compile(r"^\s*Step[ \t]+Time[^\S\n]*\n[ \t]*(-?\d+)[ \t]+([\d.eE+-]+)",
                        re.MULTILINE)
_SEGMENT = re.compile(r"^(?: *Reading checkpoint file| *Restarting from checkpoint|"
                      r" *Input Parameters:)", re.MULTILINE)
_RUN_KEYS = re.compile(r"^\s*(integrator|nsteps|init-step|nstenergy|nstxout-compressed|"
                       r"nstxout|nstvout|nstfout)\s*=\s*(\S+)", re.MULTILINE)


def dynamics_parameters(text: str) -> dict[str, str]:
    """The input parameters in GROMACS's own text dump."""
    return dict(_RUN_KEYS.findall(text))


def dynamics_end(text: str, stderr: str) -> tuple[bool, int | None, int | None, int | None]:
    """Read the latest mdrun segment of an appended log and its restart announcement.

    The last step table is a lower bound when the output interval is sparse. The text
    formats are GROMACS diagnostics, which trajectory and energy readers do not read.
    """
    starts = list(_SEGMENT.finditer(text))
    segment = text[starts[-1].start():] if starts else text
    steps = list(_STEP_TIME.finditer(segment))
    resumed = re.findall(r"continuing from step\s+(-?\d+)\b", segment + "\n" + stderr,
                         re.IGNORECASE)
    finishes = list(re.finditer(r"^Finished mdrun on rank", segment, re.MULTILINE))
    stats = list(re.finditer(r"^\s*Statistics over (\d+) steps using \d+ frames", segment,
                             re.MULTILINE))
    last_evidence = max(steps[-1].end() if steps else 0, stats[-1].end() if stats else 0)
    normal = bool(finishes and finishes[-1].start() >= last_evidence)
    return (normal, int(steps[-1].group(1)) if steps else None,
            int(resumed[-1]) if resumed else None, int(stats[-1].group(1)) if stats else None)


def has_energy_frame(path: Path) -> bool:
    """Check one XDR frame (GROMACS enxio.cpp, do_eheader and do_enx).

    The analysis reader runs gmx energy. Collection needs just the first sample
    and must also work without the engine, regardless of the series length.
    """
    with path.open("rb") as stream:
        def read(fmt: str) -> tuple:
            size = struct.calcsize(">" + fmt)
            data = stream.read(size)
            if len(data) != size:
                raise EOFError("truncated energy table or frame")
            return struct.unpack(">" + fmt, data)

        magic, version, terms = read("iii")
        size = path.stat().st_size
        if magic != -55555 or not 2 <= version <= 5 or not 0 < terms <= size // 8:
            return False
        for index in range(2 * terms):  # each term has a name and a unit
            length, = read("i")
            if length < 0 or (index % 2 == 0 and length == 0):
                return False
            padded = (length + 3) & ~3
            if stream.tell() + padded > size:
                return False
            stream.seek(padded, 1)

        # The sentinel is in the writer's real precision. Time is always double.
        marker, = read("f")
        real = "f"
        if marker != -2e10:
            stream.seek(-4, 1)
            if read("d")[0] != -2e10:
                return False
            real = "d"
        width = struct.calcsize(real)
        frame_magic, frame_version, _, _, sums = read("iidqi")
        if frame_magic != -7777777 or frame_version != version or sums < 0:
            return False
        if version >= 3:
            read("q")  # integration steps
        if version >= 5:
            read("d")  # dt
        count, restraints, blocks = read("iii")
        if count != terms or blocks < 0 or restraints < 0:
            return False
        extra = 2 * restraints * width if version < 4 else 0
        for _ in range(blocks):
            if version < 4:
                length, = read("i")
                if length < 0:
                    return False
                extra += length * width
                continue
            _, subblocks = read("ii")
            if subblocks < 0:
                return False
            for _ in range(subblocks):
                kind, length = read("ii")
                # XDR int, float, double, int64 and char. Unknown or variable
                # length data cannot be verified from its element count.
                if not 0 <= kind < 5 or length < 0:
                    return False
                extra += (4, 4, 8, 8, 4)[kind] * length
        energy_size, _, _ = read("iii")
        # e_size always counts four reals per term, but only the instantaneous
        # value and, when accumulated, two statistics are actually written.
        if energy_size != 4 * width * terms:
            return False
        for _ in range(terms):
            read(real * (3 if sums else 1))
        return stream.tell() + extra <= size


_STEP_HEADER = re.compile(r"\s*Step[ \t]+Time\s*")
_STEP_ROW = re.compile(r"\s*(\d+)\s+([-+\d.eE]+)\s*")
_RESUMED = re.compile(r"continuing from step\s+(\d+)\b", re.IGNORECASE)
_PERFORMANCE = re.compile(r"^Performance:\s+([\d.]+)")
_PARAMETER = re.compile(r"\s*(init-step|nsteps|integrator|tcoupl)\s*=\s*(\S+)")


def read_progress_lines(log: ProgressLog, lines: list[tuple[int, str]]) -> None:
    """Consume mdrun's text log tables, which the energy and trajectory readers do not read."""
    for offset, line in lines:
        if "GROMACS - gmx mdrun" in line or _SEGMENT.match(line):
            if log.needs_boundary or log.value.step is not None or not log.fields.get("header"):
                log.begin(offset)
            log.fields["header"] = True
            if line.lstrip().startswith(("Reading checkpoint", "Restarting from checkpoint")):
                log.fields["checkpoint"] = True
                log.value.initial_step = None
        resumed = _RESUMED.search(line)
        if resumed:
            if log.needs_boundary or (
                log.value.step is not None and not log.fields.get("checkpoint")
            ):
                log.begin(offset)
            log.fields.update(checkpoint=True, resumed=int(resumed[1]))
        if log.needs_boundary:
            continue
        value, fields = log.value, log.fields
        parameter = _PARAMETER.fullmatch(line)
        if parameter:
            key, raw = parameter.groups()
            fields[key] = int(raw) if key in ("init-step", "nsteps") and raw.isdecimal() else raw
        _progress_work(value, fields)
        if log.pending.pop("step_row", False) and (row := _STEP_ROW.fullmatch(line)):
            try:
                step, time_ps = int(row[1]), float(row[2])
            except ValueError:
                continue
            if not math.isfinite(time_ps):
                continue
            if value.step is not None and step < value.step:
                log.reset()
                log.value.sample_gap = "step counter went backwards without a segment header"
                continue
            if value.initial_step is not None and step < value.initial_step:
                continue
            if step == 0 and not fields.get("checkpoint"):
                value.initial_step = 0
                fields["zero_confirmed"] = True
            value.step = step
            value.work_unit = "steps"
            value.time_ps = None if fields.get("integrator") in _MINIMISERS else time_ps
            value.availability, value.unavailable_reason = "measured", None
            _progress_work(value, fields)
        if _STEP_HEADER.fullmatch(line):
            log.pending["step_row"] = True
        _progress_temperature(value, fields, log.pending, line)
        if perf := _PERFORMANCE.match(line):
            try:
                speed = float(perf[1])
            except ValueError:
                continue
            if math.isfinite(speed):
                value.ns_per_day = speed
                value.ns_per_day_availability = "historical"



def apply_progress_restart(log: ProgressLog, startup: str) -> None:
    """Read the explicit restart step mdrun may announce only on stderr."""
    if log.needs_boundary or not log.fields.get("checkpoint") or "resumed" in log.fields:
        return
    starts = set(_RESUMED.findall(startup))
    if len(starts) == 1:
        log.fields["resumed"] = int(starts.pop())
        _progress_work(log.value, log.fields)


def _progress_work(value: RunProgress, fields: dict) -> None:
    initial = fields.get("init-step")
    if not isinstance(initial, int):
        initial = 0 if fields.get("zero_confirmed") else None
    checkpoint = fields.get("checkpoint")
    value.initial_step = fields.get("resumed") if checkpoint else initial
    nsteps = fields.get("nsteps")
    value.steps_requested = None
    if isinstance(nsteps, int):
        if not checkpoint:
            value.steps_requested = nsteps
        elif value.initial_step is not None and initial is not None:
            value.steps_requested = max(0, initial + nsteps - value.initial_step)
    value.steps_completed = value.steps_remaining = None
    if (value.step is not None and value.initial_step is not None
            and value.step >= value.initial_step):
        value.steps_completed = value.step - value.initial_step
        if value.steps_requested is not None:
            value.steps_remaining = max(0, value.steps_requested - value.steps_completed)


def _progress_temperature(value: RunProgress, fields: dict, pending: dict, line: str) -> None:
    if (column := pending.pop("temperature_column", None)) is not None:
        nums = line.split()
        if len(nums) == column[1] and value.step is not None:
            try:
                temp = float(nums[column[0]])
            except ValueError:
                pass
            else:
                if math.isfinite(temp):
                    value.facts["temperature"] = ProgressFact(value=temp, unit="K", step=value.step)
    # mdrun prints 15-character energy columns, with some labels containing spaces.
    if "Temperature" in line and "Temperature" in line[:75]:
        labels = [line[i:i + 15].strip() for i in range(0, len(line), 15)]
        if "Temperature" in labels:
            pending["temperature_column"] = labels.index("Temperature"), len(labels)
    if line.lstrip().startswith("ref-t:") and fields.get("tcoupl", "no").lower() != "no":
        try:
            targets = {float(token) for token in line.split(":")[1].split()}
        except ValueError:
            return
        if len(targets) == 1 and math.isfinite(target := targets.pop()):
            value.facts["target_temperature"] = ProgressFact(value=target, unit="K")
        else:
            value.facts["target_temperature"] = ProgressFact(
                unit="K", unavailable_reason="no single thermostat group target")


def parse_progress(log_path: Path) -> RunProgress | None:
    """Read the latest complete mdrun counter records from a bounded log tail."""
    try:
        with log_path.open("rb") as stream:
            start = max(0, os.fstat(stream.fileno()).st_size - 64 * 1024)
            stream.seek(start)
            text = stream.read(64 * 1024)
    except OSError:
        return None
    log = ProgressLog(RunProgress(sample_gap="log tail only" if start else None))
    offset = start
    for line in text.splitlines(keepends=True):
        if line.endswith(b"\n") and (offset != start or not start):
            read_progress_lines(log, [(offset, line.decode(errors="replace").rstrip("\r\n"))])
        offset += len(line)
    return log.value if log.value.step is not None or log.value.ns_per_day is not None else None


#: what the head of an mdrun log says, finished or not (a log cut short may start at the
#: parameter dump)
_LOG_MARKS = (b"GROMACS - gmx mdrun", b"Started mdrun on rank", b"Input Parameters:",
              b"Reading checkpoint file")
#: the labels of mdrun's end-of-run averages block a report states, by fact key and unit;
#: the keys are shared with the QM engine's facts where the quantity is one
_AVERAGE_FACTS = {
    "Temperature": ("mean_temperature_k", "K"),
    "Pressure (bar)": ("mean_pressure_bar", "bar"),
    "Potential": ("mean_potential_kj_mol", "kJ/mol"),
    "Total Energy": ("mean_total_energy_kj_mol", "kJ/mol"),
    "Conserved En.": ("mean_conserved_energy_kj_mol", "kJ/mol"),
}
#: what an mdrun log states, how a report labels it and its unit (``run_facts``): the means
#: are mdrun's own, averaged over the whole run, relaxation included
GROMACS_FACTS = {
    "minimisation_steps": ("minimisation steps", ""),
    "minimisation_converged": ("minimisation converged to its force tolerance", ""),
    "final_potential_kj_mol": ("final potential energy", "kJ/mol"),
    "final_max_force_kj_mol_nm": ("final maximum force", "kJ/mol/nm"),
    "md_steps_completed": ("MD steps completed", ""),
    "md_time_ps": ("simulated time", "ps"),
    "mean_temperature_k": ("mean temperature over the run (mdrun's average)", "K"),
    "mean_pressure_bar": ("mean pressure over the run (mdrun's average)", "bar"),
    "mean_potential_kj_mol": ("mean potential energy over the run (mdrun's average)",
                              "kJ/mol"),
    "mean_total_energy_kj_mol": ("mean total energy over the run (mdrun's average)",
                                 "kJ/mol"),
    "mean_conserved_energy_kj_mol": ("mean conserved energy over the run (mdrun's average)",
                                     "kJ/mol"),
    "averaged_over_frames": ("energy frames the averages are over", ""),
    "atoms": ("atoms", ""),
    "performance_ns_per_day": ("performance", "ns/day"),
    "dt_ps": ("time step the run integrated with", "ps"),
    "ref_t_k": ("thermostat reference temperature of each coupling group", "K"),
    "ref_p_bar": ("barostat reference pressure", "bar"),
    "lincs_warnings": ("LINCS warnings: constraint deviations past the warning angle", ""),
    "pressure_scaling_warnings": ("steps whose pressure scaling exceeded 1%", ""),
    "finished_normally": ("finished normally", ""),
}
#: what says a run of each stage kind did what it asks: a minimisation's last force and whether
#: it reached its tolerance, a run's mean temperature, and an NPT run's pressure beside it
HEADLINE = {
    "energy_minimization": ("final_max_force_kj_mol_nm", "minimisation_converged"),
    "molecular_dynamics NVE": ("mean_conserved_energy_kj_mol",),
    "molecular_dynamics NPT": ("mean_temperature_k", "mean_pressure_bar"),
    "molecular_dynamics": ("mean_temperature_k",),
}
#: how far a run got: its last time (one log holds a run and every continuation appended to
#: it), else its steps
PROGRESS = {"ps": ("md_time_ps",), "steps": ("md_steps_completed", "minimisation_steps")}
_COLUMN = 15  # mdrun prints its energy tables in %15s / %15.5e columns
_MINIMISERS = ("steep", "cg", "l-bfgs")
#: mdrun's warning lines (GROMACS 2021.6): a constraint deviation, written to stderr
#: (mdlib/lincs.cpp), and a pressure-coupling step scaling the box by more than 1%, written
#: to the log (mdlib/coupling.cpp): "Pressure scaling" by Parrinello-Rahman, "pressure
#: scaling ..., mu:" by Berendsen and C-rescale
_LINCS_WARNING = re.compile(r"^Step \d+, time \S+ \(ps\)\s+LINCS WARNING", re.MULTILINE)
_PRESSURE_SCALING = re.compile(r"^Step \S+\s+Warning: [Pp]ressure scaling more than 1%",
                               re.MULTILINE)


def warning_counts(text: str) -> dict[str, int]:
    """How many LINCS warnings and pressure-scaling warnings mdrun wrote into ``text``."""
    return {"lincs_warnings": len(_LINCS_WARNING.findall(text)),
            "pressure_scaling_warnings": len(_PRESSURE_SCALING.findall(text))}


def _one_or_each(values: list[float]) -> float | list[float]:
    """One value where every group or axis states the same, else each in order."""
    return values[0] if len(set(values)) == 1 else values


def input_parameters(text: str) -> dict:
    """What mdrun's dump of its input parameters into the log states of the dynamics: the
    time step, each coupling group's reference temperature where a thermostat couples, and
    the reference pressure (the diagonal of ref-p) where a barostat does."""
    facts: dict = {}
    found = {key: re.search(rf"^\s*{key}\s*=\s*(\S+)", text, re.MULTILINE)
             for key in ("integrator", "dt", "tcoupl", "pcoupl")}
    if found["integrator"] is None or found["integrator"].group(1).lower() in _MINIMISERS:
        return facts
    if found["dt"] is not None:
        facts["dt_ps"] = float(found["dt"].group(1))
    ref_t = re.search(r"^\s*ref-t:((?:\s+[\d.eE+-]+)+)\s*$", text, re.MULTILINE)
    if ref_t and found["tcoupl"] is not None and found["tcoupl"].group(1).lower() != "no":
        facts["ref_t_k"] = _one_or_each([float(v) for v in ref_t.group(1).split()])
    rows = re.findall(r"^\s*ref-p\[\s*(\d)\]=\{([^}]*)\}", text, re.MULTILINE)
    if len(rows) == 3 and found["pcoupl"] is not None \
            and found["pcoupl"].group(1).lower() != "no":
        diagonal = [float(row.split(",")[int(i)]) for i, row in rows]
        facts["ref_p_bar"] = _one_or_each(diagonal)
    return facts


def is_gromacs_text(text: str) -> bool:
    """Whether this log text is an mdrun log, finished or not, from its first 16 kB."""
    head = text[:16384]
    return any(mark.decode() in head for mark in _LOG_MARKS)


def is_gromacs_log(path: Path) -> bool:
    """Whether this file is an mdrun log, finished or not, from its first 16 kB."""
    try:
        stat = path.stat()
    except OSError:
        # No data lost: File-type probe rejects missing paths before opening a parser; no parsed
        # content is discarded.
        return False
    if stat.st_size == 0 or stat.st_mode & 0o111:  # an output is never a program
        return False
    with path.open("rb") as fh:
        head = fh.read(16384)
    return any(mark in head for mark in _LOG_MARKS)


def _columns(line: str) -> list[str]:
    return [line[k:k + _COLUMN].strip() for k in range(0, len(line), _COLUMN)]


def parse_averages(text: str) -> Reading[dict[str, float]]:
    """Read fixed-column run averages, retaining malformed or truncated columns."""
    reading = Reading({})
    marker = text.rfind("A V E R A G E S")
    if marker < 0:
        return reading
    block = text[marker:]
    start = block.find("Energies (kJ/mol)")
    if start < 0:
        reading.skip("averages", block.splitlines()[0], "energy table missing")
        return reading
    lines = block[start:].splitlines()[1:]
    i = 0
    while i < len(lines) and lines[i].strip():
        labels = lines[i]
        values = lines[i + 1] if i + 1 < len(lines) else ""
        for label, value in zip_longest(_columns(labels), _columns(values), fillvalue=""):
            if not label and not value:
                continue
            try:
                number = float(value)
                if not label or not math.isfinite(number):
                    raise ValueError("invalid column")
            except ValueError:
                reading.skip("averages", f"{label}: {value}" if values else labels,
                             "expected a label and finite average")
                continue
            reading.value[label] = number
        i += 2
    return reading


def run_facts(text: str) -> Reading[dict]:
    """What an mdrun log states: how far the dynamics got, whether mdrun finished, its
    performance, and — for a completed run — the means mdrun itself averaged over the run.
    Parsed from the log, never typed; the keys are the report's (GROMACS_FACTS).
    """
    facts: dict = {}
    reading = Reading(facts)
    integrator = re.search(r"^\s*integrator\s*=\s*(\S+)", text, re.MULTILINE)
    minimiser = integrator is not None and integrator.group(1).lower() in _MINIMISERS
    steps = _STEP_TIME.findall(text)
    if minimiser:
        # a minimiser's "Time" column counts steps: there is no simulated time, and the
        # averages block averages nothing dynamical. Its verdict is its own closing lines.
        done = re.search(r"converged to Fmax < \S+ in (\d+) steps", text)
        if done:
            facts["minimisation_steps"] = int(done.group(1))
            facts["minimisation_converged"] = True
        elif steps:
            facts["minimisation_steps"] = int(steps[-1][0])
            if re.search(r"reached the maximum number of steps|did not converge", text):
                facts["minimisation_converged"] = False
        for pattern, key in ((r"^Potential Energy\s*=\s*(\S+)", "final_potential_kj_mol"),
                             (r"^Maximum force\s*=\s*(\S+)", "final_max_force_kj_mol_nm")):
            found = re.search(pattern, text, re.MULTILINE)
            if found:
                facts[key] = float(found.group(1))
    elif steps:
        facts["md_steps_completed"] = int(steps[-1][0])
        facts["md_time_ps"] = float(steps[-1][1])
    atoms = re.search(r"^There are:\s+(\d+)\s+Atoms", text, re.MULTILINE)
    if atoms:
        facts["atoms"] = int(atoms.group(1))
    perf = re.findall(r"^Performance:\s+([\d.]+)", text, re.MULTILINE)
    if perf and not minimiser:
        facts["performance_ns_per_day"] = float(perf[-1])
    if not minimiser:
        average_read = parse_averages(text)
        reading.unread.extend(average_read.unread)
        averages = average_read.value
        for label, (key, _unit) in _AVERAGE_FACTS.items():
            if label in averages:
                facts[key] = averages[label]
        found = re.search(r"Statistics over (\d+) steps using (\d+) frames", text)
        if found:
            facts["averaged_over_frames"] = int(found.group(2))
    if not minimiser:
        facts.update(input_parameters(text))
        # the log holds the pressure-scaling warnings; the LINCS ones are in the run's stderr,
        # which the diagnosis of a run reads beside its log
        facts["pressure_scaling_warnings"] = warning_counts(text)["pressure_scaling_warnings"]
    facts["finished_normally"] = bool(re.search(r"^Finished mdrun on rank", text, re.MULTILINE))
    return reading


def parse_nsteps(text: str) -> int | None:
    """How many steps the run was asked for, from mdrun's own dump of the input
    parameters into the log — never from the mdp the harness thinks it used."""
    found = re.search(r"^\s*nsteps\s*=\s*(\d+)", text, re.MULTILINE)
    return int(found.group(1)) if found else None


def walltime_diagnosis(log_path: Path, text: str) -> str:
    """A walltime kill, with how far it got: the number that decides whether to continue
    from the checkpoint or to book a bigger job."""
    progress = parse_progress(log_path)
    step = progress.step if progress is not None else None
    reached = f"step {step}" if step is not None else "no completed step"
    asked = parse_nsteps(text)
    of = f" of {asked}" if asked else ""
    share = ""
    if step is not None and asked:
        share = f" ({100 * step / asked:.0f}% of the run)"
    integrator = re.search(r"^\s*integrator\s*=\s*(\S+)", text, re.MULTILINE)
    if integrator and integrator.group(1) in _MINIMISERS:
        # a minimisation writes no checkpoint: it starts again, for longer
        return (f"killed at its walltime after {reached}{of}{share} — the booking was "
                "shorter than the minimisation needed, and a minimisation writes no "
                "checkpoint: run it again with a longer walltime_min (or, on fewer than a "
                "node's cores, more ntasks)")
    return (
        f"killed at its walltime after {reached}{of}{share} — the booking was shorter "
        "than the run needed. Continue from the checkpoint: stage_run with continue_run, or "
        "book more (stage_run walltime_min)."
    )


def parse_tpr_atom_identity(text: str) -> Reading[dict | None]:
    """Actual numeric atom types in global order, expanded from a recorded gmx dump.

    Only compiled identity, integrator/counter and initial box are read; force parameters,
    names, coordinates and velocities are deliberately not interpreted here. GROMACS owns
    binary decoding; its molecule-block order is the order its MiMiC communicator sends.
    """
    result: Reading[dict | None] = Reading(None)
    try:
        def one(pattern):
            matches = re.findall(pattern, text, re.MULTILINE)
            if len(matches) != 1:
                raise ValueError(f"expected one field matching {pattern}")
            return matches[0]

        total = int(one(r"^\s*natoms\s*=\s*(\d+)\s*$"))
        count = int(one(r"^\s*#molblock\s*=\s*(\d+)\s*$"))
        blocks = re.findall(r"^\s*molblock \((\d+)\):\s*\n(.*?)(?=^\s*molblock \(|"
                            r"^\s*bIntermolecularInteractions|\Z)", text, re.M | re.S)
        if [int(i) for i, _ in blocks] != list(range(count)):
            raise ValueError("missing, repeated or out-of-order molecule blocks")
        definitions = re.findall(r"^   moltype \((\d+)\):\n(.*?)(?=^   moltype \(|"
                                 r"^\S|\Z)", text, re.M | re.S)
        moltypes = {}
        for index, body in definitions:
            index = int(index)
            if index in moltypes:
                raise ValueError("duplicate molecule type definition")
            declared = re.search(r"^\s*atom \((\d+)\):", body, re.M)
            rows = re.findall(r"^\s*atom\[\s*(\d+)\]=\{type=\s*(\d+),\s*"
                              r"typeB=\s*(\d+),\s*ptype=\s*(\w+),", body, re.M)
            moltypes[index] = (declared, rows)
        types, particles, changed = [], [], []
        for _, body in blocks:
            kinds = re.findall(r"^\s*moltype\s*=\s*(\d+)\b", body, re.M)
            copies = re.findall(r"^\s*#molecules\s*=\s*(\d+)\s*$", body, re.M)
            if len(kinds) != 1 or len(copies) != 1:
                raise ValueError("unread molecule block type or count")
            n = int(copies[0])
            if not n:
                continue  # an explicitly empty block contributes no atom identity
            declared, rows = moltypes.get(int(kinds[0]), (None, []))
            if declared is None or [int(r[0]) for r in rows] != list(range(int(declared[1]))):
                raise ValueError("missing, duplicate, unread or out-of-order molecule atoms")
            types += [int(r[1]) for r in rows] * n
            changed += [r[1] != r[2] for r in rows] * n
            particles += [r[3] for r in rows] * n
        if total <= 0 or len(types) != total:
            raise ValueError("expanded molecule blocks disagree with the atom count")
        box_rows = re.findall(r"^\s*box\[\s*(\d+)\]=\{([^}]+)\}\s*$", text, re.M)
        if [int(i) for i, _ in box_rows] != [0, 1, 2]:
            raise ValueError("missing, duplicate or out-of-order initial box rows")
        box = [[float(x) for x in row.split(",")] for _, row in box_rows]
        if any(len(row) != 3 or not all(math.isfinite(x) for x in row) for row in box):
            raise ValueError("initial box needs nine finite values")
        result.value = {"types": types, "particles": particles, "alchemical": any(changed),
                        "natoms": total, "box_nm": box,
                        "integrator": one(r"^\s*integrator\s*=\s*(\S+)\s*$"),
                        "init_step": int(one(r"^\s*init-step\s*=\s*(-?\d+)\s*$"))}
    except (ValueError, OverflowError) as exc:
        result.skip("compiled atom identity", str(exc), "TPR dump identity is incomplete")
    return result
