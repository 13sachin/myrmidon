"""QM/MM diagnostics: the CPMD output parsed into typed convergence facts and
time-series statistics. What a failed run's log says is read by the model from its tail;
this module reads the numbers (steps, temperatures, energies, the NVE drift) and the
error message CPMD leaves in its LocalError file."""

from __future__ import annotations

import math
import re
import statistics
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from myrmidon.core.observable import Series, Window
from myrmidon.core.observation import InnerProgress, ProgressFact, RunProgress, TemperatureSample
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import ProgressLog

#: what an unthermostatted run's log says of where it settles or still climbs: the conserved
#: energy's drift and its fluctuation about the fit over the second half, and the ionic
#: temperature's over the last third, with the temperature at the run's start, middle and end
NVE_TRENDS = {
    "half_span_ps": ("span of the run's second half", "ps"),
    "half_eclassic_drift_ha_per_ps": ("conserved-energy drift over the second half",
                                      "Ha/ps"),
    "half_eclassic_fluctuation_ha": ("its fluctuation about the fit", "Ha"),
    "late_span_ps": ("span of the run's last third", "ps"),
    "late_temperature_drift_k_per_ps": ("ionic-temperature drift over the last third", "K/ps"),
    "late_temperature_fluctuation_k": ("its fluctuation about the fit", "K"),
    "temperature_first_k": ("ionic temperature at the run's start", "K"),
    "temperature_middle_k": ("ionic temperature at the run's middle", "K"),
    "temperature_last_k": ("ionic temperature at the run's end", "K"),
}
#: what a coupled run's log states of each subsystem apart: the QM and MM temperatures
#: (T(QM), T(MM)) at the run's start, middle and end, the QM temperature's drift over the
#: last third, and the conserved-energy drift per atom of the system (the rows of GEOMETRY
#: beside the log) and per QM atom (the rows of the log's ATOMS table)
REGION_TRENDS = {
    "qm_temperature_first_k": ("QM-subsystem temperature at the run's start", "K"),
    "qm_temperature_middle_k": ("QM-subsystem temperature at the run's middle", "K"),
    "qm_temperature_last_k": ("QM-subsystem temperature at the run's end", "K"),
    "qm_late_temperature_drift_k_per_ps": ("QM-subsystem temperature drift over the last "
                                           "third", "K/ps"),
    "mm_temperature_first_k": ("MM-subsystem temperature at the run's start", "K"),
    "mm_temperature_middle_k": ("MM-subsystem temperature at the run's middle", "K"),
    "mm_temperature_last_k": ("MM-subsystem temperature at the run's end", "K"),
    "system_atoms": ("atoms of the system", ""),
    "qm_atoms": ("QM atoms", ""),
    "eclassic_drift_ha_per_atom_ps": ("conserved-energy drift per atom", "Ha/ps"),
    "eclassic_drift_ha_per_qm_atom_ps": ("conserved-energy drift per QM atom", "Ha/ps"),
    "eclassic_drift_per_atom_unread": ("conserved-energy drift per atom not stated", ""),
}
#: the closing fraction of a coupled run's steps its subsystem temperatures' tail is read over
TAIL_FRACTION = 0.25
#: what a coupled run's log states of each subsystem's temperature over the closing
#: ``TAIL_FRACTION`` of its steps: T(QM)'s mean, standard deviation, statistical inefficiency,
#: the standard error of its mean counting that inefficiency, and its drift; the standard
#: deviation equipartition gives the kinetic temperature of n QM atoms at that mean,
#: T·sqrt(2/(3n−3)) (a QM region's centre of mass is not fixed, so its degrees of freedom
#: are about 3n: the two differ only for a few atoms); and T(MM)'s mean
SUBSYSTEM_TAIL = {
    "tail_fraction": ("fraction of the steps the subsystem temperatures' tail spans", ""),
    "t_qm_tail_mean": ("mean QM-subsystem temperature over the tail", "K"),
    "t_qm_tail_sd": ("its standard deviation", "K"),
    "t_qm_tail_statistical_inefficiency": ("its statistical inefficiency", ""),
    "t_qm_tail_se": ("the standard error of its mean", "K"),
    "t_qm_tail_drift": ("its drift over the tail", "K/ps"),
    "t_qm_equipartition_sd": ("the standard deviation equipartition gives T(QM) at that mean",
                              "K"),
    "t_mm_tail_mean": ("mean MM-subsystem temperature over the tail", "K"),
}
#: what a coupled run's CPMD log states, by its key, and how a report labels it
RUN_FACTS = {
    "ion_temperature_control": ("ionic temperature control", ""),
    "md_steps_completed": ("MD steps completed", ""),
    "md_time_ps": ("simulated time", "ps"),
    "temperature_steps": ("steps the ionic temperature is stated at", ""),
    "final_temperature_k": ("final ionic temperature", "K"),
    "tail_mean_temperature_k": ("mean ionic temperature over the last 10 % of steps", "K"),
    "mean_temperature_k": ("mean ionic temperature", "K"),
    "sd_temperature_k": ("its standard deviation", "K"),
    "t_qm_mean": ("mean QM-subsystem temperature", "K"),
    "t_qm_sd": ("its standard deviation", "K"),
    "t_qm_last": ("last QM-subsystem temperature", "K"),
    "t_mm_mean": ("mean MM-subsystem temperature", "K"),
    "t_mm_sd": ("its standard deviation", "K"),
    "t_mm_last": ("last MM-subsystem temperature", "K"),
    **SUBSYSTEM_TAIL,
    "eclassic_drift_ha_per_ps": ("conserved-energy drift", "Ha/ps"),
    "eclassic_fluctuation_ha": ("fluctuation about the fit", "Ha"),
    **NVE_TRENDS,
    **REGION_TRENDS,
    "total_spin_density": ("integrated spin density", "e"),
    "total_abs_spin_density": ("integrated absolute spin density", "e"),
    "finished_normally": ("finished normally", ""),
}
#: what says a coupled run of each stage kind did what it asks: an annealing's final ionic
#: temperature; an NVE run's conserved-energy drift and fluctuation, and how its temperature
#: trend over its last third and the energy's over its second half; for both, each
#: subsystem's temperature and the drift per atom (REGION_TRENDS); a thermostatted run's mean
#: ionic temperature and each subsystem's over the tail (SUBSYSTEM_TAIL); any other run's
#: mean ionic temperature
HEADLINE = {
    "molecular_dynamics annealing": ("final_temperature_k", *REGION_TRENDS),
    "molecular_dynamics NVE": ("eclassic_drift_ha_per_ps", "eclassic_fluctuation_ha",
                               *NVE_TRENDS, *REGION_TRENDS),
    "molecular_dynamics NVT": ("mean_temperature_k", *SUBSYSTEM_TAIL),
    "molecular_dynamics NPT": ("mean_temperature_k", *SUBSYSTEM_TAIL),
    "molecular_dynamics": ("mean_temperature_k",),
}
#: how far a coupled run got: the span its log covers, else its steps
PROGRESS = {"ps": ("md_time_ps",), "steps": ("md_steps_completed",)}
#: what DIPOLE DYNAMICS's file beside a coupled run's log states, with the log's cell volume
DIPOLE_FACTS = {
    "dipole_steps": ("steps of the QM dipole series", ""),
    "dipole_debye_mean": ("mean magnitude of the QM dipole", "D"),
    "dipole_debye_sd": ("its standard deviation", "D"),
    "dipole_debye_last": ("last magnitude of the QM dipole", "D"),
}


def run_completed(facts: dict) -> bool:
    """Whether the log's own evidence says the run did what it was asked: it ended
    normally and, for dynamics, reached the step count its input set (``md_steps_requested``
    from the MAXIMUM NUMBER OF STEPS echo), or, for a wavefunction optimisation, converged,
    or, for a PROPERTIES run, which has neither table, reached its property calculations.
    A log that ended without a step count to compare is not known to have completed."""
    if not facts.get("finished_normally"):
        return False
    converged = facts.get("wavefunction_converged")
    if converged is not None:
        return converged is True
    if facts.get("properties_calculated") is True:
        return True
    done = facts.get("md_steps_completed")
    requested = facts.get("md_steps_requested")
    if requested is not None:
        return done is not None and done >= requested
    return done is not None


def incomplete_run_note(facts: dict) -> str:
    """How far a run that did not complete got, by its own parsed facts."""
    if facts.get("wavefunction_converged") is False:
        return (f"the wavefunction optimisation stopped after {facts.get('scf_iterations')} "
                f"iteration(s) with GEMAX {facts.get('gemax_last')} above the criterion "
                f"{facts.get('gemax_criterion')}")
    done, asked = facts.get("md_steps_completed"), facts.get("md_steps_requested")
    if asked is not None:
        return f"{done if done is not None else 0} of {asked} MD steps"
    if not facts.get("finished_normally"):
        return "the log does not end normally"
    return "the log states no step count or convergence to judge it by"


def force_references(directory: Path) -> list[Path]:
    """The reference force files (FMTRAJECTORY*.json) a run wrote in ``directory``, without
    the sidecars written beside them."""
    return sorted(p for p in directory.glob("FMTRAJECTORY*.json")
                  if not p.name.endswith(".myrmidon.json"))


def read_local_errors(directory: Path, *, files: Iterable[Path] | None = None) -> str | None:
    """CPMD writes LocalError-<rank>.log on abort; return its error message(s)."""
    messages: list[str] = []
    for log in sorted(directory.glob("LocalError-*.log") if files is None else files):
        for line in log.read_text(errors="replace").splitlines():
            m = re.match(r"\s*error message:\s*(.+)", line)
            if m and m.group(1).strip() not in messages:
                messages.append(m.group(1).strip())
    return "; ".join(messages) if messages else None


_PLAIN = r"-?\d+\.\d*"  # a decimal without exponent
# BO-MD step line (real CPMD 4.3): NFI TEMPP EKS ECLASSIC DIS TCPU. SCF lines
# (INFR GEMAX ETOT DETOT TCPU) and wavefunction-optimisation lines have an
# exponent in their second column, which is what keeps them out of this match.
_MD_STEP_RE = re.compile(
    rf"^\s*(\d+)\s+(?:{_PLAIN}\s+)*?(-\d+\.\d+)\s+(-\d+\.\d+)(?:\s|$)", re.MULTILINE
)
_SCF_LINE_RE = re.compile(r"^\s*(\d+)\s+\d\.\d+E[-+]\d+\s+-\d+\.\d+", re.MULTILINE)

# A single point is a WAVEFUNCTION OPTIMIZATION run, not dynamics: its table is
# `NFI GEMAX CNORM ETOT DETOT TCPU`, interleaved with LINE SEARCH lines, and it has no MD
# step table at all, so the MD parser above reads nothing from it.
_WFOPT_HEADER_RE = re.compile(r"^\s*NFI\s+GEMAX\s+CNORM\s+ETOT\s+DETOT", re.MULTILINE)
_WFOPT_ROW_RE = re.compile(
    r"^\s*(\d+)\s+(\d\.\d+E[-+]\d+)\s+(\d\.\d+E[-+]\d+)\s+(-?\d+\.\d+)", re.MULTILINE
)
_WFOPT_CRITERION_RE = re.compile(
    r"CONVERGENCE CRITERIA FOR WAVEFUNCTION OPTIMIZATION:\s*([\d.]+E[-+]\d+)"
)
_WFOPT_MAXSTEP_RE = re.compile(r"MAXIMUM NUMBER OF ITERATIONS FOR SC:\s*(\d+)")
_TOTAL_ENERGY_RE = re.compile(
    r"TOTAL ENERGY\s*=\s*(-?\d+\.\d+)\s*A\.U\.", re.MULTILINE
)


def parse_wavefunction_optimisation(text: str) -> dict:
    """The facts of a single point: how many SCF iterations, how far GEMAX fell, against
    which criterion, and the total energy that came out.

    A wavefunction that stopped at its iteration cap exits 0 and writes a RESTART and a
    reference file that looks exactly like a good one; this table is what tells them apart.
    """
    if not _WFOPT_HEADER_RE.search(text):
        return {}
    rows = _WFOPT_ROW_RE.findall(text)
    if not rows:
        return {}
    facts: dict = {
        "scf_iterations": int(rows[-1][0]),
        "gemax_last": float(rows[-1][1]),
        "energy_last": float(rows[-1][3]),
    }
    criterion = _WFOPT_CRITERION_RE.search(text)
    if criterion:
        facts["gemax_criterion"] = float(criterion.group(1))
    cap = _WFOPT_MAXSTEP_RE.search(text)
    if cap:
        facts["scf_max_iterations"] = int(cap.group(1))
    totals = _TOTAL_ENERGY_RE.findall(text)
    if totals:
        facts["energy_total"] = float(totals[-1])
    if "gemax_criterion" in facts:
        facts["wavefunction_converged"] = facts["gemax_last"] <= facts["gemax_criterion"]
    return facts


#: an open-shell (LSD) run's integrated spin density, N_alpha - N_beta, and the integral of
#: its absolute value, in e, as CPMD 4.3 prints them with the energies
#: (wrener_utils.mod.F90)
_SPIN_DENSITY_RES = {
    "total_spin_density": re.compile(rf"TOTAL INTEGRATED SPIN DENSITY\s+({_PLAIN})"),
    "total_abs_spin_density": re.compile(
        rf"TOTAL INTEGRATED ABSOLUTE VALUE OF SPIN DENSITY\s+({_PLAIN})"),
}
#: the banner a PROPERTIES run prints before the properties it calculates
#: (proppt_utils.mod.F90)
_PROPERTIES_RE = re.compile(r"^\s*\*\s+PROPERTY CALCULATIONS\s+\*\s*$", re.MULTILINE)
_POPULATION_TITLE = "POPULATION ANALYSIS FROM PROJECTED WAVEFUNCTIONS"


def parse_population_analysis(text: str, *, source: str | None = None
                              ) -> Reading[dict | None]:
    """The atomic charges and spin populations of the last POPULATION ANALYSIS FROM
    PROJECTED WAVEFUNCTIONS table of a CPMD 4.3 log (&PROP PROJECT WAVEFUNCTION with
    POPULATION ANALYSIS; prowfn_utils.mod.F90, dist_prowfn_utils.mod.F90), which no
    external library reads: ``spin_polarized``, each atom of ``atoms`` with its 1-based
    ``index``, ``element``, ``mulliken_charge``, ``lowdin_charge`` and ``valence``, and the
    ``unassigned_mulliken`` and ``unassigned_lowdin`` charge of the UNASSIGNED CHARGE line
    under the table's checksum; None for a log with no such table.

    A spin-polarized (LSD) table carries the Mulliken charge and spin population under
    MULLIKEN(SPIN). CPMD accumulates that population with the electron's sign
    (``qa(iat,6)=qa(iat,6)-scr(i)`` in prowfn_utils.mod.F90), so one unpaired alpha
    electron prints as -1.000 where TOTAL INTEGRATED SPIN DENSITY prints +1.000000. Each
    atom's ``spin`` is the printed value negated, N_alpha - N_beta, with ``spin_sum`` and
    ``max_abs_spin`` over the atoms read. A row of the table that does not read as an atom
    is retained as unread evidence, as is a table under any other column header."""
    reading: Reading[dict | None] = Reading(None)
    _, title, table = text.rpartition(_POPULATION_TITLE)
    if not title:
        return reading
    lines = iter(table.splitlines()[1:])
    header = next((line for line in lines if line.strip()), "")
    columns = header.split()
    if columns[:1] != ["ATOM"] or columns[1:2] not in (["MULLIKEN"], ["MULLIKEN(SPIN)"]):
        reading.skip("population analysis", header,
                     "expected an ATOM MULLIKEN or ATOM MULLIKEN(SPIN) column header",
                     file=source)
        return reading
    polarized = columns[1] == "MULLIKEN(SPIN)"
    width = 6 if polarized else 5
    atoms: list[dict] = []
    unassigned: list[float | None] = [None, None]
    for line in lines:
        words = line.split()
        if not words or "MAYER BOND ORDERS" in line:
            break
        if words[0] == "ChkSum(POP_MUL)":
            words = next(lines, "").split()
            if words[:2] == ["UNASSIGNED", "CHARGE"]:
                try:
                    unassigned = _finite(words[2:], 2)
                except ValueError:
                    reading.skip("population analysis", " ".join(words),
                                 "expected two finite unassigned charges", file=source)
            break
        try:
            index, numbers = int(words[0]), _finite(words[2:], width - 2)
        except ValueError:
            reading.skip("population analysis", line,
                         f"expected an atom index, an element and {width - 2} finite numbers",
                         file=source)
            continue
        atom = {"index": index, "element": words[1], "mulliken_charge": numbers[0],
                "lowdin_charge": numbers[-2], "valence": numbers[-1]}
        if polarized:
            atom["spin"] = -numbers[1] or 0.0  # a printed 0.000 is no negative zero
        atoms.append(atom)
    reading.value = {"spin_polarized": polarized, "atoms": atoms,
                     "unassigned_mulliken": unassigned[0], "unassigned_lowdin": unassigned[1]}
    if polarized and atoms:
        reading.value["spin_sum"] = sum(a["spin"] for a in atoms)
        reading.value["max_abs_spin"] = max(abs(a["spin"]) for a in atoms)
    return reading


def _finite(words: list[str], count: int) -> list[float]:
    """``count`` finite numbers of as many words; ValueError for anything else."""
    numbers = [float(word) for word in words]
    if len(numbers) != count or not all(map(math.isfinite, numbers)):
        raise ValueError(f"expected {count} finite numbers")
    return numbers


def seconds_per_step(text: str) -> Reading[float | None]:
    """Median MD step TCPU, retaining unread timing rows beside readable samples."""
    reading: Reading[float | None] = Reading(None)
    times = []
    for line in text.splitlines():
        if not _MD_STEP_RE.match(line):
            continue
        try:
            value = float(line.split()[-1])
            if not math.isfinite(value) or value <= 0:
                raise ValueError("nonpositive or nonfinite duration")
            times.append(value)
        except ValueError:
            reading.skip("MD step timing", line, "expected positive finite seconds")
    if times:
        times.sort()
        reading.value = times[len(times) // 2]
    return reading


def parse_cpmd_series(text: str) -> list[dict]:
    """Per-MD-step series from a CPMD BO-MD log: nfi, temperature (TEMPP), EKS,
    ECLASSIC and the SCF iteration count of the step's INFR block. Subsystem
    temperatures are included when the build prints nonzero values.

    A step's INFR block and its SUBSYSTEM TEMPERATURES block are printed before its own
    line (real CPMD 4.3 + MiMiC logs: the SCF block, the temperatures, then the NFI line;
    TEMPP, the whole system's temperature, is the degree-of-freedom weighted mean of the
    T(QM) and T(MM) printed just above it), so both belong to the step line that follows."""
    steps: list[dict] = []
    scf = 0
    t_qm = t_mm = None
    for line in text.splitlines():
        m = _SCF_LINE_RE.match(line)
        if m:
            scf = int(m.group(1))
            continue
        m = re.match(r"\s*T\((QM|MM)\)\s*=\s*([\d.]+)", line)
        if m:
            value = float(m.group(2)) or None
            if m.group(1) == "QM":
                t_qm = value
            else:
                t_mm = value
            continue
        m = _MD_STEP_RE.match(line)
        if m and "E" not in line.split()[1].upper():
            fields = line.split()
            steps.append(
                {
                    "nfi": int(fields[0]),
                    "temp_k": float(fields[1]),
                    "eks": float(m.group(2)),
                    "eclassic": float(m.group(3)),
                    "scf_iters": scf or None,
                    "t_qm": t_qm,
                    "t_mm": t_mm,
                }
            )
            scf = 0
            t_qm = t_mm = None
    return steps



_LIVE_START = re.compile(r"\s*PROGRAM CPMD STARTED\b")
_INFR_HEADER = re.compile(r"\s*INFR\s+GEMAX\s+ETOT\s+DETOT\b")
_SUBSYSTEM_TEMPERATURE = re.compile(r"\s*T\((QM|MM)\)\s*=\s*([-\d.]+)\s*")
_LIVE_MD_ROW = re.compile(
    r"\s*(\d+)\s+([-+\d.]+)\s+([-+\d.]+)\s+([-+\d.]+)"
    r"\s+([-+\d.]+[EeDd][-+]?\d+)\s+([-+\d.]+)\s*"
)
_LIVE_SCF_ROW = re.compile(
    r"\s*(\d+)\s+([-+\d.]+[EeDd][-+]?\d+)\s+([-+\d.]+)"
    r"\s+([-+\d.eEdD]+)\s+([-+\d.]+)\s*"
)
_ODIIS_RESET = re.compile(r"\bODIIS\b.*\bRESET\w*\b|\bRESET\w*\b.*\bODIIS\b", re.I)


def read_progress_lines(log: ProgressLog, lines: list[tuple[int, str]],
                        samples: deque[TemperatureSample]) -> None:
    """Read CPMD's MD rows and unfinished BO electronic blocks from stdout.

    Energy and trajectory readers do not read CPMD's interleaved stdout diagnostics.
    """
    reading = Reading(log.value)
    for offset, line in lines:
        if _LIVE_START.match(line):
            log.begin(offset)
            samples.clear()
            log.fields["started"] = True
        if log.needs_boundary:
            continue
        value, fields = log.value, log.fields
        if reading.value is not value:
            reading = Reading(value)
        if match := _WFOPT_MAXSTEP_RE.search(line):
            fields["scf_limit"] = int(match[1])
        if match := re.search(r"MAXIMUM NUMBER OF STEPS:\s*(\d+)", line):
            fields["requested"] = int(match[1])
        if _MD_TABLE_RE.match(line) or "BORN-OPPENHEIMER MOLECULAR DYNAMICS" in line:
            fields["dynamics"] = True
        pending = log.pending
        if _INFR_HEADER.match(line):
            pending.clear()
            value.inner = InnerProgress(
                label="SCF", block=offset,
                limit=log.inputs.get("scf_limit", fields.get("scf_limit")),
            )
        elif value.inner and (match := _LIVE_SCF_ROW.fullmatch(line)):
            scf = _live_row(match, "SCF", reading)
            if scf is None:
                pending.pop("gemax", None)
                continue
            iteration = scf[0]
            if value.inner.iteration is None or iteration > value.inner.iteration:
                value.inner.iteration = iteration
                pending["gemax"] = scf[1]
                if value.step is None and log.contiguous and fields.get("dynamics"):
                    _live_md_step(log, 0)
        elif line.strip() == "SUBSYSTEM TEMPERATURES:":
            pending.pop("temperatures", None)
            _finish_live_scf(value, pending, log.inputs.get("scf_criterion"))
        elif temp := _SUBSYSTEM_TEMPERATURE.fullmatch(line):
            # These temperatures belong to the following complete NFI row.
            _subsystem_sample(temp, pending.setdefault("temperatures", {}), reading)
        elif match := _LIVE_MD_ROW.fullmatch(line):
            row = _live_row(match, "NFI", reading)
            if row is None:
                pending.clear()
                samples.clear()
                value.inner = None
                log.contiguous = False
                value.sample_gap = "unreadable MD row"
                continue
            step = row[0]
            if value.step is not None and step < value.step:
                log.reset()
                samples.clear()
                log.value.sample_gap = "step counter went backwards without a segment header"
                continue
            _live_md_step(log, step)
            _finish_live_scf(value, pending, log.inputs.get("scf_criterion"))
            if (qm_k := pending.get("temperatures", {}).get("QM")) is not None:
                samples.append(TemperatureSample(step=step, measured_k=qm_k))
            else:
                samples.clear()
                value.sample_gap = f"no readable T(QM) at MD step {step}"
            _finish_live_step(value, pending, row[1])
    for issue in reading.unread:
        reading.value.facts[f"unread_{issue.section}"] = ProgressFact(
            unavailable_reason=f"{issue.reason}: {issue.first_row}")


def live_segment(text: str, offset: int, *, prefix: str | None) -> tuple[str, int, bool]:
    """Keep the last invocation and establish whether it reaches the submitted boundary."""
    marker = re.compile(r"^[ \t]*PROGRAM CPMD STARTED\b", re.MULTILINE)
    starts = list(marker.finditer(text))
    start = starts[-1].start() if starts else 0
    submitted = (prefix is not None and len(marker.findall(prefix)) + len(starts) <= 1
                 and "PROGRAM CPMD ENDED" not in prefix)
    return text[start:], offset + len(text[:start].encode()), submitted


def live_log_history(text: str, *, offset: int, step_ps: float | None,
                     scf_limit: int | None, scf_criterion: float | None) -> dict:
    """Read complete CPMD BO-MD and INFR records in one invocation of stdout."""
    series: dict = {}
    temperatures: dict = {}
    reading = Reading({})
    warnings = reading.value
    active = finished = None
    step = None
    pos = offset
    for raw in text.splitlines(keepends=True):
        line, at = raw.rstrip("\r\n"), pos
        pos += len(raw.encode())
        if scf_limit is None and (limit := _WFOPT_MAXSTEP_RE.search(line)):
            scf_limit = int(limit[1])
        if scf_criterion is None and (criterion := _WFOPT_CRITERION_RE.search(line)):
            try:
                value, = _finite([criterion[1]], 1)
                if value <= 0:
                    raise ValueError
            except ValueError:
                reading.skip("SCF criterion", line[:120], "expected a positive finite criterion")
            else:
                scf_criterion = value
        if _INFR_HEADER.match(line):
            temperatures.clear()
            active = {"label": "SCF", "block": at, "iteration": None, "limit": scf_limit,
                      "residual_definition": "GEMAX", "residual_unit": "a.u.",
                      "iterations": [], "markers": []}
        elif active is not None and (match := _LIVE_SCF_ROW.fullmatch(line)):
            scf = _live_row(match, "SCF", reading)
            if scf is None:
                active["iteration"] = None
                continue
            iteration, residual, energy, change, cpu_seconds = scf
            active["iteration"] = iteration
            active["iterations"].append({"iteration": iteration, "residual": residual,
                                         "electronic_energy_ha": energy,
                                         "energy_change_ha": change, "cpu_seconds": cpu_seconds})
        elif active is not None and _ODIIS_RESET.search(line):
            active["markers"].append({"kind": "odiis_reset", "text": line.strip(),
                                      "after_samples": len(active["iterations"])})
            warnings["odiis_resets"] = warnings.get("odiis_resets", 0) + 1
        elif line.strip() == "SUBSYSTEM TEMPERATURES:" and active is not None:
            finished, active = _finished_history(active, scf_criterion), None
        elif temp := _SUBSYSTEM_TEMPERATURE.fullmatch(line):
            _subsystem_sample(temp, temperatures, reading)
        elif match := _LIVE_MD_ROW.fullmatch(line):
            row = _live_row(match, "NFI", reading)
            if row is None:
                temperatures.clear()
                active = None
                if finished and finished["step"] is None:
                    finished = None
                continue
            current, ionic_k, eks, eclassic, _, _ = row
            if step is not None and current <= step:
                return {"series": {}, "inner": None, "last_inner": None, "last_step": None,
                        "last_time_ps": None, "warnings": {"counter_reset": 1},
                        "unread": [asdict(issue) for issue in reading.unread]}
            step = current
            if active is not None:
                finished, active = _finished_history(active, scf_criterion), None
            if finished is not None and finished["step"] is None:
                finished["step"] = step
            fields = {"temp_k": ionic_k, "eks": eks, "eclassic": eclassic,
                      "t_qm": temperatures.get("QM"), "t_mm": temperatures.get("MM")}
            for name, (column, unit) in LOG_SERIES.items():
                if (value := fields[column]) is not None:
                    sample = series.setdefault(name, {"unit": unit, "steps": [], "times_ps": [],
                                                      "values": []})
                    sample["steps"].append(step)
                    sample["times_ps"].append(step * step_ps if step_ps is not None else None)
                    sample["values"].append(value)
            temperatures.clear()
    return {"series": series, "inner": active, "last_inner": finished, "last_step": step,
            "last_time_ps": step * step_ps if step is not None and step_ps is not None else None,
            "warnings": warnings, "unread": [asdict(issue) for issue in reading.unread]}


def _finished_history(block: dict, criterion: float | None) -> dict:
    samples = block["iterations"]
    converged = None
    if block["iteration"] is not None and criterion is not None:
        converged = samples[-1]["residual"] <= criterion
    block.update(step=None, converged=converged)
    return block


def _subsystem_sample(match: re.Match, temperatures: dict, reading: Reading) -> None:
    try:
        kelvin, = _finite([match[2]], 1)
    except ValueError:
        temperatures.pop(match[1], None)
        reading.skip(f"T({match[1]})", match[0][:120], "expected a finite temperature")
    else:
        temperatures[match[1]] = kelvin


def _live_row(match: re.Match, section: str, reading: Reading) -> tuple | None:
    try:
        cells = [part.upper().replace("D", "E") for part in match.groups()[1:]]
        return int(match[1]), *_finite(cells, match.re.groups - 1)
    except ValueError:
        reading.skip(section, match[0][:120], "expected a counter and finite numeric columns")
        return None


def _live_md_step(log: ProgressLog, step: int) -> None:
    value, fields = log.value, log.fields
    value.step = step
    value.work_unit = "MD steps"
    value.availability, value.unavailable_reason = "measured", None
    if fields.get("started") or step == 0:
        value.initial_step = 0  # CPMD numbers each dynamics invocation from zero.
    value.steps_requested = log.inputs.get("requested", fields.get("requested"))
    if value.initial_step is not None:
        value.steps_completed = step - value.initial_step
        if value.steps_requested is not None:
            value.steps_remaining = max(0, value.steps_requested - value.steps_completed)


def _finish_live_scf(value: RunProgress, fields: dict, criterion: float | None) -> None:
    if value.inner is None:
        return
    value.last_inner, value.inner = value.inner, None
    fields["scf_awaiting_step"] = True
    gemax = fields.pop("gemax", None)
    value.facts["last_SCF_GEMAX"] = ProgressFact(
        value=gemax, unit="a.u.",
        unavailable_reason="no complete electronic residual" if gemax is None else None,
    )
    value.facts["last_SCF_converged"] = ProgressFact(
        value=gemax <= criterion if gemax is not None and criterion is not None else None,
        unavailable_reason=(
            "no explicit electronic convergence criterion or complete residual"
            if gemax is None or criterion is None else None),
    )


def _finish_live_step(value: RunProgress, fields: dict, ionic_k: float) -> None:
    facts, step = value.facts, value.step
    facts["ionic_temperature"] = ProgressFact(value=ionic_k, unit="K", step=step)
    temperatures = fields.pop("temperatures", {})
    for label, kelvin in temperatures.items():
        facts[f"T({label})"] = ProgressFact(value=kelvin, unit="K", step=step)
    if fields.pop("scf_awaiting_step", False) and value.last_inner is not None:
        value.last_inner.step = step
        for key in ("last_SCF_GEMAX", "last_SCF_converged"):
            facts[key].step = step


def restart_steps(text: str) -> list[int]:
    """The steps after which a BO-MD log says it wrote its restart, in order: the step line
    each ``RESTART INFORMATION WRITTEN`` line follows."""
    out: list[int] = []
    last = None
    for line in text.splitlines():
        m = _MD_STEP_RE.match(line)
        if m and "E" not in line.split()[1].upper():
            last = int(line.split()[0])
        elif "RESTART INFORMATION WRITTEN" in line and last is not None:
            out.append(last)
    return out


_TIMESTEP_IONS_RE = re.compile(r"TIME STEP FOR IONS:[ \t]*(\S+)")
_MD_TABLE_RE = re.compile(r"^\s*NFI\s+TEMPP\s+EKS\s+ECLASSIC", re.MULTILINE)
#: what the header of a CPMD 4.3 log says about the ionic temperature (as the annealing,
#: NVE, heating and production stages of a solvated solute print it).
#: NVE is said outright; annealing is a line of its own beside "NOT CONTROLLED".
_ION_NOT_CONTROLLED = re.compile(r"ION DYNAMICS:\s+THE TEMPERATURE IS NOT CONTROLLED")
_ION_DYNAMICS_LINE = re.compile(r"^\s*(ION DYNAMICS.*?)\s*$", re.MULTILINE)
_ION_CONTROL = (
    (re.compile(r"SIMULATED ANNEALING OF IONS"), "simulated annealing"),
    (re.compile(r"BERENDSEN-STYLE THERMOSTAT"), "Berendsen-style thermostat"),
    (re.compile(r"TEMPERATURE CONTROL \(NOSE-HOOVER"), "Nose-Hoover thermostats"),
    (re.compile(r"TEMPERATURE RAMP"), "temperature ramp"),
)
#: atomic unit of time in ps (CODATA 2018)
_AU_TIME_PS = 2.4188843265857e-5


def _step_ps(text: str) -> Reading[float | None]:
    """The ions' time step in ps, retaining any unread clock record."""
    reading: Reading[float | None] = Reading(None)
    dt = _TIMESTEP_IONS_RE.search(text)
    if dt is None:
        return reading
    try:
        value, = _finite([dt[1].upper().replace("D", "E")], 1)
        if value <= 0:
            raise ValueError
    except ValueError:
        reading.skip("time step", dt[0][:120], "expected a positive finite ionic timestep")
    else:
        reading.value = value * _AU_TIME_PS
    return reading


def _times(steps: list[int], dt_ps: float) -> tuple[list[float], list[int], list[int]]:
    """(the time of each step kept, the index among them where each segment begins, the
    index in ``steps`` of each step kept) of steps numbered as one log or several joined
    count them. A step numbered no higher than the one before begins a segment: one counted
    again from the start runs on from the last one's time; one whose count carries on the
    current count (a restart that kept the step counter) is on that clock, and each earlier
    step at or after its time, which it runs again, gives way to the later segment's. CPMD
    counts a run whose counter it resets from step 1, so a segment beginning above step 1
    carries on a count."""
    times: list[float] = []
    starts: list[int] = []
    kept: list[int] = []
    origin, first = 0.0, 0
    for i, nfi in enumerate(steps):
        if not i or nfi <= steps[i - 1]:
            if i and nfi - 1 > first:  # the count carries on: the same clock
                at = origin + (nfi - first) * dt_ps
                while times and times[-1] > at - dt_ps / 2:
                    times.pop()
                    kept.pop()
                starts = [s for s in starts if s < len(times)]
            elif i:
                origin, first = times[-1], nfi - 1
            starts.append(len(times))
        times.append(origin + (nfi - first) * dt_ps)
        kept.append(i)
    return times, starts, kept


#: each per-step series a BO-MD log states: its column (parse_cpmd_series) and its unit
LOG_SERIES = {"temperature": ("temp_k", "K"), "potential_energy": ("eks", "Ha"),
              "conserved_energy": ("eclassic", "Ha"), "qm_temperature": ("t_qm", "K"),
              "mm_temperature": ("t_mm", "K")}


def log_series(text: str) -> dict[str, Series]:
    """The per-step table of a BO-MD log as series: ``temperature`` (TEMPP, K),
    ``potential_energy`` (EKS, the Kohn-Sham energy, Ha), ``conserved_energy`` (ECLASSIC,
    Ha), and the subsystem temperatures ``qm_temperature`` and ``mm_temperature`` (T(QM),
    T(MM), K) where the build prints them for every step; each over the ions' time (ps) from
    the header's time step, with the start of each segment of logs joined, a step a later
    segment runs again stated once, as the later one states it (``_times``); none without a
    time step."""
    dt_ps = _step_ps(text).value
    steps = parse_cpmd_series(text)
    if dt_ps is None or not steps:
        return {}
    times, starts, kept = _times([s["nfi"] for s in steps], dt_ps)
    steps = [steps[i] for i in kept]
    return {name: Series(time_ps=times, values=[s[column] for s in steps], segments=starts)
            for name, (column, _unit) in LOG_SERIES.items()
            if all(s.get(column) is not None for s in steps)}


def _trend(series: Series, window: Window | None = None) -> tuple[float, float] | None:
    """(the drift per ps, ``summarize_series``'s least-squares slope, and the standard
    deviation about that line, not below the resolution the series' own magnitude allows: a
    constant series' fit leaves a drift and a spread of rounding size, which are no trend)
    of a series over the window; None where it gives no slope."""
    import numpy as np

    from myrmidon.analysis.series import summarize_series, windowed

    stated, _ = summarize_series(series, ("drift", "mean"), "ps", window)
    if "drift" not in stated:
        return None
    t, y, _ = windowed(series, window)
    line = stated["mean"] + stated["drift"] * (t - t.mean())
    resolution = 8 * float(np.finfo(float).eps * np.max(np.abs(y)))
    return stated["drift"], max(float(np.std(y - line)), resolution)


def nve_drift(text: str) -> dict:
    """The energy-conservation facts of a BO-MD log: what controls the ionic temperature,
    read from the header before the MD table (an NVE log names Nose only in its end-of-run
    summary), how long the dynamics ran, and, only when the header says the ionic
    temperature is not controlled, the drift of ECLASSIC with its fluctuation about that
    line, over the run and over its second half, and that of the ionic temperature over its last
    third (``NVE_TRENDS``): whether either still climbs once the run has settled."""
    table = _MD_TABLE_RE.search(text)
    if not table:
        return {}
    header = text[: table.start()]
    control = next((label for pat, label in _ION_CONTROL if pat.search(header)), None)
    if control is None and not _ION_NOT_CONTROLLED.search(header):
        line = _ION_DYNAMICS_LINE.search(header)
        control = f"unrecognised: {line.group(1)}" if line else "not stated in the header"
    facts: dict = {"ion_temperature_control": control}
    series = log_series(text)
    energy = series.get("conserved_energy")
    if energy is None or len(energy.values) < 3:
        return facts
    span = energy.time_ps[-1] - energy.time_ps[0]
    facts["md_time_ps"] = span
    whole = _trend(energy)
    if control is None and whole is not None:
        facts["eclassic_drift_ha_per_ps"], facts["eclassic_fluctuation_ha"] = whole
        half, third = Window(last_ps=span / 2), Window(last_ps=span / 3)
        temperature = series.get("temperature")
        energy_trend = _trend(energy, half)
        temperature_trend = _trend(temperature, third) if temperature else None
        if energy_trend is not None:
            facts["half_span_ps"] = span / 2
            facts["half_eclassic_drift_ha_per_ps"], facts["half_eclassic_fluctuation_ha"] = (
                energy_trend)
        if temperature_trend is not None:
            values = temperature.values
            facts["late_span_ps"] = span / 3
            facts["late_temperature_drift_k_per_ps"], facts["late_temperature_fluctuation_k"] = (
                temperature_trend)
            facts["temperature_first_k"] = values[0]
            facts["temperature_middle_k"] = values[len(values) // 2]
            facts["temperature_last_k"] = values[-1]
    return facts


_ATOMS_TABLE_RE = re.compile(r"^\s*\*+ ATOMS \*+\s*$(.*?)^\s*\*+\s*$",
                             re.MULTILINE | re.DOTALL)
_ATOM_ROW_RE = re.compile(r"^\s*\d+\s+[A-Z][a-z]?\s+-?\d", re.MULTILINE)


def system_atoms(log: Path) -> int | None:
    """The atoms of the system a coupled run simulated: the rows of the GEOMETRY file CPMD
    writes beside its log, one per atom of the whole system the run holds; None without it."""
    geometry = log.parent / "GEOMETRY"
    if not geometry.is_file():
        return None
    with geometry.open("rb") as fh:
        return sum(1 for line in fh if line.strip()) or None


def region_trends(text: str, atoms: int | None = None, drift: float | None = None) -> dict:
    """``REGION_TRENDS`` of a BO-MD log: each subsystem temperature series' first, middle
    and last value, the QM one's drift over the last third (``_trend``), the QM atoms its
    ATOMS table lists, and the conserved energy's drift ``drift`` (``nve_drift``, Ha/ps)
    divided by the QM atoms and by ``atoms``, the system's (``system_atoms``)."""
    facts: dict = {}
    table = _ATOMS_TABLE_RE.search(text)
    qm_atoms = len(_ATOM_ROW_RE.findall(table.group(1))) if table else 0
    if qm_atoms:
        facts["qm_atoms"] = qm_atoms
    if atoms:
        facts["system_atoms"] = atoms
    series = log_series(text)
    for prefix, name in (("qm", "qm_temperature"), ("mm", "mm_temperature")):
        held = series.get(name)
        if held is None:
            continue
        values = held.values
        facts[f"{prefix}_temperature_first_k"] = values[0]
        facts[f"{prefix}_temperature_middle_k"] = values[len(values) // 2]
        facts[f"{prefix}_temperature_last_k"] = values[-1]
        span = held.time_ps[-1] - held.time_ps[0]
        late = _trend(held, Window(last_ps=span / 3)) if prefix == "qm" and span > 0 else None
        if late is not None:
            facts["qm_late_temperature_drift_k_per_ps"] = late[0]
    if drift is not None and atoms:
        facts["eclassic_drift_ha_per_atom_ps"] = drift / atoms
    if drift is not None and qm_atoms:
        facts["eclassic_drift_ha_per_qm_atom_ps"] = drift / qm_atoms
    return facts


_OMEGA_RE = re.compile(r"VOLUME\(OMEGA IN BOHR\^3\):[^\S\n]*([^\n]*)")
#: one atomic unit of dipole moment (e bohr) in debye
_AU_DEBYE = 2.541746


def _dipole_moments(text: str, dipole: str, source: str | None,
                    log_source: str | None) -> Reading[tuple[list[int], list[float]] | None]:
    """(each row's step, the moment's magnitude in debye) of the DIPOLE file DIPOLE
    DYNAMICS writes beside the log. Each row is the step, the electronic and the total
    dipole per cell volume (a.u.); the total, measured about the centre of ionic charge,
    times the volume the log states is the moment. CPMD takes each Berry phase in
    (-pi/2, pi/2), so a component of the moment wraps at half its cell vector: a QM region
    polar enough to reach it shows as a jump in the series. A row that does not read as
    seven finite numbers is retained as unread evidence; None with no volume or no row."""
    reading: Reading[tuple[list[int], list[float]] | None] = Reading(None)
    omega = _OMEGA_RE.search(text)
    rows = []
    for ln in dipole.splitlines():
        if not ln.strip():
            continue
        try:
            row = [float(x) for x in ln.split()]
            if len(row) != 7 or not all(map(math.isfinite, row)):
                raise ValueError("expected seven finite numbers")
        except ValueError:
            reading.skip("dipole rows", ln, "expected seven finite numbers", file=source)
            continue
        rows.append(row)
    if not omega:
        if rows:
            reading.skip("cell volume", "", "volume absent from log", file=log_source)
        return reading
    try:
        volume = float(omega.group(1))
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError("invalid volume")
    except ValueError:
        reading.skip("cell volume", omega.group(0), "expected positive finite volume",
                     file=log_source)
        return reading
    if not rows:
        return reading
    import numpy as np

    debye = np.linalg.norm(np.array([r[4:7] for r in rows]) * volume, axis=1) * _AU_DEBYE
    reading.value = ([int(r[0]) for r in rows], [float(v) for v in debye])
    return reading


def dipole_series(text: str, dipole: str, *, source: str | None = None,
                  log_source: str | None = None) -> Reading[Series | None]:
    """The QM region's dipole moment (``_dipole_moments``) as a series of its magnitude in
    debye over the ions' time, with the start of each segment of files joined; None, said,
    when the log states no time step."""
    moments = _dipole_moments(text, dipole, source, log_source)
    reading: Reading[Series | None] = Reading(None, moments.unread)
    clock = _step_ps(text)
    reading.unread.extend(clock.unread)
    dt_ps = clock.value
    if moments.value is None or clock.unread:
        return reading
    if dt_ps is None:
        reading.skip("time step", "", "the log states no time step for ions", file=log_source)
        return reading
    steps, debye = moments.value
    times, starts, kept = _times(steps, dt_ps)
    reading.value = Series(time_ps=times, values=[debye[i] for i in kept], segments=starts)
    return reading


def dipole_facts(text: str, dipole: str, *, source: str | None = None,
                 log_source: str | None = None) -> Reading[dict]:
    """The QM region's dipole moment as facts of the run: its magnitude in debye per step
    (``_dipole_moments``) as mean, standard deviation and last (``summarize_series``)."""
    from myrmidon.analysis.series import summarize_series

    moments = _dipole_moments(text, dipole, source, log_source)
    reading = Reading({}, moments.unread)
    if moments.value is None:
        return reading
    _, debye = moments.value
    # mean, spread and last need the order of the rows, not their times
    stated, _ = summarize_series(
        Series(time_ps=[float(i) for i in range(len(debye))], values=debye),
        ("mean", "sd", "final"))
    reading.value = {"dipole_steps": len(debye), "dipole_debye_mean": stated["mean"],
                     "dipole_debye_sd": stated.get("sd", 0.0),
                     "dipole_debye_last": stated["final"]}
    return reading


def dipole_values(log: Path) -> tuple[Reading[list[tuple[str, object, str]]], Path | None]:
    """The dipole report values and unread evidence, with their source beside the log.
    An absent DIPOLE file yields an empty reading and no source."""
    dipole = log.parent / "DIPOLE"
    if not dipole.is_file():
        return Reading([]), None
    reading = dipole_facts(log.read_text(errors="replace"), dipole.read_text(errors="replace"),
                           source=str(dipole), log_source=str(log))
    facts = reading.value
    return Reading([(label, facts[key], unit) for key, (label, unit) in DIPOLE_FACTS.items()
                    if key in facts], reading.unread), dipole


def _subsystem_temperatures(prefix: str, values: list[float]) -> dict:
    """``<prefix>_mean``, ``_sd`` (from two values) and ``_last`` of a subsystem's printed
    temperatures; none without."""
    if not values:
        return {}
    facts = {f"{prefix}_mean": statistics.fmean(values), f"{prefix}_last": values[-1]}
    if len(values) >= 2:
        facts[f"{prefix}_sd"] = statistics.stdev(values)
    return facts


def subsystem_tail(series: dict[str, Series], qm_atoms: int | None = None) -> dict:
    """``SUBSYSTEM_TAIL`` of a coupled run's subsystem temperature series (``log_series``),
    each over the closing ``TAIL_FRACTION`` of its values (``closing_window``), by the shared
    series reducer; the statistical inefficiency is the values the tail window holds over its
    effective samples, and the equipartition standard deviation is stated for two or more QM
    atoms."""
    from myrmidon.analysis.series import closing_window, summarize_series, windowed

    facts: dict = {}
    for prefix, name in (("t_qm", "qm_temperature"), ("t_mm", "mm_temperature")):
        held = series.get(name)
        if held is None or not held.values:
            continue
        tail = closing_window(held, TAIL_FRACTION)
        if prefix == "t_mm":
            facts["t_mm_tail_mean"] = summarize_series(held, ("mean",), "ps", tail)[0]["mean"]
            continue
        stated, _ = summarize_series(held, ("mean", "sd", "standard_error",
                                            "effective_samples", "drift"), "ps", tail)
        facts["t_qm_tail_mean"] = stated["mean"]
        for key, stat in (("t_qm_tail_sd", "sd"), ("t_qm_tail_se", "standard_error"),
                          ("t_qm_tail_drift", "drift")):
            if stat in stated:
                facts[key] = stated[stat]
        if "effective_samples" in stated:
            held_values = len(windowed(held, tail)[1])
            facts["t_qm_tail_statistical_inefficiency"] = (held_values
                                                           / stated["effective_samples"])
        if qm_atoms and qm_atoms > 1:
            facts["t_qm_equipartition_sd"] = stated["mean"] * math.sqrt(2 / (3 * qm_atoms - 3))
    if facts:
        facts["tail_fraction"] = TAIL_FRACTION
    return facts


def parse_cpmd_output(text: str) -> dict:
    facts: dict = {}
    steps = [
        m for m in _MD_STEP_RE.finditer(text)
        if "E" not in m.group(0).split()[1].upper()  # 2nd column is TEMPP/EKINC, never GEMAX
    ]
    if steps:
        facts["md_steps_completed"] = int(steps[-1].group(1))
        facts["energy_first"] = float(steps[0].group(2))  # EKS
        facts["energy_last"] = float(steps[-1].group(2))
        facts["eclassic_last"] = float(steps[-1].group(3))
    # SCF iterations of the last step: the last INFR block
    blocks = re.split(r"^\s*INFR\s+GEMAX.*$", text, flags=re.MULTILINE)
    if len(blocks) > 1:
        last_iters = [int(m.group(1)) for m in _SCF_LINE_RE.finditer(blocks[-1])]
        if last_iters:
            facts["scf_last_iterations"] = max(last_iters)
    if "scf_last_iterations" not in facts:
        legacy = re.findall(r"^\s*ITERATIONS:\s*(\d+)", text, re.MULTILINE)
        if legacy:
            facts["scf_last_iterations"] = int(legacy[-1])
    t_qm = re.findall(r"T\(QM\)\s*=\s*([-\d.]+)", text)
    t_mm = re.findall(r"T\(MM\)\s*=\s*([-\d.]+)", text)
    # statistics over the steps that state them: a log printing them once, before the first
    # step, holds no series
    per_step = parse_cpmd_series(text)
    for prefix in ("t_qm", "t_mm"):
        facts.update(_subsystem_temperatures(
            prefix, [s[prefix] for s in per_step if s.get(prefix) is not None]))
    if t_qm:
        facts["t_qm_last"] = float(t_qm[-1])
    if t_mm:
        facts["t_mm_last"] = float(t_mm[-1])
    facts.update(parse_wavefunction_optimisation(text))
    facts.update(nve_drift(text))
    for key, pattern in _SPIN_DENSITY_RES.items():
        stated = pattern.findall(text)
        if stated:
            facts[key] = float(stated[-1])
    if _PROPERTIES_RE.search(text):
        facts["properties_calculated"] = True
    facts["finished_normally"] = bool(
        re.search(r"PROGRAM CPMD ENDED|JOB DONE|CPU TIME", text)
    )
    requested = re.search(r"MAXIMUM NUMBER OF STEPS:\s*(\d+)", text)
    if requested:
        facts["md_steps_requested"] = int(requested.group(1))
    return facts


#: phrases only CPMD's stdout prints near its top — the banner, and the input echo every run
#: writes before it can fail (a start-up crash has no banner-free run, but a log trimmed to
#: its tail-end echo still has the echo)
_CPMD_MARKS = (b"PROGRAM CPMD STARTED", b"The CPMD consortium",
               b"PATH TO THE RESTART FILES", b"MAXIMUM NUMBER OF ITERATIONS FOR SC")


def is_cpmd_text(text: str) -> bool:
    """Whether this log text is CPMD's stdout, finished or not, from its first 16 kB."""
    head = text[:16384]
    return any(mark.decode() in head for mark in _CPMD_MARKS)


def cpmd_facts(text: str, atoms: int | None = None) -> dict:
    """What a coupled run's CPMD log states, by RUN_FACTS key: how the ionic temperature
    was controlled, how far the dynamics got, the temperature it ran at, each subsystem's
    temperature (``region_trends``, the drift per atom over ``atoms``, the system's; and over
    the tail, ``subsystem_tail``), an
    open-shell run's integrated spin density, and — only for a run whose header says the
    ions were not thermostatted — the drift of the conserved energy."""
    parsed = parse_cpmd_output(text)
    series = parse_cpmd_series(text)
    facts: dict = {}
    if series:
        facts["ion_temperature_control"] = (parsed.get("ion_temperature_control")
                                            or "none (energy conserved)")
    for key in ("md_steps_completed", "md_time_ps", "eclassic_drift_ha_per_ps",
                "eclassic_fluctuation_ha", *NVE_TRENDS, "total_spin_density",
                "total_abs_spin_density",
                *(f"{sub}_{stat}" for sub in ("t_qm", "t_mm")
                                             for stat in ("mean", "sd", "last"))):
        if parsed.get(key) is not None:
            facts[key] = parsed[key]
    from myrmidon.analysis.series import summarize_series

    logged = log_series(text)
    temperature = logged.get("temperature")
    if temperature is not None:
        n = len(temperature.values)
        facts["temperature_steps"] = n
        stated, _ = summarize_series(temperature, ("mean", "sd", "final"))
        facts["final_temperature_k"] = stated["final"]
        # the last tenth of the steps, at least one
        tail = Series(time_ps=temperature.time_ps[-max(1, -(-n // 10)):],
                      values=temperature.values[-max(1, -(-n // 10)):])
        facts["tail_mean_temperature_k"] = summarize_series(tail, ("mean",))[0]["mean"]
        if n > 1:
            facts["mean_temperature_k"] = stated["mean"]
            facts["sd_temperature_k"] = stated["sd"]
    facts.update(region_trends(text, atoms, parsed.get("eclassic_drift_ha_per_ps")))
    facts.update(subsystem_tail(logged, facts.get("qm_atoms")))
    facts["finished_normally"] = bool(parsed.get("finished_normally"))
    return facts


def log_facts(log: Path, text: str | None = None) -> dict:
    """``cpmd_facts`` of a log (``text``, read from ``log`` where not given) with the
    system's atoms the GEOMETRY beside it states; where the log states a conserved-energy
    drift and no GEOMETRY states the atoms, why its drift per atom is not stated. The log's
    own count of the atoms each process group holds is no total (one group's share of
    each subsystem, CPMD's mimic_ifc_sort_fragments), so it is not read."""
    facts = cpmd_facts(log.read_text(errors="replace") if text is None else text,
                       system_atoms(log))
    if "eclassic_drift_ha_per_ps" in facts and "system_atoms" not in facts:
        facts["eclassic_drift_per_atom_unread"] = ("no GEOMETRY beside the log states the "
                                                   "system's atom count")
    return facts


def is_cpmd_output(path: Path) -> bool:
    """Whether this file is CPMD's stdout, finished or not, from its first 16 kB."""
    stat = path.stat()
    if stat.st_size == 0 or stat.st_mode & 0o111:  # an output is never a program
        return False
    with path.open("rb") as fh:
        head = fh.read(16384)
    return any(mark in head for mark in _CPMD_MARKS)
