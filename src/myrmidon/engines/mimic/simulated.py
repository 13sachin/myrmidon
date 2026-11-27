"""MiMiC runs written for a simulated job (execution/simulated.py): a coupled CPMD/GROMACS run,
a scan of coupled single points over frames, and a force-matching fit, each leaving the files
its collectors read, marked synthetic. Nothing is computed: the numbers are invented.

What MiMiC's readers take back from a run is this writer's whole contract:

    coupled run (cpmd.x INPUT, GROMACS partner)
      <stdout>       CPMD's log: the header lines (TIME STEP FOR IONS, the ION DYNAMICS or
                     thermostat line), one step row per MD step with its SCF block and
                     subsystem temperatures, PROGRAM CPMD ENDED (diagnostics.parse_cpmd_output)
      RESTART.1, LATEST   what the next segment restarts from; RESTART.1 carries T_FINAL
      ENERGIES       a row per step; GEOMETRY, TRAJECTORY  rows per system atom
      DIPOLE         a row per step, when the input asks for DIPOLE DYNAMICS
      FMTRAJECTORY.json   reference forces, when the input asks for FORCE_MATCHING
      the partner's files   as engines/gromacs/simulated.py writes an mdrun's
    scan (its points' directories)
      prepared.json, and per point cpmd.out, FMTRAJECTORY.json, <deffnm>.trr
    fit (mimicpy fm)
      fm.log, optimization_results.txt, validation_force_residuals.csv, and the fitted .itp
      of the molecule holding the QM atoms, named after the file it was read from

A failed run leaves the recorded log its outcome names as its own: CPMD's log, or what the
fit wrote on stderr beside the log it had begun.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from myrmidon.engines.synthetic import SYNTHETIC
from myrmidon.engines.synthetic import mark as _mark


def simulate(spec, outcome) -> int | None:
    """The files of the MiMiC job ``spec`` launches, as ``outcome`` leaves them; its exit
    code. None for a job that is not a coupled run, a scan or a fit."""
    argv = [str(a) for a in spec.argv]
    if not argv:
        return None
    if "mimicpy" in Path(argv[0]).name and "fm" in argv[1:2]:
        return _fit(Path(spec.cwd), argv, spec, outcome)
    if "cpmd" not in Path(argv[0]).name:
        return None
    cwd = Path(spec.cwd)
    if spec.points:
        return _scan(cwd, spec, outcome)
    return _coupled(cwd, cwd / argv[1], spec, outcome)


def _coupled(cwd: Path, inp: Path, spec, outcome, stdout: str | None = None) -> int:
    from myrmidon.engines.gromacs.run import run_input_held
    from myrmidon.engines.gromacs.simulated import _universe
    from myrmidon.engines.gromacs.simulated import simulate as mdrun
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.simulated import Completed, Failed, TimedOut

    log = cwd / (stdout or spec.stdout)
    if isinstance(outcome, Failed) or (isinstance(outcome, Completed) and outcome.log):
        shutil.copy(outcome.log, log)
        _mark(log, outcome="failed" if isinstance(outcome, Failed) else "completed")
        if isinstance(outcome, Completed):
            _restart(cwd, None)
        return 1 if isinstance(outcome, Failed) else 0
    text = inp.read_text() if inp.is_file() else ""
    if _restarting(text) and not (cwd / "RESTART").is_file():
        log.write_text(" PROGRAM CPMD STARTED\n")
        (cwd / "LocalError-0-0-0.log").write_text(
            " process stops in file: rv30_utils.mod.F90\n in procedure: ZHRWF\n"
            " error message: FILE NOT FOUND\n")
        return 231
    steps = _steps(text)
    ran = steps if not isinstance(outcome, TimedOut) else max(1, int(steps * outcome.fraction))
    atoms = 1
    for partner in spec.coupled or []:
        argv = [str(a) for a in partner.argv]
        if "-s" in argv:
            tpr = cwd / argv[argv.index("-s") + 1]
            facts = run_input_held(tpr).value if tpr.is_file() else {}
            universe = _universe(facts, int(facts["natoms"]) if facts.get("natoms") else None)
            atoms = len(universe.atoms)
            universe.trajectory.close()
    t_final = _cpmd_log(log, text, cwd, ran, finished=not isinstance(outcome, TimedOut),
                        atoms=atoms)
    _restart(cwd, t_final)
    if isinstance(outcome, TimedOut):
        (cwd / spec.stderr).write_text(
            "slurmstepd: error: *** JOB 0 ON simulated CANCELLED AT 1970-01-01T00:00:00 "
            "DUE TO TIME LIMIT ***\n")
    for partner in spec.coupled or []:
        mdrun(JobSpec(argv=partner.argv, cwd=cwd, stdout=partner.stdout,
                      stderr=partner.stderr), Completed())
        _stamped_by_step(cwd, [str(a) for a in partner.argv])
    return 1 if isinstance(outcome, TimedOut) else 0


def _stamped_by_step(cwd: Path, argv: list[str]) -> None:
    """The partner's energy rows as the MiMiC integrator stamps them: each with its step
    number as its time (tests/fixtures/mimic_stage/coupled_excerpt/potential.xvg)."""
    from myrmidon.engines.gromacs.run import run_input_held
    from myrmidon.engines.synthetic import written

    if "-deffnm" not in argv or "-s" not in argv:
        return
    edr = cwd / f"{argv[argv.index('-deffnm') + 1]}.edr"
    held, run_input = written(edr), run_input_held(cwd / argv[argv.index("-s") + 1])
    dt = float((run_input.value or {}).get("dt", 0) or 0)
    if held is None or not dt:
        return
    kept = {k: v for k, v in held.items() if k not in SYNTHETIC}
    _mark(edr, **{**kept, "time_ps": [round(t / dt) for t in held["time_ps"]]})


def _restarting(text: str) -> bool:
    return bool(re.search(r"^\s*RESTART", text, re.M | re.I))


def _section(text: str, name: str) -> str:
    m = re.search(r"&" + name + r"\b(.*?)&END", text, re.S)
    return m.group(1) if m else ""


def _after(block: str, keyword: str) -> list[float] | None:
    lines = [ln.strip() for ln in block.splitlines()]
    for i, ln in enumerate(lines):
        if ln.upper().startswith(keyword) and i + 1 < len(lines):
            try:
                return [float(x) for x in lines[i + 1].split()]
            except ValueError:
                # No data lost: Synthetic fixture writer input probe, not a scientific engine
                # reader.
                return None
    return None


def _steps(text: str) -> int:
    maxstep = _after(_section(text, "CPMD"), "MAXSTEP")
    return max(1, int(maxstep[0])) if maxstep else 5


def _temperature(text: str, cwd: Path, steps: int):
    """(how the temperature runs step by step, the line that says what controls it), as the
    &CPMD block states it: a ramp climbs at its rate, a thermostat holds its target, annealing
    cools by its factor, and none keeps where the run started."""
    cpmd = _section(text, "CPMD")
    ramp, nose = _after(cpmd, "TEMPERATURE RAMP"), _after(cpmd, "NOSE IONS")
    berendsen, anneal = _after(cpmd, "BERENDSEN IONS"), _after(cpmd, "ANNEALING IONS")
    started = None
    restart = cwd / "RESTART"
    if _restarting(text) and restart.is_file():
        started = next((float(ln.split()[1]) for ln in restart.read_text().splitlines()
                        if ln.startswith("T_FINAL")), None)
    if ramp:
        t0, t1, rate = (ramp + [0.0, 0.0, 0.0])[:3]
        timestep = (_after(cpmd, "TIMESTEP") or [5.0])[0]

        def ramped(step):
            climbed = rate * step * timestep
            return min(t1, t0 + climbed) if t1 >= t0 else max(t1, t0 - climbed)
        return ramped, "TEMPERATURE RAMP"
    if nose:
        return (lambda step: nose[0] + 0.3 * ((step * 7919) % 11 - 5) / 5.0,
                "TEMPERATURE CONTROL (NOSE-HOOVER THERMOSTATS)")
    if berendsen:
        start = started if started is not None else berendsen[0]
        return (lambda step: berendsen[0] + (start - berendsen[0])
                * (0.5 ** (step / max(1.0, steps / 5))), "BERENDSEN-STYLE THERMOSTAT")
    if anneal:
        start = started if started is not None else 300.0
        return (lambda step: start * anneal[0] ** (2 * step), "SIMULATED ANNEALING OF IONS")
    start = started if started is not None else 0.5
    return (lambda step: start + 0.02 * ((step * 7919) % 11 - 5) / 5.0,
            "ION DYNAMICS:          THE TEMPERATURE IS NOT CONTROLLED")


def _cpmd_log(log: Path, text: str, cwd: Path, steps: int, finished: bool, atoms: int) -> float:
    """CPMD's log of ``steps`` MD steps, and the files the steps leave; the last
    temperature."""
    temperature, control = _temperature(text, cwd, steps)
    rows = [" PROGRAM CPMD STARTED (simulated)",
            " TIME STEP FOR IONS:                                 10.0000",
            " VOLUME(OMEGA IN BOHR^3):                              9727.28109", f" {control}",
            "       NFI   TEMPP           EKS      ECLASSIC         DIS    TCPU"]
    t_final = 0.0
    for nfi in range(1, steps + 1):  # a step's SCF and temperatures come before its line
        t_final = max(0.0, temperature(nfi))
        e = -17.123456 + 0.00000001 * nfi
        rows += ["        INFR         GEMAX            ETOT         DETOT     TCPU",
                 *(f"           {it}     {1e-4 / it:.3E}      {e - 8.6:.6f}    -5.587E-06"
                   "     1.22" for it in range(1, 13)),
                 "        SUBSYSTEM TEMPERATURES:",
                 f"        T(QM) =                                              {t_final:.2f}",
                 f"        T(MM) =                                              "
                 f"{t_final * 0.15:.2f}",
                 f"      {nfi:4d}  {t_final:8.1f}     {e:.5f}     {e + 0.003:.5f}   0.557E-04"
                 f"   {71.89 if nfi == 1 else 0.62:.2f}"]
    if finished:
        rows += [" PROGRAM CPMD ENDED AT:   (simulated)", " CPU TIME :    0 HOURS  0 MINUTES"
                 "  1 SECONDS"]
    log.write_text("\n".join(rows) + "\n")
    _mark(log, outcome="completed" if finished else "timed out")
    (cwd / "ENERGIES").write_text("".join(
        f"   {n}   0.00000000   {max(0.0, temperature(n)):.3f}  -17.12345678\n"
        for n in range(1, steps + 1)))
    (cwd / "GEOMETRY").write_text("  0.0  0.0  0.0  0.0  0.0  0.0\n" * atoms)
    sample = _after(_section(text, "CPMD"), "TRAJECTORY SAMPLE")
    (cwd / "TRAJECTORY").write_text("".join(
        f"   {n}  0.0  0.0  0.0  0.0  0.0  0.0\n" * atoms
        for n in range(1, steps + 1, max(1, int(sample[0])) if sample else 1)))
    for name in ("ENERGIES", "GEOMETRY", "TRAJECTORY"):
        _mark(cwd / name)
    if "DIPOLE DYNAMICS" in text:
        (cwd / "DIPOLE").write_text("".join(
            f"{n:7d}" + "".join(f"  {v:16.6E}" for v in (-1.13e-04, -3.20e-04,
                                                          -2.56e-05 + 1e-7 * (n % 5)) * 2)
            + "\n" for n in range(1, steps + 1)))
        _mark(cwd / "DIPOLE")
    if "FORCE_MATCHING" in text:
        _references(cwd / "FMTRAJECTORY.json")
    return t_final


def _restart(cwd: Path, t_final: float | None) -> None:
    (cwd / "RESTART.1").write_text("SIMULATED CPMD RESTART\n"
                                   + (f"T_FINAL {t_final:.3f}\n" if t_final is not None
                                      else "UNCONVERGED\n"))
    (cwd / "LATEST").write_text("{:<1024}\n{:>12}\n".format("./RESTART.1", 1))
    _mark(cwd / "RESTART.1")


def _references(path: Path, steps: int = 2) -> None:
    atom = {"region": 1, "id": 1, "coordinate": [0.0, 0.0, 0.0], "force": [0.001, 0.0, 0.0],
            "electric_field": [0.0, 0.0, 0.0], "electric_potential": 0.0, "charge": 4.0,
            "hirshfeld_charge": 0}
    path.write_text("".join(json.dumps({"time_step": step, "atoms": [atom]}, indent=2) + "\n"
                            for step in range(1, steps + 1)))
    _mark(path)


def _scan(cwd: Path, spec, outcome) -> int:
    """Each point prepared and run as a coupled single point: its input, and its MM half's run
    input on the scan's structure (what the job's prelude makes of each frame)."""
    from myrmidon.engines.mimic.batch import PREPARED_FILENAME, RUN_INPUT, RUN_TPR, point_name
    from myrmidon.execution.backend import JobSpec

    params = json.loads(Path(spec.prelude[-1]).read_text()) if spec.prelude else {}
    by_point = {point_name(f): f for f in params.get("frames", [])}
    frames = []
    for point in spec.points:
        work = cwd / point
        work.mkdir(parents=True, exist_ok=True)
        (work / RUN_INPUT).write_text("&CPMD\nMIMIC\nFORCE_MATCHING\nMAXSTEP\n 1\n&END\n")
        if params.get("structure"):
            _run_input_on(work / RUN_TPR, Path(params["structure"]))
        _coupled(work, work / RUN_INPUT, JobSpec(
            argv=spec.argv, cwd=work, stdout=spec.stdout, stderr=spec.stderr,
            coupled=spec.coupled), outcome)
        frames.append({"index": by_point.get(point), "prepared": True})
    (cwd / PREPARED_FILENAME).write_text(json.dumps({"frames": frames}, indent=1) + "\n")
    _mark(cwd / PREPARED_FILENAME)
    return 0 if frames else 1


def _run_input_on(tpr: Path, structure: Path) -> None:
    """A run input standing for one compiled on ``structure``, its facts beside it as a
    compile writes them, so the MM half's files hold the system's atoms."""
    import MDAnalysis as mda

    from myrmidon.engines.gromacs.run import sha256_cached, write_sidecar

    tpr.write_text("simulated run input\n")
    write_sidecar(tpr, **SYNTHETIC, run_input={
        "sha256": sha256_cached(tpr), "nsteps": "0", "dt": "0.001", "init-step": "0",
        "integrator": "md", "natoms": str(len(mda.Universe(str(structure)).atoms)),
        "structure": str(structure)})


#: what the fit leaves beside its fitted molecule
FIT_LOG = """Running Force matching in MiMiCPy (simulated)
Number of snapshots used for fitting: 10
QM total charge: 0.0
Running DRESP optimization
DRESP optimization completed.
Split 10 configurations into 8 training and 2 validation
Validation SDB: 0.412345
Validation cost: 0.098765
Output from optimization:
        status: 2
        message: `ftol` termination condition is satisfied.
        success: True
Force field parameter optimization completed.
Successfully wrote .itp files for molecules containing QM atoms: {fitted}
MiMiCPy Force matching workflow completed (simulated).
"""


def _fit(cwd: Path, argv: list[str], spec, outcome) -> int:
    from myrmidon.execution.simulated import Failed

    if isinstance(outcome, Failed):  # MiMiCPy starts its log, and says on stderr why it stopped
        (cwd / "fm.log").write_text("Running Force matching in MiMiCPy (simulated)\n")
        shutil.copy(outcome.log, cwd / spec.stderr)
        _mark(cwd / "fm.log", outcome="failed")
        return 1
    source, molecule = _molecule(Path(argv[argv.index("-top") + 1]) if "-top" in argv else None)
    fitted = ("resp_" if "-dresp" in argv else "opt_") + (source or "fitted.itp")
    (cwd / fitted).write_text("; written by a simulated fit: charges as given\n" + (molecule or (
        "[ moleculetype ]\n ACT 3\n\n[ atoms ]\n 1 c  1 ACT C1 1  0.75000 12.0\n"
        " 2 o  1 ACT O1 2 -0.60000 16.0\n 3 hc 1 ACT H1 3  0.12500  1.0\n")))
    first, second = _residual_atoms(molecule)
    (cwd / "validation_force_residuals.csv").write_text(
        "frame_index,gmx_id,name,type,resname,resid,element,is_bound,"
        "res_x,res_y,res_z,ref_x,ref_y,ref_z\n"
        f"3,{first},0,3.000000,4.000000,0.000000,2.000000,2.000000,2.000000\n"
        f"3,{second},0,0.000000,0.000000,1.000000,2.000000,2.000000,2.000000\n")
    (cwd / "optimization_results.txt").write_text(
        "1.0 0.5\n0.9 0.4\n\n# VALIDATION RESULTS\n# Validation SDB: 0.412345\n"
        "# Validation cost: 0.098765\n# Validation configurations: 2\n")
    (cwd / "fm.log").write_text(FIT_LOG.format(fitted=fitted))
    for name in (fitted, "validation_force_residuals.csv", "optimization_results.txt",
                 "fm.log"):
        _mark(cwd / name)
    return 0


#: the residual rows' atoms of a fit whose topology names no molecule file
_DEFAULT_ATOMS = ("1,C1,c,ACT,1,C", "2,O1,o,ACT,1,O")


def _residual_atoms(molecule: str | None) -> tuple[str, str]:
    """The first two atoms of the fitted molecule as residual rows name them: (number, name,
    type, residue name, residue number, element), the element left unstated since the
    topology does not state it."""
    from myrmidon.engines.gromacs.itp import itp_rows

    rows = [f for _, section, f in itp_rows(molecule or "")
            if section == "atoms" and len(f) >= 5 and f[0].isdigit()]
    if len(rows) < 2:
        return _DEFAULT_ATOMS
    first, second = (f"{f[0]},{f[4]},{f[1]},{f[3]},{f[2]}," for f in rows[:2])
    return first, second


def _molecule(top: Path | None) -> tuple[str | None, str | None]:
    """(the name, the text) of the first file the topology includes that defines a molecule:
    the file a fit of its QM atoms writes again."""
    if top is None or not top.is_file():
        return None, None
    for line in top.read_text(errors="replace").splitlines():
        m = re.match(r'\s*#include\s+"([^"/]+\.itp)"', line)
        if m and (top.parent / m.group(1)).is_file():
            text = (top.parent / m.group(1)).read_text(errors="replace")
            if "moleculetype" in text:
                return m.group(1), text
    return None, None
