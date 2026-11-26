"""A GROMACS run written for a simulated job (execution/simulated.py): the files a run with
the stated outcome leaves, sized from what the run input's compile stated of it, each marked
synthetic in its sidecar. Nothing integrates: the numbers are invented, and say so.

What GROMACS's readers take back from a run is this writer's whole contract:

    <name>.log     collect_run, run_facts, parse_progress, parse_nsteps, walltime_diagnosis:
                   the parameter dump (integrator, nsteps), "There are: N Atoms", the step
                   blocks, the averages and "Finished mdrun" of a run that ended; no
                   Performance line, so no pace is recorded from a run that took no time
    <name>.stderr  the scheduler's TIME LIMIT line of a run stopped at its walltime
    <name>.gro     the run input's atoms where the run left them, with velocities
    <name>.xtc, <name>.trr   frames at the output intervals, real XDR (MDAnalysis)
    <name>.edr     a placeholder; its sidecar holds each term's series
                   (common.extract_energy_series reads it)
    <name>.cpt     a placeholder; its sidecar holds the step and the output names
                   (run.checkpoint_output_names reads it)
    a rerun        the -o forces trajectory over the frames given, a force array (zeros) on
                   every frame (fm.force_comparison reads it), -e and -g

A failed run leaves the recorded log its outcome names, and nothing else; a minimisation
that completes on a recorded log leaves that log as its own beside the files it writes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from myrmidon.engines.gromacs.run import EM_INTEGRATORS, run_input_held
from myrmidon.engines.synthetic import mark as _mark
from myrmidon.engines.synthetic import written

#: the terms a simulated energy file holds, and a value each starts from
TERMS = {"Potential": -4200.0, "Kinetic-En.": 2400.0, "Total-Energy": -1800.0,
         "Temperature": 300.0, "Pressure": 1.0, "Density": 997.0, "Volume": 27.0,
         "Box-X": 3.0, "Conserved-En.": -1800.0}
#: at most this many frames are written to a trajectory: a simulated run needs no thousands
MAX_FRAMES = 200


def _after(argv: list[str], flag: str, default: str | None = None) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else default


def _universe(facts: dict, n_atoms: int | None):
    """The atoms the run input was compiled from, or as many at the origin."""
    import MDAnalysis as mda
    import numpy as np

    structure = facts.get("structure")
    if structure and Path(structure).is_file():
        return mda.Universe(structure)
    u = mda.Universe.empty(n_atoms or 1, trajectory=True)
    u.atoms.positions = np.zeros((n_atoms or 1, 3))
    u.dimensions = [30.0, 30.0, 30.0, 90.0, 90.0, 90.0]
    return u


def _frame_steps(nsteps: int, every: int) -> list[int]:
    if every <= 0:
        return [0, nsteps] if nsteps > 0 else [0]
    written = nsteps // every
    stride = max(1, -(-written // (MAX_FRAMES - 1)))
    return list(range(0, written * every + 1, every * stride))


def _trajectory(path: Path, u, steps: list[int], dt: float, forces: bool = False) -> None:
    """Frames at ``steps``, the atoms drifting by a thousandth of a nanometre a frame; with
    ``forces``, every frame carries a force array of zeros (a .trr only)."""
    import MDAnalysis as mda
    import numpy as np

    start = u.atoms.positions.copy()
    ts = u.trajectory.ts
    if forces:
        ts.has_forces = True
    with mda.Writer(str(path), n_atoms=len(u.atoms)) as w:
        for frame, step in enumerate(steps):
            u.atoms.positions = start + [0.01 * frame, 0.0, 0.0]
            if forces:
                ts.forces = np.zeros((len(u.atoms), 3))
            ts.time = step * dt
            ts.data["step"] = step
            w.write(u.atoms)
    u.atoms.positions = start
    _mark(path, frames=len(steps), **({"forces": "zeros"} if forces else {}))


def _final_gro(path: Path, u, step: int) -> None:
    """The atoms where the run left them, a hundredth of a nanometre on, with velocities."""
    rows = []
    for i, atom in enumerate(u.atoms):
        x, y, z = (atom.position / 10.0) + [0.01, 0.0, 0.0]
        resid, resname, name = (getattr(atom, attr, default) for attr, default in (
            ("resid", 1), ("resname", "MOL"), ("name", "X")))
        rows.append(f"{resid % 100000:5d}{resname[:5]:<5s}{name[:5]:>5s}"
                    f"{(i + 1) % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"{0.0:8.4f}{0.0:8.4f}{0.0:8.4f}")
    box = u.dimensions[:3] / 10.0 if u.dimensions is not None else [3.0, 3.0, 3.0]
    path.write_text("\n".join([f"simulated run step= {step}", f"{len(rows):5d}", *rows,
                               "   " + "   ".join(f"{b:.5f}" for b in box)]) + "\n")
    _mark(path, step=step)


def _energy(path: Path, span_ps: float, times: list[float] | None = None) -> None:
    """A placeholder energy file and, in its sidecar, every term's series over the run: at
    ``times`` when the run input states its energy interval, else one a picosecond."""
    if times is None:
        rows = int(min(max(span_ps, 1.0), 1000.0)) + 1
        times = [span_ps * k / (rows - 1) for k in range(rows)]
    rows = len(times)
    series = {term: [round(start + 0.001 * abs(start) * ((k % 7) - 3) / 3, 6)
                     for k in range(rows)] for term, start in TERMS.items()}
    path.write_text("synthetic energy file: its series are in its sidecar\n")
    _mark(path, time_ps=times, terms=series)


def _checkpoint(path: Path, step: int, deffnm: str) -> None:
    path.write_text("synthetic checkpoint: its step and outputs are in its sidecar\n")
    _mark(path, step=step, outputs=[f"{deffnm}.{ext}" for ext in ("log", "xtc", "edr")])


def _log_head(integrator: str, nsteps: int, n_atoms: int | None, emtol: str = "") -> str:
    return ("                :-) GROMACS - gmx mdrun (simulated) (-:\n\n"
            "Input Parameters:\n"
            f"   integrator                     = {integrator}\n"
            f"   nsteps                         = {nsteps}\n"
            + (f"   emtol                          = {emtol}\n" if emtol else "")
            + (f"There are: {n_atoms} Atoms\n" if n_atoms else ""))


def _block(step: int, time_ps: float) -> str:
    return f"           Step           Time\n       {step:8d}  {time_ps:12.5f}\n\n"


AVERAGES = (
    "\t<======  ###############  ==>\n\t<====  A V E R A G E S  ====>\n"
    "\t<==  ###############  ======>\n\n"
    "\tStatistics over {steps} steps using {frames} frames\n\n"
    "   Energies (kJ/mol)\n"
    "      Potential    Kinetic En.   Total Energy    Temperature Pressure (bar)\n"
    "   -4.20000e+03    2.40000e+03   -1.80000e+03    3.00000e+02    1.00000e+00\n\n"
    "Finished mdrun on rank 0 (simulated)\n")


#: what the scheduler writes of a job it stops at its walltime
TIME_LIMIT = ("slurmstepd: error: *** JOB 0 ON simulated CANCELLED AT 1970-01-01T00:00:00 DUE "
              "TO TIME LIMIT ***\n")


def simulate(spec, outcome) -> int | None:
    """The files of the GROMACS run ``spec`` launches, as ``outcome`` leaves them; its exit
    code. None for a job that is not an mdrun."""
    from myrmidon.execution.simulated import Failed, TimedOut

    argv = [str(a) for a in spec.argv]
    if "myrmidon.engines.gromacs.batch" in argv:
        return _minimised(Path(spec.cwd), Path(argv[-1]), outcome)
    if "mdrun" not in argv:
        return None
    cwd = Path(spec.cwd)
    deffnm = _after(argv, "-deffnm", "md")
    log = cwd / f"{deffnm}.log"
    if isinstance(outcome, Failed):
        shutil.copy(outcome.log, log)
        _mark(log, outcome="failed")
        return 1
    tpr = cwd / _after(argv, "-s")  # a path the job names relative to where it runs
    cached = run_input_held(tpr) if tpr.is_file() else None
    if cached is not None and cached.unread:
        (cwd / spec.stderr).write_text("\n".join(f.message for f in cached.findings(str(tpr))))
        return 1
    facts = cached.value if cached is not None else {}
    nsteps = int(float(facts.get("nsteps", 5000)))
    dt = float(facts.get("dt", 0.002))
    n_atoms = int(facts["natoms"]) if facts.get("natoms") else None
    integrator = facts.get("integrator", "md")
    u = _universe(facts, n_atoms)
    if "-rerun" in argv:
        return _rerun(cwd, argv, u, deffnm)
    begin = 0
    if "-cpi" in argv:
        held = _checkpoint_held(cwd / _after(argv, "-cpi"))
        if held is None or any(Path(n).stem != Path(deffnm).name for n in held["outputs"]):
            (cwd / spec.stderr).write_text(
                "Fatal error:\nSome output files listed in the checkpoint file are not "
                "present or not named as the output files by the current program\n")
            return 1
        begin = int(held["step"])
    end = nsteps if not isinstance(outcome, TimedOut) else begin + int(
        (nsteps - begin) * outcome.fraction)
    if integrator in EM_INTEGRATORS:
        emtol = facts.get("emtol", "1000")
        head = _log_head(integrator, nsteps, n_atoms, emtol) + _block(0, 0.0) \
            + _block(end, float(end))
        if isinstance(outcome, TimedOut):  # stopped before it converged
            log.write_text(head)
            _mark(log, outcome="timed out")
            (cwd / spec.stderr).write_text(TIME_LIMIT)
            return 1
        if getattr(outcome, "log", None) is not None:  # a real minimisation's own words
            shutil.copy(outcome.log, log)
        else:
            log.write_text(head + f"Steepest Descents converged to Fmax < {emtol} in "
                           f"{end + 1} steps\nPotential Energy  = -4.20000e+03\n"
                           + AVERAGES.format(steps=end + 1, frames=2))
        _mark(log, outcome="completed")
        _energy(cwd / f"{deffnm}.edr", float(end))
        _final_gro(cwd / f"{deffnm}.gro", u, end)
        return 0
    head = log.read_text() if begin and log.is_file() else ""
    text = head + (f"Reading checkpoint file {_after(argv, '-cpi')}\n\n" if begin else "") \
        + _log_head(integrator, nsteps, n_atoms) + _block(begin, begin * dt) \
        + _block(end, end * dt)
    if isinstance(outcome, TimedOut):
        log.write_text(text)
        _mark(log, outcome="timed out")
        (cwd / spec.stderr).write_text(TIME_LIMIT)
        _checkpoint(cwd / f"{deffnm}.cpt", end, deffnm)
        return 1
    log.write_text(text + AVERAGES.format(steps=end - begin + 1, frames=2))
    _mark(log, outcome="completed")
    every = int(float(facts.get("nstxout-compressed", 0) or 0)) or int(
        float(facts.get("nstxout", 0) or 0)) or max(1, nsteps // 10)
    _trajectory(cwd / f"{deffnm}.xtc", u, _frame_steps(end, every), dt)
    _trajectory(cwd / f"{deffnm}.trr", u, _frame_steps(
        end, int(float(facts.get("nstxout", 0) or 0)) or every), dt)
    nstenergy = int(float(facts.get("nstenergy", 0) or 0))
    _energy(cwd / f"{deffnm}.edr", end * dt,
            [step * dt for step in _frame_steps(end, nstenergy)] if nstenergy > 0 else None)
    _final_gro(cwd / f"{deffnm}.gro", u, end)
    if integrator != "mimic":  # a coupled run's state is CPMD's RESTART
        _checkpoint(cwd / f"{deffnm}.cpt", end, deffnm)
    return 0


def _minimised(cwd: Path, params: Path, outcome) -> int:
    """A batch minimising frames one by one: each frame minimised and converged, the
    minimised frames' trajectory, and the results the collector reads
    (batch.collect_minimized)."""
    import MDAnalysis as mda

    from myrmidon.engines.gromacs.batch import LOG_FILENAME, RESULTS_FILENAME
    from myrmidon.execution.simulated import Failed

    p = json.loads(params.read_text())
    if isinstance(outcome, Failed):
        shutil.copy(outcome.log, cwd / LOG_FILENAME)
        _mark(cwd / LOG_FILENAME, outcome="failed")
        return 1
    frames = [{"index": f, "ok": True, "converged": True, "steps": 10,
               "final_potential_kj_mol": -4200.0, "final_max_force_kj_mol_nm": 900.0}
              for f in p["frames"]]
    u = mda.Universe(p["structure"], p["trajectory"])
    with mda.Writer(str(cwd / p["output"]), n_atoms=len(u.atoms)) as w:
        for f in p["frames"]:
            u.trajectory[f]
            w.write(u.atoms)
    _mark(cwd / p["output"], frames=len(frames))
    (cwd / RESULTS_FILENAME).write_text(json.dumps({
        "frames": frames, "n_requested": len(frames), "n_minimised": len(frames),
        "output": p["output"]}, indent=1) + "\n")
    (cwd / LOG_FILENAME).write_text("".join(f"frame {f}: minimised (simulated)\n"
                                            for f in p["frames"]))
    for name in (RESULTS_FILENAME, LOG_FILENAME):
        _mark(cwd / name)
    return 0


def _checkpoint_held(cpt: Path) -> dict | None:
    held = written(cpt)
    return held if held is not None and "step" in held else None


def energy_series(edr: Path, terms: list[str]) -> str | None:
    """The terms asked of a simulated run's energy file, as gmx energy writes them in its
    .xvg; None for an energy file a run wrote."""
    held = written(edr)
    if held is None:
        return None
    by_lower = {t.lower(): t for t in held["terms"]}
    asked = [by_lower[t.lower()] for t in terms if t.lower() in by_lower]
    lines = ['@    title "GROMACS Energies"',
             *(f'@ s{i} legend "{t}"' for i, t in enumerate(asked))]
    lines += [f"{t:12.4f}  " + "  ".join(f"{held['terms'][a][k]:14.4f}" for a in asked)
              for k, t in enumerate(held["time_ps"])]
    return "\n".join(lines) + "\n"


def _rerun(cwd: Path, argv: list[str], u, deffnm: str) -> int:
    """Forces over the frames given: one frame of forces for each frame read."""
    import MDAnalysis as mda

    frames = cwd / _after(argv, "-rerun")
    try:
        n = len(mda.Universe(u.filename, str(frames)).trajectory) if u.filename else 1
    except Exception:  # noqa: BLE001 — a trajectory the reader cannot open has one frame
        # No data lost: Synthetic fixture writer fallback, not a production engine reader.
        n = 1
    _trajectory(cwd / _after(argv, "-o", f"{deffnm}.trr"), u, list(range(n)), 1.0, forces=True)
    _energy(cwd / _after(argv, "-e", f"{deffnm}.edr"), float(max(n - 1, 1)))
    log = cwd / _after(argv, "-g", f"{deffnm}.log")
    log.write_text(_log_head("md", 0, len(u.atoms)) + AVERAGES.format(steps=n, frames=n))
    _mark(log, outcome="completed")
    return 0
