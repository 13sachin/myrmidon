"""What a coupled run leaves of its frames: CPMD's ENERGIES and TRAJECTORY read, a stored step
written as the GEOMETRY file a later stage starts from, and the steps it shares with the frames
of the GROMACS half (tests/fixtures/cpmd/acetone_coupled.*).

TRAJECTORY holds every atom, QM and MM, each line ``step x y z vx vy vz`` in atomic units, at
steps 1, 1 + N, 1 + 2N for a stride N; the GROMACS half numbers the same frames 0, N, 2N. GEOMETRY
is one such frame without the step.
"""

from __future__ import annotations

from pathlib import Path

from myrmidon.engines.mimic.reader import parse_energies

# CPMD cnst.mod.F90: native state uses these atomic length/time units.
BOHR_NM = 0.0529177210859
ATOMIC_TIME_PS = 2.418884326505e-5


def native_atom_order(sections: dict, identity: dict):
    """Native-row to MM-atom bijection and fixed-cell shift, from compiled types/OVERLAPS.

    MiMiC stores QM atoms by explicit target ID, then nonoverlapped client atoms by numeric
    compiled type and global atom ID. No atom-name or approximate force-parameter inference.
    """
    import math

    from myrmidon.engines.mimic.cpmd_input import get_keyword, qm_geometry
    from myrmidon.engines.reading import Reading

    geometry = qm_geometry(sections, exact=True)
    result = Reading(None, list(geometry.unread))
    if geometry.value is None:
        result.skip("native atom mapping", "QM cell/atoms", "source QM identity is unread")
        return result
    try:
        cpmd = [" ".join(line.upper().split()) for line in sections.get("CPMD", [])]
        if "MOLECULAR DYNAMICS BO" not in cpmd or any(
                line.startswith(("TRAJECTORY", "CELL", "DUMMY"))
                and line != "TRAJECTORY SAMPLE" for line in cpmd):
            raise ValueError("native state needs complete fixed-cell BO output")
        if identity["integrator"] != "mimic" or identity["alchemical"] or any(
                p != "Atom" for p in identity["particles"]):
            raise ValueError("unsupported compiled integrator, alchemical or extra-particle state")
        count = identity["natoms"]
        if len(identity["types"]) != count or len(identity["particles"]) != count:
            raise ValueError("compiled atom identity is incomplete")
        mimic = [line.strip() for line in sections.get("MIMIC", []) if line.strip()]
        for key in ("OVERLAPS", "PATHS", "BOX"):
            if sum(line.upper() == key for line in mimic) != 1:
                raise ValueError(f"source needs one unambiguous {key}")
        if get_keyword(mimic, "PATHS") != "1":
            raise ValueError("only one MM client has a native mapping")
        start = next(i for i, line in enumerate(mimic) if line.upper() == "OVERLAPS")
        n_qm = int(mimic[start + 1])
        rows = [list(map(int, row.split())) for row in mimic[start + 2:start + 2 + n_qm]]
        if n_qm != geometry.value["n_atoms"] or len(rows) != n_qm or any(
                len(row) != 4 or row[0] != 2 or row[2] != 1 for row in rows):
            raise ValueError("native QM atoms and one-client overlaps disagree")
        if start + 2 + n_qm < len(mimic) and mimic[start + 2 + n_qm][0].isdigit():
            raise ValueError("unaccounted overlap rows")
        targets = [row[3] for row in rows]
        qm = [row[1] for row in sorted(rows, key=lambda row: row[3])]
        if sorted(targets) != list(range(1, n_qm + 1)) or len(set(qm)) != n_qm or any(
                not 1 <= i <= count for i in qm):
            raise ValueError("overlaps are not a one-to-one QM identity")
        remaining = set(range(1, count + 1)) - set(qm)
        order = qm + sorted(remaining, key=lambda i: (identity["types"][i - 1], i))
        box = [float(x) for x in get_keyword(mimic, "BOX").split()]
        cell = geometry.value["cell_bohr"]
        if len(box) != 3 or any(not math.isfinite(x) or x <= 0 for x in [*box, *cell]):
            raise ValueError("native conversion needs positive finite fixed cells")
        tpr_box = identity["box_nm"]
        if any(tpr_box[i][j] != 0 for i in range(3) for j in range(3) if i != j) or any(
                not math.isclose(tpr_box[i][i], box[i] * BOHR_NM,
                                 rel_tol=5e-6, abs_tol=5e-6) for i in range(3)):
            raise ValueError("fixed native and compiled MM cells disagree at dump precision")
        result.value = {"native_to_mm": order, "box_nm": [x * BOHR_NM for x in box],
                        "shift_bohr": [(b - q) / 2 for b, q in zip(box, cell, strict=True)]}
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        result.skip("native atom mapping", str(exc), "source cannot establish native identity")
    return result


def gromacs_step(cpmd_step: int) -> int:
    """The step the GROMACS half numbers a CPMD step's frame with."""
    return cpmd_step - 1


def trajectory_steps(path: Path) -> list[int]:
    """The steps TRAJECTORY stores, in order."""
    steps: list[int] = []
    with path.open() as fh:
        for line in fh:
            first = line.split(None, 1)[0] if line.strip() else ""
            if first.isdigit() and (not steps or steps[-1] != int(first)):
                steps.append(int(first))
    return steps


def frame_rows(path: Path, step: int) -> list[list[float]]:
    """Each atom's x, y, z, vx, vy, vz at a stored step; empty when it is not stored."""
    rows: list[list[float]] = []
    wanted = str(step)
    with path.open() as fh:
        for line in fh:
            cols = line.split()
            if len(cols) >= 7 and cols[0] == wanted:
                rows.append([float(v) for v in cols[1:7]])
    return rows


def write_geometry(rows: list[list[float]], path: Path) -> None:
    """A frame as CPMD's GEOMETRY file: positions then velocities, one atom a line."""
    path.write_text("".join(
        "".join(f"{v:20.12f}" for v in row[:3]) + "  " + "".join(f"{v:20.12f}" for v in row[3:])
        + "\n" for row in rows))


def cut_snapshots(ctx, request):
    """A coupled run's frames as matched pairs: GEOMETRY for CPMD and a .gro for GROMACS, cut at
    a step both engines stored, so neither starts from the other's past."""
    import MDAnalysis as mda
    import numpy as np

    from myrmidon.analysis.snapshots import closest_to_target, evenly_spaced
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observation import Observation, failed
    from myrmidon.engines.inputs import resolve_in_ws
    from myrmidon.engines.mimic.reader import frame_steps

    if request.output != "structures":
        return failed("SNAPSHOT_OUTPUT_UNSUPPORTED", "matched coupled snapshots write structures",
                      "output: structures")
    qm_path = resolve_in_ws(ctx, request.qm_trajectory)
    temps, findings = {}, []
    if request.target_temperature_k is not None:
        if not request.energies:
            return failed("SNAPSHOT_NO_TEMPERATURES", "temperature selection needs ENERGIES")
        energy_reading = parse_energies(resolve_in_ws(ctx, request.energies).read_text())
        temps = energy_reading.value
        findings = energy_reading.findings(request.energies)
    trr = resolve_in_ws(ctx, request.trajectory)
    steps_read = frame_steps(trr)
    findings += steps_read.findings(request.trajectory)
    if steps_read.value is None:
        return failed("SNAPSHOT_TRAJECTORY_UNREAD", "the MM frame steps are unread",
                      findings=findings)
    mm_steps = steps_read.value
    common = [s for s in trajectory_steps(qm_path) if gromacs_step(s) in mm_steps]
    if request.target_temperature_k is not None:
        common = [s for s in common if s in temps]
    if not common:
        return failed("SNAPSHOT_NO_COMMON_STEP", "the requested sources hold no matched frames",
                      findings=findings)
    from myrmidon.analysis.snapshots import (
        frame_state,
        nearest_time,
        output_directory,
        selection_record,
    )
    from myrmidon.engines.mimic.reader import clock

    times = None
    clock_file = getattr(request, "clock_file", None)
    if clock_file:
        ticks = clock(resolve_in_ws(ctx, clock_file))
        findings += ticks.findings(clock_file)
        if ticks.value is not None:
            times = [gromacs_step(s) * ticks.value.step_ps for s in common]
    requested_time = getattr(request, "time_ps", None)
    if requested_time is not None:
        try:
            picks = [nearest_time(times or [], requested_time)]
        except ValueError as exc:
            # No data lost: selection refuses with the missing or out-of-range time evidence.
            return failed("SNAPSHOT_TIME_UNAVAILABLE", str(exc), findings=findings)
    elif request.target_temperature_k is not None:
        picks = [closest_to_target([temps[s] for s in common], request.target_temperature_k)]
    elif request.frames:
        picks = list(request.frames)
    else:
        picks = evenly_spaced(len(common), request.n_frames)
    past = [i for i in picks if not 0 <= i < len(common)]
    if past:
        return failed("SNAPSHOT_FRAMES_OUT_OF_RANGE", f"frame index out of range {past}",
                      f"set frames within 0..{len(common) - 1}", n_total=len(common),
                      findings=findings)
    stage = output_directory(ctx, request)
    root = ctx.workspace.root
    u = mda.Universe(str(resolve_in_ws(ctx, request.structure)), str(trr))
    prepared = []
    for pick in picks:
        step = common[pick]
        try:
            rows = frame_rows(qm_path, step)
        except ValueError as exc:
            # No data lost: incomplete geometry refuses rather than writing a partial state.
            return failed("SNAPSHOT_GEOMETRY_UNREAD", str(exc), findings=findings)
        if len(rows) != len(u.atoms) or not np.isfinite(rows).all():
            return failed("SNAPSHOT_GEOMETRY_UNREAD", "QM and MM frame atom rows disagree",
                          findings=findings)
        prepared.append((pick, step, rows))
    frames, artifacts = [], []
    for pick, step, rows in prepared:
        geometry = stage / f"{request.prefix}_{step}.GEOMETRY"
        write_geometry(rows, geometry)
        gro = stage / f"{request.prefix}_{step}.gro"
        native_index = mm_steps.index(gromacs_step(step))
        ts = u.trajectory[native_index]
        u.atoms.write(str(gro))
        frames.append({**selection_record(request, pick, times[pick] if times else None),
                       "native_index": native_index, "step": step,
                       "mm_step": gromacs_step(step), "temperature_k": temps.get(step),
                       "state": {"geometry": {"coordinates": "available",
                                              "velocities": "available", "box": "not_included"},
                                 "structure": frame_state(ts), "electronic_state": "not_included"},
                       "precision": "GRO coordinate precision; GEOMETRY twelve decimal places",
                       "geometry": ctx.workspace.relpath(geometry),
                       "structure": ctx.workspace.relpath(gro)})
        artifacts += [ArtifactRef.from_path(geometry, "geometry", root=root),
                      ArtifactRef.from_path(gro, "structure", root=root)]
    u.trajectory.close()
    return Observation(ok=True, frames=frames, artifacts=artifacts, findings=findings,
                       summary=f"{len(frames)} matched snapshot(s) of {len(common)} stored frames")
