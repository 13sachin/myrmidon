"""Native coupled frames: CPMD TRAJECTORY ionic state, selected directly or by ENERGIES.

TRAJECTORY holds every atom, QM and MM, each line ``step x y z vx vy vz`` in atomic units.
Its counter labels the post-integration state. GEOMETRY is that frame without its step; a
structure derives from those same rows through the native atom map, origin and units.
"""

from __future__ import annotations

from pathlib import Path

from myrmidon.core.contracts import AtomMapping, AtomRange, MappedAtoms
from myrmidon.core.provenance import CALL_EVENT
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

    from myrmidon.engines.mimic.cpmd_deck import value_line
    from myrmidon.engines.mimic.cpmd_input import qm_geometry
    from myrmidon.engines.reading import Reading

    geometry = qm_geometry(sections, exact=True)
    result = Reading(None, list(geometry.unread))
    if geometry.value is None:
        result.skip("native atom mapping", "QM cell/atoms", "source QM identity is unread")
        return result
    try:
        cpmd = [" ".join(line.upper().split()) for line in sections.get("CPMD", [])]
        for line in cpmd:
            tokens = line.split()
            if tokens and ((tokens[0] == "RESTART" and {"CELL", "ALL"} & set(tokens[1:]))
                           or (tokens[0] == "RANDOMIZE" and "CELL" in tokens[1:])):
                raise ValueError("restored or randomized cell needs an executed-cell witness")
        if ("MOLECULAR DYNAMICS BO" not in cpmd
                or any("PARRINELLO" in line and "RAHMAN" in line for line in cpmd) or any(
                line.startswith(("TRAJECTORY", "CELL", "DUMMY"))
                and line != "TRAJECTORY SAMPLE" for line in cpmd)):
            raise ValueError("native state needs complete fixed-cell BO output")
        if identity["integrator"] != "mimic" or identity["alchemical"] or any(
                p != "Atom" for p in identity["particles"]):
            raise ValueError("unsupported compiled integrator, alchemical or extra-particle state")
        count = identity["natoms"]
        if len(identity["types"]) != count or len(identity["particles"]) != count:
            raise ValueError("compiled atom identity is incomplete")
        mimic = [line.strip() for line in sections.get("MIMIC", []) if line.strip()]
        from myrmidon.engines.mimic.cpmd_deck import qm_atom_order

        if sum(line.upper() == "BOX" for line in mimic) != 1:
            raise ValueError("source needs one unambiguous BOX")
        mapped = qm_atom_order(sections, geometry.value["n_atoms"], count)
        if mapped.unread:
            result.unread.extend(mapped.unread)
            return result
        qm = mapped.value
        remaining = set(range(1, count + 1)) - set(qm)
        order = qm + sorted(remaining, key=lambda i: (identity["types"][i - 1], i))
        box = [float(x) for x in (value_line(sections, "MIMIC", "BOX") or "").split()]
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


def trajectory_steps(path: Path) -> list[int]:
    """The steps TRAJECTORY stores, in order."""
    import math

    steps: list[int] = []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            cols = line.split()
            if len(cols) != 7 or not cols[0].isdigit() or int(cols[0]) <= 0 or not all(
                    math.isfinite(float(v)) for v in cols[1:]):
                raise ValueError("native trajectory needs a positive step and six finite values")
            step = int(cols[0])
            if not steps or steps[-1] != step:
                if steps and step <= steps[-1]:
                    raise ValueError("native trajectory steps repeat or run backwards")
                steps.append(step)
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


def _permutation(rows: list[int]) -> tuple[list[AtomRange], list[tuple[int, int]]]:
    """Pack the verified order into repeated contiguous blocks and individual rows."""
    ranges, exceptions = [], []
    i = 0
    while i < len(rows):
        start = rows[i]
        end = i + 1
        while end < len(rows) and rows[end] == rows[end - 1] + 1:
            end += 1
        width = end - i
        stride = rows[end] - start if end < len(rows) else 0
        count = 1
        while stride > 0 and end + width <= len(rows) and all(
                rows[end + k] == start + count * stride + k for k in range(width)):
            count += 1
            end += width
        if count >= 3:
            ranges.append(AtomRange(source_start=start, target_start=i + 1, count=count,
                                    source_stride=stride, target_stride=width,
                                    offsets=tuple(range(width))))
            i = end
        elif width > 1:
            ranges.append(AtomRange(source_start=start, target_start=i + 1, count=width))
            i += width
        else:
            exceptions.append((i + 1, start))
            i += 1
    return ranges, exceptions


def cut_snapshots(ctx, request):
    """One complete native physical state written as GEOMETRY and MM-ordered GRO."""
    import hashlib
    import json

    import MDAnalysis as mda
    import numpy as np

    from myrmidon.analysis.snapshots import (
        closest_to_target,
        evenly_spaced,
        nearest_time,
        output_directory,
        selection_record,
    )
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observation import Observation, failed
    from myrmidon.engines.inputs import resolve_in_ws
    from myrmidon.engines.mimic.cpmd_input import parse_cpmd
    from myrmidon.engines.mimic.reader import native_frame_times
    from myrmidon.engines.registry import adapter

    if request.output != "structures":
        return failed("SNAPSHOT_OUTPUT_UNSUPPORTED", "native snapshots write structures")
    inputs = getattr(request, "inputs", {})
    if not {"tpr", "cpmd_input"} <= inputs.keys():
        return failed("SNAPSHOT_SOURCE_INCOMPLETE", "native extraction needs its TPR and input")
    qm_path = resolve_in_ws(ctx, request.qm_trajectory)
    tpr = resolve_in_ws(ctx, inputs["tpr"])
    native_input = resolve_in_ws(ctx, inputs["cpmd_input"])
    try:
        sections = parse_cpmd(native_input.read_text(), unique=True)
    except (OSError, ValueError) as exc:
        # No data lost: source-section ambiguity refuses rather than asserting fixed state.
        return failed("SNAPSHOT_SOURCE_INCOMPLETE", str(exc))
    identity = adapter("gromacs").compiled_atom_identity(ctx, tpr)
    findings = identity.findings(inputs["tpr"])
    if identity.value is None:
        return failed("SNAPSHOT_MAPPING_UNAVAILABLE", "compiled atom identity is unread",
                      findings=findings)
    mapped = native_atom_order(sections, identity.value)
    findings += mapped.findings(inputs["cpmd_input"])
    if mapped.value is None:
        return failed("SNAPSHOT_MAPPING_UNAVAILABLE", "native mapping or fixed cell is unread",
                      findings=findings)
    try:
        steps = trajectory_steps(qm_path)
    except (OSError, ValueError) as exc:
        # No data lost: an incomplete native trajectory refuses with its concrete cause.
        return failed("SNAPSHOT_GEOMETRY_UNREAD", str(exc), findings=findings)
    if not steps:
        return failed("SNAPSHOT_GEOMETRY_UNREAD", "the native trajectory holds no frames",
                      findings=findings)
    temps = {}
    candidates = list(range(len(steps)))
    if request.target_temperature_k is not None:
        if not request.energies:
            return failed("SNAPSHOT_NO_TEMPERATURES", "temperature selection needs ENERGIES")
        reading = parse_energies(resolve_in_ws(ctx, request.energies).read_text())
        temps = reading.value
        findings += reading.findings(request.energies)
        candidates = [i for i, step in enumerate(steps) if step in temps]
        if not candidates:
            return failed("SNAPSHOT_NO_COMMON_STEP", "no native frame has a readable temperature",
                          findings=findings)
    clock_file = getattr(request, "clock_file", None)
    timing = native_frame_times(sections, steps,
        resolve_in_ws(ctx, clock_file) if clock_file else None)
    findings += timing.findings(clock_file or inputs["cpmd_input"])
    times = timing.value["times"] if timing.value else []
    requested_time = getattr(request, "time_ps", None)
    if requested_time is not None:
        try:
            picks = [nearest_time(times, requested_time)]
        except ValueError as exc:
            # No data lost: unavailable or out-of-range clocks refuse with their evidence.
            return failed("SNAPSHOT_TIME_UNAVAILABLE", str(exc), findings=findings)
    elif request.target_temperature_k is not None:
        picks = [candidates[closest_to_target([temps[steps[i]] for i in candidates],
                                              request.target_temperature_k)]]
    else:
        picks = list(request.frames) or evenly_spaced(len(steps), request.n_frames)
    past = [i for i in picks if not 0 <= i < len(steps)]
    if past:
        return failed("SNAPSHOT_FRAMES_OUT_OF_RANGE", f"native frame index out of range {past}",
                      findings=findings)
    u = mda.Universe(str(tpr))
    count = len(u.atoms)
    if count != identity.value["natoms"]:
        return failed("SNAPSHOT_MAPPING_UNAVAILABLE", "TPR readers disagree on atom count")
    u.load_new(np.zeros((1, count, 3), dtype=np.float32))
    prepared = []
    for pick in picks:
        rows = np.asarray(frame_rows(qm_path, steps[pick]))
        if rows.shape != (count, 6) or not np.isfinite(rows).all():
            return failed("SNAPSHOT_GEOMETRY_UNREAD", "native frame has incomplete atom state",
                          findings=findings)
        prepared.append((pick, rows))
    mapping = mapped.value
    order = np.asarray(mapping["native_to_mm"]) - 1
    stage = output_directory(ctx, request)
    frames, artifacts = [], []
    for pick, rows in prepared:
        step = steps[pick]
        geometry, gro = (stage / f"{request.prefix}_{step}.{suffix}"
                         for suffix in ("GEOMETRY", "gro"))
        write_geometry(rows.tolist(), geometry)
        positions, velocities = np.empty((count, 3)), np.empty((count, 3))
        positions[order] = (rows[:, :3] + mapping["shift_bohr"]) * BOHR_NM * 10
        velocities[order] = rows[:, 3:] * BOHR_NM * 10 / ATOMIC_TIME_PS
        u.atoms.positions = positions
        u.trajectory.ts.velocities = velocities
        u.dimensions = [*(np.asarray(mapping["box_nm"]) * 10), 90, 90, 90]
        u.atoms.write(str(gro))
        state = {"coordinates": "available", "velocities": "available",
                 "electronic_state": "not_included"}
        frames.append({**selection_record(request, pick, times[pick] if times else None),
            "time_origin": timing.value["origin"] if timing.value else "unavailable",
            "native_index": pick, "step": step, "temperature_k": temps.get(step),
            "state": {"geometry": {**state, "box": "not_included"},
                      "structure": {**state, "box": "available"},
                      "electronic_state": "not_included"},
            "mapping": {"sha256": hashlib.sha256(
                            json.dumps(mapping, sort_keys=True).encode()).hexdigest(),
                        "input": inputs["cpmd_input"], "tpr": inputs["tpr"],
                        "tpr_sha256": identity.value["sha256"],
                        "coordinates": "native_plus_half_mm_minus_qm_cell", "bohr_nm": BOHR_NM,
                        "atomic_time_ps": ATOMIC_TIME_PS},
            "precision": "GRO positions 0.001 nm, velocities 0.0001 nm/ps; native 12 decimals",
            "geometry": ctx.workspace.relpath(geometry), "structure": ctx.workspace.relpath(gro)})
        artifacts += [ArtifactRef.from_path(geometry, "geometry", root=ctx.workspace.root),
                      ArtifactRef.from_path(gro, "structure", root=ctx.workspace.root)]
    u.trajectory.close()
    recorded_inputs = []
    if CALL_EVENT.get():
        ws = ctx.workspace
        pinned = request._source
        source = pinned.files["tpr"] if pinned else ArtifactRef(
            path=ws.relpath(tpr), role="inputs.tpr", sha256=identity.value["sha256"],
            size_bytes=tpr.stat().st_size)
        recorded_inputs.append(source)
        ranges, exceptions = _permutation(mapping["native_to_mm"])
        unchanged = [AtomRange(source_start=1, target_start=1, count=count)]
        targets = [MappedAtoms(target=a, ranges=ranges, exceptions=exceptions)
                   if a.role == "geometry" else MappedAtoms(target=a, ranges=unchanged)
                   for a in artifacts]
        correspondence = AtomMapping(study=ws.root.name, producer=CALL_EVENT.get(),
                                     source=source, source_atoms=count, targets=targets,
                                     source_event=pinned.segment if pinned else "")
        artifacts.append(correspondence.write(stage, ws.root))
    return Observation(ok=True, frames=frames, artifacts=artifacts, inputs=recorded_inputs,
                       findings=findings,
                       summary=f"{len(frames)} snapshot(s) from {len(steps)} stored native states")
