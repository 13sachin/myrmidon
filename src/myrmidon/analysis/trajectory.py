"""Trajectory metrics via MDAnalysis (optional dependency, imported lazily).

Full series are saved as .npz artifacts; the result carries the summary
statistics the harness computed from them, and the choices that define the metric: what
the frames were superposed on and to, how periodic boundaries were treated, which frames
were analysed. A fluctuation is internal only after the rigid-body motion is removed, so
``rmsd`` and ``rmsf`` superpose every frame on the fit selection before measuring; a
bonded molecule split across the box is made whole first, which needs the bonds a run
input or a .pdb with CONECT records carries: a structure file with none is measured as the
box split it, and that is said."""

from __future__ import annotations

import math
import os
from collections import deque
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack_from
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from myrmidon.core.artifacts import ArtifactRef
from myrmidon.core.observable import Extracted, Series, Window
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding
from myrmidon.engines.inputs import resolve_in_ws

#: what each metric is a function of
_AXIS = {"rmsd": "time_ps", "rmsf": "atom_index", "rg": "time_ps", "rdf": "r_angstrom",
         "mindist": "time_ps", "pair_distance": "time_ps", "contacts": "resid",
         "bond_angle": "time_ps", "dihedral": "time_ps", "hydrogen_bonds": "time_ps",
         "coordination_number": "time_ps", "donor_occupancy": "time_ps"}
#: the distance cutoffs unset: a contact's atom pair, a hydrogen bond's donor and acceptor
CONTACT_ANGSTROM = 4.0
HBOND_ANGSTROM = 3.5
#: the elements a hydrogen bond's donor and acceptor are
POLAR = frozenset({"N", "O", "S", "F"})
#: the metrics of the selection against a second one, selection2
_PAIRED = ("rdf", "mindist", "contacts", "coordination_number", "donor_occupancy")
#: each metric of named atoms: the request field naming them, MDAnalysis's function of
#: their positions under a periodic box, and whether it returns an angle (radians)
_NAMED = {"pair_distance": ("pairs", "calc_bonds", False),
          "bond_angle": ("angles", "calc_angles", True),
          "dihedral": ("dihedrals", "calc_dihedrals", True)}

_LIVE_BYTES = 16 * 1024 * 1024
_LIVE_FRAMES = 256
_TRR_HEADER = pack(">iii", 1993, 13, 12) + b"GMX_trn_file"


class TrajectoryMetric(Extracted):
    """A metric of a trajectory: its series, profile or number over the frames analysed
    (named and reduced by the observable registry), when its extremes fell, and the choices
    that define it."""

    metric: str = ""
    axis: str = ""
    min_time_ps: float | None = None
    max_time_ps: float | None = None
    n_points: int | None = None
    n_frames: int | None = None
    time_window_ps: list[float] = Field(default_factory=list)
    selection: str | None = None
    selection2: str | None = None
    fit_selection: str | None = None
    reference: str | None = None
    #: the time of the trajectory frame the others were superposed to; None for a structure
    reference_time_ps: float | None = None
    transformations: list[str] = Field(default_factory=list)
    #: how many hydrogens each side of a pair holds, and how many its residues carry
    selection_hydrogens: list[int] = Field(default_factory=list)
    residue_hydrogens: list[int] = Field(default_factory=list)


class Contacts(TrajectoryMetric):
    """The residues of one selection in contact with another, each with the fraction of
    frames it is and its closest approach."""

    contacts: list[dict] = Field(default_factory=list)


class HydrogenBonds(TrajectoryMetric):
    """Hydrogen bonds per frame, and each donor–hydrogen···acceptor that formed, most
    occupied first: its atoms, the fraction of frames it holds and its mean geometry."""

    hbonds: list[dict] = Field(default_factory=list)


class CoordinationNumber(TrajectoryMetric):
    """How many molecules of the reference sit within the cutoff of the target in each
    frame, how many distinct ones ever did, and the fraction of frames the most present
    did: a locked shell holds the same few throughout, an exchanging one many in turn."""

    unique_coordinators: int = 0
    coordinators: list[dict] = Field(default_factory=list)


class DonorOccupancy(TrajectoryMetric):
    """The fraction of frames each candidate donor of the reference — each atom, or each
    residue copy — sits within the cutoff of the target, most occupied first: a ligand's
    donor held throughout, or donors that take turns."""

    identity: Literal["atom", "residue"] = "atom"
    element: str | None = None
    donors: list[dict] = Field(default_factory=list)


class PairDistances(TrajectoryMetric):
    """Named atom pairs' distances: each pair's statistics, against a reference ensemble's
    where one was given."""

    pairs: dict[str, dict[str, float]] = Field(default_factory=dict)
    mae: float | None = None


class TrajectoryRequest(BaseModel):
    """What the extractor is asked: the files, the extractor's metric, its MDAnalysis
    selections (``selection``, the second side ``selection2``, the superposition
    ``fit_selection``), the reference (a frame or a structure), the frames analysed, the
    pairs and a second trajectory to compare them with. Built from a resolved measurement
    (analysis/measure.py), never stated by a caller: the tool's schema names subsystems."""

    structure: str | None = None
    trajectory: str | None = None
    metric: Literal["rmsd", "rmsf", "rg", "rdf", "mindist", "pair_distance", "contacts",
                    "bond_angle", "dihedral", "hydrogen_bonds", "coordination_number",
                    "donor_occupancy"] | None = None
    selection: str = "protein"
    selection2: str = ""
    #: contacts: the atom-pair distance cutoff in Å; hydrogen_bonds: the donor–acceptor
    #: one; unset, the metric's own (``CONTACT_ANGSTROM``, ``HBOND_ANGSTROM``);
    #: coordination_number, donor_occupancy: the shell's, which has none of its own
    cutoff_angstrom: float | None = Field(default=None, gt=0.0)
    #: hydrogen_bonds: the smallest D–H···A angle in degrees
    angle_cutoff_deg: float = Field(default=150.0, gt=0.0, le=180.0)
    #: donor_occupancy: the element of the candidate donors (their polar atoms, unset), and
    #: whether each atom or each residue copy is one donor
    element: str | None = None
    identity: Literal["atom", "residue"] = "atom"
    #: rmsd, rmsf: the atoms every frame is superposed on (the selection itself, unset)
    fit_selection: str = ""
    #: rmsd, rmsf: the frame the others are superposed to, or a structure of the same atoms
    reference_frame: int = Field(default=0, ge=0)
    reference_structure: str | None = None
    #: make bonded molecules whole across the box before the metric, where the structure
    #: carries bonds; measured as the box split them, and said, where it carries none
    unwrap: bool = True
    #: pair_distance: label -> (atom, atom), 1-based serials as in the structure file
    pairs: dict[str, tuple[int, int]] = Field(default_factory=dict)
    #: pair_distance: one series from the pairs at each frame instead of one per pair: the
    #: first pair's distance minus the second's (``difference``), or the smallest
    #: (``minimum``)
    combine: Literal["difference", "minimum"] | None = None
    #: bond_angle: label -> (atom, vertex, atom); dihedral: label -> four atoms; serials
    angles: dict[str, tuple[int, int, int]] = Field(default_factory=dict)
    dihedrals: dict[str, tuple[int, int, int, int]] = Field(default_factory=dict)
    #: pair_distance: a second trajectory of the same atoms, a reference ensemble
    reference: str | None = None
    start_ps: float | None = None
    stop_ps: float | None = None


def universe(structure, *trajectories):
    """MDAnalysis's Universe of a structure or topology and its trajectories, the topology
    read in the format its engine declares where its suffix alone selects another."""

    import MDAnalysis as mda

    from myrmidon.engines.registry import topology_format

    declared = topology_format(Path(structure))
    named = {"topology_format": declared} if declared else {}
    return mda.Universe(str(structure), *(str(t) for t in trajectories), **named)


def _xdr_frame_end(data: bytes, pos: int, n_atoms: int, trr: bool) -> int:
    """Exclusive record end from XDR framing. A short header raises EOFError."""
    header = _TRR_HEADER if trr else pack(">ii", 1995, n_atoms)
    remaining = len(data) - pos
    if not data.startswith(header[:remaining], pos):
        raise ValueError("trajectory frame header or atom count differs from the topology")
    if trr:
        if remaining < 76:
            raise EOFError
        sizes = unpack_from(">10i", data, pos + 24)
        if unpack_from(">i", data, pos + 64)[0] != n_atoms:
            raise ValueError("trajectory frame atom count differs from the topology")
        # Current TRR stores only box, virial, pressure, coordinates, velocities and forces.
        ir, energy, box, virial, pressure, top, symbols, x, v, f = sizes
        width = box // 9 if box else (x or v or f) // (3 * n_atoms)
        if (width not in (4, 8) or any((ir, energy, top, symbols))
                or any(size not in (0, 9 * width) for size in (box, virial, pressure))
                or any(size not in (0, 3 * n_atoms * width) for size in (x, v, f))):
            raise ValueError("invalid or unsupported TRR frame layout")
        return pos + 76 + 2 * width + sum(sizes)

    if remaining < 56:
        raise EOFError
    if unpack_from(">i", data, pos + 52)[0] != n_atoms:
        raise ValueError("XTC coordinate count differs from the topology")
    if n_atoms <= 9:
        return pos + 56 + 12 * n_atoms
    if remaining < 92:
        raise EOFError
    length = unpack_from(">i", data, pos + 88)[0]
    if not 0 < length <= 4 * (int(3 * n_atoms * 1.2) - 3):
        raise ValueError("invalid XTC compressed frame length")
    return pos + 92 + ((length + 3) & ~3)


def _live_frame_offsets(
    data: bytes, *, base: int, start_offset: int, n_atoms: int, trr: bool,
) -> tuple[deque[int], int]:
    """Find a whole record after the byte limit, then follow contiguous XDR boundaries."""
    pos = 0
    if base > start_offset and not trr and n_atoms <= 9:
        # Uncompressed XTC has a fixed stride from the verified segment boundary.
        pos = (start_offset - base) % (56 + 12 * n_atoms)
        if pos >= len(data):
            raise ValueError("no complete frame boundary within the bounded trajectory window")
    elif base > start_offset:
        header = _TRR_HEADER if trr else pack(">ii", 1995, n_atoms)
        pos = data.find(header)
        while pos != -1:
            if (base + pos - start_offset) % 4 == 0:
                try:
                    end = _xdr_frame_end(data, pos, n_atoms, trr)
                    # The next header corroborates the length at a discovered boundary.
                    if end <= len(data) and data.startswith(header[:len(data) - end], end):
                        break
                except (ValueError, EOFError):
                    pass
            pos = data.find(header, pos + 1)
        if pos == -1:
            raise ValueError("no complete frame boundary within the bounded trajectory window")
    offsets: deque[int] = deque(maxlen=_LIVE_FRAMES)
    while pos < len(data):
        try:
            end = _xdr_frame_end(data, pos, n_atoms, trr)
        except EOFError:
            break
        if end > len(data):
            break
        offsets.append(pos)
        pos = end
    return offsets, pos


def _decode_live_frames(
    sample: bytes, *, suffix: str, offsets: list[int], n_atoms: int,
    pairs: dict[str, tuple[int, int]], step_ps: float | None,
) -> tuple[list[int], list[float], list[list[float]], list[int]]:
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile
    from MDAnalysis.lib.mdamath import triclinic_box

    steps, times, rows, usable = [], [], [], []
    indices = np.asarray(list(pairs.values()), dtype=int).reshape(-1, 2).T - 1
    opener = TRRFile if suffix == ".trr" else XTCFile
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / f"frames{suffix}"
        snapshot.write_bytes(sample)
        with opener(str(snapshot)) as frames:
            if frames.n_atoms != n_atoms:
                raise ValueError("trajectory frame atom count differs from the topology")
            for index, end in enumerate(offsets):
                frame = frames.read()
                if frames._bytes_tell() != end:
                    raise ValueError("trajectory reader consumed an inconsistent frame length")
                if not getattr(frame, "hasx", True):
                    continue
                step = int(frame.step)
                time = float(frame.time) if step_ps is None else step * step_ps
                if not math.isfinite(time) or (steps and (step < steps[-1] or time < times[-1])):
                    raise ValueError("trajectory frame clock is inconsistent within this window")
                if not np.isfinite(frame.x).all() or not np.isfinite(frame.box).all():
                    raise ValueError("trajectory frame contains nonfinite coordinates or box")
                if pairs:
                    box = triclinic_box(*frame.box)
                    box[:3] *= 10
                    rows.append(_pair_distances(frame.x[indices[0]] * 10,
                                                frame.x[indices[1]] * 10,
                                                box=box if box.any() else None).tolist())
                steps.append(step)
                times.append(time)
                usable.append(index)
    return steps, times, rows, usable


def _file_identity(stat: os.stat_result) -> tuple[int, int]:
    return stat.st_dev, stat.st_ino


def _file_stamp(stat: os.stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def live_frame_window(
    path: Path, *, topology: Path, pairs: dict[str, tuple[int, int]], window: Window | None,
    step_ps: float | None, start_offset: int = 0, before_byte: int | None = None,
) -> dict:
    """Read complete coordinate frames from a verified topology and trajectory segment.

    Pair endpoints are one-based file ordinals. With no pairs, report frame stamps only.
    A supplied step_ps overrides the stored clock. Byte endpoints are exclusive, except
    start_offset, which is the inclusive attempt boundary established by the caller.
    Pass older_before_byte to before_byte to page backwards within the same source identity.
    """
    def unavailable(reason: str, *, truncated: bool = False) -> dict:
        return {"available": False, "reason": reason, "pending": False, "truncated": truncated,
                "steps": [], "times_ps": [], "values": {}, "unit": "Å", "source": None,
                "count": 0}

    suffix = path.suffix.lower()
    if suffix not in (".trr", ".xtc"):
        return unavailable("live frame inspection requires an XTC or TRR trajectory")
    if step_ps is not None and (not math.isfinite(step_ps) or step_ps <= 0):
        return unavailable("the trajectory step duration is unavailable")
    base = start_offset
    try:
        from MDAnalysis.core._get_readers import get_parser_for

        from myrmidon.engines.registry import topology_format

        topology_pin = topology.stat()
        parser = get_parser_for(str(topology), format=topology_format(topology))
        with parser(str(topology)) as reader:
            n_atoms = reader.parse().n_atoms
        if n_atoms <= 0 or any(not 1 <= i <= n_atoms for pair in pairs.values() for i in pair):
            return unavailable("pair ordinals or trajectory atom count disagree with the topology")
        with path.open("rb") as stream:
            pin = os.fstat(stream.fileno())
            limit = pin.st_size if before_byte is None else before_byte
            if not 0 <= start_offset <= limit <= pin.st_size:
                return unavailable("the requested trajectory byte boundaries are unavailable")
            base = max(start_offset, limit - _LIVE_BYTES)
            stream.seek(base)
            data = stream.read(limit - base)
            if len(data) != limit - base:
                return unavailable("the trajectory changed while it was read")
            offsets, complete_end = _live_frame_offsets(
                data, base=base, start_offset=start_offset, n_atoms=n_atoms, trr=suffix == ".trr")
            pending = complete_end < len(data)
            if pending and before_byte is not None:
                return unavailable("the requested end byte is not a complete frame boundary")
            first = offsets[0] if offsets else complete_end
            sample = data[first:complete_end]
            ends = [offset - first for offset in [*offsets, complete_end][1:]]
            steps, times, rows, usable = _decode_live_frames(
                sample, suffix=suffix, offsets=ends, n_atoms=n_atoms, pairs=pairs, step_ps=step_ps,
            ) if offsets else ([], [], [], [])
            stream.seek(base)
            unchanged = stream.read(len(data)) == data
            current = path.stat()
            if (not unchanged or _file_identity(current) != _file_identity(pin)
                    or current.st_size < pin.st_size
                    or (current.st_size == pin.st_size and current.st_mtime_ns != pin.st_mtime_ns)
                    or _file_stamp(topology.stat()) != _file_stamp(topology_pin)):
                return unavailable("the trajectory or topology changed while frames were measured")
    except (OSError, EOFError, ImportError, ValueError, RuntimeError) as error:
        return unavailable(str(error) or "a complete trajectory frame could not be decoded",
                           truncated=base > start_offset)

    lower = None
    if window is not None:
        lower = window.from_ps
        if window.last_ps is not None and times:
            lower = times[-1] - window.last_ps
    selected = 0 if lower is None else int(np.searchsorted(times, lower - 1e-9))
    sample_start = base + first
    older = sample_start > start_offset
    truncated = older and (lower is None or not times or lower <= times[0])
    cursor = base + offsets[usable[selected]] if selected < len(times) else sample_start
    result = {
        "available": selected < len(times), "steps": steps[selected:], "times_ps": times[selected:],
        "values": {label: [row[i] for row in rows[selected:]] for i, label in enumerate(pairs)},
        "unit": "Å", "pending": pending, "truncated": truncated, "count": len(times) - selected,
        "window": window.model_dump(exclude_none=True) if window is not None else None,
        "older_before_byte": cursor if cursor > start_offset else None,
        "last_step": steps[-1] if steps else None, "last_time_ps": times[-1] if times else None,
        "source": {
            "identity": f"{pin.st_dev}:{pin.st_ino}", "size_bytes": pin.st_size,
            "segment_start_byte": start_offset,
            "start_byte": sample_start, "end_byte": base + complete_end,
            "sample_digest": sha256(sample).hexdigest(),
            "last_source_change_at": datetime.fromtimestamp(pin.st_mtime_ns / 1e9, UTC).isoformat(),
            "bound_bytes": _LIVE_BYTES, "bound_frames": _LIVE_FRAMES,
            "frames_without_coordinates": len(offsets) - len(times),
        },
    }
    if not result["available"]:
        result["reason"] = ("no coordinate frame lies within the requested time window" if times
                            else "no complete coordinate frame is available")
    return result


def has_bonds(u) -> bool:
    try:
        return len(u.bonds) > 0
    except Exception:  # noqa: BLE001 — MDAnalysis raises its own NoDataError
        return False


def _hydrogen_facts(atoms, g2) -> dict:
    """How many hydrogens each selection holds, and how many its own residues carry: a
    distance from every atom of one side to the heavy atoms of the other is neither a
    heavy-atom distance nor an all-atom one, which the agent reads from these."""
    return {"selection_hydrogens": [_hydrogens(atoms), _hydrogens(g2)],
            "residue_hydrogens": [_hydrogens(atoms.residues.atoms),
                                  _hydrogens(g2.residues.atoms)]}


def _molecules(u, group):
    """The whole molecules (bonded fragments) the atoms of ``group`` belong to."""
    return u.atoms[np.isin(u.atoms.fragindices, np.unique(group.fragindices))]


def _hydrogens(group) -> int:
    """How many of a group's atoms are hydrogens, by element where the topology has them,
    else by name."""
    try:
        return int(sum(1 for e in group.elements if str(e).strip().upper() == "H"))
    except Exception:  # noqa: BLE001 — a topology without elements
        return int(sum(1 for n in group.names if str(n).lstrip("0123456789").startswith("H")))


def residue_numbers_refused(topology: Path, selections: list[str]) -> str:
    """Why ``selections`` cannot be read against ``topology``: an engine's view of the system
    numbered its residues anew (``engines/registry.py::view_changes``), so a residue number
    in a selection names the view's residue, not the deposit's. "" where the selections read
    as written."""
    from myrmidon.engines.registry import (
        RESIDUE_NUMBERS,
        renumbered_message,
        residue_number_selections,
        view_changes,
    )

    if RESIDUE_NUMBERS not in view_changes(topology):
        return ""
    raw = residue_number_selections(selections)
    return renumbered_message(topology.name, raw) if raw else ""


def _selection_error(selection: str, exc: Exception) -> str:
    hint = ""
    if "heavy" in selection.lower():
        hint = " (in MDAnalysis, select heavy atoms with 'not name H*', never 'heavy')"
    return f"invalid MDAnalysis selection {selection!r}: {exc}{hint}"


def measure_trajectory(ctx: ToolContext, params) -> TrajectoryMetric:
    """A trajectory metric, the series saved and its statistics computed by the harness. A
    run input the reader cannot take as a topology (one newer than it knows) is measured with
    its atoms and bonds as its engine writes them from the trajectory's first frame."""

    structure = resolve_in_ws(ctx, params.structure)
    try:
        universe(structure)
    except Exception as exc:  # noqa: BLE001 — reader failures need the engine fallback.
        trajectory = resolve_in_ws(ctx, params.trajectory)
        bonded = _with_bonds(ctx, structure, trajectory, ctx.workspace.stage("analysis"))
        notes = bonded.findings(str(trajectory))
        if bonded.value is not None:
            written = ctx.workspace.relpath(bonded.value)
            found = _analyze(ctx, params.model_copy(update={"structure": written}))
            found.notes = [*notes, Finding(
                id="TRAJECTORY_STRUCTURE_WRITTEN",
                message=f"{params.structure} cannot be read as a topology here: measured with "
                f"its atoms and bonds as its engine writes them, {written}"), *found.notes]
            return found
        return TrajectoryMetric(ok=False, metric=params.metric, notes=notes,
                                summary=f"the structure could not be read: {exc}")
    return _analyze(ctx, params)


def _with_bonds(ctx: ToolContext, run_input, trajectory, stage):
    """The run input's atoms and bonds from the trajectory's first frame, as the engine that
    reads it writes them, retaining evidence when no engine can."""
    from myrmidon.core.artifacts import fresh_path
    from myrmidon.engines.reading import Reading
    from myrmidon.engines.registry import adapter_owning

    engine = adapter_owning(run_input)
    if engine is None or engine.bonded_structure is None:
        read = Reading(None)
        read.skip("bonded_structure", str(run_input),
                  f"no engine here writes the bonds of {run_input.name}")
        return read
    return engine.bonded_structure(ctx, run_input, trajectory,
                                   fresh_path(stage / f"{run_input.stem}_bonded.pdb"))


def _analyze(ctx: ToolContext, params: TrajectoryRequest) -> TrajectoryMetric:
    try:
        import MDAnalysis  # noqa: F401 — its absence is the refusal below
    except ImportError:
        return TrajectoryMetric(
            ok=False,
            summary="MDAnalysis is not installed — install myrmidon[analysis]",
            metric=params.metric,
        )
    from MDAnalysis import transformations as trans

    stage = ctx.workspace.stage("analysis")
    structure = resolve_in_ws(ctx, params.structure)
    trajectory = resolve_in_ws(ctx, params.trajectory)
    u = universe(structure, trajectory)
    metric = params.metric

    def refuse(why: str) -> TrajectoryMetric:
        return TrajectoryMetric(ok=False, summary=why, metric=metric, axis=_AXIS[metric],
                                selection=params.selection)

    if metric in _PAIRED and not params.selection2:
        return refuse(f"{metric} needs selection2")
    if metric in _NAMED:
        return _named_atoms(ctx, params, u, structure, trajectory)
    renumbered = residue_numbers_refused(
        structure, [params.selection, params.selection2, params.fit_selection])
    if renumbered:
        return refuse(renumbered)
    try:
        atoms = u.select_atoms(params.selection)
    except Exception as exc:  # noqa: BLE001
        return refuse(_selection_error(params.selection, exc))
    if len(atoms) == 0:
        return refuse(f"selection matched no atoms ({params.selection!r})")
    g2 = None
    if metric in _PAIRED or (metric == "hydrogen_bonds" and params.selection2):
        try:
            g2 = u.select_atoms(params.selection2)
        except Exception as exc:  # noqa: BLE001
            return refuse(_selection_error(params.selection2, exc))
        if len(g2) == 0:
            return refuse(f"selection2 matched no atoms ({params.selection2!r})")
    # what each side of a pair holds, for reading the number
    facts = _hydrogen_facts(atoms, g2) if g2 is not None else {}
    n_total = len(u.trajectory)
    if params.reference_frame >= n_total:
        return refuse(f"reference_frame {params.reference_frame} is past the trajectory's "
                      f"{n_total} frames")

    # the frames analysed: an index window from the times asked for
    times = np.array([ts.time for ts in u.trajectory])
    inside = np.ones(n_total, dtype=bool)
    if params.start_ps is not None:
        inside &= times >= params.start_ps
    if params.stop_ps is not None:
        inside &= times <= params.stop_ps
    if not inside.any():
        return refuse(f"no frame between {params.start_ps} and {params.stop_ps} ps: the "
                      f"trajectory spans {times[0]:g} to {times[-1]:g} ps")
    start, stop = int(np.argmax(inside)), int(n_total - np.argmax(inside[::-1]))
    if metric == "hydrogen_bonds":
        return _hydrogen_bonds(ctx, params, u, atoms, g2, start, stop, stage, trajectory)
    if metric == "coordination_number":
        return _coordination_number(ctx, params, u, atoms, g2, start, stop, stage, trajectory)
    if metric == "donor_occupancy":
        return _donor_occupancy(ctx, params, u, atoms, g2, start, stop, stage, trajectory)

    # every frame is read through the same preprocessing, recorded as it is applied
    workflow, transformations = [], []
    fit_selection = reference = ""
    reference_time = None
    fit = None
    if metric in ("rmsd", "rmsf"):
        fit_selection = params.fit_selection or params.selection
        try:
            fit = u.select_atoms(fit_selection)
        except Exception as exc:  # noqa: BLE001
            return refuse(_selection_error(fit_selection, exc))
        if len(fit) == 0:
            return refuse(f"fit_selection matched no atoms ({fit_selection!r})")
    # a minimum distance is taken under the minimum image: whole molecules change nothing
    unwrap = params.unwrap and metric != "mindist"
    if params.unwrap and not unwrap:
        transformations.append("no unwrap: a minimum distance is taken under the minimum "
                               "image, whatever the box split")
    unbonded: list[Finding] = []
    if unwrap and not has_bonds(u):
        unwrap = False
        transformations.append(f"no unwrap: {params.structure} carries no bonds, so "
                               "molecules are measured as the box split them")
        unbonded.append(Finding(
            id="TRAJECTORY_NOT_MADE_WHOLE",
            message=f"{params.structure} carries no bonds: a molecule split across the box "
            "is measured split; name the run's .tpr (or a .pdb with CONECT records) as "
            "structure to make it whole", details={"structure": params.structure}))
    # the molecules measured, and those the fit is on: made whole, and — for a fit — the
    # fit group centred with the other molecules wrapped around it as whole molecules, so
    # a ligand is measured against the pocket it sits in, not a periodic image of it
    measured = atoms | g2 if g2 is not None else atoms
    groups = measured | fit if fit is not None else measured
    if unwrap:
        whole = _molecules(u, groups)
        workflow.append(trans.unwrap(whole))
        transformations.append(
            "unwrap: the molecules of the selection" + (" and the fit" if fit is not None
                                                        else "")
            + " made whole across periodic boundaries")
        if fit is not None:
            workflow += [trans.center_in_box(fit), trans.wrap(whole, compound="fragments")]
            transformations.append(f"centred on {fit_selection!r}, the measured molecules "
                                   "wrapped around it whole")
    if fit is not None:
        held = resolve_in_ws(ctx, params.reference_structure) \
            if params.reference_structure else trajectory
        try:
            ref = universe(structure, held)
        except Exception as exc:  # noqa: BLE001 — any reader failure is a file it cannot take
            return refuse(f"{params.reference_structure} cannot be read as {len(u.atoms)} "
                          f"atoms of {params.structure}: {exc}")
        ref_fit = ref.select_atoms(fit_selection)
        if unwrap and ref.dimensions is not None:
            ref_whole = _molecules(ref, ref.atoms[groups.indices])
            ref.trajectory.add_transformations(
                trans.unwrap(ref_whole), trans.center_in_box(ref_fit),
                trans.wrap(ref_whole, compound="fragments"))
        if params.reference_structure:
            ref.trajectory[0]
            reference = params.reference_structure
        else:
            ref.trajectory[params.reference_frame]
            reference_time = float(times[params.reference_frame])
            reference = (f"frame {params.reference_frame} "
                         f"(t = {times[params.reference_frame]:g} ps)")
        workflow.append(trans.fit_rot_trans(fit, ref_fit))
        transformations.append(f"superposition: translation and rotation fitted on "
                               f"{fit_selection!r} to {reference}")
    if workflow:
        u.trajectory.add_transformations(*workflow)

    if metric == "contacts":
        found = _contacts(ctx, params, u, atoms, g2, times, start, stop, stage, trajectory,
                          transformations)
        return found.model_copy(update={**facts, "notes": [*found.notes, *unbonded]})

    x: np.ndarray
    y: np.ndarray
    if metric == "rmsd":
        from MDAnalysis.analysis import rms

        # the frames are already superposed by the workflow; RMSD's own superposition would
        # fit on `selection`, not on fit_selection
        ref_atoms = ref.select_atoms(params.selection)
        frames = []
        for ts in u.trajectory[start:stop]:
            frames.append((ts.time, float(rms.rmsd(atoms.positions, ref_atoms.positions,
                                                   superposition=False))))
        x, y = np.array([f[0] for f in frames]), np.array([f[1] for f in frames])
    elif metric == "rmsf":
        from MDAnalysis.analysis import rms

        result = rms.RMSF(atoms).run(start=start, stop=stop)
        x = np.array(atoms.indices, dtype=float)
        y = result.results.rmsf
    elif metric == "rg":
        frames = [(ts.time, atoms.radius_of_gyration()) for ts in u.trajectory[start:stop]]
        x, y = np.array([f[0] for f in frames]), np.array([f[1] for f in frames])
    elif metric == "rdf":
        from MDAnalysis.analysis.rdf import InterRDF

        result = InterRDF(atoms, g2).run(start=start, stop=stop)
        x, y = result.results.bins, result.results.rdf
        transformations.append("minimum image: pair distances under the frame's periodic box")
    else:  # mindist
        from MDAnalysis.lib import distances as libdist

        frames = []
        for ts in u.trajectory[start:stop]:
            # Fast capped distance search first (15 A), falling back to full distance_array
            pairs, dists = libdist.capped_distance(
                atoms.positions, g2.positions, max_cutoff=15.0, box=ts.dimensions,
                return_distances=True,
            )
            if len(dists) > 0:
                dmin = float(dists.min())
            else:
                d = libdist.distance_array(atoms.positions, g2.positions, box=ts.dimensions)
                dmin = float(d.min())
            frames.append((ts.time, dmin))
        x, y = np.array([f[0] for f in frames]), np.array([f[1] for f in frames])
        transformations.append("minimum image: pair distances under the frame's periodic box")

    if y.size == 0:
        return refuse(f"no values: the trajectory is empty ({params.trajectory})")

    from myrmidon.core.artifacts import fresh_path

    axis = _AXIS[metric]
    n_frames = stop - start
    window = [float(times[start]), float(times[stop - 1])]
    out = fresh_path(stage / f"{trajectory.stem}_{metric}.npz")
    np.savez(out, **{axis: x, metric: y})
    over = (f"{len(y)} atoms" if axis == "atom_index" else f"{len(y)} bins"
            if axis == "r_angstrom" else f"{len(y)} frames")
    min_val = float(np.min(y))
    max_val = float(np.max(y))
    min_t = float(x[int(np.argmin(y))]) if axis == "time_ps" else None
    max_t = float(x[int(np.argmax(y))]) if axis == "time_ps" else None
    stats = f"mean {float(np.mean(y)):.3f}, min {min_val:.3f}, largest {max_val:.3f}"
    if axis == "time_ps":
        stats = (f"mean {float(np.mean(y)):.3f}, min {min_val:.3f} at {min_t:g} ps, "
                 f"largest {max_val:.3f} at {max_t:g} ps")
    if axis == "r_angstrom":
        stats = f"peak {max_val:.3f} at r = {float(x[int(np.argmax(y))]):.2f} Å"
    elif axis == "time_ps":
        stats += f", final {float(y[-1]):.3f}"
    found: dict = {}
    if axis == "time_ps":  # a time series: reduced as every series is, by its measurement
        found["series"] = {"": Series(time_ps=[float(v) for v in x],
                                      values=[float(v) for v in y])}
    elif axis == "atom_index":  # a profile over atoms: its own summary
        found["profile"] = {"mean": float(np.mean(y)), "min": min_val, "max": max_val,
                            **({"sd": float(np.std(y, ddof=1))} if len(y) > 1 else {})}
    else:  # a profile over distance: where its peak stands, and its height
        found["profile"] = {"peak_height": max_val,
                            "peak_position_a": float(x[int(np.argmax(y))])}
    return TrajectoryMetric(
        summary=f"{metric} of {params.selection!r}"
        + (f" with {params.selection2!r}" if g2 is not None else "")
        + (f", fitted on {fit_selection!r}" if metric in ("rmsd", "rmsf") else "")
        + f" over {over} ({n_frames} frames, "
        f"{window[0]:g}–{window[1]:g} ps): {stats}"
        + ("; " + "; ".join(transformations) if transformations else "; no preprocessing"),
        artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(out),
        frames=n_frames,
        **found,
        metric=metric,
        axis=axis,
        min_time_ps=min_t,
        max_time_ps=max_t,
        n_points=int(len(y)),
        n_frames=n_frames,
        time_window_ps=window,
        selection=params.selection,
        selection2=params.selection2 or None,
        fit_selection=fit_selection,
        reference=reference,
        reference_time_ps=reference_time,
        transformations=transformations,
        notes=unbonded,
        **facts,
    )


def _contacts(ctx: ToolContext, params: TrajectoryRequest, u, atoms, g2, times: np.ndarray,
              start: int, stop: int, stage, trajectory, transformations: list[str]
              ) -> Contacts:
    """Per-residue contact fraction between `atoms` and `g2` within `cutoff_angstrom`."""
    from MDAnalysis.lib import distances as libdist

    from myrmidon.core.artifacts import fresh_path
    from myrmidon.engines.structure.prepare import load_residue_map

    map_read = load_residue_map(ctx.workspace.root if ctx.workspace else None)
    res_map = map_read.value
    cutoff = params.cutoff_angstrom or CONTACT_ANGSTROM
    n_frames = stop - start
    counts: dict[int, int] = {}
    min_dists: dict[int, float] = {}
    resnames: dict[int, str] = {}
    for a in g2:
        resnames.setdefault(int(a.resid), str(a.resname))

    g2_resids = np.array([int(a.resid) for a in g2])
    for ts in u.trajectory[start:stop]:
        pairs, dists = libdist.capped_distance(
            atoms.positions, g2.positions, max_cutoff=cutoff,
            box=ts.dimensions, return_distances=True,
        )
        if len(pairs) == 0:
            continue
        hit_resids = g2_resids[pairs[:, 1]]
        for r in set(hit_resids.tolist()):
            counts[r] = counts.get(r, 0) + 1
        for (_, j), d in zip(pairs, dists, strict=False):
            r = int(g2_resids[j])
            if r not in min_dists or float(d) < min_dists[r]:
                min_dists[r] = float(d)

    rows = []
    for r in sorted(counts, key=lambda k: (-counts[k], k)):
        frac = round(counts[r] / max(n_frames, 1), 4)
        entry = {
            "resid": r,
            "resname": resnames.get(r, ""),
            "deposited": res_map.get(r, f"{resnames.get(r, '')}{r}"),
            "contact_fraction": frac,
            "min_distance_angstrom": round(min_dists[r], 3),
        }
        rows.append(entry)

    out = fresh_path(stage / f"{trajectory.stem}_contacts.npz")
    np.savez(
        out,
        resid=np.array([r["resid"] for r in rows], dtype=int),
        contact_fraction=np.array([r["contact_fraction"] for r in rows], dtype=float),
        min_distance_angstrom=np.array([r["min_distance_angstrom"] for r in rows], dtype=float),
    )
    window = [float(times[start]), float(times[stop - 1])]
    transformations.append(
        f"minimum image: contacts within {cutoff:g} Å under periodic box"
    )
    top_str = ", ".join(
        f"{r['deposited']} (resid {r['resid']}: {r['contact_fraction']*100:.0f}%)"
        for r in rows[:8]
    ) or "none"
    return Contacts(
        summary=f"contacts of {params.selection!r} with {params.selection2!r} within "
        f"{cutoff:g} Å over {n_frames} frames ({window[0]:g}–{window[1]:g} ps): "
        f"{len(rows)} contacting residue(s) — {top_str}",
        artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(out),
        frames=n_frames,
        value=float(len(rows)),
        notes=map_read.findings("residue map"),
        metric="contacts",
        axis="resid",
        n_points=len(rows),
        n_frames=n_frames,
        time_window_ps=window,
        selection=params.selection,
        transformations=transformations,
        contacts=rows,
    )


def _elements(group) -> list[str]:
    """Each atom's element: the topology's where it states them, else MDAnalysis's guess from
    the atom's name."""
    try:
        stated = [str(e).strip().upper() for e in group.elements]
    except Exception:  # noqa: BLE001 — a topology without elements
        stated = []
    if stated and all(stated):
        return stated
    from MDAnalysis.guesser.default_guesser import DefaultGuesser

    guess = DefaultGuesser(None).guess_atom_element
    return [str(guess(n)).upper() for n in group.names]


def _polar(group):
    """The atoms of ``group`` a hydrogen bond's donor or acceptor may be."""
    return group[[e in POLAR for e in _elements(group)]]


def _hydrogen_bonds(ctx: ToolContext, params: TrajectoryRequest, u, atoms, g2, start: int,
                    stop: int, stage, trajectory) -> HydrogenBonds:
    """Hydrogen bonds within ``atoms``, or between ``atoms`` and ``g2`` either way, over the
    frames [start, stop): each a donor–hydrogen bond of the topology, its donor and acceptor
    polar heavy atoms (``POLAR``) of the selections, within the donor–acceptor cutoff and at
    a D–H···A angle of the angle cutoff or more under the frame's periodic box, found by
    MDAnalysis's HydrogenBondAnalysis. A topology with no bonds is refused: a D–H bond is
    never guessed from a distance."""
    from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
    from MDAnalysis.lib.distances import calc_bonds

    from myrmidon.core.artifacts import fresh_path
    from myrmidon.engines.structure.prepare import load_residue_map

    def refuse(why: str, code: str = "") -> HydrogenBonds:
        return HydrogenBonds(ok=False, summary=why, code=code, metric="hydrogen_bonds",
                             axis="time_ps", selection=params.selection)

    if not has_bonds(u):
        return refuse(f"{params.structure} carries no bonds: a hydrogen bond's D–H bond is read "
                      "from the topology, never guessed from a distance; name the run's .tpr "
                      "(or a .pdb with CONECT records) as structure",
                      "MEASURE_TOPOLOGY_BONDS_REQUIRED")
    polar = _polar(atoms | g2 if g2 is not None else atoms)
    bonded = u.atoms[np.unique(np.concatenate([[], *(a.bonded_atoms.indices for a in polar)])
                               .astype(int))]
    hydrogens = bonded[[e == "H" for e in _elements(bonded)]]
    if not len(hydrogens) or not len(polar):
        return refuse(f"no polar hydrogen or no acceptor in {params.selection!r}"
                      + (f" and {params.selection2!r}" if g2 is not None else ""))
    cutoff = params.cutoff_angstrom or HBOND_ANGSTROM

    def index(group) -> str:
        return "index " + " ".join(str(i) for i in group)

    found = HydrogenBondAnalysis(
        u, hydrogens_sel=index(hydrogens.indices), acceptors_sel=index(polar.indices),
        between=[index(atoms.indices), index(g2.indices)] if g2 is not None else None,
        d_a_cutoff=cutoff, d_h_a_angle_cutoff=params.angle_cutoff_deg,
        update_selections=False).run(start=start, stop=stop)
    rows = found.results.hbonds  # frame, donor, hydrogen, acceptor, D–A (Å), D–H···A (deg)
    times = np.asarray(found.times, dtype=float)
    counts = np.asarray(found.count_by_time(), dtype=float)
    n_frames = stop - start
    # the H···A distance of each bond in each frame it holds
    ha = np.zeros(len(rows))
    for f in np.unique(rows[:, 0]).astype(int) if len(rows) else []:
        ts = u.trajectory[f]
        at = rows[:, 0] == f
        ha[at] = calc_bonds(u.atoms[rows[at, 2].astype(int)].positions,
                            u.atoms[rows[at, 3].astype(int)].positions, box=ts.dimensions)
    res_read = load_residue_map(ctx.workspace.root if ctx.workspace else None)

    def atom(i: int) -> dict:
        a = u.atoms[i]
        return {"residue": res_read.value.get(int(a.resid), f"{a.resname}{a.resid}"),
                "resid": int(a.resid), "name": str(a.name), "serial": i + 1}

    table = []
    keys = {tuple(int(v) for v in r[1:4]) for r in rows}
    for d, h, a in keys:
        held = (rows[:, 1] == d) & (rows[:, 2] == h) & (rows[:, 3] == a)
        table.append({"donor": atom(d), "hydrogen": atom(h), "acceptor": atom(a),
                      "occupancy": round(int(held.sum()) / max(n_frames, 1), 4),
                      "mean_da_angstrom": round(float(rows[held, 4].mean()), 3),
                      "mean_ha_angstrom": round(float(ha[held].mean()), 3),
                      "mean_dha_deg": round(float(rows[held, 5].mean()), 1)})
    table.sort(key=lambda r: (-r["occupancy"], r["donor"]["serial"], r["acceptor"]["serial"]))
    out = fresh_path(stage / f"{trajectory.stem}_hydrogen_bonds.npz")
    np.savez(out, time_ps=times, hydrogen_bonds=counts,
             **{f"{role}_serial": np.array([r[role]["serial"] for r in table], dtype=int)
                for role in ("donor", "hydrogen", "acceptor")},
             **{k: np.array([r[k] for r in table], dtype=float)
                for k in ("occupancy", "mean_da_angstrom", "mean_ha_angstrom", "mean_dha_deg")})
    window = [float(times[0]), float(times[-1])]
    listed = ", ".join(f"{r['donor']['residue']} {r['donor']['name']}→{r['acceptor']['residue']} "
                       f"{r['acceptor']['name']} {r['occupancy'] * 100:.0f}%"
                       for r in table[:8]) or "none"
    return HydrogenBonds(
        summary=f"hydrogen_bonds of {params.selection!r}"
        + (f" with {params.selection2!r}" if g2 is not None else "")
        + f" (D–A ≤ {cutoff:g} Å, D–H···A ≥ {params.angle_cutoff_deg:g}°) over {n_frames} "
        f"frames ({window[0]:g}–{window[1]:g} ps): {len(table)} bond(s) — {listed}",
        artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(out), frames=n_frames,
        series={"": Series(time_ps=[float(v) for v in times], values=[float(v) for v in counts])},
        notes=res_read.findings("residue map"), metric="hydrogen_bonds", axis="time_ps",
        n_points=n_frames, n_frames=n_frames, time_window_ps=window,
        selection=params.selection, selection2=params.selection2 or None,
        transformations=["minimum image: donor–acceptor distances and D–H···A angles under "
                         "the frame's periodic box"],
        hbonds=table)


def _within(u, atoms, group, keys: np.ndarray, cutoff: float, start: int, stop: int
            ) -> tuple[list[float], list[np.ndarray]]:
    """The time of each frame of [start, stop), and in each the distinct ``keys`` (one per
    atom of ``group``: its residue copy, or itself) of the atoms of ``group`` within
    ``cutoff`` Å of an atom of ``atoms`` under the frame's periodic box (minimum image)."""
    from MDAnalysis.lib.distances import capped_distance

    times, within = [], []
    for ts in u.trajectory[start:stop]:
        pairs = capped_distance(atoms.positions, group.positions, max_cutoff=cutoff,
                                box=ts.dimensions, return_distances=False)
        within.append(np.unique(keys[pairs[:, 1]]) if len(pairs) else np.array([], dtype=int))
        times.append(float(ts.time))
    return times, within


def _coordination_number(ctx: ToolContext, params: TrajectoryRequest, u, atoms, g2,
                         start: int, stop: int, stage, trajectory) -> CoordinationNumber:
    """In each frame of [start, stop), how many molecules of ``g2`` — each residue copy by
    its own ``resindex``, so waters or ions sharing a residue number count apart — have an
    atom within ``cutoff_angstrom`` of an atom of ``atoms`` under the frame's periodic box;
    and the fraction of frames each was."""
    from myrmidon.core.artifacts import fresh_path
    from myrmidon.engines.structure.prepare import load_residue_map

    cutoff = params.cutoff_angstrom
    if cutoff is None:
        return CoordinationNumber(
            ok=False, metric="coordination_number", axis="time_ps", selection=params.selection,
            summary="coordination_number needs cutoff_angstrom: the coordination shell's "
            "radius, the first minimum of the rdf of the reference about the target")
    held: dict[int, int] = {}
    times, within = _within(u, atoms, g2, g2.resindices, cutoff, start, stop)
    for near in within:
        for r in near.tolist():
            held[r] = held.get(r, 0) + 1
    counts = [float(len(near)) for near in within]
    n_frames = stop - start
    res_read = load_residue_map(ctx.workspace.root if ctx.workspace else None)
    rows = []
    for r in sorted(held, key=lambda k: (-held[k], k)):
        res = u.residues[r]
        rows.append({"residue": res_read.value.get(int(res.resid), f"{res.resname}{res.resid}"),
                     "resid": int(res.resid), "first_serial": int(res.atoms.indices[0]) + 1,
                     "occupancy": round(held[r] / max(n_frames, 1), 4)})
    out = fresh_path(stage / f"{trajectory.stem}_coordination_number.npz")
    np.savez(out, time_ps=np.array(times), coordination_number=np.array(counts),
             first_serial=np.array([r["first_serial"] for r in rows], dtype=int),
             occupancy=np.array([r["occupancy"] for r in rows], dtype=float))
    window = [times[0], times[-1]]
    listed = ", ".join(f"{r['residue']} (atom {r['first_serial']}): {r['occupancy'] * 100:.0f}%"
                       for r in rows[:8]) or "none"
    return CoordinationNumber(
        summary=f"coordination_number of {params.selection!r} by {params.selection2!r} within "
        f"{cutoff:g} Å over {n_frames} frames ({window[0]:g}–{window[1]:g} ps): {len(rows)} "
        f"distinct coordinator(s) — {listed}",
        artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(out), frames=n_frames,
        series={"": Series(time_ps=times, values=counts)},
        notes=res_read.findings("residue map"), metric="coordination_number", axis="time_ps",
        n_points=n_frames, n_frames=n_frames, time_window_ps=window,
        selection=params.selection, selection2=params.selection2,
        transformations=[f"minimum image: atoms within {cutoff:g} Å under the frame's periodic "
                         "box"],
        unique_coordinators=len(rows), coordinators=rows[:20])


def _donor_occupancy(ctx: ToolContext, params: TrajectoryRequest, u, atoms, g2,
                     start: int, stop: int, stage, trajectory) -> DonorOccupancy:
    """The fraction of the frames of [start, stop) each candidate donor of ``g2`` — its atoms
    of ``element``, else its polar atoms (``POLAR``) — is within ``cutoff_angstrom`` of an
    atom of ``atoms`` under the frame's periodic box: each atom a donor of its own, or each
    residue copy (by ``resindex``, so waters sharing a residue number count apart) one donor
    of all its candidates. Each donor ever within the cutoff has a series of 1 in the frames
    it is and 0 in the others, so the series' mean is its occupancy."""
    from myrmidon.core.artifacts import fresh_path
    from myrmidon.engines.structure.prepare import load_residue_map

    element = params.element.strip().upper() if params.element else None
    identity = params.identity

    def refuse(why: str) -> DonorOccupancy:
        return DonorOccupancy(ok=False, summary=why, metric="donor_occupancy", axis="time_ps",
                              selection=params.selection, identity=identity, element=element)

    cutoff = params.cutoff_angstrom
    if cutoff is None:
        return refuse("donor_occupancy needs cutoff_angstrom: the distance a bound donor sits "
                      "within, the first minimum of the rdf of the donors about the target")
    donors = g2[[e == element for e in _elements(g2)]] if element else _polar(g2)
    if not len(donors):
        return refuse(f"no {element or 'polar'} atom in {params.selection2!r}")
    keys = donors.indices if identity == "atom" else donors.resindices
    times, within = _within(u, atoms, donors, keys, cutoff, start, stop)
    seen = np.unique(np.concatenate([np.array([], dtype=int), *within])).astype(int)
    held = np.array([np.isin(seen, near) for near in within], dtype=float).reshape(
        len(within), len(seen))
    occupancy = held.mean(axis=0) if len(within) else np.zeros(len(seen))
    order = sorted(range(len(seen)), key=lambda k: (-occupancy[k], int(seen[k])))
    res_read = load_residue_map(ctx.workspace.root if ctx.workspace else None)
    rows, labels = [], []
    for k in order:
        key = int(seen[k])
        res = u.atoms[key].residue if identity == "atom" else u.residues[key]
        residue = res_read.value.get(int(res.resid), f"{res.resname}{res.resid}")
        row = {"residue": residue, "resid": int(res.resid),
               **({"name": str(u.atoms[key].name), "serial": key + 1} if identity == "atom"
                  else {"serial": int(res.atoms.indices[0]) + 1}),
               "occupancy": round(float(occupancy[k]), 4)}
        rows.append(row)
        labels.append(f"{residue}:{row['name']}" if identity == "atom" else residue)
    # residue copies sharing a label (waters of one residue number) are told apart by serial
    labels = [f"{label}@{row['serial']}" if labels.count(label) > 1 else label
              for label, row in zip(labels, rows, strict=True)]
    n_frames = stop - start
    out = fresh_path(stage / f"{trajectory.stem}_donor_occupancy.npz")
    # a column per donor, under the label its series is read by
    np.savez(out, time_ps=np.array(times), donor_occupancy=held[:, order],
             donor=np.array(labels, dtype=str),
             serial=np.array([r["serial"] for r in rows], dtype=int),
             occupancy=np.array([r["occupancy"] for r in rows], dtype=float))
    window = [times[0], times[-1]]
    listed = ", ".join(f"{label}: {r['occupancy'] * 100:.0f}%"
                       for label, r in zip(labels[:8], rows, strict=False)) or "none"
    return DonorOccupancy(
        summary=f"donor_occupancy of {params.selection!r} by the {element or 'polar'} atoms of "
        f"{params.selection2!r}, each {identity} a donor, within {cutoff:g} Å over {n_frames} "
        f"frames ({window[0]:g}–{window[1]:g} ps): {len(rows)} donor(s) — {listed}",
        artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(out), frames=n_frames,
        series={label: Series(time_ps=times, values=[float(v) for v in held[:, k]])
                for label, k in zip(labels, order, strict=True)},
        notes=res_read.findings("residue map"), metric="donor_occupancy", axis="time_ps",
        n_points=n_frames, n_frames=n_frames, time_window_ps=window,
        selection=params.selection, selection2=params.selection2,
        transformations=[f"minimum image: atoms within {cutoff:g} Å under the frame's periodic "
                         "box"],
        identity=identity, element=element, donors=rows)


def _combined(d: np.ndarray, how: str | None) -> np.ndarray:
    """The pairs' distances (frames × pairs) as one column per frame: the first pair's minus
    the second's, or the smallest; as they are for none."""
    if how == "difference":
        return (d[:, 0] - d[:, 1])[:, None]
    return d.min(axis=1)[:, None] if how == "minimum" else d


def _pair_distances(first: np.ndarray, second: np.ndarray, *, box) -> np.ndarray:
    from MDAnalysis.lib.distances import calc_bonds

    return calc_bonds(first, second, box=box)


def _tuple_series(u, metric: str, tuples: dict[str, tuple[int, ...]], start: int = 0,
                  stop: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(times, values frames × tuples): each pair's distance in Å, each triple's angle at its
    middle atom in [0, 180] deg, each quadruple's dihedral in [-180, 180] deg, under the
    frame's periodic box (minimum image)."""
    from MDAnalysis.lib import distances

    _, name, angular = _NAMED[metric]
    measure = _pair_distances if metric == "pair_distance" else getattr(distances, name)
    width = len(next(iter(tuples.values())))
    groups = [u.atoms[[atoms[k] - 1 for atoms in tuples.values()]] for k in range(width)]
    times, rows = [], []
    for ts in u.trajectory[start:stop]:
        times.append(ts.time)
        rows.append(measure(*(g.positions for g in groups), box=ts.dimensions))
    values = np.array(rows).reshape(len(rows), len(tuples))
    return np.array(times), np.degrees(values) if angular else values


def _named_atoms(ctx: ToolContext, params: TrajectoryRequest, u, structure, trajectory
                 ) -> TrajectoryMetric:
    """Named atom tuples per frame, a series per label; pairs also against a reference
    ensemble when one is given."""

    from myrmidon.core.artifacts import fresh_path

    metric = params.metric
    field = _NAMED[metric][0]
    tuples = getattr(params, field)
    unit = "Å" if metric == "pair_distance" else "deg"

    def refuse(why: str) -> TrajectoryMetric:
        return TrajectoryMetric(ok=False, summary=why, metric=metric, axis="time_ps")

    if not tuples:
        return refuse(f"{metric} needs {field}: label -> its atoms")
    how = params.combine
    if how and (len(tuples) != 2 if how == "difference" else len(tuples) < 2):
        return refuse(f"a {how} of pair distances is of "
                      + ("two pairs" if how == "difference" else "two or more pairs")
                      + f", not {len(tuples)}")
    n_atoms = len(u.atoms)
    bad = sorted({i for atoms in tuples.values() for i in atoms if not 1 <= i <= n_atoms})
    if bad:
        return refuse(f"atom serial(s) {bad} outside 1..{n_atoms} of {params.structure}")
    times = np.array([ts.time for ts in u.trajectory])
    inside = np.ones(len(times), dtype=bool)
    if params.start_ps is not None:
        inside &= times >= params.start_ps
    if params.stop_ps is not None:
        inside &= times <= params.stop_ps
    if not inside.any():
        return refuse(f"no frame between {params.start_ps} and {params.stop_ps} ps")
    start, stop = int(np.argmax(inside)), int(len(times) - np.argmax(inside[::-1]))
    t, d = _tuple_series(u, metric, tuples, start, stop)
    labels = [f"pair_{how}"] if how else list(tuples)
    d = _combined(d, how)
    arrays = {"time_ps": t, metric: d, field: np.array(labels)}
    series = {label: Series(time_ps=[float(v) for v in t], values=[float(v) for v in d[:, k]])
              for k, label in enumerate(labels)}
    stage = ctx.workspace.stage("analysis")
    shared = {"series": series, "metric": metric, "axis": "time_ps", "n_frames": len(t),
              "frames": len(t), "n_points": len(t),
              "time_window_ps": [float(t[0]), float(t[-1])],
              "transformations": [f"minimum image: {field} under the frame's periodic box"]}
    if metric != "pair_distance":
        out = fresh_path(stage / f"{trajectory.stem}_{metric}.npz")
        np.savez(out, **arrays)
        listed = "; ".join(f"{label} final {d[-1, k]:.1f}" for k, label in enumerate(labels))
        return TrajectoryMetric(
            summary=f"{metric} over {len(t)} frames ({t[0]:g}–{t[-1]:g} ps), {unit}: {listed}",
            artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
            series_file=ctx.workspace.relpath(out), **shared)
    stats = {label: {"mean": float(d[:, k].mean()), "std": float(d[:, k].std())}
             for k, label in enumerate(labels)}
    mae = None
    if params.reference:
        ref_u = universe(structure, resolve_in_ws(ctx, params.reference))
        _, r = _tuple_series(ref_u, metric, tuples)
        r = _combined(r, how)
        for k, label in enumerate(labels):
            stats[label]["reference_mean"] = float(r[:, k].mean())
            stats[label]["reference_std"] = float(r[:, k].std())
            stats[label]["difference"] = stats[label]["mean"] - stats[label]["reference_mean"]
        mae = float(np.mean([abs(s["difference"]) for s in stats.values()]))
        arrays.update(reference_mean=r.mean(axis=0), reference_std=r.std(axis=0))
    out = fresh_path(stage / f"{trajectory.stem}_pair_distance.npz")
    np.savez(out, **arrays)
    listed = "; ".join(
        f"{label} {s['mean']:.3f} ± {s['std']:.3f}"
        + (f" (reference {s['reference_mean']:.3f}, {s['difference']:+.3f})"
           if "difference" in s else "") for label, s in stats.items())
    return PairDistances(
        summary=f"pair_distance over {len(t)} frames ({t[0]:g}–{t[-1]:g} ps), Å: {listed}"
        + (f"; mean absolute difference from the reference {mae:.3f} Å" if mae is not None
           else ""),
        artifacts=[ArtifactRef.from_path(out, "data", root=ctx.workspace.root)],
        series_file=ctx.workspace.relpath(out),
        values={"mean absolute difference from the reference": mae} if mae is not None else {},
        pairs=stats, mae=mae, **shared,
    )
