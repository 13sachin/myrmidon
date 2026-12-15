"""A force-matching reference dataset as MiMiC writes it and MiMiCPy reads it: the coupled
runs' reference forces converted, pooled with their trajectories frame for frame, held to the
checks a fit needs before any parameter moves, split into contiguous training and held-out
blocks (or, under a grouped split, training and selection blocks, the final groups written
to a sealed pair of their own), and the parent force field's errors on it.

MiMiCPy's HDF5 holds one group per configuration (``config_<i>/atoms``) whose rows carry the
CPMD atom id, the region (1 for QM), coordinates in bohr, forces in Ha/bohr, the potential and
field at the short-range MM atoms and the Hirshfeld charge (mimicpy/scripts/fmdata.py). It is
read here with h5py, MiMiCPy's own dependency: no other library reads that layout. The QM
region's atoms, their order in CPMD and in the topology, and the electrostatic errors are
MiMiCPy's own (``QMRegion``, ``build_fm_to_top_order``, ``compute_sd``).
"""

from __future__ import annotations

import contextlib
import math
import re
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from myrmidon.core.artifacts import ArtifactRef, sha256_cached
from myrmidon.core.fitting import DatasetSummary, ForceErrors, ReferenceGroup, ResidualGroup
from myrmidon.core.observation import Observation
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.fitting import DatasetRequest, DatasetSource, ReferenceState, split_leaks
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.mimic.cpmd_deck import find_block, value_line
from myrmidon.engines.mimic.cpmd_input import (
    NO_VACUUM_BOHR,
    QM_CELL_NO_VACUUM,
    QM_CELL_TIGHT,
    TIGHT_VACUUM_BOHR,
    parse_cpmd,
)
from myrmidon.engines.mimic.diagnostics import parse_wavefunction_optimisation
from myrmidon.engines.mimic.job import partner_engine
from myrmidon.engines.mimic.qm_region import mimicpy_bin
from myrmidon.engines.partner import IsolationRequest, RerunRequest

#: the method whose values every check and default here reads
METHOD = "mimic_force_matching"
#: the subcommands a dataset needs of mimicpy
NEEDS = ("json2h5", "fmcheck")
_CRITERION = re.compile(r"CONVERGENCE CRITERIA FOR WAVEFUNCTION OPTIMIZATION:\s*(\S+)")
_REPORT = re.compile(r"^\s*(status|aligned \(index\)|remapped \(coord\)|dropped \(no twin\))"
                     r"\s*:\s*(\S+)", re.M)


def method() -> dict[str, Any]:
    """The force-matching method's values, by name."""
    from myrmidon.knowledge.methods import MethodStore

    return {k: v.value for k, v in MethodStore.builtin().get(METHOD).parameters.items()}


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """MiMiCPy's library prints as it reads; a tool server's stdout is its transport."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def refuse(code: str, message: str, suggestion: str = "") -> Refused:
    return Refused([Precondition(id=code, message=message, suggestion=suggestion)])


@dataclass
class Region:
    """The QM region as MiMiCPy reads it from a topology and its selection: each QM atom's
    topology ordinal (1-based, in selection order) with its label, element, molecule, atom
    type, parent charge and boundary flag, the covalent bonds among them, and which are
    solvent."""

    qm: Any  # mimicpy QMRegion
    ids: list[int]
    labels: list[str]
    elements: list[str]
    molecules: list[str]
    types: list[str]
    charges: np.ndarray
    bound: list[bool]
    bonds: list[tuple[int, int]]
    solvent: set[int]

    def roles(self, target: list[str], reset_bonds: int) -> dict[str, list[int]]:
        """QM atom positions by topological role: the fitted molecules' heavy atoms and
        hydrogens, the atoms within ``reset_bonds`` of a covalent boundary, and QM solvent
        and other QM molecules whose parameters stay the parent's. A role no atom plays is
        absent."""
        fitted = set(target) or {m for i, m in enumerate(self.molecules) if i not in self.solvent}
        depth = self.depth()
        out: dict[str, list[int]] = {}
        for i, molecule in enumerate(self.molecules):
            if i in self.solvent:
                role = "pinned_solvent"
            elif molecule not in fitted:
                role = "pinned_spectators"
            elif i in depth and depth[i] <= reset_bonds:
                role = "boundary_buffer"
            else:
                role = "target_hydrogen" if self.elements[i] == "H" else "target_heavy"
            out.setdefault(role, []).append(i)
        return out

    def depth(self, limit: int = 4) -> dict[int, int]:
        """QM atom position -> bonds from the nearest boundary atom, within ``limit``."""
        import networkx

        graph = networkx.Graph(self.bonds)
        graph.add_nodes_from(range(len(self.ids)))
        found: dict[int, int] = {}
        for start in (i for i, b in enumerate(self.bound) if b):
            for atom, d in networkx.single_source_shortest_path_length(graph, start,
                                                                       limit).items():
                found[atom] = min(d, found.get(atom, d))
        return found

    def groups(self, roles: dict[str, list[int]]) -> dict[str, list[int]]:
        """Every group a residual is reported over: each role, each component, each atom
        type."""
        out = dict(roles)
        for key, values in (("component", self.molecules), ("atomtype", self.types)):
            for i, value in enumerate(values):
                out.setdefault(f"{key}:{value}", []).append(i)
        return out


def read_region(ctx: ToolContext, topology: Path, structure: Path, selection: Path) -> Region:
    """The QM region of a topology and its selection file, as MiMiCPy reads it."""
    from mimicpy.force_matching import QMRegion

    data = ctx.engines.get("gromacs")
    with _quiet():
        qm = QMRegion(str(topology), str(structure),
                      gmxdata=data.data_dir if data is not None else None)
        qm.setup_qm_region(selection, None)
        labels = list(qm.qm_atom_labels())
    atoms = qm.qm_atoms
    bonds = [tuple(b["atoms"]) for b in qm.qm_interactions["bonds"] if not b["involves_mm"]]
    return Region(qm=qm, ids=[int(i) for i in atoms.index], labels=labels,
                  elements=[str(e) for e in atoms["element"]],
                  molecules=[str(m) for m in atoms["mol"]],
                  types=[str(t) for t in atoms["type"]],
                  charges=np.asarray(atoms["charge"], dtype=float),
                  bound=[bool(b) for b in atoms["is_bound"]], bonds=bonds,
                  solvent=set(qm.solvent_atom_indices))


def reference_forces(h5: Path, region: Region) -> np.ndarray:
    """Every configuration's QM forces, kJ mol^-1 nm^-1, in the topology's QM order."""
    import h5py
    from mimicpy.force_matching.frame_consistency import build_fm_to_top_order
    from mimicpy.scripts.fmdata import FMDataset
    from mimicpy.utils import units

    with _quiet():
        order = build_fm_to_top_order(FMDataset(h5), region.qm, 0)
    with h5py.File(h5, "r") as f:
        frames = [f[f"config_{i}"]["atoms"] for i in range(len(f))]
        return np.array([rows["force"][rows["region"][:] == 1][order] for rows in frames]
                        ) * units.H5_FORCE


def classical_forces(structure: Path, trajectory: Path, ids: list[int]) -> np.ndarray:
    """Every frame's classical forces on the QM atoms, kJ mol^-1 nm^-1, read by MDAnalysis."""
    import MDAnalysis as mda
    from mimicpy.utils import units

    universe = mda.Universe(str(structure), str(trajectory))
    rows = np.asarray(ids) - 1
    return np.array([universe.atoms.forces[rows] for _ in universe.trajectory]) * units.MDA_FORCE


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(x ** 2, axis=-1)))) if x.size else 0.0


def force_errors(reference: np.ndarray, classical: np.ndarray, frames: list[int],
                 groups: dict[str, list[int]]) -> ForceErrors | None:
    """RMS(F_ref - F_MM) over ``frames``, absolute and relative to RMS(F_ref), in all and over
    each group of QM atom positions; None over no frames."""
    if not frames:
        return None
    ref, diff = reference[frames], reference[frames] - classical[frames]

    def row(name: str, atoms: list[int]) -> ResidualGroup:
        scale = _rms(ref[:, atoms])
        return ResidualGroup(group=name, atoms=len(atoms), force_rmse=_rms(diff[:, atoms]),
                             relative_force_rmse=_rms(diff[:, atoms]) / scale if scale else 0.0)

    whole = row("all", list(range(reference.shape[1])))
    return ForceErrors(frames=len(frames), force_rmse=whole.force_rmse,
                       relative_force_rmse=whole.relative_force_rmse,
                       groups=[row(name, atoms) for name, atoms in groups.items()])


def electrostatic_errors(h5: Path, region: Region, charges: np.ndarray,
                         frames: list[int]) -> tuple[float | None, float | None]:
    """(sigma_V, sigma_E): the relative RMS errors of the potential and the field the QM
    atoms' point ``charges`` give at the short-range MM atoms against the reference, over
    ``frames`` (MiMiCPy's ``compute_sd``); (None, None) over no frames."""
    from mimicpy.force_matching import compute_sd, get_configurations
    from mimicpy.scripts.fmdata import FMDataset

    if not frames:
        return None, None
    with _quiet():
        configurations = get_configurations(FMDataset(h5), min(frames), max(frames) + 1, 1,
                                            region.qm)
        chosen = [configurations[i - min(frames)] for i in frames]
        sigma_v, sigma_e = compute_sd(np.asarray(charges, float), chosen)
    return float(sigma_v), float(sigma_e)


@dataclass
class _Source:
    """A source's pieces as converted, and its frames by the role they play, numbered over
    the pieces in order."""

    pieces: list[tuple[Path, Path]]
    counts: list[int]
    picked: dict[str, list[int]]
    weight: float
    cpmd_input: Path | None
    logs: list[Path]
    #: the SHA-256 of each of its reference files as named
    content: set[str]
    max_scf_criterion_au: float | None = None

    def locate(self, frame: int) -> tuple[Path, Path, int]:
        """(the piece's reference, its trajectory, the frame's index in the piece)."""
        for (h5, trajectory), n in zip(self.pieces, self.counts, strict=True):
            if frame < n:
                return h5, trajectory, frame
            frame -= n
        raise IndexError(frame)


def _converted(ctx: ToolContext, reference: Path, out: Path) -> Path:
    """The reference converted to HDF5 by ``mimicpy json2h5`` (an HDF5 one is taken as is)."""
    if reference.suffix == ".h5":
        return reference
    proc = process.run(ctx, "mimicpy", [mimicpy_bin(ctx), "json2h5", "-i", reference, "-o", out],
                       out.parent)
    if proc.returncode != 0 or not out.is_file():
        raise refuse("FM_REFERENCE_UNREAD", f"mimicpy json2h5 could not convert "
                     f"{reference.name}: {(proc.stdout + proc.stderr).strip()[-400:]}")
    return out


def _counts(h5: Path, trajectory: Path, structure: Path) -> tuple[int, int]:
    import h5py
    import MDAnalysis as mda

    with h5py.File(h5, "r") as f:
        configs = sum(k.startswith("config_") for k in f)
    return configs, len(mda.Universe(str(structure), str(trajectory)).trajectory)


def _split(n: int, source: DatasetSource, fraction: float, role: str = ""
           ) -> dict[str, list[int]]:
    """One source's frames by role: its frames after the burn-in at its stride, up to its
    end; all of them in its group's ``role``, else the trailing contiguous block held out
    (all of them for a held-out source) and the rest training."""
    frames = list(range(source.burn_in_frames, min(n, source.end_frame or n), source.stride))
    if role or source.held_out:
        return {role or "held_out": frames}
    held = math.ceil(fraction * len(frames)) if len(frames) > 1 else 0
    return {"training": frames[:len(frames) - held], "held_out": frames[len(frames) - held:]}


def _pool(sources: list[_Source], roles: tuple[str, ...], structure: Path, h5: Path,
          trajectory: Path) -> tuple[dict[str, int], dict[str, float]]:
    """One HDF5 reference and one trajectory holding every source's frames of each of
    ``roles`` in turn, index-aligned: (role -> its frames' count, pooled frame -> weight for
    frames whose weight is not one)."""
    import h5py
    import MDAnalysis as mda

    picks = [(s, i) for role in roles for s in sources for i in s.picked.get(role, [])]
    weights = {str(j): s.weight for j, (s, _) in enumerate(picks) if s.weight != 1}
    located = [s.locate(i) for s, i in picks]
    with h5py.File(h5, "w") as out:
        for j, (piece, _, i) in enumerate(located):
            with h5py.File(piece, "r") as src:
                src.copy(src[f"config_{i}"], out, name=f"config_{j}")
    universes = {t: mda.Universe(str(structure), str(t)) for _, t, _ in located}
    with mda.Writer(str(trajectory), next(iter(universes.values())).atoms.n_atoms) as writer:
        for _, t, i in located:
            universes[t].trajectory[i]
            writer.write(universes[t].atoms)
    return {role: sum(len(s.picked.get(role, [])) for s in sources) for role in roles}, weights


def _aligned(ctx: ToolContext, request_files: dict[str, Path], h5: Path, trajectory: Path,
             tolerance: float) -> None:
    """``mimicpy fmcheck`` on the pooled pair: every reference configuration is the
    trajectory frame of its index, or the dataset is refused as
    ``FM_FRAME_ALIGNMENT_MISMATCH`` (a frame dropped or appended twice shifts every pairing
    after it)."""
    f = request_files
    proc = process.run(ctx, "mimicpy", [
        mimicpy_bin(ctx), "fmcheck", "-top", f["topology"], "-coords", f["coords"], "-sele",
        f["selection"], "-fmdata", h5, "-trr", trajectory, "-tol", tolerance], h5.parent)
    report = dict(_REPORT.findall(proc.stdout))
    if proc.returncode != 0 or report.get("status") != "ok":
        said = (f"status {report['status']}: {report.get('aligned (index)')} aligned by index, "
                f"{report.get('remapped (coord)')} found at another index, "
                f"{report.get('dropped (no twin)')} without a twin" if "status" in report
                else (proc.stderr or proc.stdout).strip()[-400:])
        raise refuse("FM_FRAME_ALIGNMENT_MISMATCH",
                     f"the reference and its trajectory are not the same frames in the same "
                     f"order ({said})", "pool runs whose reference and trajectory were written "
                     "at the same steps; mimicpy fmcheck -o writes an aligned pair")


def _cell_bohr(sections: dict) -> tuple[float, float, float] | None:
    """The QM cell's edges in bohr from &SYSTEM CELL: a and the ratios b/a, c/a, or the
    edges themselves with ABSOLUTE; None where the input states them otherwise."""
    block = find_block(sections, "SYSTEM", "CELL")
    words = (value_line(sections, "SYSTEM", "CELL") or "").split()
    if block is None or len(words) < 3 or find_block(sections, "SYSTEM", "ANGSTROM"):
        return None
    a, b, c = (float(w) for w in words[:3])
    return (a, b, c) if "ABSOLUTE" in block.lines[0].upper() else (a, a * b, a * c)


def _source_findings(s: _Source) -> list[Finding]:
    """Record the SCF criterion and constraints, refusing an unconverged reference."""
    found: list[Finding] = []
    criteria = []
    for log in (p for p in s.logs if p.is_file()):
        text = log.read_text(errors="replace")
        if parse_wavefunction_optimisation(text).get("wavefunction_converged") is False:
            raise refuse("FM_SCF_UNCONVERGED", f"{log.name} reports a wavefunction that did "
                         "not converge: its reference forces are those of an unconverged "
                         "wavefunction", "rerun the reference with more SCF iterations")
        criteria += [float(c.replace("D", "E")) for c in _CRITERION.findall(text)]
    s.max_scf_criterion_au = max(criteria, default=None)
    if s.cpmd_input is not None and s.cpmd_input.is_file():
        sections = parse_cpmd(s.cpmd_input.read_text(errors="replace"))
        if find_block(sections, "ATOMS", "CONSTRAINTS") is not None:
            found.append(Finding(
                id="FM_QM_BONDS_CONSTRAINED", message=f"{s.cpmd_input.name} constrains QM "
                "atoms: a constrained bond's stretching leaves no force to fit",
                suggestion="exclude the constrained bonds from a bonded fit"))
    return found


def _vacuum(sources: list[_Source], h5: Path) -> float | None:
    """The least distance of a QM atom of any pooled frame from the QM cell's walls, bohr."""
    import h5py

    cells = [c for s in sources if s.cpmd_input is not None and s.cpmd_input.is_file()
             if (c := _cell_bohr(parse_cpmd(s.cpmd_input.read_text(errors="replace"))))]
    if not cells or len(set(cells)) != 1:
        return None
    edges = np.array(cells[0])
    with h5py.File(h5, "r") as f:
        qm = [rows["coordinate"][rows["region"][:] == 1] for rows in (f[k]["atoms"] for k in f)]
    return min(float(np.min(np.minimum(x, edges - x))) for x in qm)


def _electronic_state(cpmd_input: Path | None) -> tuple[int, int] | None:
    """(QM charge, spin multiplicity) a CPMD input computes, from &SYSTEM CHARGE and
    MULTIPLICITY (a singlet where it states none); None without an input."""
    if cpmd_input is None or not cpmd_input.is_file():
        return None
    sections = parse_cpmd(cpmd_input.read_text(errors="replace"))
    charge = value_line(sections, "SYSTEM", "CHARGE")
    multiplicity = value_line(sections, "SYSTEM", "MULTIPLICITY")
    return (round(float(charge)) if charge else 0,
            round(float(multiplicity)) if multiplicity else 1)


def _state_checked(sources: list[_Source], required: ReferenceState | None
                   ) -> tuple[int, int] | None:
    """The one electronic state every source's reference was computed in, held to the
    design's multiplicity; refused as ``FM_ELECTRONIC_STATE_MISMATCH`` where two sources, or
    a source and the design, differ."""
    states = {state for s in sources if (state := _electronic_state(s.cpmd_input))}
    if len(states) > 1 or (required is not None and states
                           and next(iter(states))[1] != required.multiplicity):
        said = "; ".join(f"charge {q:+d}, multiplicity {m}" for q, m in sorted(states))
        raise refuse("FM_ELECTRONIC_STATE_MISMATCH", f"the references were computed in "
                     f"{said}" + (f", the design states multiplicity {required.multiplicity}"
                                  if required is not None else ""),
                     "pool references of the one electronic state the candidate describes")
    return next(iter(states), None)


def _grouped(request: DatasetRequest, sources: list[_Source],
             state: tuple[int, int] | None
             ) -> tuple[list[ReferenceGroup], str | None]:
    """(each source's group as the design's grouped split assigns it, how independent the
    roles are; ([], None) without a split), held to the split: every role holds a usable
    frame (``FM_SPLIT_INCOMPLETE``), and no configuration, block of one trajectory too near
    another or parent conformer reaches two roles (``FM_SPLIT_OVERLAP``)."""
    split = request.split
    if split is None:
        return [], None
    contents = [s.content for s in sources]
    leaks, blocks = split_leaks(request.sources, split, contents)
    if leaks:
        raise refuse("FM_SPLIT_OVERLAP", "; ".join(leaks), "assign each trajectory, block "
                     "and conformer to one role")
    empty = [role for role in ("training", "selection", "final")
             if not any(s.picked.get(role) for s in sources)]
    if empty:
        raise refuse("FM_SPLIT_INCOMPLETE", f"no usable frame is left for "
                     f"{', '.join(empty)} after the burn-in and the stride",
                     "assign a source with frames to each role")
    said = f"QM charge {state[0]:+d}, multiplicity {state[1]}" if state else ""
    groups = [ReferenceGroup(group=src.group, role=split.groups[src.group].role,
                             source=src.label(), frames=next(iter(s.picked.values())),
                             conformer=split.groups[src.group].conformer, chemical_state=said,
                             sha256=sorted(s.content), weight=src.weight)
              for src, s in zip(request.sources, sources, strict=True)]
    return groups, "single_trajectory_blocks" if blocks else "independent_sources"


def rerun(ctx: ToolContext, request: RerunRequest, frames: int, log: Path | None) -> Path:
    """Time one classical pass, including its preprocessing, on the job's node."""
    start = time.monotonic()
    path = partner_engine().rerun_forces(ctx, request)
    if log is not None:
        with log.open("a") as stream:
            print(f"Rerun {request.name}: {frames} frames in {time.monotonic() - start} s",
                  file=stream)
    return path


def assemble(ctx: ToolContext, request: DatasetRequest, directory: Path,
             *, log: Path | None = None) -> Observation:
    """Assemble the dataset and check its reference state and partition."""
    bound = method()
    lacking = [c for c in NEEDS if c not in ctx.engines["mimicpy"].subcommands]
    if lacking:
        raise refuse("FM_MIMICPY_INCOMPLETE", f"this mimicpy offers no {', '.join(lacking)}",
                     "install a MiMiCPy with force matching (myrmidon doctor)")
    files = {k: resolve_in_ws(ctx, getattr(request, k))
             for k in ("topology", "coords", "selection", "index", "parameters")}
    fraction = request.held_out_fraction or bound["held_out_fraction"]
    split = request.split
    undeclared = [k for k, s in enumerate(request.sources)
                  if (split is not None or s.group) and s.group not in (split.groups if split
                                                                       else {})]
    if undeclared:
        raise refuse("FM_SPLIT_INCOMPLETE", f"source(s) {', '.join(map(str, undeclared))} "
                     "name no group of the protocol's grouped split (workflow.design.split)",
                     "name each source's group, one the split declares")
    directory.mkdir(parents=True, exist_ok=True)
    sources = []
    sealed_sources = set()
    for k, source in enumerate(request.sources):
        role = split.groups[source.group].role if split is not None else ""
        pieces, counts = [], []
        for j, (named, traj) in enumerate(zip(source.references, source.trajectories,
                                              strict=True)):
            trajectory = resolve_in_ws(ctx, traj)
            reference = resolve_in_ws(ctx, named)
            h5 = _converted(ctx, reference, directory / f"source{k}_{j}.h5")
            if role == "final":
                sealed_sources.update(str(p.resolve()) for p in (reference, h5, trajectory))
            configs, frames = _counts(h5, trajectory, files["coords"])
            if configs != frames:
                raise refuse("FM_FRAME_ALIGNMENT_MISMATCH", f"{named} holds {configs} "
                             f"reference configurations and {traj} {frames} frames",
                             "pool a reference with the trajectory of the same run")
            pieces.append((h5, trajectory))
            counts.append(configs)
        sources.append(_Source(pieces, counts, _split(sum(counts), source, fraction, role),
                               source.weight,
                               resolve_in_ws(ctx, source.qm_input) if source.qm_input else None,
                               [resolve_in_ws(ctx, p) for p in source.logs],
                               {sha256_cached(resolve_in_ws(ctx, r)) for r in source.references}))
    findings = [f for s in sources for f in _source_findings(s)]
    state = _state_checked(sources, request.state)
    groups, independence = _grouped(request, sources, state)
    pooled_h5, pooled_trr = directory / f"{request.name}.h5", directory / f"{request.name}.trr"
    if not any(s.picked.get("training") for s in sources):
        raise refuse("FM_NO_TRAINING_FRAMES", "no frame is left for training after the "
                     "burn-in, the stride and the held-out split")
    # a grouped split compares candidates on its selection groups; its final groups are
    # written apart, sealed, and nothing below reads them
    compared = "selection" if split is not None else "held_out"
    counts, weights = _pool(sources, ("training", compared), files["coords"], pooled_h5,
                            pooled_trr)
    n_train, n_held = counts["training"], counts[compared]
    pairs, final = [(pooled_h5, pooled_trr)], 0
    if split is not None:
        pairs.append((directory / "final_sealed.h5", directory / "final_sealed.trr"))
        final = _pool(sources, ("final",), files["coords"], *pairs[1])[0]["final"]
    for h5, trr in pairs:
        _aligned(ctx, files, h5, trr, bound["alignment_tolerance_bohr"])
    vacuum = min((v for h5, _ in pairs if (v := _vacuum(sources, h5)) is not None),
                 default=None)
    # The least vacuum over the frames is stated beside the two sourced values the QM input
    # is checked against before a run (``cpmd_input.QM_CELL_NO_VACUUM``, ``QM_CELL_TIGHT``).
    # The reference has run by now, so the dataset reports the distance and refuses nothing.
    if vacuum is None:
        findings.append(Finding(id="FM_QM_CELL_UNREAD", message="no single QM cell is read from "
                                "the sources' CPMD inputs: the QM atoms' distance from the "
                                "cell's wall is not measured"))
    topology, written, renamed = _isolated(ctx, request, files, bound, directory)
    region = read_region(ctx, topology, files["coords"], files["selection"])
    if request.state is not None:
        targets = request.charge_targets or request.target
        fitted = {renamed.get(m, m) for m in targets}
        charge = float(sum(q for q, m in zip(region.charges, region.molecules, strict=True)
                           if m in fitted))
        if abs(charge - request.state.net_charge) > 1e-3:
            raise refuse("FM_ELECTRONIC_STATE_MISMATCH", f"the targets' QM atoms carry "
                         f"{charge:+.3f} e in the parent topology; the design states "
                         f"{request.state.net_charge:+d}", "state the targets' net charge, or "
                         "pool references of the chemical state the design describes")
    reference = reference_forces(pooled_h5, region)
    hirshfeld = _hirshfeld_present(pooled_h5)
    if not hirshfeld:
        findings.append(Finding(
            id="FM_HIRSHFELD_ZERO", message="every QM atom's Hirshfeld charge in the reference "
            "is zero: a charge fit cannot be restrained toward them",
            suggestion="restrain toward the parent charges (reference_charges: ff_charges)"))
    parent_forces = rerun(ctx, RerunRequest(
        topology, files["coords"], pooled_trr, files["parameters"], directory / "parent_rerun",
        "parent"), n_train + n_held, log)
    classical = classical_forces(files["coords"], parent_forces, region.ids)
    if float(np.sum(reference * classical)) < 0:
        raise refuse("FM_FORCE_SIGN_INVERTED", "the reference forces point against the parent "
                     "force field's on the QM atoms (their summed dot product is negative), as "
                     "a reference holding the energy gradient does",
                     "convert the reference to forces before pooling it")
    roles = region.roles([renamed.get(m, m) for m in request.target], bound["num_bonds_away"])
    residual_groups = region.groups(roles)
    training, held = list(range(n_train)), list(range(n_train, n_train + n_held))
    sigma_v, sigma_e = electrostatic_errors(pooled_h5, region, region.charges, training)
    summary = DatasetSummary(
        name=request.name, reference=ctx.workspace.relpath(pooled_h5),
        trajectory=ctx.workspace.relpath(pooled_trr), topology=ctx.workspace.relpath(topology),
        coords=request.coords, selection=request.selection, index=request.index,
        parameters=request.parameters, frames=n_train + n_held, training_frames=training,
        held_out_frames=held,
        frame_weights=weights, hirshfeld_available=hirshfeld, min_vacuum_bohr=vacuum,
        max_scf_criterion_au=max((s.max_scf_criterion_au for s in sources
                                  if s.max_scf_criterion_au is not None), default=None),
        roles={role: [region.ids[i] for i in atoms] for role, atoms in roles.items()},
        equivalence_candidates=_equivalent(region, roles),
        boundary_depth={region.labels[i]: d for i, d in sorted(region.depth().items())},
        esp_relative_error=sigma_v, field_relative_error=sigma_e,
        training=force_errors(reference, classical, training, residual_groups),
        held_out=force_errors(reference, classical, held, residual_groups),
        groups=groups, independence=independence, final_frames=final,
        sealed_sources=sorted(sealed_sources),
        sealed={ctx.workspace.relpath(f): sha256_cached(f) for pair in pairs[1:]
                for f in pair})
    root = ctx.workspace.root
    artifacts = [ArtifactRef.from_path(pooled_h5, "fm_dataset", root=root),
                 ArtifactRef.from_path(pooled_trr, "fm_trajectory", root=root),
                 *(ArtifactRef.from_path(p, "topology" if p.suffix == ".top" else "itp",
                                         root=root) for p in written)]
    read = [(files[k], role) for k, role in (
        ("topology", "topology"), ("coords", "structure"), ("selection", "qm_selection"),
        ("index", "index"), ("parameters", "mdp"))]
    read += [(resolve_in_ws(ctx, p), role) for source in request.sources for paths, role in (
        (source.references, "fm_reference"), (source.trajectories, "trajectory"),
        (source.logs, "qm_log"), ([source.qm_input] if source.qm_input else [],
                                  "cpmd_input")) for p in paths]
    parent = summary.training
    return Observation(
        ok=True, result=summary, artifacts=artifacts, findings=findings,
        inputs=[ArtifactRef.from_path(p, role, root=root) for p, role in read],
        summary=f"dataset {request.name}: {n_train} training and {n_held} held-out frames of "
        f"{len(region.ids)} QM atoms; the parent force field's training force error "
        f"{parent.force_rmse:.1f} kJ/mol/nm ({parent.relative_force_rmse:.3f} relative), "
        f"potential error {sigma_v:.3f}, field error {sigma_e:.3f}"
        + ("" if vacuum is None else (
            f"; over the pooled frames a QM atom comes within {vacuum:.2f} bohr of the QM "
            "cell's wall at the least" if vacuum >= 0 else
            f"; over the pooled frames a QM atom lies {-vacuum:.2f} bohr outside the QM cell "
            "the sources' inputs state")
           + f"; a coupled run with under {NO_VACUUM_BOHR:g} bohr crashed in the short-range "
           f"potential ({QM_CELL_NO_VACUUM.id}, a recorded engine failure), and "
           f"{TIGHT_VACUUM_BOHR:g} bohr is the vacuum the input check reports under "
           f"({QM_CELL_TIGHT.id}, the CPMD manual's Poisson solver section)"))


def _hirshfeld_present(h5: Path) -> bool:
    import h5py

    with h5py.File(h5, "r") as f:
        return any(np.any(rows["hirshfeld_charge"][rows["region"][:] == 1] != 0)
                   for rows in (f[k]["atoms"] for k in f))


def _equivalent(region: Region, roles: dict[str, list[int]]) -> list[list[str]]:
    """Fitted QM atoms that share a molecule and an atom type, two or more to a class."""
    fitted = [i for role in ("target_heavy", "target_hydrogen") for i in roles.get(role, [])]
    classes: dict[tuple[str, str], list[str]] = {}
    for i in sorted(fitted):
        classes.setdefault((region.molecules[i], region.types[i]), []).append(region.labels[i])
    return [labels for labels in classes.values() if len(labels) > 1]


def _isolated(ctx: ToolContext, request: DatasetRequest, files: dict[str, Path],
              bound: dict[str, Any], directory: Path
              ) -> tuple[Path, list[Path], dict[str, str]]:
    """(the topology the dataset is fitted on, the files written, molecule -> the name of its
    own moleculetype): the parent's, with each fitted molecule's QM copy moved to a
    moleculetype of its own wherever other copies of it share its definition, so a fit
    rewrites that copy alone."""
    region = read_region(ctx, files["topology"], files["coords"], files["selection"])
    fitted = request.target or sorted({m for i, m in enumerate(region.molecules)
                                       if i not in region.solvent})
    topology, written, renamed = files["topology"], [], {}
    for molecule in fitted:
        atoms = tuple(region.ids[i] for i, m in enumerate(region.molecules) if m == molecule)
        if not atoms:
            raise refuse("FM_TARGET_NOT_IN_REGION", f"no QM atom belongs to {molecule}",
                         "name molecules of the QM region as the target")
        try:
            isolated = partner_engine().isolate_moleculetype(ctx, IsolationRequest(
                topology, files["coords"], files["parameters"], atoms, f"{molecule}_FM",
                directory / "isolated", bound["isolation_force_tolerance"]))
        except Refused as exc:
            # No data lost: a molecule alone in its moleculetype needs no isolation; any
            # other refusal is raised
            if [f.id for f in exc.findings] == ["FM_ISOLATION_NEEDLESS"]:
                continue
            raise
        topology, written = isolated.topology, [*written, *isolated.written]
        renamed[molecule] = f"{molecule}_FM"
    return topology, written, renamed
