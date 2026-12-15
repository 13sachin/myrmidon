"""Force matching with MiMiCPy against MiMiC reference forces: the engine's ``ForceMatcher``.

A revision is fitted in a directory of its own, on a copy of the topology it starts from
(``mimicpy fm`` writes its derived topology beside the one it reads). Its input file is
compiled from the force-matching method's values, the dataset's frames and the caller's
settings, each key's source recorded beside it; the classical rerun ``fm`` subtracts is
compiled by the MM partner from the coupled run's own parameter file, never the coupled one.
After the fit, the written topology is rerun by GROMACS on every frame, and only those
forces state the revision's training and held-out errors. The revision selected is frozen as
a portable topology bundle, and only that bundle and the parent topology are rerun on the
sealed final frames.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.fitting import (
    DatasetSummary,
    FinalComparison,
    FitSummary,
    FrozenEvaluationSummary,
    IdentifiabilityReport,
    ParameterShift,
)
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.tool import Refused, ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.fitting import DatasetRequest, FitInputs, FitRequest
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.mimic import dataset
from myrmidon.engines.mimic.dataset import (
    Region,
    classical_forces,
    electrostatic_errors,
    force_errors,
    method,
    read_region,
    reference_forces,
    refuse,
)
from myrmidon.engines.mimic.job import partner_engine
from myrmidon.engines.mimic.qm_region import mimicpy_bin
from myrmidon.engines.partner import IsolationRequest, RerunRequest
from myrmidon.engines.registry import StageJob

#: the method's values a stage's input states, by the input key MiMiCPy reads each under
INPUT_KEYS = {
    "charges": {"wv": "wv", "we": "we", "wh": "wh", "wq": "wq",
                "reference_charges": "reference_charges", "num_bonds_away": "num_bonds_away",
                "equivalence_spread_warn_e": "equivalence_spread_warn"},
    "bonded": {"regularization_alpha": "regularization_alpha",
               "max_force_closure_error": "closure_max_fraction"},
}
#: what every stage's input states
COMMON_KEYS = {"eq_atoms": "eq_atoms", "skip_solvent_optimization": "skip_solvent_optimization",
               "alignment_tolerance_bohr": "frame_consistency_tol"}
#: the fm flag that runs a stage alone
FLAGS = {"charges": "-dresp", "bonded": "-opt_ff"}
#: the prefix fm writes a stage's topology files under (cli/fm.py)
PREFIXES = {"charges": "resp_", "bonded": "opt_"}
#: the suffix a cloned atom type takes (gromacs itp.py::isolate_copy)
CLONE = "_FM"
#: the directory fitlj works in, and the report it writes there (cli/fitlj.py)
LJ_WORKDIR, LJ_REPORT = "lj_fit", "lj_fit_report.json"
#: a held quantity as fitlj names it
LJ_HOLDS = {"sigma": "sigma", "epsilon": "eps", "c6": "c6", "c12": "c12"}
#: the job kind a fit booked as a job is collected under
JOB_KIND = "force_matching_fit"
#: the closure ``fm`` states in its log after a bonded fit (force_matching/closure.py); the
#: log is MiMiCPy's own, which no library reads back
_CLOSURE = re.compile(r"topology change reproduces the model change to ([\d.eE+-]+) %")
_HARMONIC = 1  # the GROMACS function number of a harmonic bond and of a harmonic angle
_IMPROPER = (2, 4)  # the GROMACS functions of a harmonic and of a periodic improper
_QUANTITIES = {("bonds", _HARMONIC): ("b0_nm", "kb"),
               ("angles", _HARMONIC): ("theta0_rad", "ktheta")}
_TERMS = {"bonds": "bond", "angles": "angle", "dihedrals": "dihedral"}


def _value(value: Any) -> str:
    """A value as MiMiCPy's fm input reads it (scripts/fm_input/_field.py)."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, list | tuple):
        return json.dumps(list(value))
    return str(value)


def fit_input(request: FitRequest, data: DatasetSummary, bound: dict[str, Any],
              directory: Path) -> tuple[dict[str, Any], dict[str, str]]:
    """(the fm input's values, the source of each): the stage's method values, the
    dataset's training frames (and their weights where any differs from one), the swept
    weights and the caller's settings, in that order of precedence."""
    from myrmidon.engines.mimic.dataset import METHOD

    keys = {**COMMON_KEYS, **INPUT_KEYS.get(request.stage, {})}
    values = {key: bound[name] for name, key in keys.items()}
    origin = {key: f"method:{METHOD}#{name}" for name, key in keys.items()}
    training = data.training_frames
    values["frames"] = [min(training), max(training) + 1, 1]
    origin["frames"] = f"dataset:{data.name}"
    weighted = {int(k): w for k, w in data.frame_weights.items() if int(k) in training}
    if weighted:
        weights = directory / "frame_weights.dat"
        weights.write_text("".join(f"{i} {weighted.get(i, 1.0)}\n" for i in training))
        values |= {"frame_weight_mode": "file", "frame_weights_file": weights.name}
        origin |= {"frame_weight_mode": f"dataset:{data.name}",
                   "frame_weights_file": f"dataset:{data.name}"}
    for key, swept in request.grid.items():
        values[key], origin[key] = list(swept), "call:grid"
    for key, value in request.settings.items():
        values[key], origin[key] = value, "call:settings"
        if value is None:  # left to MiMiCPy's own default
            del values[key], origin[key]
    return values, origin


def _fitted_topology(stage: str, top: Path, directory: Path) -> Path | None:
    """The topology fm wrote: a charge fit's ``resp_<top>``; a bonded fit's ``check_<top>``
    when its closure check ran, else its ``opt_`` files included into a copy of ``top``."""
    from mimicpy.topology.includes import derive_top

    if stage == "charges":
        written = directory / f"resp_{top.name}"
        return written if written.is_file() else None
    checked = directory / f"check_{top.name}"
    if checked.is_file():
        return checked
    itps = sorted(directory.glob(f"{PREFIXES['bonded']}*.itp"))
    if not itps:
        return None
    with dataset._quiet():
        return Path(derive_top(top, [str(p) for p in itps], PREFIXES["bonded"],
                               directory / f"opt_{top.name}"))


def closure_error(directory: Path) -> float | None:
    """The relative force closure fm measured on GROMACS's rerun of the written topology: its
    CLOSURE_FAILED marker's, else the line its log states; None where it states none."""
    for marker in ("CLOSURE_FAILED", "CLOSURE_ERROR"):
        held = directory / marker
        if held.is_file():
            value = json.loads(held.read_text()).get("metrics", {}).get("closure")
            return float(value) if value is not None else None
    log = directory / "fm.log"
    found = _CLOSURE.findall(log.read_text(errors="replace")) if log.is_file() else []
    return float(found[-1]) / 100 if found else None


def _interactions(region: Region) -> dict[tuple, list[float]]:
    """(term, atom labels, function, occurrence) -> parameters, for every bonded row among
    the QM atoms as MiMiCPy reads them (lengths nm, angles rad, constants kJ/mol units)."""
    out: dict[tuple, list[float]] = {}
    for term in ("bonds", "angles", "dihedrals"):
        for row in region.qm.qm_interactions[term]:
            if row["involves_mm"]:
                continue
            key = (term, tuple(region.labels[i] for i in row["atoms"]), int(row["function"]))
            n = sum(k[:3] == key for k in out)
            out[(*key, n)] = [float(p) for p in row["parameters"]]
    return out


def parameter_shifts(parent: Region, fitted: Region) -> list[ParameterShift]:
    """Every QM atom charge and bonded parameter the fit moved, parent beside fitted."""
    shifts = [ParameterShift(term="charge", atoms=[label], quantity="charge", parent=float(a),
                             fitted=float(b))
              for label, a, b in zip(parent.labels, parent.charges, fitted.charges, strict=True)
              if a != b]
    before, after = _interactions(parent), _interactions(fitted)
    for key in sorted(set(before) & set(after)):
        term, labels, function, _ = key
        names = _QUANTITIES.get((term, function)) or [f"c{i}" for i in range(len(before[key]))]
        kind = "improper" if term == "dihedrals" and function in _IMPROPER else _TERMS[term]
        shifts += [ParameterShift(term=kind, atoms=list(labels), quantity=name, parent=a,
                                  fitted=b)
                   for name, a, b in zip(names, before[key], after[key], strict=False) if a != b]
    return shifts


def equilibrium_shifts(shifts: list[ParameterShift]) -> dict[str, tuple[str, float]]:
    """The largest moves of a revision's equilibrium geometry from the parent's, each as
    (the term's atoms, the move): ``bond``, the bond length's change as a fraction of the
    parent's; ``angle``, the angle's change in degrees. A term none of which moved is
    absent."""
    moved = {"bond": [("-".join(s.atoms), (s.fitted - s.parent) / s.parent) for s in shifts
                      if (s.term, s.quantity) == ("bond", "b0_nm") and s.parent],
             "angle": [("-".join(s.atoms), float(np.degrees(s.fitted - s.parent)))
                       for s in shifts if (s.term, s.quantity) == ("angle", "theta0_rad")]}
    return {term: max(rows, key=lambda row: abs(row[1])) for term, rows in moved.items() if rows}


def _pairs(region: Region) -> int:
    held = [region.qm.top.topol_dict.get_pairs(m) for m in sorted(set(region.molecules))]
    return sum(len(p[0]) for p in held if p)


def physicality(parent: Region, fitted: Region, bound: dict[str, Any]) -> list[Finding]:
    """What a fitted parameter set says of itself: a harmonic bond or angle constant that is
    not positive (no restoring force), an equilibrium angle outside the interval an angle
    is defined on, and improper or pair rows the write-back dropped. How far an equilibrium
    bond length moved from the parent's is stated with the revision's parameter shifts."""
    found = []
    before, after = _interactions(parent), _interactions(fitted)
    low, high = (np.radians(a) for a in bound["angle_range_deg"])
    for key, values in after.items():
        term, labels, function, _ = key
        if function != _HARMONIC or term not in ("bonds", "angles"):
            continue
        name = "-".join(labels)
        if values[1] <= 0:
            found.append(Finding(
                id="FM_NEGATIVE_FORCE_CONSTANT", message=f"the fitted {term[:-1]} {name} has "
                f"force constant {values[1]:g}: no restoring force",
                suggestion="fit force constants with stronger regularization"))
        if term == "angles" and not low < values[0] < high:
            lowest, highest = bound["angle_range_deg"]
            found.append(Finding(
                id="FM_GEOMETRY_OUT_OF_RANGE", message=f"the fitted angle {name} has "
                f"equilibrium value {np.degrees(values[0]):.4g} deg; an angle lies between "
                f"{lowest:g} and {highest:g} deg (angle_range_deg)",
                suggestion="a fit of force constants alone leaves equilibrium values at the "
                "parent's"))
    impropers = [{k[:3] for k in rows if k[0] == "dihedrals" and k[2] in _IMPROPER}
                 for rows in (before, after)]
    pairs = [_pairs(parent), _pairs(fitted)]
    if impropers[0] - impropers[1] or pairs[0] != pairs[1]:
        found.append(Finding(
            id="FM_IMPROPERS_ALTERED", message=f"the written topology lost "
            f"{len(impropers[0] - impropers[1])} improper dihedral(s) or changed its pairs "
            f"({pairs[0]} -> {pairs[1]}): its planarity or 1-4 interactions differ from the "
            "parent's", suggestion="compare the revision's itp with its parent's"))
    return found


def charge_findings(parent: Region, fitted: Region, roles: dict[str, list[int]],
                    bound: dict[str, Any]) -> list[Finding]:
    """A charge revision held to what it must conserve: the QM region's total and the
    parent charges of atoms within the boundary reset depth."""
    tol = bound["charge_tolerance_e"]
    drift = float(fitted.charges.sum() - parent.charges.sum())
    reset = [i for i in roles.get("boundary_buffer", [])
             if abs(fitted.charges[i] - parent.charges[i]) > tol]
    found: list[Finding] = []
    if abs(drift) > tol or reset:
        found.append(Precondition(
            id="FM_CHARGE_CONSERVATION_FAILED", message=f"the fitted charges change the QM "
            f"region's total by {drift:+.2e} e" + (", and move the boundary atoms "
            + ", ".join(fitted.labels[i] for i in reset) if reset else ""),
            suggestion="fit with charge groups (charge_group_by: resid) and the boundary reset"))
    return found


def equivalence_spread(parent: Region, fitted: Region, roles: dict[str, list[int]]
                       ) -> dict[str, float]:
    """Parent charge range per group sharing one written charge (six decimals)."""
    classes: dict[float, list[int]] = {}
    for i in (i for r in ("target_heavy", "target_hydrogen") for i in roles.get(r, [])):
        classes.setdefault(round(float(fitted.charges[i]), 6), []).append(i)
    return {", ".join(fitted.labels[i] for i in members): float(np.ptp(parent.charges[members]))
            for members in classes.values() if len(members) > 1}


def _vectors(path: Path, region: Region, residual: np.ndarray, sources: list[Path],
             root: Path) -> Path:
    """The mean force residual on each QM atom as an atom vector manifest."""
    from myrmidon.analysis.viz.scene import AtomVectorManifest

    manifest = AtomVectorManifest(
        quantity="mean QM/MM minus classical force", unit="kJ/mol/nm", atoms=region.ids,
        vectors=[tuple(float(x) for x in v) for v in residual.mean(axis=0)],
        sources={str(p.relative_to(root)): sha256_file(p) for p in sources})
    path.write_text(manifest.model_dump_json())
    return path


def _fit_fm(ctx: ToolContext, request: FitRequest, files: dict[str, Path], fm_input: Path,
            rerun_mdp: Path, start: Path, directory: Path
            ) -> tuple[Path | None, Observation | None]:
    """(the topology mimicpy fm wrote, the failure when it wrote none or stopped)."""
    argv = [mimicpy_bin(ctx), "fm", "-top", start, "-sele", files["selection"], "-fmdata",
            files["reference"], "-fi", fm_input, "-trr", files["trajectory"], "-mdp", rerun_mdp,
            "-ndx", files["index"], "-coords", files["coords"], "-gmx",
            ctx.engines["gromacs"].path, FLAGS[request.stage], "-n_processes", "1",
            *(["-grid_search"] if request.grid else [])]
    proc = process.run(ctx, "mimicpy", argv, directory, timeout=24 * 3600)
    (directory / "fm.stdout").write_text(proc.stdout)
    (directory / "fm.stderr").write_text(proc.stderr)
    fitted = _fitted_topology(request.stage, start, directory)
    if proc.returncode in (0, 3) and fitted is not None:
        return fitted, None
    said = (proc.stderr or proc.stdout).strip()
    code = ("FM_CHARGE_CONSERVATION_FAILED" if "charge fit acceptance failed" in said
            else "FM_FIT_FAILED")
    return None, Observation(ok=False, summary=f"mimicpy fm failed: {said[-300:]}",
                             error=ToolError(code=code, message=said[-600:]),
                             log_tail=said[-2000:])


def _shell(structure: Path, region: Region, atoms: list[int], radius_nm: float) -> list[int]:
    """QM atom positions within ``radius_nm`` of a fitted atom in ``structure``, the fitted
    atoms among them."""
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array

    universe = mda.Universe(str(structure))
    fitted = universe.atoms[[a - 1 for a in atoms]]
    qm = universe.atoms[[a - 1 for a in region.ids]]
    near = (distance_array(qm.positions, fitted.positions, box=universe.dimensions)
            <= radius_nm * 10).any(axis=1)  # MDAnalysis lengths are in angstrom
    return [i for i, inside in enumerate(near) if inside]


def pair_force_balance(residual: np.ndarray, shell: list[int], fitted: list[int]) -> float:
    """How far the force residual on the fitted atoms and their contact shell is from
    action and reaction: RMS over frames of the residual summed over the shell (fitted atoms
    included), over RMS of it summed over the fitted atoms. Near zero, the residual is a
    pair force between the two, which a Lennard-Jones term can take up; near one or above,
    it is a net force on the shell — polarisation, many-body, or interactions with atoms
    outside it — that no pair term removes."""
    whole = np.linalg.norm(residual[:, shell].sum(axis=1), axis=-1)
    own = np.linalg.norm(residual[:, fitted].sum(axis=1), axis=-1)
    scale = float(np.sqrt(np.mean(own ** 2)))
    return float(np.sqrt(np.mean(whole ** 2))) / scale if scale else 0.0


def _cloned(ctx: ToolContext, start: Path, files: dict[str, Path], atoms: list[int],
            directory: Path, bound: dict[str, Any]) -> tuple[Path, Path, list[str]]:
    """(the topology the fit runs on, the file holding the fitted atom types, their names):
    the start's own clones where its fitted atoms already carry them, else clones made now,
    the derivation held to the parent's forces."""
    region = read_region(ctx, start, files["coords"], files["selection"])
    position = {a: i for i, a in enumerate(region.ids)}
    if any(a not in position for a in atoms):
        raise refuse("FM_TARGET_NOT_IN_REGION", "an atom named in lj_atoms is not a QM atom")
    types = sorted({region.types[position[a]] for a in atoms})
    held = sorted(directory.glob("*_atomtypes.itp"))
    if all(t.endswith(CLONE) for t in types) and held:
        return start, held[0], types
    molecule = region.molecules[position[atoms[0]]]
    copy = tuple(a for a, m in zip(region.ids, region.molecules, strict=True) if m == molecule)
    isolated = partner_engine().isolate_moleculetype(ctx, IsolationRequest(
        start, files["coords"], files["parameters"], copy, f"{molecule}_LJ", directory,
        bound["isolation_force_tolerance"], tuple(atoms)))
    clones = next(p for p in isolated.written if p.name.endswith("_atomtypes.itp"))
    return isolated.topology, clones, sorted(isolated.atomtypes.values())


def _fit_lj(ctx: ToolContext, request: FitRequest, files: dict[str, Path], fm_input: Path,
            rerun_mdp: Path, start: Path, bound: dict[str, Any], directory: Path
            ) -> tuple[Path | None, Observation | None, IdentifiabilityReport | None]:
    """(the topology carrying the fitted types, the failure when fitlj rejected the fit, the
    identifiability it reports): mimicpy fitlj on the fitted atoms' cloned types against
    the QM atoms around them, the clone file rewritten in place with the fitted values."""
    if "fitlj" not in ctx.engines["mimicpy"].subcommands:
        raise refuse("FM_MIMICPY_INCOMPLETE", "this mimicpy offers no fitlj")
    topology, clones, types = _cloned(ctx, start, files, request.lj_atoms, directory, bound)
    region = read_region(ctx, topology, files["coords"], files["selection"])
    targets = [region.ids[i] for i in _shell(files["coords"], region, request.lj_atoms,
                                             bound["lj_contact_shell_nm"])]
    argv = [mimicpy_bin(ctx), "fitlj", "-top", topology, "-coords", files["coords"],
            "-fmdata", files["reference"], "-trr", files["trajectory"], "-sele",
            files["selection"], "-fi", fm_input, "-ffnb", clones, "-types", ",".join(types),
            "-targets", ",".join(map(str, targets)), "-objective", request.objective,
            "-mode", request.mode, "-rerun-mdp", rerun_mdp, "-gmx",
            ctx.engines["gromacs"].path, "-workdir", LJ_WORKDIR,
            *(w for t in types for q in request.hold for w in ("-hold", f"{t}:{LJ_HOLDS[q]}"))]
    proc = process.run(ctx, "mimicpy", argv, directory, timeout=24 * 3600)
    (directory / "fitlj.stdout").write_text(proc.stdout)
    (directory / "fitlj.stderr").write_text(proc.stderr)
    report = directory / LJ_WORKDIR / LJ_REPORT
    if proc.returncode != 0 or not report.is_file():
        said = (proc.stdout + proc.stderr).strip()
        return None, Observation(ok=False, summary=f"mimicpy fitlj rejected the fit: "
                                 f"{said[-300:]}", error=ToolError(code="FM_FIT_FAILED",
                                                                    message=said[-600:]),
                                 log_tail=said[-2000:]), None
    held = json.loads(report.read_text()).get("identifiability") or {}
    identifiability = IdentifiabilityReport(
        parameters=held.get("labels", []), singular_values=held.get("singular_values", []),
        condition_number=float(held.get("condition_number", 1.0)),
        weak_direction=held.get("weak_direction", [])) if held else None
    return topology, None, identifiability


def _lj_shifts(directory: Path) -> list[ParameterShift]:
    """Each fitted atom type's sigma and epsilon as fitlj started and ended them."""
    report = directory / LJ_WORKDIR / LJ_REPORT
    if not report.is_file():
        return []
    held = json.loads(report.read_text())
    fitted = held.get("fitted") or {}
    out = []
    for i, name in enumerate(held.get("types", [])):
        for k, quantity in enumerate(("sigma_nm", "epsilon_kj_mol")):
            key = ("sigma", "eps")[k]
            if fitted.get(key):
                out.append(ParameterShift(term="lennard_jones", atoms=[name], quantity=quantity,
                                          parent=float(held["start"][i][k]),
                                          fitted=float(fitted[key][i])))
    return out


def run_fit(ctx: ToolContext, request: FitRequest, data: DatasetSummary,
            parent: FitSummary | None, fit_id: str, directory: Path,
            *, log: Path | None = None) -> Observation:
    """One revision: fm on a copy of the topology it starts from, its written topology rerun
    by GROMACS on every frame, and the revision held to closure, conservation and
    physicality."""
    bound = method()
    if request.contact_shell_nm is not None:
        bound["lj_contact_shell_nm"] = request.contact_shell_nm
    if "fm" not in ctx.engines["mimicpy"].subcommands:
        raise refuse("FM_MIMICPY_INCOMPLETE", "this mimicpy offers no fm")
    files = {k: resolve_in_ws(ctx, getattr(data, k)) for k in
             ("reference", "trajectory", "coords", "selection", "index", "parameters")}
    partner = partner_engine()
    directory.mkdir(parents=True, exist_ok=True)
    start = partner.relocate_topology(
        ctx, resolve_in_ws(ctx, parent.topology if parent else data.topology), directory)
    root = ctx.workspace.root
    values, origin = fit_input(request, data, bound, directory)
    if (request.stage == "charges" and values.get("reference_charges") != "ff_charges"
            and not data.hirshfeld_available):
        raise refuse("FM_HIRSHFELD_ZERO", f"dataset {data.name}'s Hirshfeld charges are all "
                     "zero: a fit restrained toward them is restrained toward zero",
                     "restrain toward the parent charges (reference_charges: ff_charges)")
    fm_input = directory / "fminput.dat"
    fm_input.write_text("".join(f"{k}: {_value(v)}\n" for k, v in values.items()))
    (directory / "fminput.dat.myrmidon.json").write_text(json.dumps(
        {"values": {k: _value(v) for k, v in values.items()}, "origin": origin}, indent=1))
    rerun_mdp = partner.rerun_input(files["parameters"], directory / "rerun.mdp")
    if request.stage == "lj":
        fitted, failure, identifiability = _fit_lj(ctx, request, files, fm_input, rerun_mdp,
                                                   start, bound, directory)
    else:
        fitted, failure = _fit_fm(ctx, request, files, fm_input, rerun_mdp, start, directory)
        identifiability = None
    written = [ArtifactRef.from_path(p, role, root=root) for p, role in (
        (fm_input, "fm_input"), (rerun_mdp, "mdp"), (directory / "fm.log", "log"),
        (directory / LJ_WORKDIR / LJ_REPORT, "fm_report")) if p.is_file()]
    if failure is not None:
        failure.artifacts = written
        return failure
    topology = directory / f"{fit_id}.top"
    topology.write_text(fitted.read_text())
    before = read_region(ctx, start, files["coords"], files["selection"])
    after = read_region(ctx, topology, files["coords"], files["selection"])
    reference = reference_forces(files["reference"], after)
    rerun = dataset.rerun(ctx, RerunRequest(
        topology, files["coords"], files["trajectory"], files["parameters"],
        directory / "verification", "fitted"), data.frames, log)
    classical = classical_forces(files["coords"], rerun, after.ids)
    position = {atom: i for i, atom in enumerate(after.ids)}
    roles = {role: [position[a] for a in atoms] for role, atoms in data.roles.items()}
    groups = after.groups(roles)
    sigma_v, sigma_e = electrostatic_errors(files["reference"], after, after.charges,
                                            data.training_frames)
    closure = closure_error(directory) if request.stage == "bonded" else None
    findings = [*charge_findings(before, after, roles, bound), *physicality(before, after, bound)]
    if identifiability is not None:
        identifiability.pair_force_balance = pair_force_balance(
            (reference - classical)[data.training_frames], _shell(
                files["coords"], after, request.lj_atoms, bound["lj_contact_shell_nm"]),
            [position[a] for a in request.lj_atoms])
    vectors = _vectors(directory / f"{fit_id}.vectors.json", after,
                       (reference - classical)[data.training_frames],
                       [files["reference"], rerun], root)
    summary = FitSummary(
        fit=fit_id, dataset=data.name, stage=request.stage,
        parent_fit=parent.fit if parent else "", topology=ctx.workspace.relpath(topology),
        esp_relative_error=sigma_v, field_relative_error=sigma_e, force_closure_error=closure,
        training=force_errors(reference, classical, data.training_frames, groups),
        held_out=force_errors(reference, classical, data.held_out_frames, groups),
        shifts=[*parameter_shifts(before, after), *_lj_shifts(directory)],
        equivalence_spread_e=equivalence_spread(before, after, roles),
        identifiability=identifiability, vectors=ctx.workspace.relpath(vectors))
    written += [ArtifactRef.from_path(topology, "topology", root=root),
                ArtifactRef.from_path(vectors, "vectors", root=root),
                ArtifactRef.from_path(rerun, "fm_rerun", root=root),
                *(ArtifactRef.from_path(p, "itp", root=root)
                  for p in sorted(directory.glob("*.itp")))]
    obs = revision_observation(summary, findings, written, bound, request.advisory)
    started = resolve_in_ws(ctx, parent.topology if parent else data.topology)
    obs.inputs = [ArtifactRef.from_path(path, role, root=root) for path, role in (
        (started, "topology"), (files["reference"], "fm_dataset"),
        (files["trajectory"], "fm_trajectory"), (files["coords"], "structure"),
        (files["selection"], "qm_selection"), (files["index"], "index"),
        (files["parameters"], "mdp"))]
    return obs


def revision_observation(summary: FitSummary, findings: list[Finding],
                         artifacts: list[ArtifactRef], bound: dict[str, Any],
                         advisory: bool) -> Observation:
    """The observation of a revision as its checks leave it: refused for unconserved
    charge; for a force closure above the method's bound or unread, failed as
    ``FM_CLOSURE_FAILED`` (the written topology does not reproduce what was fitted), or kept
    and marked when the call asked for advisory closure."""
    error = None
    stop = next((f for f in findings if f.severity == "block"), None)
    closure, limit = summary.force_closure_error, bound["max_force_closure_error"]
    if stop is not None:
        error = ToolError(code=stop.id, message=stop.message, hint=stop.suggestion)
    elif summary.stage == "bonded" and (closure is None or closure > limit):
        said = (f"the engine's rerun of {summary.topology} differs from the fitted model's "
                f"force change by {closure:.1%} (relative RMS); the method's bound is "
                f"{limit:.0%} (max_force_closure_error)" if closure is not None
                else "fm stated no force closure for the written topology")
        if advisory:
            findings.append(Finding(id="FM_CLOSURE_FAILED", message=said))
        else:
            error = ToolError(code="FM_CLOSURE_FAILED", message=said,
                              hint="read the revision's fm.log for the terms written; a run "
                              "on this topology samples other forces than the fit's errors "
                              "describe")
    errors, held = summary.training, summary.held_out
    moved = equilibrium_shifts(summary.shifts)
    return Observation(
        ok=error is None, result=summary, findings=findings, artifacts=artifacts, error=error,
        summary=f"{summary.fit} ({summary.stage}): training force error "
        f"{errors.force_rmse:.1f} kJ/mol/nm ({errors.relative_force_rmse:.3f} relative)"
        + (f", held out {held.relative_force_rmse:.3f}" if held else "")
        + (f", force closure {closure:.2%}" if closure is not None else "")
        + f", potential error {summary.esp_relative_error:.3f}"
        + (f", condition number of the fitted parameters' Jacobian {flat.condition_number:.3g}"
           f" (singular values {', '.join(f'{v:.3g}' for v in flat.singular_values)})"
           if (flat := summary.identifiability) is not None else "")
        + (f", largest equilibrium bond-length shift {moved['bond'][1]:+.1%} of the parent's "
           f"({moved['bond'][0]})" if "bond" in moved else "")
        + (f", largest equilibrium angle shift {moved['angle'][1]:+.2f} deg "
           f"({moved['angle'][0]})" if "angle" in moved else "")
        + (f"; {error.code}: {error.message}" if error else ""))


def evaluate_final(ctx: ToolContext, data: DatasetSummary, frozen: FrozenEvaluationSummary,
                   directory: Path, *, log: Path | None = None) -> Observation:
    """The parent topology and the frozen candidate's scored once on the sealed final
    frames: the sealed reference and trajectory held to the SHA-256 the dataset recorded
    before either is read (``FM_SEALED_SPLIT_ALTERED``) and the bundle's files to its
    manifest (``FM_TOPOLOGY_BUNDLE_BROKEN``), each topology rerun by GROMACS on
    the sealed trajectory with the coupled run's interactions, and its classical forces on
    the QM atoms held to the sealed reference forces in the topology's QM order, over all
    final frames and each final group's, with the potential and field errors of its QM
    charges."""
    root = ctx.workspace.root
    sealed = {resolve_in_ws(ctx, p, allow_sealed=True): sha for p, sha in data.sealed.items()}
    altered = [p.name for p, sha in sealed.items() if not p.is_file() or sha256_file(p) != sha]
    if altered or not sealed:
        raise refuse("FM_SEALED_SPLIT_ALTERED", f"dataset {data.name}'s sealed final frames "
                     f"are not as assembled: {', '.join(altered) or 'none were sealed'}",
                     "assemble a dataset with final groups of its own")
    bundle = resolve_in_ws(ctx, frozen.bundle)
    broken = [p for p, sha in frozen.bundle_files.items()
              if not (bundle / p).is_file() or sha256_file(bundle / p) != sha]
    if broken:
        raise refuse("FM_TOPOLOGY_BUNDLE_BROKEN", f"the frozen bundle {frozen.bundle} is not "
                     f"as frozen: {', '.join(broken)}", "freeze the candidate again")
    h5, trr = (next(p for p in sealed if p.suffix == x) for x in (".h5", ".trr"))
    files = {k: resolve_in_ws(ctx, getattr(data, k))
             for k in ("topology", "coords", "selection", "parameters")}
    blocks: dict[str, list[int]] = {"all": list(range(data.final_frames))}
    start = 0
    for group in (g for g in data.groups if g.role == "final"):  # pooled in this order
        blocks.setdefault(group.group, []).extend(range(start, start + len(group.frames)))
        start += len(group.frames)
    candidate = resolve_in_ws(ctx, frozen.topology)
    scored, reruns = {}, []
    for who, top in (("parent", files["topology"]), ("candidate", candidate)):
        region = read_region(ctx, top, files["coords"], files["selection"])
        reference = reference_forces(h5, region)
        reruns.append(dataset.rerun(ctx, RerunRequest(
            top, files["coords"], trr, files["parameters"], directory / "final_rerun", who),
            data.final_frames, log))
        classical = classical_forces(files["coords"], reruns[-1], region.ids)
        position = {atom: i for i, atom in enumerate(region.ids)}
        groups = region.groups({role: [position[a] for a in atoms]
                                for role, atoms in data.roles.items()})
        scored[who] = {name: (force_errors(reference, classical, frames, groups),
                              electrostatic_errors(h5, region, region.charges, frames))
                       for name, frames in blocks.items()}
    (p, (pv, pe)), (c, (cv, ce)) = scored["parent"]["all"], scored["candidate"]["all"]
    result = FrozenEvaluationSummary.model_validate({
        **frozen.model_dump(), "final": [FinalComparison(
            group=name, parent=scored["parent"][name][0], candidate=scored["candidate"][name][0],
            esp_relative_error=(scored["parent"][name][1][0], scored["candidate"][name][1][0]),
            field_relative_error=(scored["parent"][name][1][1],
                                  scored["candidate"][name][1][1]))
            for name in blocks]})
    obs = Observation(
        ok=True, result=result,
        artifacts=[ArtifactRef.from_path(r, "fm_rerun", root=root) for r in reruns],
        summary=f"{frozen.selected_fit} frozen and scored once on {data.final_frames} sealed "
        f"final frames: force error {p.force_rmse:.1f} kJ/mol/nm for the parent, "
        f"{c.force_rmse:.1f} for the candidate ({p.relative_force_rmse:.3f} -> "
        f"{c.relative_force_rmse:.3f} relative), potential error {pv:.3f} -> {cv:.3f}, field "
        f"error {pe:.3f} -> {ce:.3f}; largest rise of a group's force error {result.worst_group} "
        f"{result.worst_regression:+.1f} kJ/mol/nm")
    obs.inputs = [ArtifactRef.from_path(path, role, root=root) for path, role in (
        (files["topology"], "topology"), (candidate, "topology"), (h5, "fm_dataset"),
        (trr, "fm_trajectory"), (files["coords"], "structure"),
        (files["selection"], "qm_selection"), (files["parameters"], "mdp"))]
    return obs


def _job(ctx: ToolContext, plan: dict, directory: Path, resources, label: str,
         summary: str) -> StageJob:
    """A dataset, a fit or an evaluation too large for the session as a job: this module run
    on the node with its plan, writing the observation its collector reads
    (``collect_fit``)."""
    import sys

    from myrmidon.core.artifacts import consumed_inputs
    from myrmidon.execution.backend import JobSpec

    directory.mkdir(parents=True, exist_ok=True)
    written = directory / PLAN
    written.write_text(json.dumps({
        "root": str(ctx.workspace.root), "directory": str(directory),
        "engines": {k: v.model_dump(mode="json") for k, v in ctx.engines.items()}, **plan},
        indent=1))

    ws = ctx.workspace
    inputs = consumed_inputs(plan, ws.root, ws.origin)
    data = plan.get("dataset", {})
    if frozen := plan.get("frozen"):
        frames, reruns = data["final_frames"], 2
        inputs.extend(consumed_inputs({"sealed": list(data["sealed"]),
                                       "bundle": [str(Path(frozen["bundle"]) / name)
                                                  for name in frozen["bundle_files"]]},
                                      ws.root, ws.origin))
    elif "request" in plan:
        frames = data["frames"]
        # The optimizer's trial count is an estimate. Only verification is certain.
        reruns = RERUNS.get(plan["request"]["stage"], 1)
    else:
        frames, reruns = None, 1  # pooling determines the open frame count
    spec = JobSpec(argv=[sys.executable, "-m", "myrmidon.engines.mimic.force_matching",
                         str(written)], cwd=directory, stdout="fit.out", stderr="fit.err",
                   resources=resources,
                   receipt_inputs=[str(written), *(str(ws.root / a.path) for a in inputs)])
    return StageJob(spec=spec, kind=JOB_KIND, label=label, summary=summary,
                    meta={"frames": frames, "reruns": reruns},
                    artifacts=[ArtifactRef.from_path(written, "provenance",
                                                     root=ctx.workspace.root)])


def dataset_job(ctx: ToolContext, request: DatasetRequest, directory: Path,
                resources) -> StageJob:
    """A dataset's assembly as a job (``_job``)."""
    return _job(ctx, {"assemble": request.model_dump(mode="json")},
                directory, resources, f"dataset:{request.name}", f"dataset {request.name} "
                f"assembled as a job in {ctx.workspace.relpath(directory)}")


def fit_job(ctx: ToolContext, request: FitRequest, data: DatasetSummary,
            parent: FitSummary | None, fit_id: str, directory: Path, resources) -> StageJob:
    """A fit as a job (``_job``)."""
    return _job(ctx, {"request": request.model_dump(mode="json"),
                      "dataset": data.model_dump(mode="json"), "fit_id": fit_id,
                      "parent": parent.model_dump(mode="json") if parent else None},
                directory, resources, f"fit:{fit_id}", f"{fit_id} ({request.stage}) fitted "
                f"as a job in {ctx.workspace.relpath(directory)}")


def evaluation_job(ctx: ToolContext, data: DatasetSummary, frozen: FrozenEvaluationSummary,
                   directory: Path, resources) -> StageJob:
    """An evaluation of a frozen candidate as a job (``_job``)."""
    return _job(ctx, {"dataset": data.model_dump(mode="json"),
                      "frozen": frozen.model_dump(mode="json")}, directory, resources,
                f"evaluate:{frozen.selected_fit}", f"{frozen.selected_fit} frozen and "
                f"evaluated on the sealed final frames as a job in "
                f"{ctx.workspace.relpath(directory)}")


#: the plan a job runs, and what it writes for its collector
PLAN, FIT_RECORD = "plan.json", "fit.json"
#: the classical reruns of every frame a fit of each stage takes: the verification rerun,
#: and for a bonded fit the reference rerun and the closure rerun fm makes (a Lennard-Jones
#: fit's are its sigma evaluations and the verification, ``MimicForceMatcher.reruns``)
RERUNS = {"charges": 1, "bonded": 3}


def main(plan_path: str) -> int:
    """A dataset, a fit or an evaluation booked as a job, run on its node: the plan's call,
    its observation written."""
    from myrmidon.config import MyrmidonConfig
    from myrmidon.core.workspace import Workspace
    from myrmidon.engines.discovery import EngineInfo

    plan = json.loads(Path(plan_path).read_text())
    ctx = ToolContext(config=MyrmidonConfig.load(), workspace=Workspace(Path(plan["root"])),
                      engines={k: EngineInfo(**v) for k, v in plan["engines"].items()})
    directory = Path(plan["directory"])
    log = directory / "reruns.log"
    frozen = FrozenEvaluationSummary.model_validate(plan["frozen"]) if "frozen" in plan else None
    try:
        if "assemble" in plan:
            obs = dataset.assemble(ctx, DatasetRequest.model_validate(plan["assemble"]),
                                   directory, log=log)
        else:
            data = DatasetSummary.model_validate(plan["dataset"])
            obs = (evaluate_final(ctx, data, frozen, directory, log=log) if frozen is not None
                   else run_fit(
                       ctx, FitRequest.model_validate(plan["request"]), data,
                       FitSummary.model_validate(plan["parent"]) if plan["parent"] else None,
                       plan["fit_id"], directory, log=log))
    except Refused as exc:  # No data lost: the refusal is the record its collector reads
        stop = exc.findings[0]
        obs = Observation(ok=False, summary=f"{directory.name} refused: {stop.message}",
                          error=ToolError(code=stop.id, message=stop.message,
                                          hint=stop.suggestion), findings=exc.findings,
                          result=frozen)
    (directory / FIT_RECORD).write_text(obs.model_dump_json())
    return 0 if obs.ok else 1


def collect_fit(ctx: ToolContext, record, state, exit_code) -> Observation:
    """A dataset, fit or evaluation job that has ended: the observation it wrote, or why it
    wrote none. An evaluation that wrote none still carries its frozen candidate: the attempt is
    on record, its final groups opened, and the same candidate may be evaluated again."""
    from myrmidon.text import tail

    directory = Path(record.spec.cwd)
    written = directory / FIT_RECORD
    if written.is_file():
        obs = Observation.model_validate_json(written.read_text())
        coords = next((a.path for a in obs.inputs if a.role == "structure"), None)
        if obs.ok and coords and not record.meta.get("collected"):
            from myrmidon.engines.mimic.collect import fit_progress
            from myrmidon.engines.structure.prepare import atom_count
            from myrmidon.execution.pace import Pace, record_pace

            rate = fit_progress(record)[0].facts.get("rerun_seconds_per_frame")
            atoms = atom_count(ctx.workspace.resolve(coords)).value if rate else None
            if rate and atoms:
                record_pace(ctx.config.pace_file, Pace(
                    engine=dataset.METHOD, atoms=atoms, cores=1, s_per_frame=rate.value,
                    where=f"{ctx.workspace.root.name} {record.job_id}"))
        return obs
    err = directory / "fit.err"
    plan = json.loads((directory / PLAN).read_text()) if (directory / PLAN).is_file() else {}
    what = ("dataset" if "assemble" in plan else "evaluation" if "frozen" in plan else "fit")
    return Observation(ok=False, summary=f"{what} job {record.job_id} {state.value.lower()} "
                       "and wrote no record", error=ToolError(
                           code="FM_FIT_FAILED", message=f"the {what} job wrote no record"),
                       result=FrozenEvaluationSummary.model_validate(plan["frozen"])
                       if "frozen" in plan else None,
                       log_tail=tail(err.read_text(errors="replace"), 40) if err.is_file()
                       else None)


class MimicForceMatcher:
    """Datasets and fits of MiMiCPy's force matching, its reruns GROMACS's."""

    requires = frozenset({"mimicpy", "gromacs"})
    method = dataset.METHOD

    def reruns(self, request: FitInputs) -> int:
        if request.stage != "lj":
            return RERUNS[request.stage]
        return 1 + dataset.method()["lj_sigma_evaluations"]

    def assemble(self, ctx: ToolContext, request: DatasetRequest, directory: Path) -> Observation:
        return dataset.assemble(ctx, request, directory)

    def assemble_job(self, ctx: ToolContext, request: DatasetRequest, directory: Path,
                     resources: object) -> StageJob:
        return dataset_job(ctx, request, directory, resources)

    def fit(self, ctx: ToolContext, request: FitRequest, data: DatasetSummary,
            parent: FitSummary | None, fit_id: str, directory: Path) -> Observation:
        return run_fit(ctx, request, data, parent, fit_id, directory)

    def fit_job(self, ctx: ToolContext, request: FitRequest, data: DatasetSummary,
                parent: FitSummary | None, fit_id: str, directory: Path,
                resources: object) -> StageJob:
        return fit_job(ctx, request, data, parent, fit_id, directory, resources)

    def freeze(self, ctx: ToolContext, topology: Path, directory: Path) -> list[ArtifactRef]:
        top, written = partner_engine().bundle_topology(ctx, topology, directory)
        return [ArtifactRef.from_path(p, "topology" if p == top else "itp", root=directory)
                for p in (top, *(w for w in written if w != top))]

    def evaluate(self, ctx: ToolContext, data: DatasetSummary,
                 frozen: FrozenEvaluationSummary, directory: Path) -> Observation:
        return evaluate_final(ctx, data, frozen, directory)

    def evaluation_job(self, ctx: ToolContext, data: DatasetSummary,
                       frozen: FrozenEvaluationSummary, directory: Path,
                       resources: object) -> StageJob:
        return evaluation_job(ctx, data, frozen, directory, resources)


MATCHER = MimicForceMatcher()


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv[1]))
