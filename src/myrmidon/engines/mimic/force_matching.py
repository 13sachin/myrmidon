"""Force matching with MiMiCPy against MiMiC reference forces: the engine's ``ForceMatcher``.

A revision is fitted in a directory of its own, on a copy of the topology it starts from
(``mimicpy fm`` writes its derived topology beside the one it reads). Its input file is
compiled from the force-matching method's values, the dataset's frames and the caller's
settings, each key's source recorded beside it; the classical rerun ``fm`` subtracts is
compiled by the MM partner from the coupled run's own parameter file, never the coupled one.
After the fit, the written topology is rerun by GROMACS on every frame, and only those
forces state the revision's training and held-out errors.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.fitting import DatasetSummary, FitSummary, ParameterShift
from myrmidon.core.observation import Observation, ToolError
from myrmidon.core.tool import ToolContext
from myrmidon.core.validation import Finding, Precondition
from myrmidon.engines import process
from myrmidon.engines.fitting import DatasetRequest, FitRequest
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
from myrmidon.engines.partner import RerunRequest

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


def _pairs(region: Region) -> int:
    held = [region.qm.top.topol_dict.get_pairs(m) for m in sorted(set(region.molecules))]
    return sum(len(p[0]) for p in held if p)


def physicality(parent: Region, fitted: Region, bound: dict[str, Any]) -> list[Finding]:
    """What a fitted parameter set says of itself: a harmonic bond or angle constant that is
    not positive (no restoring force), an equilibrium angle outside its range or a bond
    moved further than the method allows from the parent's, and improper or pair rows the
    write-back dropped."""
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
        parent_b0 = before.get(key, values)[0]
        out = (not low < values[0] < high) if term == "angles" else (
            abs(values[0] - parent_b0) > bound["max_bond_length_shift_fraction"] * parent_b0)
        if out:
            found.append(Finding(
                id="FM_GEOMETRY_OUT_OF_RANGE", message=f"the fitted {term[:-1]} {name} has "
                f"equilibrium value {values[0]:.4g}, out of range for its kind",
                suggestion="fit force constants only"))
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
    parent charges of atoms within the boundary reset depth (refused: the topology would
    change the system's net charge or the cut's bonds); and equivalence classes merging
    atoms whose parent charges spread wider than the method's bound (said)."""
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
    classes: dict[float, list[int]] = {}
    for i in (i for r in ("target_heavy", "target_hydrogen") for i in roles.get(r, [])):
        classes.setdefault(round(float(fitted.charges[i]), 6), []).append(i)
    for members in (m for m in classes.values() if len(m) > 1):
        spread = float(np.ptp(parent.charges[members]))
        if spread > bound["equivalence_spread_warn_e"]:
            found.append(Finding(
                id="FM_EQUIVALENCE_SPREAD", message=f"one fitted charge replaces "
                f"{', '.join(fitted.labels[i] for i in members)}, whose parent charges spread "
                f"{spread:.3f} e", suggestion="equivalence by atom name, not atom type"))
    return found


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


def run_fit(ctx: ToolContext, request: FitRequest, data: DatasetSummary,
            parent: FitSummary | None, fit_id: str, directory: Path) -> Observation:
    """One revision: fm on a copy of the topology it starts from, its written topology rerun
    by GROMACS on every frame, and the revision held to closure, conservation and
    physicality."""
    bound = method()
    if "fm" not in ctx.engines["mimicpy"].subcommands:
        raise refuse("FM_MIMICPY_INCOMPLETE", "this mimicpy offers no fm")
    files = {k: resolve_in_ws(ctx, getattr(data, k)) for k in
             ("reference", "trajectory", "coords", "selection", "index", "parameters")}
    partner = partner_engine()
    directory.mkdir(parents=True, exist_ok=True)
    start = partner.relocate_topology(
        ctx, resolve_in_ws(ctx, parent.topology if parent else data.topology), directory)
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
    argv = [mimicpy_bin(ctx), "fm", "-top", start, "-sele", files["selection"], "-fmdata",
            files["reference"], "-fi", fm_input, "-trr", files["trajectory"], "-mdp", rerun_mdp,
            "-ndx", files["index"], "-coords", files["coords"], "-gmx",
            ctx.engines["gromacs"].path, FLAGS[request.stage], "-n_processes", "1",
            *(["-grid_search"] if request.grid else [])]
    proc = process.run(ctx, "mimicpy", argv, directory, timeout=24 * 3600)
    (directory / "fm.stdout").write_text(proc.stdout)
    (directory / "fm.stderr").write_text(proc.stderr)
    root = ctx.workspace.root
    written = [ArtifactRef.from_path(p, role, root=root) for p, role in (
        (fm_input, "fm_input"), (rerun_mdp, "mdp"), (directory / "fm.log", "log"))
               if p.is_file()]
    fitted = _fitted_topology(request.stage, start, directory)
    if proc.returncode not in (0, 3) or fitted is None:
        said = (proc.stderr or proc.stdout).strip()
        code = ("FM_CHARGE_CONSERVATION_FAILED" if "charge fit acceptance failed" in said
                else "FM_FIT_FAILED")
        return Observation(ok=False, summary=f"{fit_id}: mimicpy fm failed: {said[-300:]}",
                           error=ToolError(code=code, message=said[-600:]),
                           artifacts=written, log_tail=said[-2000:])
    topology = directory / f"{fit_id}.top"
    topology.write_text(fitted.read_text())
    before = read_region(ctx, start, files["coords"], files["selection"])
    after = read_region(ctx, topology, files["coords"], files["selection"])
    reference = reference_forces(files["reference"], after)
    rerun = partner.rerun_forces(ctx, RerunRequest(topology, files["coords"],
                                                   files["trajectory"], files["parameters"],
                                                   directory / "verification", "fitted"))
    classical = classical_forces(files["coords"], rerun, after.ids)
    position = {atom: i for i, atom in enumerate(after.ids)}
    roles = {role: [position[a] for a in atoms] for role, atoms in data.roles.items()}
    groups = after.groups(roles)
    sigma_v, sigma_e = electrostatic_errors(files["reference"], after, after.charges,
                                            data.training_frames)
    closure = None if request.stage == "charges" else closure_error(directory)
    findings = [*charge_findings(before, after, roles, bound), *physicality(before, after, bound)]
    vectors = _vectors(directory / f"{fit_id}.vectors.json", after,
                       (reference - classical)[data.training_frames],
                       [files["reference"], rerun], root)
    summary = FitSummary(
        fit=fit_id, dataset=data.name, stage=request.stage,
        parent_fit=parent.fit if parent else "", topology=ctx.workspace.relpath(topology),
        esp_relative_error=sigma_v, field_relative_error=sigma_e, force_closure_error=closure,
        training=force_errors(reference, classical, data.training_frames, groups),
        held_out=force_errors(reference, classical, data.held_out_frames, groups),
        shifts=parameter_shifts(before, after), vectors=ctx.workspace.relpath(vectors))
    written += [ArtifactRef.from_path(topology, "topology", root=root),
                ArtifactRef.from_path(vectors, "vectors", root=root),
                ArtifactRef.from_path(rerun, "fm_rerun", root=root),
                *(ArtifactRef.from_path(p, "itp", root=root)
                  for p in sorted(directory.glob(f"{PREFIXES[request.stage]}*.itp")))]
    return judged(summary, findings, written, bound, request.advisory)


def judged(summary: FitSummary, findings: list[Finding], artifacts: list[ArtifactRef],
           bound: dict[str, Any], advisory: bool) -> Observation:
    """The revision as its checks leave it: refused for unconserved charge; for a force
    closure above the method's bound or unread, failed as ``FM_CLOSURE_FAILED`` (the
    written topology does not reproduce what was fitted), or kept and marked when the call
    asked for advisory closure."""
    error = None
    stop = next((f for f in findings if f.severity == "block"), None)
    closure, limit = summary.force_closure_error, bound["max_force_closure_error"]
    if stop is not None:
        error = ToolError(code=stop.id, message=stop.message, hint=stop.suggestion)
    elif summary.stage != "charges" and (closure is None or closure > limit):
        said = (f"the rerun of {summary.topology} reproduces the fitted force change to "
                f"{closure:.1%}, above {limit:.0%}" if closure is not None
                else "fm stated no force closure for the written topology")
        if advisory:
            findings.append(Finding(id="FM_CLOSURE_FAILED", message=said))
        else:
            error = ToolError(code="FM_CLOSURE_FAILED", message=said,
                              hint="read the revision's fm.log; do not run on its topology")
    errors, held = summary.training, summary.held_out
    return Observation(
        ok=error is None, result=summary, findings=findings, artifacts=artifacts, error=error,
        summary=f"{summary.fit} ({summary.stage}): training force error "
        f"{errors.force_rmse:.1f} kJ/mol/nm ({errors.relative_force_rmse:.3f} relative)"
        + (f", held out {held.relative_force_rmse:.3f}" if held else "")
        + (f", force closure {closure:.2%}" if closure is not None else "")
        + f", potential error {summary.esp_relative_error:.3f}"
        + (f"; {error.code}: {error.message}" if error else ""))


class MimicForceMatcher:
    """Datasets and fits of MiMiCPy's force matching, its reruns GROMACS's."""

    requires = frozenset({"mimicpy", "gromacs"})

    def assemble(self, ctx: ToolContext, request: DatasetRequest,
                 directory: Path) -> Observation:
        return dataset.assemble(ctx, request, directory)

    def fit(self, ctx: ToolContext, request: FitRequest, data: DatasetSummary,
            parent: FitSummary | None, fit_id: str, directory: Path) -> Observation:
        return run_fit(ctx, request, data, parent, fit_id, directory)


MATCHER = MimicForceMatcher()
