"""Recalculate density observations from frozen coordinates, maps and trajectory segments."""

import json
import math
from statistics import fmean

import numpy as np

from myrmidon.analysis.trajectory import universe
from myrmidon.core.access import sealed_files
from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.mandate import read_mandate
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun
from myrmidon.orchestration.spec import pinned_spec
from myrmidon.workflows.ligand_placement.compile import SHIFT_KEY
from myrmidon.workflows.ligand_placement.measures import BINDINGS


class Site:
    """Observed voxels and the calculated density grid for the union of supplied starts."""

    def __init__(self, path, starts, radius, resolution):
        import mrcfile
        from scipy.spatial import cKDTree

        with mrcfile.mmap(path, mode="r") as m:
            h = m.header
            order = np.argsort([h.mapc, h.mapr, h.maps])
            data = m.data.T.transpose(order)
            self.spacing = np.array(m.voxel_size.tolist(), float)
            origin = np.array(h.origin.tolist(), float)
            if not origin.any():
                origin = self.spacing * np.array([h.nxstart, h.nystart, h.nzstart])[order]
            self.resolution = (2 * float(self.spacing.max()) if resolution == "nyquist"
                               else resolution)
            lo = np.floor((starts.min(0) - radius - origin) / self.spacing).astype(int)
            hi = np.ceil((starts.max(0) + radius - origin) / self.spacing).astype(int)
            self.reason = ""
            self.voxels = 0
            if (lo < 0).any() or (hi >= data.shape).any():
                self.reason = "off_map"
                return
            indices = np.indices(hi - lo + 1).reshape(3, -1).T
            xyz = origin + (indices + lo) * self.spacing
            indices = indices[cKDTree(starts).query(xyz)[0] < radius]
            self.observed = data[tuple((indices + lo).T)].astype(float)
        self.voxels = len(indices)
        if self.voxels < 2:
            self.reason = "too_few_voxels"
        elif not np.isfinite(self.observed).all():
            self.reason = "undefined_values"
        elif not np.ptp(self.observed):
            self.reason = "flat_map"
        # Reproduce the density model's four Gaussian widths plus atomic padding.
        sigma = self.resolution / (math.pi * math.sqrt(2))
        pad = np.ceil((4 * sigma + 2) / self.spacing).astype(int)
        self.shape = hi - lo + 1 + 2 * pad
        self.corner = origin + (lo - pad) * self.spacing
        self.selection = tuple((indices + pad).T)

    def _density(self, elements, positions):
        import gemmi

        calculator = gemmi.DensityCalculatorE()
        grid = calculator.grid
        grid.set_size(*map(int, self.shape))
        grid.set_unit_cell(gemmi.UnitCell(*(self.spacing * self.shape), 90, 90, 90))
        atom = gemmi.Atom()
        atom.b_iso = 4 * self.resolution**2
        upper = self.spacing * (self.shape - 1)
        for element, xyz in zip(elements, np.asarray(positions) - self.corner, strict=True):
            if (xyz >= 0).all() and (xyz <= upper).all():
                atom.element, atom.pos = gemmi.Element(element), gemmi.Position(*xyz)
                calculator.add_atom_density_to_grid(atom)
        return grid.array[self.selection].astype(float)

    def score(self, ligand, receptor):
        from scipy.stats import pearsonr

        if self.reason:
            return dict(correlation=None, receptor_only=None, ligand_share=None,
                        unavailable=self.reason)
        background = self._density(*receptor)
        contribution = self._density(*ligand)
        model = background + contribution

        def correlation(values):
            return float(pearsonr(self.observed, values).statistic) if np.ptp(values) else None

        return dict(correlation=correlation(model), receptor_only=correlation(background),
                    ligand_share=float(contribution.sum()/model.sum()) if model.sum() > 0 else None,
                    unavailable=None if np.ptp(model) else "flat_model")


def window(u, paths, fraction):
    """Stream selected frames with their original concatenated indices and times in ps."""
    selected = []
    offset = 0
    for part, path in enumerate(paths):
        u.load_new(str(path))
        times = [float(ts.time) for ts in u.trajectory]
        if times:
            selected = [row for row in selected if row[3] < times[0]]
            selected.extend((part, i, offset+i, t) for i, t in enumerate(times))
            offset += len(times)
    current = None
    for part, i, frame, time in selected[-math.ceil(len(selected) * fraction):]:
        if part != current:
            u.load_new(str(paths[part]))
            current = part
        ts = u.trajectory[i]
        yield frame, time, ts.positions.astype(float), ts.dimensions


def fit_only(rigid, candidates, tolerance):
    """Candidates within the stated tolerance of the highest rigid work correlation."""
    scores = {n: rigid.get(n, {}).get("correlation") for n in candidates}
    if not scores or None in scores.values():
        return []
    best = max(scores.values())
    return [n for n, value in scores.items() if best - value <= tolerance]


def aggregate(values):
    """Release means and signed differences between complete, frame-weighted pools."""
    out = {}
    for name, releases in values.items():
        means = [fmean(s) if s and None not in s else None for s in releases]
        out[name] = {"means": means, "pooled": fmean(v for s in releases for v in s)
                     if means and None not in means else None}
    for name, row in out.items():
        row["differences"] = {
            k: row["pooled"] - v["pooled"] if None not in (row["pooled"], v["pooled"]) else None
            for k, v in out.items() if k != name}
    return out


def _elements(atoms):
    from MDAnalysis.guesser.default_guesser import DefaultGuesser

    guess = DefaultGuesser(None).guess_atom_element
    return [getattr(a, "element", "") or guess(a.name) for a in atoms]


def heavy(path):
    atoms = universe(path).atoms
    elements = _elements(atoms)
    keep = [i for i, e in enumerate(elements) if e not in ("H", "D")]
    return [elements[i] for i in keep], atoms.positions[keep].astype(float)


class Sources:
    """The frozen inputs and most recent attempts of a study, without its scores."""

    def __init__(self, ws):
        self.files = {}
        self.ws = ws
        self.design = read_protocol(ws).design_of("ligand_placement")
        mandate = read_mandate(ws)
        self.pins = {ws.resolve(pin.path): pin.sha256 for pin in mandate.system_pins}
        self.sealed = sealed_files(ws.root)
        spec_path, self.spec = pinned_spec(ws)
        self.file(spec_path)
        self.runs = {run.stage: run for run in StageRun.all(ws, include_failed=True)}
        self.shifts = {lock.target: 10 * np.array(str(lock.keys[SHIFT_KEY]).split(), float)
                       for lock in mandate.locks if SHIFT_KEY in lock.keys}

    def file(self, name, digest=None):
        path = self.ws.resolve(name)
        if path.resolve() in self.sealed or not path.is_file() or (
                sha256_cached(path) != (digest or self.pins.get(path))):
            raise ValueError(f"unavailable or changed: {name}")
        self.files[self.ws.relpath(path)] = digest or self.pins[path]
        return path

    def binding(self, name):
        path, = [p for p in self.pins if p.parent.name.endswith(BINDINGS)
                 and p.name == f"{name}.json"]
        return json.loads(self.file(path).read_text())

    def structure(self, stage):
        run = self.runs.get(stage)
        if not run or run.status != "collected" or not (end := run.file("structure")):
            raise ValueError(f"missing endpoint: {stage}")
        return universe(self.file(end.path, end.sha256))

    def frames(self, stage, u):
        paths = [self.file(ref.path, ref.sha256) for ref in self.runs[stage].files("trajectory")]
        if not paths:
            raise ValueError(f"missing trajectory: {stage}")
        return window(u, paths, self.spec.evaluation.frames)


def recompute(ws, *, tie_tolerance: float) -> dict:
    """Rebuild the rigid and per-frame observations of an evaluated study."""
    source = Sources(ws)
    spec = source.spec
    path, = [p for p in source.pins if p.name == "assessment.json"]
    assessment = json.loads(source.file(path).read_text())
    receptor = heavy(source.file(assessment["receptor"]["path"]))
    starts = np.vstack([heavy(source.file(p))[1] for p in spec.design.candidates.values()])
    fitted = assessment["placement"]["fitted"]
    candidates = source.design.candidates
    result = {"maps": {}, "tie_tolerance": tie_tolerance, "fraction": spec.evaluation.frames}
    common = source.files.copy()
    resolution = spec.evaluation.resolution_a
    for role, name in (("work", spec.maps.work), ("reserved", spec.maps.reserved)):
        if not name:
            continue
        source.files = common.copy()
        site = Site(source.file(name), starts, 10 * spec.site.mask_padding_nm, resolution)
        resolution = site.resolution
        rigid = {k: site.score(heavy(source.file(f["path"], f["sha256"])), receptor)
                 for k, f in fitted.items()}
        if role == "work":
            result["fit_only"] = fit_only(rigid, candidates, tie_tolerance)
        map_files = source.files
        releases, values = {}, {}
        for label, candidate in candidates.items():
            values[label] = []
            for stage in candidate.release:
                rows = []
                source.files = {}
                releases[stage] = record = {"candidate": label, "frames": rows,
                                            "files": source.files}
                try:
                    binding = source.binding(label)
                    u = source.structure(stage)
                    elements = _elements(u.atoms[binding["receptor"]])
                    record["run_id"] = source.runs[stage].run_id
                    for frame, time, positions, _ in source.frames(stage, u):
                        xyz = positions + source.shifts[candidate.refine]
                        score = site.score((binding["elements"], xyz[binding["ligand"]]),
                                           (elements, xyz[binding["receptor"]]))
                        rows.append({"frame": frame, "time_ps": time, **score})
                except ValueError as exc:
                    record["missing"] = str(exc)
                values[label].append([row["correlation"] for row in rows]
                                     if "missing" not in record else [])
        result["maps"][role] = {"rigid": rigid, "files": map_files, "releases": releases,
                                "voxels": site.voxels,
                                "resolution_a": resolution, "summary": aggregate(values)}
    return result
