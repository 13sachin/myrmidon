"""Biochemical process metrics a script computes on an MDAnalysis Universe or on arrays it
already holds: proton-transfer and bond-alternation coordinates, smooth coordination
numbers, out-of-plane displacements and pyramidalization, near-attack populations, a
two-dimensional free-energy surface and sampled occupancy, the proton sharing of a
hydrogen bond, metal-polyhedron indices, the solvent margin of a quantum region, ring
puckering and folding, and the paired contrasts of two arms run from matched starts.

    from myrmidon_study import metrics

    time_ps, r_da, delta = metrics.proton_transfer_coordinates(u, donor, proton, acceptor)

Distances are in Å, angles in degrees, times in ps and free energies in kJ/mol. Every
distance takes the minimum image in the frame's box. Atoms are given as an MDAnalysis
``Atom`` or a one-atom ``AtomGroup``; an ordered path or ring is given as an ``AtomGroup``
or as a sequence of single atoms, which keeps the order written (a selection is sorted by
atom index, a sequence is not).
"""

from __future__ import annotations

import numpy as np

#: the Boltzmann constant, kJ/(mol K)
KB_KJ_MOL_K = 0.008314462618
#: the tetrahedral angle, degrees
TETRAHEDRAL_DEG = float(np.degrees(np.arccos(-1.0 / 3.0)))


def _single(group):
    """The one atom of an ``Atom`` or a one-atom ``AtomGroup``."""
    if not hasattr(group, "indices"):
        return group
    if len(group) != 1:
        raise ValueError(f"one atom is needed; the group holds {len(group)}")
    return group[0]


def _ordered_atoms(atoms):
    """An ``AtomGroup`` in the order given: the group itself, or the single atoms of a
    sequence in the sequence's order."""
    if hasattr(atoms, "indices"):
        return atoms
    singles = [_single(a) for a in atoms]
    if not singles:
        raise ValueError("at least one atom is needed")
    return singles[0].universe.atoms[[a.index for a in singles]]


def _relative(positions, origin, box) -> np.ndarray:
    """``positions`` from ``origin``, each by its minimum image in ``box``."""
    vectors = np.asarray(positions, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    if box is None:
        return vectors
    from MDAnalysis.lib.distances import minimize_vectors

    return minimize_vectors(np.atleast_2d(vectors), box).reshape(vectors.shape)


def _sorted_angles(angles_deg, count: int) -> np.ndarray:
    """``count`` finite ligand-metal-ligand angles, ascending."""
    angles = np.asarray(angles_deg, dtype=float)
    if angles.shape != (count,) or not np.isfinite(angles).all():
        raise ValueError(f"{count} finite ligand-metal-ligand angles are needed; got "
                         f"an array of shape {angles.shape}")
    return np.sort(angles)


def proton_transfer_coordinates(u, donor, proton, acceptor):
    """The donor-acceptor distance and the proton-sharing coordinate of each frame:
    ``(time_ps, r_da_a, delta_a)`` with ``delta_a = d(donor, proton) - d(proton, acceptor)``,
    negative while the proton is on the donor, zero where it is shared equally, positive
    once it is on the acceptor."""
    from MDAnalysis.lib.distances import calc_bonds

    atoms = _ordered_atoms([donor, proton, acceptor])
    time_ps, r_da, delta = [], [], []
    for ts in u.trajectory:
        p = atoms.positions
        d_dh, d_ha, d_da = calc_bonds(p[[0, 1, 0]], p[[1, 2, 2]], box=ts.dimensions)
        time_ps.append(ts.time)
        r_da.append(d_da)
        delta.append(d_dh - d_ha)
    return np.array(time_ps, dtype=float), np.array(r_da), np.array(delta)


def bond_length_alternation(u, ordered_atoms):
    """The bond-length alternation along a path of three or more atoms in each frame:
    ``(time_ps, bla_a)``, the mean of the path's first, third, ... bond lengths less the
    mean of its second, fourth, ... . On three atoms it is the asymmetry of the two bonds
    at the middle atom (a carboxylate's or an imidazole's tautomer coordinate)."""
    from MDAnalysis.lib.distances import calc_bonds

    atoms = _ordered_atoms(ordered_atoms)
    if len(atoms) < 3:
        raise ValueError(f"a path of three or more atoms is needed; got {len(atoms)}")
    time_ps, bla = [], []
    for ts in u.trajectory:
        p = atoms.positions
        bonds = calc_bonds(p[:-1], p[1:], box=ts.dimensions)
        time_ps.append(ts.time)
        bla.append(bonds[0::2].mean() - bonds[1::2].mean())
    return np.array(time_ps, dtype=float), np.array(bla)


def continuous_coordination(u, centers, partners, r0_a: float, *, n: int = 6, m: int = 12):
    """The smooth coordination number of each center in each frame: ``(time_ps, cn)`` with
    ``cn`` of shape ``(frames, centers)``, the sum over ``partners`` of the rational
    switching function ``(1 - x**n) / (1 - x**m)`` at ``x = r / r0_a`` (``n / m`` at
    ``x = 1``). An atom in both groups is not its own partner."""
    from MDAnalysis.lib.distances import distance_array

    if not r0_a > 0 or not 0 < n < m:
        raise ValueError(f"r0_a > 0 and 0 < n < m are needed; got r0_a={r0_a}, n={n}, m={m}")
    centers, partners = _ordered_atoms(centers), _ordered_atoms(partners)
    time_ps, cn = [], []
    for ts in u.trajectory:
        r = distance_array(centers.positions, partners.positions, box=ts.dimensions)
        x = r / r0_a
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(np.abs(x - 1.0) < 1e-6, n / m, (1.0 - x**n) / (1.0 - x**m))
        time_ps.append(ts.time)
        cn.append(np.where(r < 1e-8, 0.0, s).sum(axis=1))
    return np.array(time_ps, dtype=float), np.array(cn)


def plane_displacement(u, apex, plane_atoms, *, away_from=None):
    """The signed distance of ``apex`` from the plane of three or more ``plane_atoms`` in
    each frame: ``(time_ps, displacement_a)``. Three atoms define the plane exactly; four
    or more (a heme's pyrrole nitrogens) define their least-squares plane.

    With ``away_from`` (one atom, such as a proximal axial ligand) a positive displacement
    is on the side of the plane opposite that atom. Without it, the positive side is the
    one ``(p1 - p0) x (p2 - p0)`` of the first three plane atoms points to; a
    least-squares plane takes that side in the first frame and keeps it from each frame
    to the next."""
    apex = _single(apex)
    plane = _ordered_atoms(plane_atoms)
    if len(plane) < 3:
        raise ValueError(f"a plane needs three or more atoms; got {len(plane)}")
    away = None if away_from is None else _single(away_from)
    time_ps, displacement, previous = [], [], None
    for ts in u.trajectory:
        origin = plane.positions[0]
        p = _relative(plane.positions, origin, ts.dimensions)
        centroid = p.mean(axis=0)
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        if len(plane) > 3:
            fitted = np.linalg.svd(p - centroid)[-1][-1]
            normal = fitted if fitted @ (normal if previous is None else previous) >= 0 \
                else -fitted
        normal = normal / np.linalg.norm(normal)
        previous = normal
        if away is not None and normal @ (
                centroid - _relative(away.position, origin, ts.dimensions)) < 0:
            normal = -normal
        time_ps.append(ts.time)
        displacement.append(normal @ (_relative(apex.position, origin, ts.dimensions)
                                      - centroid))
    return np.array(time_ps, dtype=float), np.array(displacement)


def improper_pyramidalization(u, center, a1, a2, a3):
    """The pyramidalization of ``center`` with substituents ``a1``, ``a2``, ``a3`` in each
    frame: ``(time_ps, chi_deg)``, the dihedral ``a1-center-a3-a2`` less its planar value
    of 180 degrees, in ``[-180, 180)``. It is 0 at a planar center and 60 in magnitude at
    an ideal tetrahedral one; exchanging ``a1`` and ``a2`` reverses its sign."""
    from MDAnalysis.lib.distances import calc_dihedrals

    atoms = _ordered_atoms([a1, center, a3, a2])
    time_ps, chi = [], []
    for ts in u.trajectory:
        p = atoms.positions
        w = calc_dihedrals(p[[0]], p[[1]], p[[2]], p[[3]], box=ts.dimensions)[0]
        time_ps.append(ts.time)
        chi.append(np.degrees((w % (2 * np.pi)) - np.pi))
    return np.array(time_ps, dtype=float), np.array(chi)


def nac_fraction(distances_a, angles_deg, *, distance_max_a: float,
                 angle_range_deg: tuple[float, float]) -> dict[str, float | int]:
    """The fraction of frames in a near-attack conformation: of the frames whose distance
    and angle are both finite (``n_frames``), those with the distance at most
    ``distance_max_a`` and the angle within ``angle_range_deg`` (``n_nac``); ``fraction``
    is nan where no frame is finite."""
    d, angle = np.asarray(distances_a, dtype=float), np.asarray(angles_deg, dtype=float)
    finite = np.isfinite(d) & np.isfinite(angle)
    lo, hi = angle_range_deg
    n_frames = int(finite.sum())
    n_nac = int((finite & (d <= distance_max_a) & (angle >= lo) & (angle <= hi)).sum())
    return {"fraction": n_nac / n_frames if n_frames else float("nan"),
            "n_nac": n_nac, "n_frames": n_frames}


def free_energy_2d(x, y, temperature_k: float, *, bins: int | tuple[int, int] = 40,
                   x_range=None, y_range=None,
                   y_is_polar_angle_deg: bool = False) -> dict[str, np.ndarray]:
    """The Boltzmann free-energy surface of two sampled coordinates at ``temperature_k``:
    ``x_edges``, ``y_edges``, ``counts`` and ``pmf_kj_mol`` (both of shape ``(nx, ny)``),
    the latter ``-kB T ln`` of the sampled density, zero at its minimum and nan in a bin
    no sample fell in.

    The density of a bin is its count over its width in ``x`` and in ``y``. With
    ``y_is_polar_angle_deg`` (``y`` an angle between two directions, within 0 to 180
    degrees) the measure of a ``y`` bin is its solid-angle element ``cos(lo) - cos(hi)``
    instead of its width, so directions distributed isotropically give a flat surface
    rather than one biased by ``-kB T ln sin(theta)``."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if not temperature_k > 0 or not finite.any():
        raise ValueError("a positive temperature and at least one finite sample are needed")
    counts, x_edges, y_edges = np.histogram2d(x[finite], y[finite], bins=bins,
                                              range=[x_range, y_range])
    measure = np.diff(y_edges)
    if y_is_polar_angle_deg:
        if y_edges[0] < -1e-9 or y_edges[-1] > 180.0 + 1e-9:
            raise ValueError("a polar angle lies within 0 to 180 degrees; the y bins span "
                             f"{y_edges[0]:g} to {y_edges[-1]:g}")
        measure = -np.diff(np.cos(np.radians(np.clip(y_edges, 0.0, 180.0))))
    with np.errstate(divide="ignore"):
        pmf = -KB_KJ_MOL_K * temperature_k * np.log(
            counts / (np.diff(x_edges)[:, None] * measure[None, :]))
    pmf = np.where(counts > 0, pmf, np.nan)
    return {"x_edges": x_edges, "y_edges": y_edges, "counts": counts,
            "pmf_kj_mol": pmf - np.nanmin(pmf)}


def occupancy_2d(x, y, *, bins: int | tuple[int, int] = 40, x_range=None, y_range=None,
                 y_is_polar_angle_deg: bool = False) -> dict[str, np.ndarray | int]:
    """The sampled occupancy of two coordinates, with no claim of equilibrium: ``x_edges``,
    ``y_edges``, ``counts``, ``fraction`` (a bin's count over ``n_samples``, the number of
    samples finite in both coordinates) and ``density`` (its fraction over its area), all
    of shape ``(nx, ny)``; ``fraction`` and ``density`` are nan in a bin no sample fell in.

    With ``y_is_polar_angle_deg`` (``y`` an angle between two directions, within 0 to 180
    degrees) the ``y`` bins are uniform in ``cos(theta)`` and a bin's area is its width in
    ``x`` times its width in ``cos(theta)``, so directions distributed isotropically fill
    every angular bin equally. ``cos_theta_edges`` then holds the ascending bin edges and
    ``y_edges`` the same edges in degrees, descending from 180 to 0 over the full range;
    the columns of ``counts`` follow them. ``y_range`` stays in degrees."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    n_samples = int(finite.sum())
    if not n_samples:
        raise ValueError("at least one sample finite in both coordinates is needed")
    x, y = x[finite], y[finite]
    if y_is_polar_angle_deg:
        lo, hi = (0.0, 180.0) if y_range is None else y_range
        if min(y.min(), lo) < -1e-9 or max(y.max(), hi) > 180.0 + 1e-9:
            raise ValueError("a polar angle lies within 0 to 180 degrees; the samples and "
                             f"range span {min(y.min(), lo):g} to {max(y.max(), hi):g}")
        y = np.cos(np.radians(np.clip(y, 0.0, 180.0)))
        y_range = (-1.0, 1.0) if y_range is None else tuple(
            float(np.cos(np.radians(np.clip(angle, 0.0, 180.0)))) for angle in (hi, lo))
    counts, x_edges, y_edges = np.histogram2d(x, y, bins=bins, range=[x_range, y_range])
    area = np.diff(x_edges)[:, None] * np.diff(y_edges)[None, :]
    fraction = np.where(counts > 0, counts / n_samples, np.nan)
    found = {"x_edges": x_edges, "y_edges": y_edges, "counts": counts, "fraction": fraction,
             "density": fraction / area, "n_samples": n_samples}
    if y_is_polar_angle_deg:
        found["cos_theta_edges"] = y_edges
        found["y_edges"] = np.degrees(np.arccos(np.clip(y_edges, -1.0, 1.0)))
    return found


def proton_sharing_summary(r_da_a, delta_a) -> dict[str, float | int]:
    """Where the proton of a hydrogen bond stays and how often it transfers, over the
    frames whose donor-acceptor distance and proton-sharing coordinate
    ``delta_a = d(donor, proton) - d(proton, acceptor)`` are both finite (``n_frames``):
    ``donor_side_fraction`` (``delta_a < 0``) and ``acceptor_side_fraction``
    (``delta_a > 0``), ``sign_changes`` (the changes of sign of ``delta_a`` along the
    frames, a frame at exactly zero counting for neither side), ``recrossings`` (the sign
    changes after the first: none for a single transfer, one for a transfer and its
    return), and ``r_da_min_a``, ``r_da_median_a`` and ``delta_median_a``."""
    r_da, delta = np.asarray(r_da_a, dtype=float), np.asarray(delta_a, dtype=float)
    finite = np.isfinite(r_da) & np.isfinite(delta)
    n_frames = int(finite.sum())
    if not n_frames:
        raise ValueError("at least one frame finite in both coordinates is needed")
    r_da, delta = r_da[finite], delta[finite]
    signs = np.sign(delta[delta != 0.0])
    sign_changes = int(np.sum(signs[1:] != signs[:-1]))
    return {"n_frames": n_frames,
            "donor_side_fraction": float((delta < 0.0).sum() / n_frames),
            "acceptor_side_fraction": float((delta > 0.0).sum() / n_frames),
            "sign_changes": sign_changes, "recrossings": max(0, sign_changes - 1),
            "r_da_min_a": float(np.min(r_da)), "r_da_median_a": float(np.median(r_da)),
            "delta_median_a": float(np.median(delta))}


def start_spread(values) -> dict[str, object]:
    """The spread of one quantity across the starts that measured it: how many (``n``), the
    ``mean``, the sample standard deviation ``std`` (None for one start), the ``min`` and the
    ``max``; every field but ``n`` None where there is none. It describes the starts as
    made, whatever their kind: a spread of velocity seeds is no spread of conformers."""
    found = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return {"n": len(found), "mean": float(np.mean(found)) if found else None,
            "std": float(np.std(found, ddof=1)) if len(found) > 1 else None,
            "min": min(found) if found else None, "max": max(found) if found else None}


def paired_contrasts(starts, arm_a: str, arm_b: str) -> dict[str, object]:
    """The contrast ``arm_a - arm_b`` of one quantity between two arms run from matched
    starts. Each of ``starts`` is a mapping with its ``start`` name, its ``independence``
    (one that states none is no independent conformer: it counts as ``"shared_start"``)
    and the value of each arm under the arm's name; an arm that is absent, None or not
    finite did not complete.

    Every start given counts in ``attempted_starts``; one with both arms complete adds its
    ``start``, ``independence``, two arm values and ``contrast`` to ``per_start``
    (``completed_starts``), and any other is named in ``incomplete_starts``.
    ``mean_contrast`` is the mean over the independent-conformer starts
    (``independent_starts``), over every completed start where there is none, and None
    where no start completed. ``positive_starts``, ``negative_starts`` and ``zero_starts``
    count the completed contrasts above, below and exactly at zero, unrounded; with
    ``incomplete_starts`` they account for every start attempted. ``consistent_direction``
    is whether every completed contrast has the same strict sign: a zero has none.

    ``start_spread`` is the spread of the completed contrasts over every completed start
    (``start_spread``), and ``start_independence`` the kinds of start they are.

    ``across_start_interval`` is the 95 % Student-t confidence interval ``[lo, hi]`` of
    the mean contrast over the independent-conformer starts, ``mean -+ t(0.975, k - 1) *
    s / sqrt(k)`` with ``s`` their sample standard deviation, for any ``k`` of two or more;
    None below two, where no standard deviation exists. Starts that share a conformer
    sample its thermal noise, not the spread between conformers, so they enter neither.

    A start may state each arm's standard error of its value under ``standard_error``
    (arm -> error, as the series reducer estimates it from the statistical inefficiency
    of the arm's own series). Each completed start then states
    ``within_run_standard_error``, the two arms' errors combined in quadrature,
    ``sqrt(se_a**2 + se_b**2)``: each run's own fluctuation over the window measured, which
    says nothing of the spread between starts. It is None where an arm states no error,
    and ``without_standard_error`` names those arms."""
    def value(row, arm):
        found = row.get(arm)
        return float(found) if found is not None and np.isfinite(float(found)) else None

    per_start, incomplete = [], []
    for row in starts:
        a, b = value(row, arm_a), value(row, arm_b)
        if a is None or b is None:
            incomplete.append(row["start"])
            continue
        errors = {arm: value(row.get("standard_error") or {}, arm) for arm in (arm_a, arm_b)}
        absent = [arm for arm, error in errors.items() if error is None]
        per_start.append({"start": row["start"],
                          "independence": row.get("independence", "shared_start"),
                          arm_a: a, arm_b: b, "contrast": a - b,
                          "within_run_standard_error": None if absent else float(
                              np.hypot(errors[arm_a], errors[arm_b])),
                          "without_standard_error": absent})
    contrasts = [p["contrast"] for p in per_start]
    independent = [p["contrast"] for p in per_start
                   if p["independence"] == "independent_conformer"]
    k = len(independent)
    interval = None
    if k >= 2:
        from scipy import stats

        half = float(stats.t.ppf(0.975, k - 1) * np.std(independent, ddof=1) / np.sqrt(k))
        interval = [float(np.mean(independent)) - half, float(np.mean(independent)) + half]
    return {"contrast": f"{arm_a}_minus_{arm_b}", "attempted_starts": len(starts),
            "completed_starts": len(per_start), "incomplete_starts": incomplete,
            "independent_starts": k, "per_start": per_start,
            "positive_starts": sum(c > 0 for c in contrasts),
            "negative_starts": sum(c < 0 for c in contrasts),
            "zero_starts": sum(c == 0 for c in contrasts),
            "mean_contrast": float(np.mean(independent or contrasts)) if contrasts else None,
            "consistent_direction": bool(contrasts) and (
                all(c > 0 for c in contrasts) or all(c < 0 for c in contrasts)),
            "start_spread": start_spread(contrasts),
            "start_independence": sorted({p["independence"] for p in per_start}),
            "across_start_interval": interval}


def qmmm_solvent_margin(u, center, qm_solvent, mm_solvent):
    """How far the classical solvent stays outside the quantum solvent shell around
    ``center`` in each frame: ``(time_ps, r_max_qm_a, r_min_mm_a, margin_a)``, the farthest
    quantum solvent atom, the nearest classical solvent atom, and the latter less the
    former. A positive margin is an intact shell; a negative one is a classical molecule
    nearer the center than a quantum one."""
    from MDAnalysis.lib.distances import distance_array

    center = _single(center)
    qm, mm = _ordered_atoms(qm_solvent), _ordered_atoms(mm_solvent)
    time_ps, r_qm, r_mm = [], [], []
    for ts in u.trajectory:
        origin = center.position[None, :]
        time_ps.append(ts.time)
        r_qm.append(distance_array(origin, qm.positions, box=ts.dimensions).max())
        r_mm.append(distance_array(origin, mm.positions, box=ts.dimensions).min())
    r_qm, r_mm = np.array(r_qm), np.array(r_mm)
    return np.array(time_ps, dtype=float), r_qm, r_mm, r_mm - r_qm


def tau4(angles_deg) -> tuple[float, float]:
    """The four-coordinate geometry indices ``(tau4, tau4_prime)`` of the six
    ligand-metal-ligand angles: with ``alpha <= beta`` the two largest and ``t`` the
    tetrahedral angle, ``tau4 = (360 - (alpha + beta)) / (360 - 2 t)`` and
    ``tau4_prime = (beta - alpha) / (360 - t) + (180 - beta) / (180 - t)``. Both are 1 at
    an ideal tetrahedron and 0 at an ideal square plane."""
    alpha, beta = _sorted_angles(angles_deg, 6)[-2:]
    t = TETRAHEDRAL_DEG
    return (float((360.0 - (alpha + beta)) / (360.0 - 2.0 * t)),
            float((beta - alpha) / (360.0 - t) + (180.0 - beta) / (180.0 - t)))


def tau5(angles_deg) -> float:
    """The five-coordinate geometry index of the ten ligand-metal-ligand angles:
    ``(beta - alpha) / 60`` with ``alpha <= beta`` the two largest; 1 at an ideal trigonal
    bipyramid and 0 at an ideal square pyramid."""
    alpha, beta = _sorted_angles(angles_deg, 10)[-2:]
    return float((beta - alpha) / 60.0)


def octahedral_distortion(angles_deg, bonds_a=None) -> dict[str, float]:
    """The distortion of a six-coordinate center from its fifteen ligand-metal-ligand
    angles, the twelve smallest taken as cis and the three largest as trans:
    ``angle_variance_deg2``, the variance of the cis angles about 90 degrees (their summed
    squared deviations over 11), and ``mean_trans_deg``.

    With the six metal-ligand distances ``bonds_a`` it adds ``bond_distortion``, the mean
    squared relative deviation of the distances from their mean, and
    ``axial_elongation_a``, the mean of the two longest less the mean of the four
    shortest."""
    angles = _sorted_angles(angles_deg, 15)
    found = {"angle_variance_deg2": float(((angles[:12] - 90.0) ** 2).sum() / 11.0),
             "mean_trans_deg": float(angles[12:].mean())}
    if bonds_a is not None:
        d = np.sort(np.asarray(bonds_a, dtype=float))
        if d.shape != (6,) or not (np.isfinite(d).all() and (d > 0).all()):
            raise ValueError("six finite positive metal-ligand distances are needed; got "
                             f"an array of shape {d.shape}")
        found["bond_distortion"] = float((((d - d.mean()) / d.mean()) ** 2).mean())
        found["axial_elongation_a"] = float(d[4:].mean() - d[:4].mean())
    return found


def cremer_pople_ring6(u, ring6_atoms):
    """The Cremer-Pople puckering coordinates of a six-membered ring in each frame:
    ``(time_ps, q_a, theta_deg, phi_deg)``, the total puckering amplitude, the polar angle
    in 0 to 180 degrees and the phase angle in 0 to 360 degrees.

    The six atoms are given in ring order, and the order sets the reference: a pyranose
    given as ``[O5, C1, C2, C3, C4, C5]`` has ``theta`` 0 in the 4C1 chair, 180 in the 1C4
    chair and 90 in its boats and twist-boats. ``phi`` carries no meaning at a chair,
    where the amplitude it is the phase of vanishes."""
    ring = _ordered_atoms(ring6_atoms)
    if len(ring) != 6:
        raise ValueError(f"six ring atoms are needed; got {len(ring)}")
    j = np.arange(6)
    time_ps, q, theta, phi = [], [], [], []
    for ts in u.trajectory:
        r = _relative(ring.positions, ring.positions[0], ts.dimensions)
        r = r - r.mean(axis=0)
        normal = np.cross(np.sin(2 * np.pi * j / 6) @ r, np.cos(2 * np.pi * j / 6) @ r)
        z = r @ (normal / np.linalg.norm(normal))
        q2_cos = np.sqrt(2 / 6) * (z * np.cos(4 * np.pi * j / 6)).sum()
        q2_sin = -np.sqrt(2 / 6) * (z * np.sin(4 * np.pi * j / 6)).sum()
        q2, q3 = np.hypot(q2_cos, q2_sin), np.sqrt(1 / 6) * (z * (-1.0) ** j).sum()
        time_ps.append(ts.time)
        q.append(np.hypot(q2, q3))
        theta.append(np.degrees(np.arctan2(q2, q3)))
        phi.append(np.degrees(np.arctan2(q2_sin, q2_cos)) % 360.0)
    return np.array(time_ps, dtype=float), np.array(q), np.array(theta), np.array(phi)


def ring_fold_angle(u, wing1_atoms, wing2_atoms):
    """The fold of two ring wings about the hinge they share in each frame:
    ``(time_ps, fold_deg)`` in 0 to 180 degrees, 180 where the wings lie flat on opposite
    sides of the hinge and less as they fold toward each other (a butterfly fold of 30
    degrees reads 150).

    Each wing is three or more atoms, and both begin with the same two hinge atoms in the
    same order: ``[hinge_a, hinge_b, w, ...]``. A wing's direction is that of the centroid
    of its remaining atoms from the hinge axis, perpendicular to the axis; the fold is the
    angle between the two wings' directions."""
    wing1, wing2 = _ordered_atoms(wing1_atoms), _ordered_atoms(wing2_atoms)
    if min(len(wing1), len(wing2)) < 3 or list(wing1.indices[:2]) != list(wing2.indices[:2]):
        raise ValueError("each wing is three or more atoms and begins with the same two "
                         "hinge atoms")
    time_ps, fold = [], []
    for ts in u.trajectory:
        origin = wing1.positions[0]
        axis = _relative(wing1.positions[1], origin, ts.dimensions)
        axis = axis / np.linalg.norm(axis)
        directions = []
        for wing in (wing1, wing2):
            out = _relative(wing.positions[2:], origin, ts.dimensions).mean(axis=0)
            out = out - (out @ axis) * axis
            directions.append(out / np.linalg.norm(out))
        time_ps.append(ts.time)
        fold.append(np.degrees(np.arccos(np.clip(directions[0] @ directions[1], -1.0, 1.0))))
    return np.array(time_ps, dtype=float), np.array(fold)
