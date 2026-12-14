"""Classical ensembles held to a reference ensemble: one Observable (by digest) measured over
a reference stage and over classical stages run on the parent and on fitted parameters,
replicas of an arm pooled, compared by the community's quantities.

- ``mean_deviation``: |x̄_MM − x̄_reference|, on the circle for a periodic angle;
- ``fluctuation_ratio``: σ_MM / σ_reference;
- ``retention_difference``: the arm's retention minus the reference's — for a coordination
  number, the mean count over the distinct coordinators ever seen (one when the same molecules
  stay throughout, toward zero as they exchange); for hydrogen bonds, the mean absolute
  difference of each donor–acceptor pair's occupancy.

A candidate topology is held to its parent by paired classical runs from the same reserved
starts (``paired_changes``): the fitted arm's value minus the parent's at each start, their
mean and spread across the starts, against the bound the calibration design permits; and, for
a coordination shell the reference holds fixed, whether each arm keeps the reference's own
coordinators, not their count alone.

Every number is read from the measurements' own statistics; nothing is recomputed from
frames here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from myrmidon.core.observable import Measurement
from myrmidon.core.simulation import NonRegressionBound

#: what an arm run on the system's own topology is called, and one run on the candidate's
PARENT = "parent"
FITTED = "fitted"
#: what two arms from one reserved start run alike, so that their difference is the
#: parameters'
MATCHED = ("kind", "ensemble", "temperature_k", "pressure_bar", "duration_ps", "steps",
           "sampling_ps")


def _pooled(measurements: list[Measurement], quantity: str, periodic: bool
            ) -> tuple[float, float, int] | None:
    """(mean, standard deviation, replicas) of one quantity over replicas of one ensemble:
    the replicas' means averaged (on the circle for a periodic angle), the spread the law
    of total variance gives (the mean of the variances plus the variance of the means)."""
    rows = [q.statistics for m in measurements for q in m.quantities
            if q.name == quantity and "mean" in q.statistics]
    if not rows:
        return None
    means = [float(r["mean"]) for r in rows]
    if periodic:
        rad = [math.radians(x) for x in means]
        mean = math.degrees(math.atan2(sum(map(math.sin, rad)), sum(map(math.cos, rad))))
        spread = [_wrapped(x - mean) for x in means]
    else:
        mean = sum(means) / len(means)
        spread = [x - mean for x in means]
    within = sum(float(r.get("sd", 0.0)) ** 2 for r in rows) / len(rows)
    between = sum(d * d for d in spread) / len(rows)
    return mean, math.sqrt(within + between), len(rows)


def _wrapped(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def retention(measurements: list[Measurement], quantity: str) -> float | None:
    """How much of an ensemble's shell stays: for a coordination number, its mean count over
    the distinct coordinators the run ever saw; None for any other property."""
    found = []
    for m in measurements:
        unique = m.data.get("unique_coordinators")
        mean = next((q.statistics.get("mean") for q in m.quantities if q.name == quantity),
                    None)
        if m.observable.property == "coordination_number" and unique and mean is not None:
            found.append(float(mean) / float(unique))
    return sum(found) / len(found) if found else None


def _occupancies(measurements: list[Measurement]) -> dict[tuple, float]:
    """Each donor–acceptor pair's occupancy, averaged over replicas (absent counting zero)."""
    held: dict[tuple, float] = {}
    for m in measurements:
        for row in m.data.get("hbonds", []):
            key = tuple(str(row.get(side, {}).get("serial")) for side in ("donor", "acceptor"))
            held[key] = held.get(key, 0.0) + float(row.get("occupancy", 0.0)) / len(measurements)
    return held


def occupancy_difference(arm: list[Measurement], reference: list[Measurement]) -> float | None:
    """The mean absolute difference of each donor–acceptor pair's occupancy between an arm
    and the reference, over every pair either formed; None where neither measured any."""
    a, r = _occupancies(arm), _occupancies(reference)
    pairs = set(a) | set(r)
    return sum(abs(a.get(p, 0.0) - r.get(p, 0.0)) for p in pairs) / len(pairs) if pairs else None


def ensemble_comparison(reference: list[Measurement], arms: dict[str, list[Measurement]],
                        periodic: bool = False) -> list[dict]:
    """One record per quantity of an Observable and per arm: the reference's and the arm's
    pooled mean, spread and replicas, and the arm's ``mean_deviation``,
    ``fluctuation_ratio`` and ``retention_difference`` from the reference."""
    out = []
    names = list(dict.fromkeys(q.name for m in reference for q in m.quantities))
    for quantity in names:
        ref = _pooled(reference, quantity, periodic)
        if ref is None:
            continue
        for label, measured in arms.items():
            arm = _pooled(measured, quantity, periodic)
            if arm is None:
                continue
            deviation = _wrapped(arm[0] - ref[0]) if periodic else arm[0] - ref[0]
            kept = [retention(m, quantity) for m in (measured, reference)]
            out.append({
                "observable": reference[0].observable.words(),
                "observable_digest": reference[0].observable_digest,
                "quantity": quantity, "arm": label,
                "reference": {"mean": ref[0], "sd": ref[1], "replicas": ref[2]},
                "classical": {"mean": arm[0], "sd": arm[1], "replicas": arm[2]},
                "mean_deviation": abs(deviation),
                "fluctuation_ratio": arm[1] / ref[1] if ref[1] else None,
                "retention_difference": (kept[0] - kept[1] if None not in kept
                                         else occupancy_difference(measured, reference))})
    return out


def _sampled(stage) -> bool:
    """Whether a stage samples one ensemble a comparison may pool: dynamics at one held
    temperature, nothing restrained (heating, minimisation and restrained equilibration do
    not)."""
    return (stage.kind == "molecular_dynamics" and isinstance(stage.temperature_k, int | float)
            and not stage.restraints)


def comparisons(measured: Iterable[tuple[Measurement, object]]) -> list[dict]:
    """Every comparison the measurements hold, each (measurement, the protocol stage it is
    over) in ledger order: the latest measurement of an Observable (by digest) per stage;
    coupled stages the reference and classical ones the arms, by the parameter set they run
    on ("" for the system's own) and their ensemble, each arm against the reference at its
    temperature; only stages that sample one ensemble are pooled, and each record names the
    stages it pooled."""
    from myrmidon.analysis.observables import OBSERVABLES

    latest: dict[tuple[str, str], tuple[Measurement, object]] = {}
    for m, stage in measured:
        if _sampled(stage):
            latest[m.observable_digest, stage.name] = (m, stage)
    groups: dict[tuple, list[tuple[Measurement, object]]] = {}
    for (digest, _), (m, stage) in latest.items():
        key = ((digest, "reference", stage.temperature_k) if stage.regime != "mm" else
               (digest, stage.parameters_from or PARENT, stage.temperature_k, stage.ensemble))
        groups.setdefault(key, []).append((m, stage))
    out = []
    for key, arm in groups.items():
        if key[1] == "reference" or (key[0], "reference", key[2]) not in groups:
            continue
        reference = groups[key[0], "reference", key[2]]
        definition = OBSERVABLES.get(reference[0][0].observable.property)
        for row in ensemble_comparison([m for m, _ in reference], {key[1]: [m for m, _ in arm]},
                                       bool(definition and definition.periodic_deg)):
            row["reference"]["stages"] = sorted(s.name for _, s in reference)
            row["classical"]["stages"] = sorted(s.name for _, s in arm)
            out.append(row)
    return out


def _mean(m: Measurement, quantity: str) -> float | None:
    return next((float(q.statistics["mean"]) for q in m.quantities
                 if q.name == quantity and "mean" in q.statistics), None)


def fixed_shell(measurements: list[Measurement], quantity: str) -> frozenset[int] | None:
    """The coordinators (by first atom serial) of a shell every replica holds fixed: its
    mean count's worth of the most present, where the run saw no other and every replica
    the same; None for any other property, or a shell that exchanges."""
    shells = set()
    for m in measurements:
        mean, rows = _mean(m, quantity), m.data.get("coordinators") or []
        if m.observable.property != "coordination_number" or mean is None:
            return None
        n = round(mean)
        if n < 1 or m.data.get("unique_coordinators") != n or len(rows) < n:
            return None
        shells.add(frozenset(int(r["first_serial"]) for r in rows[:n]))
    return next(iter(shells)) if len(shells) == 1 else None


def _retained(m: Measurement, shell: frozenset[int]) -> float:
    """The fraction of ``shell`` among a run's as many most present coordinators."""
    rows = m.data.get("coordinators") or []
    return len(shell & {int(r["first_serial"]) for r in rows[:len(shell)]}) / len(shell)


def paired_changes(measured: Iterable[tuple[Measurement, object]], digest: str, fitted: str,
                   bound: NonRegressionBound) -> list[dict]:
    """One Observable (by digest) held to its non-regression ``bound``, per quantity, over
    paired classical arms: each (measurement, the protocol stage it is over) in ledger order,
    the latest per stage; the parent arm runs on the system's own topology, the fitted one on
    ``fitted`` (a stage's ``parameters_from``), and the two of a reserved start both start
    from it (``starts_from``) and run alike (``MATCHED``), unrestrained at one temperature.

    Each record states the reference's pooled mean where a coupled stage is measured, each
    start's parent and fitted values and their ``change`` (fitted minus parent, on the
    circle for a periodic angle), the starts that lack an arm or run unlike (``unpaired``),
    the mean change, its spread across starts (``between_start_sd``; ``uncertainty``
    ``unavailable`` below two starts), all three as ``myrmidon_study.metrics.paired_contrasts``
    reduces the starts, and, for a shell the reference holds fixed
    (``fixed_shell``), the fraction of its coordinators each arm keeps. ``status``:
    ``coordinator_lost`` where the fitted arm keeps fewer of them than the parent at a start;
    ``incomplete`` where no start is paired or one is not; ``under_sampled`` on one start;
    ``regression`` where the mean change passes the bound in its direction by more than its
    standard error across starts, ``indistinguishable`` by less; else ``within_bound``."""
    from myrmidon.analysis.observables import OBSERVABLES
    from myrmidon_study.metrics import paired_contrasts

    latest = {stage.name: (m, stage) for m, stage in measured
              if m.observable_digest == digest and _sampled(stage)}
    reference = [m for m, stage in latest.values() if stage.regime != "mm"]
    starts: dict[str, dict[str, list]] = {}
    for m, stage in latest.values():
        arm = (PARENT if not stage.parameters_from else
               FITTED if stage.parameters_from == fitted else "")
        if stage.regime == "mm" and arm:
            starts.setdefault(stage.starts_from, {}).setdefault(arm, []).append((m, stage))
    definition = OBSERVABLES.get(next(iter(latest.values()))[0].observable.property
                                 if latest else "")
    periodic = bool(definition and definition.periodic_deg)
    out = []
    for quantity in dict.fromkeys(q.name for m, _ in latest.values() for q in m.quantities):
        shell = fixed_shell(reference, quantity) if reference else None
        pooled = _pooled(reference, quantity, periodic)
        rows, held_at = [], {}
        for start, arms in starts.items():
            held = [arms.get(PARENT, []), arms.get(FITTED, [])]
            values = [_mean(h[0][0], quantity) if len(h) == 1 else None for h in held]
            if (not start or None in values or any(
                    getattr(held[0][0][1], k) != getattr(held[1][0][1], k) for k in MATCHED)):
                rows.append({"start": start})
                continue
            # a periodic angle's fitted value on the parent's branch of the circle, so that
            # the contrast of the two is the change on the circle
            fitted_value = (values[0] + _wrapped(values[1] - values[0]) if periodic
                            else values[1])
            rows.append({"start": start, PARENT: values[0], FITTED: fitted_value})
            held_at[start] = (values[1], held)
        reduced = paired_contrasts(rows, FITTED, PARENT)
        paired, unpaired = [], reduced["incomplete_starts"]
        for contrast in reduced["per_start"]:
            value, held = held_at[contrast["start"]]
            row = {"start": contrast["start"], PARENT: contrast[PARENT], FITTED: value,
                   "change": contrast["contrast"]}
            if shell:
                row["retention"] = {arm: _retained(h[0][0], shell)
                                    for arm, h in zip((PARENT, FITTED), held, strict=True)}
            paired.append(row)
        n = reduced["completed_starts"]
        mean, sd = reduced["mean_contrast"], reduced["start_spread"]["std"]
        past = (None if mean is None else
                {"loss": -mean, "gain": mean, "either": abs(mean)}[bound.direction]
                - bound.max_change)
        status = (
            "coordinator_lost" if any(r["retention"][FITTED] < r["retention"][PARENT]
                                      for r in paired if "retention" in r) else
            "incomplete" if unpaired or not n else
            "under_sampled" if n < 2 else
            "regression" if past > sd / math.sqrt(n) else
            "indistinguishable" if past > 0 else "within_bound")
        out.append({"quantity": quantity, "observable_digest": digest,
                    "reference": pooled[0] if pooled else None,
                    "starts": paired, "unpaired": unpaired, "n_starts": n,
                    "mean_change": mean, "between_start_sd": sd,
                    "uncertainty": "between_starts" if sd is not None else "unavailable",
                    "fixed_shell": sorted(shell) if shell else [],
                    "bound": bound.model_dump(mode="json"), "status": status})
    return out
