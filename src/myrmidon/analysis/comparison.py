"""Classical ensembles held to a reference ensemble: one Observable (by digest) measured over
a reference stage and over classical stages run on the parent and on fitted parameters,
replicas of an arm pooled, compared by the community's quantities.

- ``mean_deviation``: |x̄_MM − x̄_reference|, on the circle for a periodic angle;
- ``fluctuation_ratio``: σ_MM / σ_reference;
- ``retention_difference``: the arm's retention minus the reference's — for a coordination
  number, the mean count over the distinct coordinators ever seen (one when the same molecules
  stay throughout, toward zero as they exchange); for hydrogen bonds, the mean absolute
  difference of each donor–acceptor pair's occupancy.

Every number is read from the measurements' own statistics; nothing is recomputed from
frames here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from myrmidon.core.observable import Measurement

#: what an arm run on the system's own topology is called
PARENT = "parent"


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
