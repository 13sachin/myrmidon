"""Build paired, self-contained interpretation inputs from a frozen report."""

import hashlib
import io
import json
from types import MappingProxyType

from myrmidon.workflows.ligand_placement.density import aggregate


def _figure(releases, panels, ylabel):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4), layout="constrained")
    for axis, (role, quantity, title) in zip(figure.subplots(1, 2), panels, strict=True):
        for stage, record in releases.items():
            row = record.get(role, {})
            if row.get(quantity):
                axis.plot(row["times_ps"], row[quantity], ".-", label=stage)
        axis.set(xlabel="Time (ps)", ylabel=ylabel, title=title)
        if axis.lines:
            axis.legend()
    stream = io.BytesIO()
    figure.savefig(stream, format="png")
    return stream.getvalue()


def _packet(placed, expected, missing):
    raw = placed["evidence"]["releases"]
    releases = {}
    for stages in expected.values():
        for stage in stages:
            if stage == missing:
                releases[stage] = {"status": "missing"}
                continue
            row = raw[stage]
            record = {"status": row["status"]}
            for role in ("work", "reserved"):
                record[role] = {key: row[role][key] for key in (
                    "times_ps", "correlation", "ligand_share", "receptor_only")}
            geometry = row.get("geometry") or {}
            record["geometry"] = {k: geometry.get(k) for k in (
                "times_ps", "pocket_rmsd_a", "map_displacement_a")}
            record["geometry"]["distances_a"] = {
                name: {pair: data["distance_a"] for pair, data in pairs.items()}
                for name, pairs in geometry.get("pairs", {}).items()}
            releases[stage] = record
    summary = {role: aggregate({
        name: [releases[s].get(role, {}).get("correlation", []) for s in stages]
        for name, stages in expected.items()}) for role in ("work", "reserved")}
    assessment = placed["approved"]["assessment"]
    rigid = {name: {k: r.get(k) for k in ("kind", "of", "displacement_a", "work",
                                          "work_ligand_share", "reserved", "reserved_ligand_share")}
             for name, r in assessment["placements"].items()}
    refined = placed["release_measurements"]["refined"] or {}
    alone = assessment.get("receptor_only") or {}
    drift = refined.get("drift_a") or {}
    pairs = [{k: row[k] for k in ("left", "right", "rmsd_a")}
             for row in refined.get("pairs", ())]
    evidence = {"expected": expected, "releases": releases, "summary": summary,
                "rigid": rigid, "receptor_only": {r: alone.get(r) for r in summary},
                "drift_a": {n: drift.get(n) for n in expected}, "endpoint_pairs": pairs}
    scores = [(r, "correlation", r.capitalize()) for r in summary]
    motion = [("geometry", "pocket_rmsd_a", "Pocket-relative RMSD"),
              ("geometry", "map_displacement_a", "Map displacement")]
    return MappingProxyType({"evidence.json": json.dumps(evidence, allow_nan=False).encode(),
                             "scores.png": _figure(releases, scores, "Local correlation"),
                             "motion.png": _figure(releases, motion, "Distance (Å)")})


def packets(cases):
    """Use the first complete (report.json path, ordered candidate → release names) pair.

    Supply both orders from the randomisation record. Sorted report keys lose that order.
    """
    for path, expected in cases:
        if not path.is_file() or len(next(iter(expected.values()), ())) < 2:
            continue
        content = path.read_bytes()
        placed = json.loads(content)["ligand_placement"]
        if placed["orientation_discrimination"]["status"] != "complete":
            continue
        rows = placed["evidence"]["releases"]
        if not all(rows.get(s, {}).get("status") == "released"
                   and all((rows[s].get(role) or {}).get("correlation")
                           and None not in rows[s][role]["correlation"]
                           for role in ("work", "reserved"))
                   for stages in expected.values() for s in stages):
            continue
        missing = next(iter(expected.values()))[1]
        return {"source_sha256": hashlib.sha256(content).hexdigest(), "missing": missing,
                "complete": _packet(placed, expected, None),
                "redacted": _packet(placed, expected, missing)}
    return {"unavailable": "no_complete_comparison"}
