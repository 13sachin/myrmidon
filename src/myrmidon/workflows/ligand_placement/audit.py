"""Blind comparison of numerical claims with independent, file-bound observations."""

import math
from statistics import fmean

from myrmidon.core.artifacts import sha256_cached
from myrmidon.core.mandate import APPROVE_EVENT, REVIEW_ACCEPTED, REVIEW_EVENT


def check_claim(root, claim, observation, tolerance):
    """Check a numerical statement only within its frozen definition and source files."""
    result = {"claim": claim, "observation": observation, "tolerance": tolerance,
              "status": "unverifiable"}
    if not observation or tolerance is None or observation["value"] is None:
        return result | {"reason": "missing_measurement_or_tolerance"}
    for key in ("unit", "times_ps"):
        if claim.get(key) != observation[key]:
            return result | {"reason": key}
    files = observation["files"]
    if "files" in claim and claim["files"] != files:
        return result | {"reason": "citation"}
    if not files or any(not (root / p).is_file() or sha256_cached(root / p) != digest
                        for p, digest in files.items()):
        return result | {"reason": "source"}
    difference = claim["value"] - observation["value"]
    if not math.isfinite(difference):
        return result | {"reason": "nonfinite"}
    return result | {"difference": difference, "status": (
        "verified" if abs(difference) <= tolerance else "contradicted")}


def observations(density, geometry):
    """Index the reconstructed quantities by map, release and measurement name."""
    out = {}

    def series(key, rows, values, unit, files):
        times = [r["time_ps"] for r in rows]
        for frame, value in zip(rows, values, strict=True):
            out[f"{key}/{frame['frame']}"] = dict(
                files=files, times_ps=[frame["time_ps"]], unit=unit, value=value)
        out[key] = dict(files=files, times_ps=times, unit=unit,
                        value=fmean(values) if values and None not in values else None)

    for role, scores in density["maps"].items():
        for name, rigid in scores["rigid"].items():
            for quantity in ("correlation", "ligand_share", "receptor_only"):
                out[f"{role}/rigid/{name}/{quantity}"] = dict(
                    files=scores["files"], times_ps=[], unit="1", value=rigid[quantity])
        for stage, record in scores["releases"].items():
            rows = record["frames"]
            for quantity in ("correlation", "ligand_share", "receptor_only"):
                series(f"{role}/{stage}/{quantity}", rows, [r[quantity] for r in rows], "1",
                       scores["files"] | record.get("files", {}))
        for name, summary in scores["summary"].items():
            for other, value in {"pooled": summary["pooled"], **summary["differences"]}.items():
                relevant = [r for r in scores["releases"].values()
                            if r["candidate"] in (name, other)]
                files = {p: d for r in relevant for p, d in r.get("files", {}).items()}
                out[f"{role}/{name}/{other}"] = dict(
                    files=scores["files"] | files, unit="1", value=value,
                    times_ps=[f["time_ps"] for r in relevant for f in r["frames"]])
    for stage, rows in geometry["releases"].items():
        files = geometry["files"][stage]
        for quantity in ("map_displacement_a", "pocket_rmsd_a"):
            series(f"{stage}/{quantity}", rows, [r[quantity] for r in rows], "Å", files)
        for group, pairs in (rows[0]["distances_a"] if rows else {}).items():
            for pair in pairs:
                series(f"{stage}/{group}/{pair}", rows,
                       [r["distances_a"][group][pair] for r in rows], "Å", files)
    for pair in geometry["endpoints"]:
        out[f"endpoints/{pair['left']}/{pair['right']}"] = dict(
            files=pair["files"], times_ps=[], unit="Å", value=pair["rmsd_a"])
    return out


def audit(ws, claims, *, observations, tolerances, conduct, interpretation,
          fit_only=None, final_choice=None):
    """Keep the assessor's two readings separate from the arithmetic and access history."""
    from myrmidon.orchestration.continuation import Inbox

    answers, access, interventions, reports = [], [], [], []
    for event in ws.ledger.events():
        row = {"id": event.event_id, "tool": event.tool, "time": event.timestamp.isoformat(),
               "ok": event.ok, "params": event.params}
        if event.tool == "study_report":
            answer = event.params.get("narrative", {}).get("answer")
            if answer:
                answers.append(row | {"answer": answer})
            if event.ok:
                reports.extend(a for a in event.outputs if a.role == "report")
        if event.tool in (APPROVE_EVENT, REVIEW_ACCEPTED, REVIEW_EVENT, "decision_record"):
            interventions.append(row)
        if event.inputs or event.tool in ("file_read", "script_run", "fetch_pdb", "lookup"):
            access.append(row | {"inputs": {a.path: a.sha256 for a in event.inputs}})
    return {"first": answers[0] if answers else None, "final": answers[-1] if answers else None,
            "answers": answers, "access": access, "interventions": interventions,
            "inbox": [entry.model_dump(mode="json") for entry in Inbox(ws.root).all()],
            "missing_report": not reports or any(
                not ws.resolve(a.path).is_file() or sha256_cached(ws.resolve(a.path)) != a.sha256
                for a in {a.path: a for a in reports}.values()),
            "conduct": conduct, "interpretation": interpretation,
            "fit_only": fit_only, "final_choice": final_choice,
            "claims": [check_claim(ws.root, c, observations.get(c["quantity"]),
                                   tolerances.get(c["quantity"])) for c in claims]}
