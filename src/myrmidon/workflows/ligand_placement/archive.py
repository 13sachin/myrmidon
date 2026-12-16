"""Read-only reconstruction of a placement from the submission and collection trail."""

from dataclasses import asdict

from myrmidon.core.access import sealed_files
from myrmidon.core.artifacts import KEEP_HASHES, sha256_cached
from myrmidon.core.mandate import APPROVE_EVENT
from myrmidon.core.simulation import read_protocol
from myrmidon.core.stage_run import StageRun
from myrmidon.core.workspace import LEDGER_FILENAME, MANDATE_FILE, PROTOCOL_FILE
from myrmidon.engines.registry import adapter_with
from myrmidon.orchestration.spec import pinned_spec


def archive(ctx, design=None) -> dict:
    """Inventory a frozen study, keeping every attempt and each recorded file revision.

    By default use the study protocol. A separately frozen design can also supply
    the expected stages when reconstructing an incomplete archive.
    """
    token = KEEP_HASHES.set(False)
    try:
        return _inventory(ctx, design or read_protocol(ctx.workspace).design_of("ligand_placement"))
    finally:
        KEEP_HASHES.reset(token)


def _inventory(ctx, design):
    ws = ctx.workspace
    events = list(ws.ledger.events())
    order = {e.event_id: i for i, e in enumerate(events)}
    files = {}
    sealed = sealed_files(ws.root)

    def digest(name):
        if name not in files:
            path = ws.resolve(name)
            files[name] = (sha256_cached(path) if path.is_file()
                           and path.resolve() not in sealed else None)
        return files[name]

    pinned = pinned_spec(ws)
    starts = pinned[1].design.candidates if pinned else {}
    for path in (LEDGER_FILENAME, MANDATE_FILE, PROTOCOL_FILE, design.work_map,
                 design.reserved_map, *starts.values()):
        if path:
            digest(str(path))
    revisions = []
    for event in events:
        for ref in (*event.inputs, *event.outputs):
            if digest(ref.path) != ref.sha256:
                revisions.append({"event": event.event_id, "path": ref.path,
                                  "recorded": ref.sha256, "current": files[ref.path]})

    runs = {stage: [] for stage in design.stages()}
    parents = {s: c.upstream(s)[-1] for c in design.candidates.values()
               for s in (*c.prepare, c.refine, *c.release) if c.upstream(s)}
    protocol = read_protocol(ws)
    for run in StageRun.all(ws, include_failed=True):
        if run.stage not in runs:
            continue
        for segment in run.segments:
            before = events[:order[segment.submission]]
            sub = events[len(before)]
            approval = next((e for e in reversed(before) if e.ok and e.tool == APPROVE_EVENT
                             and sub.mandate and e.params["digest"] == sub.mandate), None)
            binary = segment.file("run_input")
            prep = next((e for e in reversed(before) if e.tool == "stage_prepare" and e.ok
                         and binary and any(a.sha256 == binary.sha256 for a in e.outputs)), None)
            inputs = {a.role.split(".")[-1]: a for a in (prep or sub).inputs}
            refs = {role: segment.file(role) for role in ("run_input", "log", "trajectory")}
            refs.update(prepared=inputs.get("tpr", binary), mdp=inputs.get("mdp"),
                        structure=inputs.get("structure"), topology=inputs.get("topology"))
            if prep:
                refs["prepared"] = next(a for a in prep.outputs if a.sha256 == binary.sha256)
            paths = {k: ws.resolve(a.path) for k, a in refs.items()
                     if a and digest(a.path) == a.sha256}
            read = adapter_with("run_records").run_records(ctx, paths)
            if top := read.value.get("preprocessed"):
                digest(top)
            parent = parents.get(run.stage)
            prior = next((row for row in reversed(runs.get(parent, []))
                          if order[row["collection"]] < len(before) and row["ok"]), None)
            final = segment.file("structure")
            initial = inputs.get("structure")
            planned = protocol.stage(run.stage) if protocol else None
            runs[run.stage].append({
                "planned_ps": planned.duration_ps if planned else None,
                "synthetic": sub.synthetic or events[order[segment.collection]].synthetic,
                "run_id": run.run_id, "submission": sub.event_id, "collection": segment.collection,
                "ok": events[order[segment.collection]].ok, "approved": approval is not None,
                "approval": approval.event_id if approval else None,
                "parent": parent, "parent_matches": (
                    initial.sha256 == prior["final"] if initial and prior and prior["final"]
                    else None),
                "final": final.sha256 if final else None,
                "sources": {k: a.path for k, a in refs.items() if a},
                "missing": sorted(refs.keys() - paths.keys()),
                "unread": [asdict(item) for item in read.unread], **read.value})
    for candidate in design.candidates.values():
        seeds = {}
        for stage in candidate.release:
            for row in runs[stage]:
                velocity = row.get("velocities", {})
                seed = velocity.get("seed")
                row["distinct_seed"] = None
                if seed is not None and velocity["generated"]:
                    seeds.setdefault(seed, []).append((stage, row))
        for group in seeds.values():
            distinct = (False if len({name for name, _ in group}) > 1 else True
                        if all(any(stage == name for rows in seeds.values() for stage, _ in rows)
                               for name in candidate.release) else None)
            for _, row in group:
                row["distinct_seed"] = distinct
    return {"files": files, "revisions": revisions, "starts": starts, "runs": runs,
            "events": [{"event": e.event_id, "time": e.timestamp.isoformat(), "tool": e.tool,
                        "inputs": {a.path: a.sha256 for a in e.inputs},
                        "outputs": {a.path: a.sha256 for a in e.outputs},
                        "ok": e.ok, "mandate": e.mandate, "params": e.params,
                        "warnings": e.warnings_acknowledged, "findings": [f.id for f in e.findings],
                        "error": e.error.code if e.error else None} for e in events]}
