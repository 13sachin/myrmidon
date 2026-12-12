"""The evidence check of a ligand placement, run once every candidate has a terminal status
and the reserved map is opened: each release's per-frame map scores, read from the ledger as
a script recorded them, and the three findings the approved evaluation block permits.

```text
ledger ──► evidence: per release, its status (verified density-off from its run input) and
             its per-frame work and reserved scores; when the candidates settled and when the
             reserved map was first cited
       ──► findings (the frozen evaluation block): site support, orientation discrimination
             by the named rule, release persistence; measurements the check does not read are
             exploratory, listed and never cited by a finding
```
"""

from __future__ import annotations

import math
from statistics import fmean

#: what a script records of each release stage, once per map it read: the map correlation of
#: every frame of the release over the site mask, one statistic per frame (``frame_<n>``,
#: n from 0 in frame order), citing that map among its sources
FRAME_SCORES = "pose_frame_scores"


def frame_values(statistics: dict) -> list[float]:
    """The per-frame scores of a ``FRAME_SCORES`` measurement, in frame order; empty where
    a statistic is not a number named ``frame_<n>``."""
    held = {}
    for name, value in statistics.items():
        prefix, _, n = name.partition("_")
        if prefix != "frame" or not n.isdigit() or not isinstance(value, int | float):
            return []
        held[int(n)] = float(value)
    return [held[n] for n in sorted(held)]
#: the release statuses that count as completed: the run is collected and its run input
#: states it applied neither density forces nor restraints
RELEASED = "released"
#: the figures a placement's report rests on, each by its role, and what it shows of every
#: candidate; the overlay waits for ``figures.contour``
FIGURES = {
    "pose_map_support": "each candidate's scores on the map it is judged by, every frame of "
                        "the scored window, with the map's provenance",
    "released_persistence": "each candidate's per-frame scores over every release, its "
                            "spread marked, a failed or missing release named",
    "pose_overlay": "every candidate's refined placement over the work map at the approved "
                    "contour",
}
#: what the orientation finding concludes
OUTCOMES = ("preferred", "indistinguishable", "incomplete")


def figure_roles(spec) -> list[str]:
    """The figure roles a placement's report owes: every one of ``FIGURES``, the overlay
    only once ``figures.contour`` is decided."""
    from myrmidon.workflows.ligand_placement.spec import undecided

    return [role for role in FIGURES if role != "pose_overlay" or not undecided(spec, "overlay")]


def scored(frames: list[float], fraction: float) -> list[float]:
    """The scored window of a release: the last ``fraction`` of its frames, at least one."""
    return frames[-max(1, math.ceil(fraction * len(frames))):] if frames else []


def within_candidate_spread(scores: dict[str, list[float]]) -> dict:
    """The named discrimination rule over each candidate's scored frames (all its releases
    pooled): a candidate's spread is the maximum minus the minimum of its scores; the
    difference of two candidates' mean scores counts only where it exceeds both spreads.
    The best mean is ``preferred`` where it is discriminated from every other candidate;
    else the candidates not discriminated from it are one ``indistinguishable`` set."""
    means = {n: fmean(v) for n, v in scores.items()}
    spreads = {n: max(v) - min(v) for n, v in scores.items()}
    best = max(means, key=lambda n: (means[n], n))
    pairs = {n: {"difference": means[best] - means[n],
                 "discriminated": means[best] - means[n] > max(spreads[best], spreads[n])}
             for n in scores if n != best}
    tied = sorted([best, *(n for n, p in pairs.items() if not p["discriminated"])])
    return {"outcome": "preferred" if len(tied) == 1 else "indistinguishable",
            "preferred": best if len(tied) == 1 else "", "set": tied,
            "means": means, "spreads": spreads, "against": pairs}


RULES = {"within_candidate_spread": within_candidate_spread}


def findings(candidates: dict[str, list[str]], releases: dict[str, dict], *,
             fraction: float, rule: str, maps: dict, held_out: bool,
             exploratory: list[str] = ()) -> dict:
    """The three findings of a placement from its evidence.

    ``candidates``: each candidate's release stages; ``releases``: each release's
    ``status`` and its per-frame ``work`` and ``reserved`` scores (None where unrecorded);
    ``maps``: the provenance of each map by role; ``held_out``: the reserved map was first
    cited after every candidate settled, so its scores judge (else the work map's, labelled
    ``in_sample``).

    - ``site_support``: each candidate's mean score on the judging map over its scored
      windows, the map's provenance and the score's label.
    - ``orientation_discrimination``: by ``rule`` over the scored windows, only where the
      comparison is complete (every candidate's every release completed and scored); else
      ``incomplete``, with no preference stated and each release that keeps it so listed.
    - ``release_persistence``: every candidate's releases, each with its status and its
      scored-window mean.

    No outcome depends on a candidate's name beyond breaking an exact tie."""
    judged = "reserved" if held_out else "work"
    label = "held_out" if held_out else "in_sample"
    window = {stage: scored(r.get(judged) or [], fraction) for stage, r in releases.items()}
    lacking = [f"{stage}: {releases.get(stage, {}).get('status', 'missing')}"
               + ("" if window.get(stage) else ", unscored")
               for stages in candidates.values() for stage in stages
               if releases.get(stage, {}).get("status") != RELEASED or not window.get(stage)]
    pooled = {n: [v for s in stages for v in window.get(s, [])]
              for n, stages in candidates.items()}
    support = {n: {"mean": fmean(v) if v else None, "frames": len(v)} for n, v in pooled.items()}
    if lacking:
        orientation = {"outcome": "incomplete", "preferred": "", "set": [], "incomplete": lacking}
    else:
        orientation = {**RULES[rule](pooled), "incomplete": []}
    persistence = {n: [{"stage": s, "status": releases.get(s, {}).get("status", "missing"),
                        "mean": fmean(window[s]) if window.get(s) else None}
                       for s in stages] for n, stages in candidates.items()}
    return {"score_kind": label, "rule": rule, "frames": fraction,
            "site_support": {"map": judged, "maps": maps, "score_kind": label,
                             "candidates": support},
            "orientation_discrimination": orientation,
            "release_persistence": persistence,
            "exploratory": sorted(set(exploratory))}


def evidence(ws, design, events, digests=frozenset(), since=None) -> dict:
    """What the findings read from the ledger, for the protocol's candidate record
    (``design``, ``CryoEMPoseDesign``): each release's latest run, ``released`` where its
    run input states it applied neither density forces nor restraints, ``held`` where it
    applied either, ``unverified`` where it states neither, ``failed``, or ``missing``, with
    the per-frame scores of that run by the map its sources cite. ``frozen_at``: the ledger
    order from which every candidate stands at a terminal status (None while one runs or
    waits). ``reserved_opened_at``: where the reserved map was first cited: a measurement's
    source, kept or refused, or an input of a call other than those pinning it by its hash
    (the protocol and mandate writes, the approval), by path or by its bytes, a script's
    declared input and the map the study context hands it alike. ``exploratory``: the
    measurements of a candidate's stages the findings do not read."""
    from myrmidon.analysis.inspection import run_input_record
    from myrmidon.core.mandate import APPROVE_EVENT
    from myrmidon.core.simulation import file_hash, posix_path
    from myrmidon.core.stage_run import StageRun
    from myrmidon.execution.study_context import pose_states
    from myrmidon.orchestration.mandate import write_mandate
    from myrmidon.orchestration.protocol import write_study_protocol
    from myrmidon.orchestration.report import measured_of, recorded_measurements

    events = list(events)
    order = {ev.event_id: n for n, ev in enumerate(events)}
    maps = {design.work_map: "work",
            **({design.reserved_map: "reserved"} if design.reserved_map else {})}
    runs = {stage: StageRun.all(ws, stage, include_failed=True) for stage in design.stages()}
    latest = {stage: held[-1].run_id for stage, held in runs.items() if held}
    released = {r for c in design.candidates.values() for r in c.release}
    frames, extra = {}, []
    for ev in recorded_measurements(events, digests, since):
        for m in measured_of(ev).get("measurements", []):
            stage = m.get("stage", "")
            if stage not in runs:
                continue
            values = frame_values(m.get("statistics") or {})
            if m.get("name") != FRAME_SCORES or stage not in released or not values:
                extra.append(m.get("name", ""))
                continue
            if (m.get("context") or {}).get("run_id") != latest.get(stage):
                continue
            for role in {maps[s] for s in map(posix_path, m.get("sources") or []) if s in maps}:
                frames.setdefault(stage, {})[role] = values
    found = {}
    for stage in released:
        run = runs[stage][-1] if runs[stage] else None
        record = (run_input_record(ws, run.segments[0].file("run_input"))
                  if run is not None and run.status == "collected" else {})
        status = ("missing" if run is None else "failed" if run.status != "collected"
                  else "unverified" if not {"density_guided", "restrained_atoms"} <= set(record)
                  else RELEASED if not record["density_guided"]
                  and record["restrained_atoms"] == 0 else "held")
        found[stage] = {"status": status, "work": frames.get(stage, {}).get("work"),
                        "reserved": frames.get(stage, {}).get("reserved")}
    terminal = design.terminal(pose_states(ws, design))
    settled = [order.get(seg.collection, -1) for held in runs.values() if held
               for seg in held[-1].segments]
    frozen = (None if any(c["status"] == "running" for c in terminal.values())
              else max(settled, default=None))
    reserved = design.reserved_map
    reserved_sha = file_hash(ws, reserved) if reserved else None
    # the calls that pin the map by its hash, writing or approving the study, read nothing of it
    pinning = (write_study_protocol.step.name, write_mandate.step.name, APPROVE_EVENT)

    def cites(ev) -> bool:
        cited = [*(m.get("sources") or [] for m in measured_of(ev).get("measurements", [])),
                 *((f.details or {}).get("sources") or [] for f in ev.findings)]
        return (any(posix_path(s) == reserved for sources in cited for s in sources)
                or ev.tool not in pinning
                and any(posix_path(a.path) == reserved or a.sha256 == reserved_sha
                        for a in ev.inputs))

    opened = next((order[ev.event_id] for ev in events if reserved and cites(ev)), None)
    return {"releases": found, "terminal": terminal, "frozen_at": frozen,
            "reserved_opened_at": opened, "exploratory": extra}


def report_rows(ws, spec, protocol, events, digests=frozenset(), since=None
                ) -> tuple[list[str], dict]:
    """(the Results lines, the record) of a placement: its evidence and the three findings
    under the pinned spec's frozen evaluation block; nothing without a candidate record."""
    from myrmidon.core.simulation import file_hash

    design = protocol.cryoem_pose
    if design is None:
        return [], {}
    held = evidence(ws, design, events, digests, since)
    opened, frozen = held["reserved_opened_at"], held["frozen_at"]
    sealed = bool(design.reserved_map) and frozen is not None and opened is not None \
        and opened > frozen
    maps = {role: {"path": path, "sha256": file_hash(ws, path) or ""}
            for role, path in (("work", design.work_map), ("reserved", design.reserved_map))
            if path}
    found = findings({n: c.release for n, c in design.candidates.items()}, held["releases"],
                     fraction=spec.evaluation.frames, rule=spec.evaluation.discrimination,
                     maps=maps, held_out=sealed, exploratory=held["exploratory"])
    if design.reserved_map and opened is not None and not sealed:
        found["reasons"] = ["reserved_map_opened_before_freeze"]
    orientation = found["orientation_discrimination"]
    lines = ["", "### Ligand placement", "",
             f"- scores: {found['score_kind'].replace('_', '-')} on the "
             f"{found['site_support']['map']} map `{maps[found['site_support']['map']]['path']}`"
             f" (sha256 {maps[found['site_support']['map']]['sha256'][:12]})",
             f"- orientation: {orientation['outcome']}"
             + (f" ({orientation['preferred']})" if orientation["preferred"] else
                f" ({', '.join(orientation['set'])})" if orientation["set"] else "")
             + (f"; incomplete: {'; '.join(orientation['incomplete'])}"
                if orientation["incomplete"] else ""),
             *([f"- exploratory, cited by no finding: {', '.join(found['exploratory'])}"]
               if found["exploratory"] else []), "",
             "| candidate | mean score | spread | releases |", "|---|---|---|---|"]
    for name, row in found["site_support"]["candidates"].items():
        spread = orientation.get("spreads", {}).get(name)
        lines.append(f"| {name} | " + (f"{row['mean']:.3f}" if row["mean"] is not None
                                       else "unavailable")
                     + " | " + (f"{spread:.3f}" if spread is not None else "-") + " | "
                     + ", ".join(f"{r['stage']} {r['status']}"
                                 for r in found["release_persistence"][name]) + " |")
    return lines, {**found, "evidence": held}
