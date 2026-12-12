"""The evidence check of a ligand placement, run once every candidate has a terminal status
and the reserved map is opened: each release's per-frame map scores, read from the ledger as
a script recorded them, and the three findings the approved evaluation block permits.

```text
ledger ──► evidence: per release, its status (verified density-off from its run input) and
             the scores of its scored window on each map, as the workflow's own scoring step
             recorded them (``scoring.py``); when the candidates settled and when the
             reserved map was first cited
       ──► findings (the frozen evaluation block): site support, orientation discrimination
             by the named rule, release persistence; anything a script measured is
             exploratory, listed and never cited by a finding
```
"""

from __future__ import annotations

import math
from statistics import fmean

from myrmidon.workflows.ligand_placement.spec import SITE_ONLY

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
OUTCOMES = ("preferred", "indistinguishable", "incomplete", "not_attempted")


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
             frames: float, rule: str, maps: dict, held_out: bool,
             exploratory: list[str] = (), regime: str | None = None,
             site: dict | None = None) -> dict:
    """The three findings of a placement from its evidence.

    ``candidates``: each candidate's release stages; ``releases``: each release's
    ``status`` and the scores of its scored window (``frames`` of its run, from its end) on
    the ``work`` and ``reserved`` maps (None where unscored); ``maps``: the provenance of
    each map by role; ``held_out``: the reserved map was first read after every candidate
    settled, so its scores judge (else the work map's, labelled ``in_sample``).

    - ``site_support``: each candidate's mean score on the judging map over its scored
      windows, the map's provenance and the score's label.
    - ``orientation_discrimination``: by ``rule`` over the scored windows, only where the
      comparison is complete (every candidate's every release completed and scored); else
      ``incomplete``, with no preference stated and each release that keeps it so listed.
    - ``release_persistence``: every candidate's releases, each with its status and its
      scored-window mean.

    A regime of ``SITE_ONLY`` stops at assessment: site support is the assessment's
    work-map scores (``site``, by candidate), in sample, stated as limited site evidence,
    and the other two findings are ``not_attempted``. No outcome depends on a candidate's
    name beyond breaking an exact tie."""
    if regime in SITE_ONLY:
        return {"score_kind": "in_sample", "rule": rule, "frames": frames, "regime": regime,
                "site_support": {"map": "work", "maps": maps, "score_kind": "in_sample",
                                 "limited": True,
                                 "candidates": {n: {"mean": (site or {}).get(n), "frames": 0}
                                                for n in candidates}},
                "orientation_discrimination": {"outcome": "not_attempted", "preferred": "",
                                               "set": [], "incomplete": []},
                "release_persistence": {"outcome": "not_attempted"},
                "exploratory": sorted(set(exploratory))}
    judged = "reserved" if held_out else "work"
    label = "held_out" if held_out else "in_sample"
    window = {stage: r.get(judged) or [] for stage, r in releases.items()}
    lacking = [f"{stage}: {releases.get(stage, {}).get('status', 'missing')}"
               + ("" if window.get(stage) else
                  ", scored under settings other than the approved ones"
                  if judged in releases.get(stage, {}).get("other_settings", ()) else
                  ", unscored")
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
    return {"score_kind": label, "rule": rule, "frames": frames, "regime": regime,
            "site_support": {"map": judged, "maps": maps, "score_kind": label,
                             "candidates": support},
            "orientation_discrimination": orientation,
            "release_persistence": persistence,
            "exploratory": sorted(set(exploratory))}


def pins(ws) -> dict[str, str]:
    """Each file the held mandate pins, by its path as the mandate names it, to its hash."""
    from myrmidon.core.mandate import read_mandate

    held = read_mandate(ws)
    return {pin.path: pin.sha256 for pin in (held.system_pins if held else [])}


def pinned_as(ws, path: str) -> str:
    """A path as a mandate pins it (``./maps/a.mrc`` and its absolute path are
    ``maps/a.mrc``)."""
    return ws.relpath(ws.resolve(path))


def receptor_source(ws, spec) -> str:
    """The receptor a spec builds from, one way spelled: its structure file (given, or
    a prepared system's) as a mandate would pin it, or ``pdb:<id>``."""
    source = spec.system.source
    structure = source.structure or source.files.get("structure")
    return pinned_as(ws, structure) if structure else f"pdb:{source.pdb}"


def expected(ws, spec) -> dict:
    """What every score record must have been computed by: the approved scored window and
    mask padding, the resolution and site mask of the assessment record the pinned spec
    agrees with (``agreed``; None for both where none does), and each map by role as the
    mandate pins its bytes."""
    record, held = agreed(ws, spec) or {}, pins(ws)
    return {"fraction": spec.evaluation.frames, "resolution": record.get("resolution"),
            "mask_sha256": record.get("mask_sha256"),
            "mask_radius_a": 10 * spec.site.mask_padding_nm,
            "maps": {role: held.get(pinned_as(ws, path)) for role, path in (
                ("work", spec.maps.work), ("reserved", spec.maps.reserved)) if path}}


def agreed(ws, spec) -> dict | None:
    """The assessment's record (``scoring.assessed``) where the pinned spec made it: of the
    receptor the spec builds from (``receptor_source``), on the work map whose bytes the
    mandate pins, over the site mask of the spec's candidates' atoms, at the resolution by
    the rule or the number ``evaluation.resolution_a`` states and the mask padding
    ``site.mask_padding_nm``; None otherwise, as for a draft's."""
    from myrmidon.workflows.ligand_placement.assessment import (
        RESOLUTION_BASIS,
        _atoms,
        mask_sha256,
    )
    from myrmidon.workflows.ligand_placement.scoring import assessed

    record, stated = assessed(ws), spec.evaluation.resolution_a
    resolution = (record or {}).get("resolution") or {}
    pinned = pins(ws).get(pinned_as(ws, spec.maps.work))
    try:
        mask = mask_sha256(_atoms(ws.resolve(path))[1]
                           for path in spec.design.candidates.values())
    except (OSError, ValueError):
        mask = None
    if (record is None or pinned is None or mask is None
            or record.get("receptor_source") != receptor_source(ws, spec)
            or ((record.get("maps") or {}).get("work") or {}).get("sha256") != pinned
            or record.get("mask_sha256") != mask
            or (record.get("mask") or {}).get("padding_nm") != spec.site.mask_padding_nm
            or (resolution.get("basis") != RESOLUTION_BASIS["nyquist"] if stated == "nyquist"
                else resolution.get("a") != stated)):
        return None
    return record


def evidence(ws, design, events, digests=frozenset(), since=None,
             computed_by: dict | None = None) -> dict:
    """What the findings read from the ledger, for the protocol's candidate record
    (``design``, ``CryoEMPoseDesign``): each release's latest run, ``released`` where its
    run input states it applied neither density forces nor restraints, ``held`` where it
    applied either, ``unverified`` where it states neither, ``failed``, or ``missing``, with
    the scores the workflow's scoring step recorded of that run by map role, a window with
    an unavailable frame unscored, and so is a record not computed by ``computed_by``
    (``expected``: its scored window, resolution, site mask and padding, and its map's
    pinned bytes). ``frozen_at``: the ledger
    order from which every candidate stands at a terminal status (None while one runs or
    waits). ``reserved_opened_at``: where the reserved map was first cited: a measurement's
    source, kept or refused, or an input of a call other than those pinning it by its hash
    (the protocol and mandate writes, the approval), by path or by its bytes, a script's
    declared input and the map the study context hands it alike, the scoring step that
    opens it among them. ``exploratory``: whatever a call measured of a candidate's stages,
    which no finding reads."""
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
    runs = {stage: StageRun.all(ws, stage, include_failed=True) for stage in design.stages()}
    latest = {stage: held[-1].run_id for stage, held in runs.items() if held}
    released = {r for c in design.candidates.values() for r in c.release}
    from myrmidon.workflows.ligand_placement.scoring import records

    frames, other = {}, {}
    for _, held in records(ws, events):
        values = held.get("correlation") or []
        agrees = computed_by is None or (
            all(held.get(k) == v for k, v in computed_by.items() if k != "maps")
            and (held.get("map") or {}).get("sha256")
            == (computed_by.get("maps") or {}).get(held.get("role")))
        if held.get("run_id") != latest.get(held.get("release")):
            continue
        if not agrees:
            other.setdefault(held["release"], set()).add(held["role"])
        elif values and all(isinstance(v, int | float) for v in values):
            frames.setdefault(held["release"], {})[held["role"]] = [float(v) for v in values]
    extra = [m.get("name", "") for ev in recorded_measurements(events, digests, since)
             for m in measured_of(ev).get("measurements", []) if m.get("stage") in runs]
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
                        "reserved": frames.get(stage, {}).get("reserved"),
                        "other_settings": sorted(other.get(stage, ()))}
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


def _site_only(ws, spec) -> tuple[list[str], dict]:
    """(the Results lines, the record) of a placement whose regime stops it at assessment:
    the work-map scores of each candidate of the assessment record the pinned spec agrees
    with (``agreed``) as limited site evidence, each unavailable without one."""
    from myrmidon.core.simulation import file_hash

    maps = {"work": {"path": spec.maps.work, "sha256": file_hash(ws, spec.maps.work) or ""}}
    scores = (agreed(ws, spec) or {}).get("scores") or {}
    site = {n: (scores.get(n) or {}).get("correlation") for n in spec.design.candidates}
    found = findings({n: [] for n in spec.design.candidates}, {}, frames=spec.evaluation.frames,
                     rule=spec.evaluation.discrimination, maps=maps, held_out=False,
                     regime=spec.design.regime, site=site)
    lines = ["", "### Ligand placement", "",
             f"- regime {spec.design.regime}: limited site evidence, the study stopped at "
             "assessment; orientation and release persistence not attempted",
             f"- scores: in-sample, rigid placement on the work map `{spec.maps.work}`", "",
             "| candidate | work-map score |", "|---|---|",
             *(f"| {n} | " + (f"{v:.3f}" if v is not None else "unavailable") + " |"
               for n, v in site.items())]
    return lines, found


def report_rows(ws, spec, protocol, events, digests=frozenset(), since=None
                ) -> tuple[list[str], dict]:
    """(the Results lines, the record) of a placement: its evidence and the three findings
    under the pinned spec's frozen evaluation block; a regime of ``SITE_ONLY``, its site
    evidence alone; nothing else without a candidate record."""
    from myrmidon.core.simulation import file_hash

    if spec.design.regime in SITE_ONLY:
        return _site_only(ws, spec)
    design = protocol.cryoem_pose
    if design is None:
        return [], {}
    held = evidence(ws, design, events, digests, since, computed_by=expected(ws, spec))
    opened, frozen = held["reserved_opened_at"], held["frozen_at"]
    sealed = bool(design.reserved_map) and frozen is not None and opened is not None \
        and opened > frozen
    maps = {role: {"path": path, "sha256": file_hash(ws, path) or ""}
            for role, path in (("work", design.work_map), ("reserved", design.reserved_map))
            if path}
    found = findings({n: c.release for n, c in design.candidates.items()}, held["releases"],
                     frames=spec.evaluation.frames, rule=spec.evaluation.discrimination,
                     maps=maps, held_out=sealed, exploratory=held["exploratory"],
                     regime=spec.design.regime)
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
