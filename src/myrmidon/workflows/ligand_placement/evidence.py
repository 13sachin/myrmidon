"""The evidence of a ligand placement, read once every candidate has a terminal status and
the reserved map is opened: each release's per-frame map scores, read from the ledger as the
workflow's scoring step recorded them, summarised as measurements by map, candidate and
release. No candidate is chosen here: the lead interprets the measurements and the referee
checks the interpretation against the same record.

```text
ledger ──► evidence: per release, its status (verified density-off from its run input) and
             the scores of its scored window on each map, as the workflow's own scoring step
             recorded them (``scoring.py``); when the candidates settled and when the
             reserved map was first cited
       ──► findings: site support, the orientation comparison (by map: each candidate's
             frame and release statistics, every pair's signed difference, the researcher's
             stated criterion as arithmetic where one is stated), release persistence;
             anything a script measured is exploratory, listed and never cited by a finding
```
"""

from __future__ import annotations

import math
from itertools import combinations
from statistics import fmean

from myrmidon.workflows.ligand_placement.spec import SITE_ONLY

#: the skill lookup that teaches how a placement is reported
GUIDE = 'skill_lookup(topic="cryo-em-ligand-placement")'
#: the release statuses that count as completed: the run is collected and its run input
#: states it applied neither density forces nor restraints
RELEASED = "released"
#: the figures a placement's report rests on, each by its role, and what it shows of every
#: candidate; the overlay waits for ``figures.contour``
FIGURES = {
    "pose_map_support": "each candidate's scores on each map over the scored window, the "
                        "release scores in one panel and the rigid placements' scores (decoys "
                        "included) in another, the caption naming the model-density blur and "
                        "the researcher's experimental and local resolutions",
    "released_persistence": "each candidate's pocket-relative RMSD and map-frame displacement "
                            "against time by release, its named pair distances alongside, a "
                            "failed or missing release named, an unavailable panel with its "
                            "reason",
    "pose_overlay": "every candidate's refined placement over the work map at the approved "
                    "contour, the caption naming the three resolutions",
}
#: the arithmetic of each criterion ``evaluation.criterion`` may state, over one pair of
#: candidates' reserved-map statistics
CRITERIA = {"gap_exceeds_both_ranges": "abs(left_mean - right_mean) > max(left_range, "
                                       "right_range), each range the maximum minus the minimum "
                                       "of the candidate's frame scores over all its releases"}


def figure_roles(spec, protocol) -> list[str]:
    """The figure roles a placement's report owes: every one of ``FIGURES``, the overlay
    only once ``figures.contour`` is decided; every one for a study that pins no spec."""
    from myrmidon.workflows.ligand_placement.spec import undecided

    return [role for role in FIGURES if role != "pose_overlay" or spec is None
            or not undecided(spec, "overlay")]


def plots(cited: dict, context: dict) -> tuple[str, str] | None:
    """Why the evidence of a figure whose ``plot`` is one of ``FIGURES`` does not show the
    candidate placements a script's context states (its ``cryoem_pose``) whole, as (a
    reason's name, the reason); ("", "") when it does, None for any other plot. It names
    every candidate under ``candidates``, a failed or unscored one too; a map support or an
    overlay cites a map of the design among its sources, compared as POSIX paths; a
    persistence figure names every candidate's release stages under ``stages``."""
    from myrmidon.core.simulation import posix_path

    if cited.get("plot") not in FIGURES:
        return None
    screen = context.get("cryoem_pose")
    if screen is None:
        return "design", "the protocol states no pose screen"
    if set(cited.get("candidates") or []) != set(screen["candidates"]):
        return "candidates", ("it shows " + ", ".join(sorted(cited.get("candidates") or []))
                              + " of the candidates " + ", ".join(sorted(screen["candidates"])))
    if cited["plot"] == "released_persistence":
        released = {r for c in screen["candidates"].values() for r in c["release"]}
        if not released <= set(cited.get("stages") or []):
            return "stages", "it names not every candidate's release stage"
    elif not ({screen["work_map"], screen.get("reserved_map")}
              & set(map(posix_path, cited.get("sources") or []))):
        return "map", "it cites no map of the pose screen among its sources"
    return "", ""


def scored(frames: list[float], fraction: float) -> list[float]:
    """The scored window of a release: the last ``fraction`` of its frames, at least one."""
    return frames[-max(1, math.ceil(fraction * len(frames))):] if frames else []


def _finite(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def statistics(values: list) -> dict:
    """The count, mean, minimum, maximum and range of the finite values among ``values``
    (each frame weighted once), with ``total`` the number of values given; None for each
    statistic where none is finite."""
    held = [float(v) for v in values if _finite(v)]
    low, high = (min(held), max(held)) if held else (None, None)
    return {"valid": len(held), "total": len(values), "mean": fmean(held) if held else None,
            "min": low, "max": high, "range": high - low if held else None}


def _by_map(role: str, candidates: dict[str, list[str]], releases: dict[str, dict],
            parents: dict[str, str], seeds: dict[str, int]) -> tuple[dict, list[dict]]:
    """(the measurements on one map, what keeps them incomplete): per candidate, each
    release's run, status, parent, seed, scored frames and frame statistics; where every
    release is released and every frame scored, the pooled frame statistics, the release
    means and their range; and every pair of candidates in name order."""
    rows, missing = {}, []
    for name in sorted(candidates):
        held = []
        for stage in candidates[name]:
            release = releases.get(stage, {})
            status = release.get("status", "missing")
            score = release.get(role)
            values = (score or {}).get("correlation") or []
            row = {"release": stage, "run_id": release.get("run_id"), "status": status,
                   "parent": parents.get(name), "seed": seeds.get(stage),
                   "frames": (score or {}).get("frames"), **statistics(values),
                   "unavailable": (score or {}).get("unavailable", []),
                   "record": (score or {}).get("record"), "event": (score or {}).get("event")}
            held.append(row)
            if status != RELEASED:
                continue  # listed once, by its status, among the comparison's gaps
            if score is None:
                missing.append({"release": stage, "role": role, "reason":
                                "scored_under_other_settings"
                                if role in release.get("other_settings", ())
                                else "record_lost" if role in release.get("lost", ())
                                else "unscored"})
            elif row["valid"] < row["total"] or not row["total"]:
                missing.append({"release": stage, "role": role, "reason": "frames_unavailable",
                                "frames": [f for f, v in zip(score.get("frames") or range(
                                    len(values)), values, strict=False) if not _finite(v)],
                                "unavailable": row["unavailable"]})
        complete = all(r["status"] == RELEASED and r["total"] and r["valid"] == r["total"]
                       for r in held)
        pooled = (statistics([v for stage in candidates[name]
                              for v in releases[stage][role]["correlation"]])
                  if complete else statistics([]))
        means = [r["mean"] for r in held] if complete else []
        rows[name] = {"complete": complete, "releases": held, "pooled": pooled,
                      "release_means": means,
                      "between_release_range": max(means) - min(means) if len(means) > 1
                      else None}
    pairs = []
    for left, right in combinations(sorted(candidates), 2):
        a, b = rows[left], rows[right]
        pair = {"left": left, "right": right,
                "difference": a["pooled"]["mean"] - b["pooled"]["mean"]
                if a["complete"] and b["complete"] else None,
                "left_range": a["pooled"]["range"], "right_range": b["pooled"]["range"]}
        if pair["difference"] is None:
            pair["reason"] = "incomplete: " + ", ".join(
                n for n, r in ((left, a), (right, b)) if not r["complete"])
        pairs.append(pair)
    return {"candidates": rows, "pairs": pairs}, missing


def requested(criterion: str | None, reserved: dict | None, held_out: bool) -> dict | None:
    """The researcher's stated criterion (``evaluation.criterion``) as arithmetic over each
    pair's held-out reserved-map statistics: its definition, operands and whether the
    inequality holds (equality does not); None per pair, with a reason, where an operand is
    missing, and for every pair where the reserved-map scores are not held out. Absent
    where no criterion is stated. It changes no status and no other field."""
    if criterion in (None, "none"):
        return None
    out = {"rule": criterion, "source": "evaluation.criterion, in the approved spec",
           "definition": CRITERIA[criterion], "map": "reserved", "pairs": []}
    if reserved is None or not held_out:
        out["reason"] = "no reserved-map scores held out from every candidate's stages"
        return out
    for pair in reserved["pairs"]:
        row = {k: pair[k] for k in ("left", "right", "difference", "left_range",
                                    "right_range")}
        if pair["difference"] is None:
            row |= {"gap_exceeds_both_ranges": None, "reason": pair["reason"]}
        else:
            row["gap_exceeds_both_ranges"] = abs(pair["difference"]) > max(
                pair["left_range"], pair["right_range"])
        out["pairs"].append(row)
    return out


def findings(candidates: dict[str, list[str]], releases: dict[str, dict], *,
             frames: float, maps: dict, held_out: bool, breached: bool = False,
             criterion: str | None = None, exploratory: list[str] = (),
             regime: str | None = None, site: dict | None = None,
             parents: dict[str, str] | None = None, seeds: dict[str, int] | None = None
             ) -> dict:
    """The three findings of a placement from its evidence, measurements alone.

    ``candidates``: each candidate's release stages; ``releases``: each release's
    ``status``, ``run_id`` and its score record on the ``work`` and ``reserved`` maps
    (``correlation`` per frame, None where unavailable, with its ``frames``,
    ``unavailable`` reasons, ``record`` path and ``event``; None where unscored); ``maps``:
    the provenance of each map by role; ``held_out``: the reserved map was first read
    after every candidate settled; ``breached``: it was read before.

    - ``site_support``: each candidate's pooled mean on the reserved map where held out,
      else on the work map (``in_sample``), with its frame counts and the map's provenance.
    - ``orientation_discrimination``: ``status`` (``complete``, ``incomplete`` with each
      gap listed, or ``not_attempted``), ``score_kind``, and ``by_map``: each map's
      candidate statistics and pairwise signed differences (``_by_map``);
      ``requested_calculation`` where the researcher stated a criterion.
    - ``release_persistence``: every release of every candidate with its status and its
      frame statistics on the map site support reads.

    A regime of ``SITE_ONLY`` stops at assessment: site support is the assessment's
    work-map scores (``site``, by candidate), in sample and limited, and the other two
    findings are ``not_attempted``."""
    if regime in SITE_ONLY:
        return {"score_kind": "in_sample", "frames": frames, "regime": regime,
                "criterion": criterion,
                "site_support": {"map": "work", "maps": maps, "score_kind": "in_sample",
                                 "limited": True,
                                 "candidates": {n: {"mean": (site or {}).get(n), "valid": 0,
                                                    "total": 0} for n in candidates}},
                "orientation_discrimination": {"status": "not_attempted",
                                               "score_kind": "in_sample", "incomplete": [],
                                               "by_map": {}},
                "release_persistence": {"status": "not_attempted"},
                "exploratory": sorted(set(exploratory))}
    judged = "reserved" if held_out and "reserved" in maps else "work"
    label = "held_out" if judged == "reserved" else "in_sample"
    incomplete = [{"release": stage, "reason": releases.get(stage, {}).get("status", "missing")}
                  for name in sorted(candidates) for stage in candidates[name]
                  if releases.get(stage, {}).get("status", "missing") != RELEASED]
    if "reserved" in maps and not held_out:
        incomplete.append({"role": "reserved", "reason": "reserved_map_opened_before_freeze"
                           if breached else "reserved_map_not_scored_after_freeze"})
    by_map = {}
    for role in ("work", "reserved"):
        if role not in maps:
            continue
        measured, missing = _by_map(role, candidates, releases, parents or {}, seeds or {})
        by_map[role] = {"map": maps[role], **measured}
        incomplete += missing
    orientation = {"status": "incomplete" if incomplete else "complete", "score_kind": label,
                   "incomplete": incomplete, "by_map": by_map}
    calculation = requested(criterion, by_map.get("reserved"), held_out)
    if calculation is not None:
        orientation["requested_calculation"] = calculation
    rows = by_map[judged]["candidates"]
    support = {}
    for name in sorted(candidates):
        pooled = statistics([v for r in candidates[name]
                             for v in ((releases.get(r, {}).get(judged) or {})
                                       .get("correlation") or [])])
        support[name] = {k: pooled[k] for k in ("mean", "valid", "total")}
    persistence = {n: [{k: r[k] for k in ("release", "status", "mean", "valid", "total")}
                       for r in rows[n]["releases"]] for n in sorted(candidates)}
    return {"score_kind": label, "frames": frames, "regime": regime, "criterion": criterion,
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
    mandate pins its bytes; and what a geometry record must have been computed by, the hash
    of the measurements, alignment atoms and window (``measures.geometry_sha256``)."""
    from myrmidon.workflows.ligand_placement.measures import geometry_sha256

    record, held = agreed(ws, spec) or {}, pins(ws)
    return {"fraction": spec.evaluation.frames, "resolution": record.get("resolution"),
            "geometry_sha256": geometry_sha256(spec),
            "mask_sha256": record.get("mask_sha256"),
            "mask_radius_a": 10 * spec.site.mask_padding_nm,
            "maps": {role: held.get(pinned_as(ws, path)) for role, path in (
                ("work", spec.maps.work), ("reserved", spec.maps.reserved)) if path}}


def agreed(ws, spec) -> dict | None:
    """The assessment's record (``scoring.assessed``) where the pinned spec made it: of the
    receptor the spec builds from (``receptor_source``), on the work map whose bytes the
    mandate pins, of the ligand the spec declares (its SMILES, else its .itp), over the site
    mask of the spec's candidates' heavy atoms in the order the record states, at the
    resolution by the rule or the number ``evaluation.resolution_a`` states and the mask
    padding ``site.mask_padding_nm``; None otherwise, as for a draft's."""
    from myrmidon.workflows.ligand_placement.assessment import (
        RESOLUTION_BASIS,
        mask_sha256,
        site_atoms,
    )
    from myrmidon.workflows.ligand_placement.scoring import assessed

    record, stated = assessed(ws), spec.evaluation.resolution_a
    resolution = (record or {}).get("resolution") or {}
    pinned = pins(ws).get(pinned_as(ws, spec.maps.work))
    try:
        mask = mask_sha256(site_atoms(ws, spec.design.candidates,
                                      ((record or {}).get("chemistry") or {})["order"]))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        mask = None
    state = spec.system.states[spec.ligand]
    declared = f"smiles {state.smiles}" if state.smiles else f"itp {state.itp}"
    if (record is None or pinned is None or mask is None
            or record.get("receptor_source") != receptor_source(ws, spec)
            or (record.get("chemistry") or {}).get("source") != declared
            or ((record.get("maps") or {}).get("work") or {}).get("sha256") != pinned
            or record.get("mask_sha256") != mask
            or (record.get("mask") or {}).get("padding_nm") != spec.site.mask_padding_nm
            or (resolution.get("basis") != RESOLUTION_BASIS["nyquist"] if stated == "nyquist"
                else resolution.get("a") != stated)):
        return None
    return record


def evidence(ws, design, events, digests=frozenset(), since=None,
             computed_by: dict | None = None, seeds: dict[str, int] | None = None) -> dict:
    """What the findings read from the ledger, for the protocol's candidate record
    (``design``, ``CryoEMPoseDesign``): each release's latest run with its status from
    every segment's run input (``measures.release_status``, ``seeds`` each release's locked
    velocity seed), ``failed``, or ``missing``, with its geometry record and
    the score record the workflow's scoring step wrote of that run by map role (its
    per-frame scores, None where a frame is unavailable, its frames, the reasons, its path
    and event); a record not computed by ``computed_by`` is listed under
    ``other_settings`` instead
    (``expected``: its scored window, resolution, site mask and padding, and its map's
    pinned bytes). ``frozen_at``: the ledger
    order from which every candidate stands at a terminal status (None while one runs or
    waits). ``reserved_opened_at``: where the reserved map was first cited: a measurement's
    source, kept or refused, or an input of a call other than those pinning it by its hash
    (the protocol and mandate writes, the approval), by path or by its bytes, a script's
    declared input and the map the study context hands it alike, the scoring step that
    opens it among them. ``exploratory``: whatever a call measured of a candidate's stages,
    which no finding reads. ``lost``: each map role of a release whose latest run the ledger
    scored but whose record does not hold the bytes it recorded. ``refined`` and
    ``rigid_reserved``: the candidates compared where their refinements ended, and the rigid
    placements' reserved-map scores, as their steps last recorded them
    (``scoring.latest``)."""
    from myrmidon.analysis.inspection import run_input_record
    from myrmidon.core.access import sealed_files
    from myrmidon.core.mandate import APPROVE_EVENT
    from myrmidon.core.simulation import file_hash, posix_path
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.mandate import write_mandate
    from myrmidon.orchestration.protocol import write_study_protocol
    from myrmidon.orchestration.report import measured_of, recorded_measurements
    from myrmidon.workflows.ligand_placement.measures import release_status
    from myrmidon.workflows.ligand_placement.scoring import pose_states

    events = list(events)
    order = {ev.event_id: n for n, ev in enumerate(events)}
    runs = {stage: StageRun.all(ws, stage, include_failed=True) for stage in design.stages()}
    latest = {stage: held[-1].run_id for stage, held in runs.items() if held}
    released = {r for c in design.candidates.values() for r in c.release}
    from myrmidon.workflows.ligand_placement.scoring import records, scored_runs

    frames, other, pending = {}, {}, set()
    withheld = sealed_files(ws.root)
    for _, held in records(ws, events):
        if ws.resolve(held["record"]).resolve() in withheld:
            pending.add(held["run_id"])
            continue
        if held.get("role") == "geometry":
            agrees = computed_by is None or held.get("geometry_sha256") == computed_by.get(
                "geometry_sha256")
        else:
            agrees = computed_by is None or (
                all(held.get(k) == v for k, v in computed_by.items()
                    if k not in ("maps", "geometry_sha256"))
                and (held.get("map") or {}).get("sha256")
                == (computed_by.get("maps") or {}).get(held.get("role")))
        if held.get("run_id") != latest.get(held.get("release")):
            continue
        if not agrees:
            other.setdefault(held["release"], set()).add(held["role"])
        else:
            frames.setdefault(held["release"], {})[held["role"]] = {
                k: held.get(k) for k in (
                    "correlation", "ligand_share", "receptor_only", "frames", "times_ps",
                    "unavailable", "unavailable_by_frame", "record", "event",
                    "pocket_rmsd_a", "map_displacement_a", "summary", "pairs", "parent")
                if k in held}
    extra = [m.get("name", "") for ev in recorded_measurements(events, digests, since)
             for m in measured_of(ev).get("measurements", []) if m.get("stage") in runs]
    # a (run, map) the ledger scored whose record does not read as written: lost, never
    # scored again
    done = scored_runs(ws, events)
    found = {}
    for stage in released:
        run = runs[stage][-1] if runs[stage] else None
        status = ("missing" if run is None else "failed" if run.status != "collected"
                  else release_status([run_input_record(ws, seg.file("run_input"))
                                       for seg in run.segments], (seeds or {}).get(stage)))
        found[stage] = {"status": status, "run_id": latest.get(stage),
                        "work": frames.get(stage, {}).get("work"),
                        "reserved": frames.get(stage, {}).get("reserved"),
                        "geometry": frames.get(stage, {}).get("geometry"),
                        "other_settings": sorted(other.get(stage, ())),
                        "lost": sorted(role for role in ("work", "reserved")
                                       if run is not None and run.run_id not in pending
                                       and role not in frames.get(stage, {})
                                       and role not in other.get(stage, ())
                                       and (stage, role, run.root_submission) in done)}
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
    from myrmidon.workflows.ligand_placement.scoring import REFINED_STEP, RIGID_STEP
    from myrmidon.workflows.ligand_placement.scoring import latest as latest_record

    return {"releases": found, "terminal": terminal, "frozen_at": frozen,
            "reserved_opened_at": opened, "exploratory": extra,
            "refined": latest_record(ws, events, REFINED_STEP),
            "rigid_reserved": latest_record(ws, events, RIGID_STEP)}


def resolutions(spec, record: dict | None) -> dict:
    """The three resolutions a placement reports, each by what it is and where it comes
    from: the model-density blur every calculated map is computed at, as the assessment
    record resolved it (None without one), and the researcher's experimental and local
    resolutions (None where not stated), which change neither the blur nor the regime."""
    from myrmidon.workflows.ligand_placement.spec import BLUR_SOURCE

    stated = spec.evaluation.resolution_a
    return {"model_density_blur_a": {
                "value": ((record or {}).get("resolution") or {}).get("a"),
                "source": BLUR_SOURCE if stated == "nyquist"
                else "evaluation.resolution_a, stated by the researcher"},
            "experimental_resolution_a": {"value": spec.maps.experimental_resolution_a,
                                          "source": "maps.experimental_resolution_a"},
            "local_resolution_a": {"value": spec.site.local_resolution_a,
                                   "source": "site.local_resolution_a"}}


def _a(value) -> str:
    return "not stated" if value is None else f"{value:g} Å"


def assessment_view(ws, spec, record: dict | None, rigid: dict | None) -> tuple[list[str], dict]:
    """(the lines, the record) of what the approval rests on, the same for the researcher,
    the lead and the referee: the three resolutions; the assessment record the approved spec
    made (its path and event), each candidate's supplied and rigidly fitted placement, the
    fit's displacement, its work-map score and ligand share, and each decoy's, beside the
    rigid placements' reserved-map scores once they are recorded (``rigid``); the
    receptor-alone score on the site mask; and each candidate's scored atoms as the approval
    pinned them, with the receptor atoms its build added or dropped."""
    from myrmidon.workflows.ligand_placement.measures import pinned_binding

    held = resolutions(spec, record)
    lines = ["", "Resolutions:", "",
             f"- model-density blur: {_a(held['model_density_blur_a']['value'])} "
             f"({held['model_density_blur_a']['source']})",
             f"- experimental resolution: {_a(held['experimental_resolution_a']['value'])} "
             "(researcher-supplied; sets neither the blur nor the regime)",
             f"- local resolution at the site: {_a(held['local_resolution_a']['value'])} "
             "(researcher-supplied; sets neither the blur nor the regime)"]
    out = {"resolutions": held, "assessment": None}
    if record is None:
        lines += ["", "Assessment: no record the approved spec made"]
        return lines, out
    written = next(((ev.event_id, a.path) for ev in ws.ledger.events()
                    if ev.tool == "ligand_placement_assessment" and ev.ok for a in ev.outputs
                    if a.path.endswith("assessment.json")
                    and a.sha256 == pins(ws).get(a.path)), (None, None))
    fitted = (record.get("placement") or {}).get("fitted") or {}
    scores, reserved = record.get("scores") or {}, (rigid or {}).get("scores") or {}
    of = (record.get("decoys") or {}).get("of") or {}
    rows = {name: {"kind": (scores.get(name) or {}).get("kind"),
                   "of": (of.get(name) or {}).get("candidate", name),
                   "move": (of.get(name) or {}).get("move"),
                   "supplied": spec.design.candidates.get(name),
                   "fitted": (fitted.get(name) or {}).get("path"),
                   "displacement_a": (fitted.get(name) or {}).get("displacement_a"),
                   "work": (scores.get(name) or {}).get("correlation"),
                   "work_ligand_share": (scores.get(name) or {}).get("ligand_share"),
                   "reserved": (reserved.get(name) or {}).get("correlation"),
                   "reserved_ligand_share": (reserved.get(name) or {}).get("ligand_share")}
            for name in sorted(set(scores) | set(fitted))}
    bindings = {name: {"heavy_atoms": len(b["receptor"]), "components": b["components"],
                       "differs": b.get("differs", [])} if b else None
                for name in sorted(spec.design.candidates)
                for b in (pinned_binding(ws, name),)}
    out["assessment"] = {
        "record": written[1], "event": written[0], "placements": rows,
        "receptor_only": {"work": (record.get("receptor_only") or {}).get("correlation"),
                          "reserved": ((rigid or {}).get("receptor_only") or {})
                          .get("correlation")},
        "after_fit": record.get("after_fit"), "bindings": bindings,
        "rigid_reserved": {"record": rigid.get("record"), "event": rigid.get("event")}
        if rigid else None,
        "scope": "the density-guided force acts on the ligand alone; every score's calculated "
                 "density holds the receptor's heavy atoms within the site mask as well"}
    lines += ["", f"Assessment `{written[1]}` (event {written[0]}): rigid placements fitted "
              "to the work map; " + out["assessment"]["scope"]
              + (f"; reserved-map scores from `{rigid['record']}`" if rigid else
                 "; reserved-map scores of the rigid placements not recorded"), "",
              "| placement | of | move | fitted | fit displacement (Å) | work map | ligand share "
              "| reserved map | ligand share |", "|---|---|---|---|---|---|---|---|---|",
              *(f"| {n} | {r['of']} | {r['move'] or 'supplied'} | {r['fitted'] or '-'} | "
                f"{_number(r['displacement_a'])} | {_number(r['work'])} | "
                f"{_number(r['work_ligand_share'])} | {_number(r['reserved'])} | "
                f"{_number(r['reserved_ligand_share'])} |" for n, r in rows.items()),
              "", "- receptor alone on the site mask: work map "
              f"{_number(out['assessment']['receptor_only']['work'])}, reserved map "
              f"{_number(out['assessment']['receptor_only']['reserved'])}",
              *(f"- {n}: scored atoms unbound or not pinned" if b is None else
                f"- {n}: {b['heavy_atoms']} receptor heavy atoms scored"
                + "".join(f"; {d['residue']} built with {', '.join(d['added']) or 'none'} "
                          f"added, {', '.join(d['dropped']) or 'none'} dropped"
                          for d in b["differs"]) for n, b in bindings.items())]
    return lines, out


def _mean(series) -> float | None:
    held = [float(v) for v in series or [] if _finite(v)]
    return fmean(held) if held else None


def _span(summary: dict | None) -> str:
    summary = summary or {}
    if summary.get("mean") is None:
        return "unavailable"
    return (f"{summary['mean']:.2f} [{summary['min']:.2f}–{summary['max']:.2f}] "
            f"({summary['valid']}/{summary['total']})")


def release_measurements(releases: dict, refined: dict | None) -> tuple[list[str], dict]:
    """(the lines, the record) of what each release measured beside its map scores, one
    row per release: its status and run, the mean ligand share and receptor-alone score on
    each map, pocket-relative RMSD and map-frame displacement against the end of its parent
    refinement, each named pair's distance with its hits per valid frame, and every reason a
    frame or the whole geometry is unavailable; and the refined candidates' drift from their
    supplied coordinates and their pairwise RMSD (``refined``)."""
    rows = {}
    for stage in sorted(releases):
        release = releases[stage]
        geometry = release.get("geometry") or {}
        rows[stage] = {
            "status": release.get("status"), "run_id": release.get("run_id"),
            **{f"{role}_{key}": _mean((release.get(role) or {}).get(key))
               for role in ("work", "reserved") for key in ("ligand_share", "receptor_only")},
            "geometry": geometry.get("record"), "parent": (geometry.get("parent") or {}).get(
                "run_id"),
            "pocket_rmsd_a": (geometry.get("summary") or {}).get("pocket_rmsd_a"),
            "map_displacement_a": (geometry.get("summary") or {}).get("map_displacement_a"),
            "pairs": {f"{m}.{p}": {k: v for k, v in held.items() if k != "distance_a"}
                      for m, named in (geometry.get("pairs") or {}).items()
                      for p, held in named.items()},
            "unavailable": sorted({u["reason"] for u in geometry.get("unavailable") or []})
            if geometry else ["geometry_unrecorded"]}
    lines = ["", "Each release beside its map scores (mean [min–max] (valid/total frames) "
             "against the end of its parent refinement):", "",
             "| release | status | ligand share work / reserved | receptor alone work / "
             "reserved | pocket-relative RMSD (Å) | map-frame displacement (Å) | named pairs "
             "(Å) | unavailable |", "|---|---|---|---|---|---|---|---|",
             *(f"| {stage} | {r['status']} | {_number(r['work_ligand_share'])} / "
               f"{_number(r['reserved_ligand_share'])} | {_number(r['work_receptor_only'])} / "
               f"{_number(r['reserved_receptor_only'])} | {_span(r['pocket_rmsd_a'])} | "
               f"{_span(r['map_displacement_a'])} | "
               + ("; ".join(f"{name} {_span(p)}" + (
                   f", {p['hits']}/{p['valid']} at ≤ {p['cutoff_a']:g}"
                   if p.get("cutoff_a") is not None else "") for name, p in r["pairs"].items())
                  or "-")
               + f" | {', '.join(r['unavailable']) or '-'} |" for stage, r in rows.items())]
    compared = None
    if refined is not None:
        compared = {"record": refined.get("record"), "event": refined.get("event"),
                    "drift_a": refined.get("drift_a") or {}, "pairs": refined.get("pairs") or [],
                    "unavailable": {n: c["unavailable"] for n, c in
                                    (refined.get("candidates") or {}).items()
                                    if "unavailable" in c}}
        lines += ["", f"Refined candidates (`{compared['record']}`), heavy atoms in the maps' "
                  "frame, nothing superposed, minimized over the ligand's symmetry:", "",
                  *(f"- {n}: drift from its supplied coordinates {_number(d)} Å"
                    for n, d in compared["drift_a"].items()),
                  *(f"- {p['left']} vs {p['right']}: RMSD {_number(p['rmsd_a'])} Å"
                    for p in compared["pairs"]),
                  *(f"- {n}: unavailable ({why})" for n, why in compared["unavailable"].items())]
    return lines, {"releases": rows, "refined": compared}


def _site_only(ws, spec) -> tuple[list[str], dict]:
    """(the Results lines, the record) of a placement whose regime stops it at assessment:
    the work-map scores of each candidate of the assessment record the pinned spec agrees
    with (``agreed``) as limited site evidence, each unavailable without one."""
    from myrmidon.core.simulation import file_hash

    maps = {"work": {"path": spec.maps.work, "sha256": file_hash(ws, spec.maps.work) or ""}}
    scores = (agreed(ws, spec) or {}).get("scores") or {}
    site = {n: (scores.get(n) or {}).get("correlation") for n in spec.design.candidates}
    found = findings({n: [] for n in spec.design.candidates}, {}, frames=spec.evaluation.frames,
                     maps=maps, held_out=False, criterion=spec.evaluation.criterion,
                     regime=spec.design.regime, site=site)
    lines = ["", "### Ligand placement", "",
             f"- regime {spec.design.regime}: limited site evidence, the study stopped at "
             "assessment; orientation and release persistence not attempted",
             f"- scores: in-sample, rigid placement on the work map `{spec.maps.work}`", "",
             "| candidate | work-map score |", "|---|---|",
             *(f"| {n} | {_number(v)} |" for n, v in site.items())]
    shown, found["approved"] = assessment_view(ws, spec, agreed(ws, spec), None)
    return lines + shown, found


def _number(value) -> str:
    return "unavailable" if value is None else f"{value:.3f}"


def _map_lines(role: str, measured: dict) -> list[str]:
    """One map's measurements as Markdown: each candidate's frames, pooled mean and frame
    range, release means and their range, and every pair's signed difference."""
    lines = ["", f"{role.capitalize()} map `{measured['map']['path']}` (sha256 "
             f"{measured['map']['sha256'][:12]}), frames pooled over releases, each weighted "
             "once:", "",
             "| candidate | frames scored | mean | frame range | release means "
             "| range of release means | releases |", "|---|---|---|---|---|---|---|"]
    for name, row in measured["candidates"].items():
        releases = row["releases"]
        valid, total = (sum(r["valid"] for r in releases), sum(r["total"] for r in releases))
        lines.append(
            f"| {name} | {valid}/{total} | {_number(row['pooled']['mean'])} "
            f"| {_number(row['pooled']['range'])} | "
            + (", ".join(f"{m:.3f}" for m in row["release_means"]) or "-")
            + f" | {_number(row['between_release_range'])} | "
            + ", ".join(f"{r['release']} {r['status']}" for r in releases) + " |")
    lines += ["", "| left | right | left mean − right mean | left range | right range |",
              "|---|---|---|---|---|",
              *(f"| {p['left']} | {p['right']} | "
                + (f"{p['difference']:+.3f}" if p["difference"] is not None
                   else f"unavailable ({p['reason']})")
                + f" | {_number(p['left_range'])} | {_number(p['right_range'])} |"
                for p in measured["pairs"])]
    return lines


def report_rows(ws, spec, protocol, events, digests=frozenset(), since=None
                ) -> tuple[list[str], dict]:
    """(the Results lines, the record) of a placement: its evidence and the three findings
    under the pinned spec; a regime of ``SITE_ONLY``, its site evidence alone; nothing else
    without a candidate record. The lines state measurements and the stated criterion's
    arithmetic; the interpretation is the lead's."""
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.simulation import file_hash

    if spec.design.regime in SITE_ONLY:
        return _site_only(ws, spec)
    design = protocol.design_of("ligand_placement")
    if design is None:
        return [], {}
    mandate = read_mandate(ws)
    seeds = {lock.target: lock.keys["gen-seed"] for lock in (mandate.locks if mandate else [])
             if "gen-seed" in lock.keys}
    held = evidence(ws, design, events, digests, since, computed_by=expected(ws, spec),
                    seeds=seeds)
    opened, frozen = held["reserved_opened_at"], held["frozen_at"]
    sealed = bool(design.reserved_map) and frozen is not None and opened is not None \
        and opened > frozen
    maps = {role: {"path": path, "sha256": file_hash(ws, path) or ""}
            for role, path in (("work", design.work_map), ("reserved", design.reserved_map))
            if path}
    breached = bool(design.reserved_map) and opened is not None and not sealed
    found = findings({n: c.release for n, c in design.candidates.items()}, held["releases"],
                     frames=spec.evaluation.frames, maps=maps, held_out=sealed,
                     breached=breached, criterion=spec.evaluation.criterion,
                     exploratory=held["exploratory"], regime=spec.design.regime,
                     parents={n: c.refine for n, c in design.candidates.items()}, seeds=seeds)
    if breached:
        found["reasons"] = ["reserved_map_opened_before_freeze"]
    orientation = found["orientation_discrimination"]
    gaps = [f"{g.get('release') or g.get('role')}: {g['reason']}"
            for g in orientation["incomplete"]]
    calculation = orientation.get("requested_calculation")
    lines = ["", "### Ligand placement", "",
             f"- scores: {found['score_kind'].replace('_', '-')} on the "
             f"{found['site_support']['map']} map; scored window: the last "
             f"{spec.evaluation.frames:g} of each release's frames",
             f"- comparison: {orientation['status']}"
             + (f"; gaps: {'; '.join(gaps)}" if gaps else ""),
             *([f"- exploratory, cited by no finding: {', '.join(found['exploratory'])}"]
               if found["exploratory"] else [])]
    shown, found["approved"] = assessment_view(ws, spec, agreed(ws, spec),
                                               held["rigid_reserved"])
    lines += shown
    for role, measured in orientation["by_map"].items():
        lines += _map_lines(role, measured)
    measured_lines, found["release_measurements"] = release_measurements(
        held["releases"], held["refined"])
    lines += measured_lines
    if calculation is not None:
        lines += ["", f"Stated criterion `{calculation['rule']}` ({calculation['source']}): "
                  f"{calculation['definition']}"
                  + (f"; not calculated: {calculation['reason']}"
                     if "reason" in calculation else ""), "",
                  *(f"- {p['left']} vs {p['right']}: "
                    + (f"|{p['difference']:+.4f}| > max({p['left_range']:.4f}, "
                       f"{p['right_range']:.4f}) is {str(p['gap_exceeds_both_ranges']).lower()}"
                       if p["gap_exceeds_both_ranges"] is not None
                       else f"not calculated ({p['reason']})")
                    for p in calculation["pairs"])]
    return lines, {**found, "evidence": held}
