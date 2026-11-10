"""A study under the researcher's approval, end to end: prepared, run on the approved system
and values, a crash kept as a deviation, what the gate refuses, and the report reading the
trace."""

from pathlib import Path

from tests.conftest import GROMACS_FIXTURES, compiles, sign
from tests.unit.findings_catalog import blocking

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import Completed, Failed

#: a real mdrun log of a run that blew up at its first step
CRASHED = Path(__file__).parents[1] / "fixtures" / "gromacs" / "mdrun_settle_crash.log"

# --- the mandate ------------------------------------------------------------------------




def test_a_job_runs_only_on_the_approved_system_with_the_researchers_values(ws_ctx, solvated):
    """The honest path submits; a run input built from another structure, or rendered with
    another value of a key the researcher decided, is refused by name, before anything is
    booked; preview says the same and books nothing; a collected run descends from the
    system through the ledger."""
    import json

    from myrmidon.core import mandate as mandates
    from myrmidon.core.lineage import lineage
    from myrmidon.execution.jobs import existing_jobstore

    ws = ws_ctx.workspace
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    # the second stage's run crashes
    ws_ctx.backend.outcomes = lambda spec: (
        Failed(CRASHED) if "nvt_again" in str(spec.cwd) else Completed())
    stage = {"kind": "dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 5000}
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", **stage}, {"name": "nvt_again", **stage, "starts_from": "nvt"}],
        # an empty decision ("no restraint define") is met by a file that sets none
        "decisions_yours": [{"said": "300 K", "target": "gromacs.dynamics",
                             "keys": {"ref_t": 300, "define": ""}}]})
    assert written.status == "ready", written.summary
    sign(ws_ctx)
    system = {"structure": solvated["structure"]}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", **system}).ok
    rendered = [e for e in ws.ledger.events() if e.tool == "inputset_apply"][-1]
    assert any(r.startswith("inputset:gromacs.dynamics@v") for r in rendered.knowledge_refs)

    preview = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert preview.ok and existing_jobstore(ws) is None, preview.summary
    # a preview sees the tool's own checks too, beside the mandate's
    missing = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True,
                                                  "inputs": {"tpr": "02_run/none.tpr"}})
    assert not missing.ok and existing_jobstore(ws) is None
    assert any(f.id.startswith("INPUT_MISSING") for f in missing.findings)
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    assert job.ok, job.summary
    # a run that crashes is a deviation, never the result
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **system}).ok
    crashed = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"})
    assert crashed.ok, crashed.summary
    REGISTRY.call("job_status", ws_ctx, {"job_id": crashed.job_id, "wait_seconds": 30})

    other = ws.stage("other") / "conf.gro"
    other.write_text((ws.root / solvated["structure"]).read_text().replace(
        "Acetone", "Another", 1) + "\n")
    # compiled from other coordinates, the run input is other bytes
    ws_ctx.process.answer("gromacs", "grompp", writes={
        "-o": "run input from other coordinates\n",
        "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp",
        "-pp": GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top"})
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again",
                                                   "structure": ws.relpath(other)}).ok
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again", "preview": True})
    assert not refused.ok and [w.id for w in blocking(refused)] == ["MANDATE_SYSTEM"]

    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    hotter = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **system,
                                                     "overrides": {"ref_t": 310}})
    assert hotter.ok, hotter.summary
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"})
    assert not refused.ok and [w.id for w in blocking(refused)] == ["MANDATE_DECISION"]

    # a rendered file edited by hand is still the set's: the decision reads it on disk
    import re

    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **system})
    assert prepared.ok, prepared.summary
    path = prepared.files["mdp"]
    hand = re.sub(r"(?m)^(ref[-_]t\s*=.*)$", lambda m: m.group(1).replace("300", "310"),
                  ws.resolve(path).read_text())
    assert "310" in hand
    edited = REGISTRY.call("file_write", ws_ctx, {"path": path, "content": hand})
    assert edited.ok, edited.summary
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again", "preview": True})
    assert {w.id for w in blocking(refused)} == {"MANDATE_DECISION"}, refused.summary
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **system}).ok

    # a run input no recorded call built reaches nothing of the system
    foreign = ws.stage("elsewhere") / "foreign.tpr"
    foreign.write_text(ws.resolve(prepared.files["tpr"]).read_text() + "   from another study\n")
    # no compile of this study stated what it holds: gmx dump reads it
    ws_ctx.process.answer("gromacs", "dump", stdout=(
        GROMACS_FIXTURES / "dump_s_acetone.out").read_text())
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again", "preview": True,
                                                  "inputs": {"tpr": ws.relpath(foreign)}})
    assert [w.id for w in blocking(refused)] == ["MANDATE_SYSTEM"], refused.summary

    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    confout = next(a for a in done.artifacts if a.role == "structure")
    held = {f.sha256 for f in mandates.holding(ws).system.files}
    verdict = lineage(ws).fits(confout.path, confout.sha256, "structure", held)
    assert verdict.ok and verdict.reached

    # the report reads the trace: each stage's run, the failed one and what the gate refused
    report = REGISTRY.call("study_report", ws_ctx, {})
    assert report.ok, report.summary
    record = json.loads((ws.root / "report.json").read_text())
    stages = {row["stage"]: row for row in record["stages"]}
    assert stages["nvt"]["reached"] == stages["nvt"]["target"] and stages["nvt"]["checks"]
    assert stages["nvt_again"]["reached"] == "failed"
    assert record["refused_or_failed_calls"] >= 1
    assert [(d["kind"], d["stage"]) for d in record["deviations"]] == [
        ("failed_job", "nvt_again"), ("refused", "nvt_again")]
    assert record["deviations"][1]["finding"] == "MANDATE_DECISION"  # a preview only looks


# --- unattended continuation under the mandate -----------------------------------------


# (failures before a success, the model fixes the mandate allows) -> the reruns made, the fix
# wakes, whether a question is parked. A failure is rerun once; what still fails wakes the
# model when the mandate allows a fix, and a wake that leaves nothing running and no report is
# a question.
TICKED = [(1, 0, 1, 0, False), (5, 1, 1, 1, True), (5, 0, 1, 0, True)]


