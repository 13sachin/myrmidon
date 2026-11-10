"""Jobs under the researcher's approval: what the gate lets book, a run held to the approved
system and values, and what runs unattended under the mandate."""

import pytest
from tests.unit.findings_catalog import blocking, unapproved

from myrmidon.core.tool import REGISTRY

# --- the mandate ------------------------------------------------------------------------


def _mandate(ws_ctx, **params):
    """A mandate over one system file, written through the tool."""
    stage = ws_ctx.workspace.stage("input")
    (stage / "conf.gro").write_text("acetone in water\n")
    call = {"question": "Equilibrate the box", "ceiling_core_h": 10.0,
            "system_files": [{"path": f"{stage.name}/conf.gro", "kind": "structure"}],
            **params}
    return REGISTRY.call("mandate_write", ws_ctx, call), stage / "conf.gro"


def _sign(ws_ctx) -> str:
    """The researcher's yes to the mandate on disk, as `myrmidon approve` records it."""
    from myrmidon.core import mandate as mandates

    ws = ws_ctx.workspace
    return mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                                    via="terminal")


# (a mandate approved, its ceiling, a person makes the call) -> the finding that decides,
# whether the job is submitted. Outside an approved mandate only a person's own call books;
# under one, the job fits what the ceiling has left or waits on the researcher.
SUBMISSIONS = [
    (False, 10.0, False, "MANDATE_ABSENT", False),
    (False, 10.0, True, "MANDATE_ABSENT", True),
    (True, 10.0, False, "MANDATE_WITHIN", True),
    (True, 0.3, False, "MANDATE_CEILING", False),
]


@pytest.mark.parametrize("approved,ceiling,person,finding,submitted", SUBMISSIONS)
def test_a_job_books_under_an_approved_mandate_within_its_ceiling(
        ws_ctx, approved, ceiling, person, finding, submitted):
    ws = ws_ctx.workspace
    written, _ = _mandate(ws_ctx, ceiling_core_h=ceiling)
    if approved:
        _sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "ok.py").write_text("open('ok.txt', 'w').write('1')\n")
    ws_ctx.person = "researcher" if person else None
    obs = REGISTRY.call("script_run", ws_ctx, {"script": "analysis/ok.py", "kind": "glue",
                                               "outputs": ["ok.txt"], "walltime_min": 30})
    assert obs.ok is submitted, obs.summary
    event = ws.ledger.get(obs.provenance_id)
    found = {w.id for w in [*obs.findings, *unapproved(obs)]}
    assert finding in found | set(event.warnings_acknowledged)  # a person's call accepts it
    if submitted and approved:
        from myrmidon.execution.jobs import open_jobstore

        assert event.mandate == written.digest
        assert open_jobstore(ws).get(obs.job_id).meta["mandate"] == written.digest


def test_a_job_runs_only_on_the_approved_system_with_the_researchers_values(ws_ctx, solvated,
                                                                           monkeypatch):
    """The honest path submits; a run input built from another structure, or rendered with
    another value of a key the researcher decided, is refused by name, before anything is
    booked; preview says the same and books nothing; a collected run descends from the
    system through the ledger."""
    import json

    from myrmidon.core import mandate as mandates
    from myrmidon.core.lineage import lineage
    from myrmidon.execution.jobs import existing_jobstore

    ws = ws_ctx.workspace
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
    _sign(ws_ctx)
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
    monkeypatch.setenv("MOCK_GMX_FAIL", "lincs")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **system}).ok
    crashed = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"})
    assert crashed.ok, crashed.summary
    REGISTRY.call("job_status", ws_ctx, {"job_id": crashed.job_id, "wait_seconds": 30})
    monkeypatch.delenv("MOCK_GMX_FAIL")

    other = ws.stage("other") / "conf.gro"
    other.write_text((ws.root / solvated["structure"]).read_text().replace(
        "Acetone", "Another", 1) + "\n")
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again",
                                                   "structure": ws.relpath(other)}).ok
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again", "preview": True})
    assert not refused.ok and [w.id for w in blocking(refused)] == ["MANDATE_SYSTEM"]
    assert ws.relpath(other) in blocking(refused)[0].message

    hotter = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **system,
                                                     "overrides": {"ref_t": 310}})
    assert hotter.ok, hotter.summary
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"})
    assert not refused.ok and [w.id for w in blocking(refused)] == ["MANDATE_DECISION"]
    assert "310" in blocking(refused)[0].message and "300 K" in blocking(refused)[0].message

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


def test_a_staged_run_input_is_rendered_from_its_stages_template(ws_ctx):
    """A coupled run input is compiled from its stage's template onto what the QM selection
    wrote: the decision for that stage reads it, and no other stage's."""
    from tests.conftest import REGION, coupled_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import lineage

    coupled_study(ws_ctx, [{"name": "reference", "kind": "single_point", "regime": "qmmm",
                            "qm_region": REGION}])
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "reference"})
    assert prepared.ok, prepared.summary
    ws = ws_ctx.workspace
    run_input = ArtifactRef.from_path(ws.resolve(prepared.files["cpmd_input"]), "cpmd_input",
                                      root=ws.root)
    assert lineage(ws).rendered_from(run_input.path, run_input.sha256).startswith(
        "cpmd.single_point@v")


# --- unattended continuation under the mandate -----------------------------------------


def _ticks_until(ws_ctx, wake, limit=60):
    """Tick until the study is done, parked or blocked; the last report."""
    import time

    from myrmidon.orchestration.continuation import tick

    for _ in range(limit):
        report = tick(ws_ctx, wake=wake)
        if report.done or report.parked or report.blocked:
            return report
        time.sleep(0.2)
    raise AssertionError(f"no tick settled: {report.render()}")


def _recorded(ws):
    import json

    state = json.loads((ws.state_dir / "recovery.json").read_text())
    index = ws.state_dir / "wakes" / "index.jsonl"
    wakes = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() \
        else []
    return state, [w for w in wakes if w["event"] == "ended"]


# (failures before a success — None submits nothing —, the mandate's reruns and model fixes,
# who collects the job first, whether it is cancelled) -> the reruns made, the fix wakes,
# whether a question is parked. A failure is handled once whoever collected it; a cancelled
# job is left as it is; a wake that leaves nothing running and no report is a question.
CONTINUATIONS = [
    (None, 1, 0, "tick", False, 0, 0, False),
    (1, 1, 0, "tick", False, 1, 0, False),
    (5, 1, 1, "tick", False, 1, 1, True),
    (5, 1, 0, "tick", False, 1, 0, True),
    (5, 1, 1, "agent", False, 0, 1, True),
    (5, 1, 0, "tick", True, 0, 0, False),
]


@pytest.mark.parametrize("fails,reruns,fixes,collector,cancel,made,fix_wakes,parked",
                         CONTINUATIONS)
def test_a_tick_collects_reruns_and_wakes_the_agent_under_the_mandate(
        ws_ctx, fails, reruns, fixes, collector, cancel, made, fix_wakes, parked):
    import json

    from myrmidon.orchestration.continuation import WakeResult, tick
    from myrmidon.orchestration.spool import Inbox

    ws = ws_ctx.workspace
    _mandate(ws_ctx, reruns=reruns, model_fixes=fixes, deliverables=[{"name": "the count"}])
    _sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "flaky.py").write_text(
        "import pathlib, sys, time\np = pathlib.Path('tries.txt')\n"
        "n = len(p.read_text().splitlines()) if p.exists() else 0\n"
        "p.write_text('x\\n' * (n + 1))\ntime.sleep(0.5)\n"
        f"sys.exit(1 if n < {fails or 0} else 0)\n")
    if fails is not None:
        ws_ctx.person = "researcher"
        first = REGISTRY.call("script_run", ws_ctx, {
            "script": "analysis/flaky.py", "kind": "glue", "outputs": ["tries.txt"],
            "walltime_min": 30})
        assert first.ok and first.job_id, first.summary
        if cancel:
            assert REGISTRY.call("job_cancel", ws_ctx, {"job_id": first.job_id}).ok
        if collector == "agent":
            REGISTRY.call("job_status", ws_ctx, {"job_id": first.job_id, "wait_seconds": 30})
        ws_ctx.person = None

    def wake(prompt, directory, turns):
        started = json.loads((directory / "index.jsonl").read_text().splitlines()[-1])
        if not started["fix"]:  # a fix wake that fixes nothing leaves the study idle
            REGISTRY.call("study_report", ws_ctx, {})
        transcript = directory / f"{started['prompt_sha256'][:8]}.jsonl"
        transcript.write_text(prompt)
        return WakeResult(transcript, "completed")

    report = _ticks_until(ws_ctx, wake)
    state, wakes = _recorded(ws)
    assert sum(state["reruns"].values()) == made and len(state["chain"]) == made
    assert sum(w["fix"] for w in wakes) == fix_wakes == state["fixes"]
    assert all(len(w["sha256"]) == 64 and w["transcript"] for w in wakes)
    assert bool(report.parked) is parked and report.done is not parked
    failed = [e.event_id for e in ws.ledger.events()
              if e.tool == "job_status" and e.kind == "call" and not e.ok]
    assert sorted(state["handled"]) == sorted(failed)
    if not parked:
        return
    # the researcher answers: `continue` adds a wake, `stop` ends the mandate's run, and a
    # revised mandate, once approved, starts afresh
    inbox = Inbox(ws.root)
    question = inbox.open_questions()[-1]
    inbox.answer(question.entry_id, "continue", by="researcher")
    before = len(wakes)
    report = _ticks_until(ws_ctx, wake)
    state, wakes = _recorded(ws)
    assert state["granted"] == 1 and len(wakes) == before + 1
    if not report.parked:  # the wake it added finished the study
        return
    inbox.answer(inbox.open_questions()[-1].entry_id, "stop", by="researcher")
    assert "stopped" in tick(ws_ctx, wake=wake).blocked
    _mandate(ws_ctx, reruns=reruns, model_fixes=fixes, ceiling_core_h=20.0, revise=True,
             reason="a larger ceiling", deliverables=[{"name": "the count"}])
    _sign(ws_ctx)
    revised = tick(ws_ctx, wake=wake)
    assert not revised.blocked and not revised.reran  # the old failures stay handled
    assert _recorded(ws)[0]["stopped"] is False


def test_without_a_wake_model_the_researcher_is_told_once(ws_ctx):
    """A failure waiting on the agent, with no model to wake, is one notice, not one a
    tick."""
    from myrmidon.orchestration.continuation import tick
    from myrmidon.orchestration.spool import Inbox

    ws = ws_ctx.workspace
    _mandate(ws_ctx, reruns=0, model_fixes=2)
    _sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "fail.py").write_text("import sys\nsys.exit(1)\n")
    ws_ctx.person = "researcher"
    job = REGISTRY.call("script_run", ws_ctx, {"script": "analysis/fail.py", "kind": "glue",
                                               "outputs": ["none.txt"],
                                               "walltime_min": 30}).job_id
    REGISTRY.call("job_status", ws_ctx, {"job_id": job, "wait_seconds": 30})
    ws_ctx.person = None
    for _ in range(4):
        tick(ws_ctx)
    assert len(Inbox(ws.root).notices()) == 1
