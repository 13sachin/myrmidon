"""Jobs under the researcher's approval: what the gate lets book, a run held to the approved
system and values, and what runs unattended under the mandate."""

from pathlib import Path

import pytest
from tests.conftest import GROMACS_FIXTURES, compiles, failing_first, script_writer
from tests.unit.findings_catalog import blocking, unapproved

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import Completed, Failed, SimulatedBackend

#: a real mdrun log of a run that blew up at its first step
CRASHED = Path(__file__).parents[1] / "fixtures" / "gromacs" / "mdrun_settle_crash.log"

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


def _script_call(ws_ctx, person: bool):
    """A script job submitted, by the researcher's own call or unattended."""
    ws = ws_ctx.workspace
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "ok.py").write_text("open('ok.txt', 'w').write('1')\n")
    ws_ctx.person = "researcher" if person else None
    return REGISTRY.call("script_run", ws_ctx, {"script": "analysis/ok.py", "kind": "glue",
                                                "outputs": ["ok.txt"], "walltime_min": 30})


def _deciding(ws_ctx, obs) -> set[str]:
    """What the gate said of a call, and what a person's call accepted."""
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    return {w.id for w in [*obs.findings, *unapproved(obs)]} | set(event.warnings_acknowledged)


# (a person makes the call) -> whether the job is submitted. Outside an approved mandate only
# a person's own call books.
@pytest.mark.parametrize("person,submitted", [(False, False), (True, True)])
def test_outside_an_approved_mandate_only_a_persons_call_books(ws_ctx, person, submitted):
    _mandate(ws_ctx, ceiling_core_h=10.0)
    obs = _script_call(ws_ctx, person)
    assert (obs.ok, "MANDATE_ABSENT" in _deciding(ws_ctx, obs)) == (submitted, True)


# (the mandate's ceiling) -> the finding that decides, whether the job is submitted. Under an
# approved mandate a job fits what the ceiling has left or waits on the researcher.
@pytest.mark.parametrize("ceiling,finding,submitted", [(10.0, "MANDATE_WITHIN", True),
                                                       (0.3, "MANDATE_CEILING", False)])
def test_a_job_books_under_an_approved_mandate_within_its_ceiling(ws_ctx, ceiling, finding,
                                                                  submitted):
    _mandate(ws_ctx, ceiling_core_h=ceiling)
    _sign(ws_ctx)
    obs = _script_call(ws_ctx, person=False)
    assert (obs.ok, finding in _deciding(ws_ctx, obs)) == (submitted, True)


def test_a_job_booked_under_a_mandate_records_its_digest(ws_ctx):
    from myrmidon.execution.jobs import open_jobstore

    written, _ = _mandate(ws_ctx, ceiling_core_h=10.0)
    _sign(ws_ctx)
    obs = _script_call(ws_ctx, person=False)
    ws = ws_ctx.workspace
    assert (ws.ledger.get(obs.provenance_id).mandate,
            open_jobstore(ws).get(obs.job_id).meta["mandate"]) == (written.digest,
                                                                   written.digest)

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
    assert ws.relpath(other) in blocking(refused)[0].message

    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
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


def _unattended(ws_ctx, fails, reruns=1, fixes=0):
    """An approved mandate that reruns a failed job ``reruns`` times and wakes the model to fix
    one ``fixes`` times, and a script job of the researcher's that fails ``fails`` times
    before it completes: its submission."""
    ws = ws_ctx.workspace
    _mandate(ws_ctx, reruns=reruns, model_fixes=fixes, deliverables=[{"name": "the count"}])
    _sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "flaky.py").write_text("open('tries.txt', 'a').write('x')\n")
    ws_ctx.backend = SimulatedBackend(failing_first(fails), [script_writer(["tries.txt"])])
    ws_ctx.person = "researcher"
    first = REGISTRY.call("script_run", ws_ctx, {
        "script": "analysis/flaky.py", "kind": "glue", "outputs": ["tries.txt"],
        "walltime_min": 30})
    assert first.ok and first.job_id, first.summary
    ws_ctx.person = None
    return first


def _woken(ws_ctx):
    """A wake that does what a model would: a fix wake fixes nothing, any other reports."""
    import json

    from myrmidon.orchestration.continuation import WakeResult

    def wake(prompt, directory, turns):
        started = json.loads((directory / "index.jsonl").read_text().splitlines()[-1])
        if not started["fix"]:  # a fix wake that fixes nothing leaves the study idle
            REGISTRY.call("study_report", ws_ctx, {})
        transcript = directory / f"{started['prompt_sha256'][:8]}.jsonl"
        transcript.write_text(prompt)
        return WakeResult(transcript, "completed")
    return wake


def _settled(ws_ctx):
    """(the reruns made, the fix wakes, whether a question is parked) once ticks settle."""
    report = _ticks_until(ws_ctx, _woken(ws_ctx))
    state, wakes = _recorded(ws_ctx.workspace)
    return sum(state["reruns"].values()), sum(w["fix"] for w in wakes), bool(report.parked)


def test_a_mandate_with_nothing_submitted_is_done_without_a_rerun(ws_ctx):
    _mandate(ws_ctx, reruns=1, model_fixes=0, deliverables=[{"name": "the count"}])
    _sign(ws_ctx)
    assert _settled(ws_ctx) == (0, 0, False)


# (failures before a success, the model fixes the mandate allows) -> the reruns made, the fix
# wakes, whether a question is parked. A failure is rerun once; what still fails wakes the
# model when the mandate allows a fix, and a wake that leaves nothing running and no report is
# a question.
TICKED = [(1, 0, 1, 0, False), (5, 1, 1, 1, True), (5, 0, 1, 0, True)]


@pytest.mark.parametrize("fails,fixes,made,fix_wakes,parked", TICKED)
def test_a_tick_collects_reruns_and_wakes_the_agent_under_the_mandate(
        ws_ctx, fails, fixes, made, fix_wakes, parked):
    _unattended(ws_ctx, fails, fixes=fixes)
    assert _settled(ws_ctx) == (made, fix_wakes, parked)


def test_a_failure_the_agent_collected_is_handled_once(ws_ctx):
    """Collected by the agent, the failure is not rerun by a tick; the fix wake still comes."""
    first = _unattended(ws_ctx, 5, fixes=1)
    REGISTRY.call("job_status", ws_ctx, {"job_id": first.job_id, "wait_seconds": 30})
    assert _settled(ws_ctx) == (0, 1, True)


def test_every_failed_collection_is_recorded_as_handled(ws_ctx):
    _unattended(ws_ctx, 5, fixes=1)
    _settled(ws_ctx)
    failed = [e.event_id for e in ws_ctx.workspace.ledger.events()
              if e.tool == "job_status" and e.kind == "call" and not e.ok]
    assert sorted(_recorded(ws_ctx.workspace)[0]["handled"]) == sorted(failed)


def test_every_wake_keeps_its_transcript_and_hash(ws_ctx):
    _unattended(ws_ctx, 5, fixes=1)
    _settled(ws_ctx)
    wakes = _recorded(ws_ctx.workspace)[1]
    assert [bool(len(w["sha256"]) == 64 and w["transcript"]) for w in wakes] == [True] * len(
        wakes)


def test_a_cancelled_job_is_left_as_it_is(ws_ctx):
    first = _unattended(ws_ctx, 5)
    ws_ctx.person = "researcher"
    assert REGISTRY.call("job_cancel", ws_ctx, {"job_id": first.job_id}).ok
    ws_ctx.person = None
    assert _settled(ws_ctx) == (0, 0, False)


@pytest.fixture
def parked(ws_ctx):
    """A study whose failure outlasted its rerun and its fix: a question waits."""
    _unattended(ws_ctx, 5, fixes=1)
    assert _settled(ws_ctx)[2]
    return ws_ctx


def test_continue_grants_one_more_wake(parked):
    from myrmidon.orchestration.spool import Inbox

    inbox = Inbox(parked.workspace.root)
    before = len(_recorded(parked.workspace)[1])
    inbox.answer(inbox.open_questions()[-1].entry_id, "continue", by="researcher")
    _ticks_until(parked, _woken(parked))
    state, wakes = _recorded(parked.workspace)
    assert (state["granted"], len(wakes)) == (1, before + 1)


def test_stop_ends_the_mandates_unattended_run(parked):
    from myrmidon.orchestration.continuation import tick
    from myrmidon.orchestration.spool import Inbox

    inbox = Inbox(parked.workspace.root)
    inbox.answer(inbox.open_questions()[-1].entry_id, "stop", by="researcher")
    assert "stopped" in tick(parked, wake=_woken(parked)).blocked


def test_a_revised_mandate_once_approved_starts_afresh(parked):
    """The old failures stay handled: the revision reruns nothing of them."""
    from myrmidon.orchestration.continuation import tick
    from myrmidon.orchestration.spool import Inbox

    inbox = Inbox(parked.workspace.root)
    inbox.answer(inbox.open_questions()[-1].entry_id, "stop", by="researcher")
    tick(parked, wake=_woken(parked))
    _mandate(parked, reruns=1, model_fixes=1, ceiling_core_h=20.0, revise=True,
             reason="a larger ceiling", deliverables=[{"name": "the count"}])
    _sign(parked)
    revised = tick(parked, wake=_woken(parked))
    assert (revised.blocked, revised.reran, _recorded(parked.workspace)[0]["stopped"]) == (
        "", [], False)

def test_without_a_wake_model_the_researcher_is_told_once(ws_ctx):
    """A failure waiting on the agent, with no model to wake, is one notice, not one a
    tick."""
    from myrmidon.orchestration.continuation import tick
    from myrmidon.orchestration.spool import Inbox

    ws = ws_ctx.workspace
    _mandate(ws_ctx, reruns=0, model_fixes=2)
    _sign(ws_ctx)
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "fail.py").write_text("raise RuntimeError('stops')\n")
    ws_ctx.backend = SimulatedBackend(failing_first(99), [script_writer(["none.txt"])])
    ws_ctx.person = "researcher"
    job = REGISTRY.call("script_run", ws_ctx, {"script": "analysis/fail.py", "kind": "glue",
                                               "outputs": ["none.txt"],
                                               "walltime_min": 30}).job_id
    REGISTRY.call("job_status", ws_ctx, {"job_id": job, "wait_seconds": 30})
    ws_ctx.person = None
    for _ in range(4):
        tick(ws_ctx)
    assert len(Inbox(ws.root).notices()) == 1
