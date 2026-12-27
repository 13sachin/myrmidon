"""The lab read: cards, attention and the study board from each study's own records,
with no model, no scheduler and nothing written."""

import json
import shutil
import sqlite3

import pytest
from tests.conftest import planted_measurement, planted_run, planted_study

from myrmidon.execution.backend import JobState
from myrmidon.orchestration.lab import attention_items, study_board, study_card, study_cards

RMSD = {"property": "rmsd", "target": "solute", "over": "production"}


@pytest.fixture
def project(tmp_path):
    return tmp_path / "project"


def _forbidden(*args, **kwargs):
    pytest.fail("a read must not poll a job, ask a backend, digest or review here")


@pytest.fixture
def no_backend(monkeypatch):
    """A read that polls a job or asks a backend anything fails the test."""
    from myrmidon.execution.simulated import SimulatedBackend

    monkeypatch.setattr("myrmidon.execution.jobs.refresh", _forbidden)
    for method in ("poll", "elapsed_s", "submit"):
        monkeypatch.setattr(SimulatedBackend, method, _forbidden)


@pytest.fixture
def no_backend_or_digest(no_backend, monkeypatch):
    """A lab read that also builds the full digest or a review fails the test."""
    for target in ("myrmidon.orchestration.report.execution_digest",
                   "myrmidon.orchestration.report.review_snapshot"):
        monkeypatch.setattr(target, _forbidden)


def test_study_card_is_cheap_and_ledger_only(tmp_path, project, no_backend_or_digest):
    root = tmp_path / "studies"
    ws = planted_study(root, "motion", origin=project, stages=["equilibrate", "production"],
                       observables={"rmsd": RMSD})
    planted_run(ws, "equilibrate", job=JobState.COMPLETED)
    planted_run(ws, "production", job=JobState.RUNNING, collected=False)

    card = study_card(ws.root, root, active=ws.root)

    assert card.model_dump(include={
        "path", "scratch", "active", "pipeline", "jobs_live", "stages_done", "stages_total",
        "deliverables_measured", "deliverables_owed", "core_h_ceiling", "core_h_booked",
        "report", "figures"}) == {
        "path": "motion", "scratch": False, "active": True, "pipeline": ["open"],
        "jobs_live": 1, "stages_done": 1, "stages_total": 2, "deliverables_measured": 0,
        "deliverables_owed": 1, "core_h_ceiling": 10.0, "core_h_booked": 3.0,
        "report": "absent", "figures": 0}
    assert card.question == "Does motion hold?"
    assert card.execution.collected == ["equilibrate"]
    assert [(j.stage, j.state, j.observed_at) for j in card.execution.jobs] == [
        ("production", "RUNNING", None)]
    assert card.evidence.owed == ["rmsd"]


def _legacy_store(path):
    """A job store written before its ``meta`` and ``attempt_key`` columns existed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, backend TEXT NOT NULL, "
                     "handle TEXT NOT NULL, spec TEXT NOT NULL, state TEXT NOT NULL, "
                     "submitted_at TEXT NOT NULL, finished_at TEXT, exit_code INTEGER, "
                     "label TEXT)")
        conn.execute("INSERT INTO jobs VALUES ('job-old', 'simulated', 'h', ?, 'RUNNING', "
                     "'2020-01-01T00:00:00+00:00', NULL, NULL, 'nvt')",
                     (json.dumps({"argv": ["engine"], "cwd": "/work"}),))
    conn.close()


def _snapshot(root):
    """Every entry under ``root`` with its bytes, and each SQLite store's schema and rows."""
    entries = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        entries[rel] = path.read_bytes() if path.is_file() else None
        if path.suffix == ".sqlite":
            conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
            entries[rel + "#db"] = (conn.execute("SELECT sql FROM sqlite_master").fetchall(),
                                    conn.execute("SELECT * FROM jobs").fetchall())
            conn.close()
    return entries


@pytest.mark.parametrize("store,live", [("missing", 0), ("current", 1), ("legacy", 1)])
def test_default_reads_preserve_missing_current_and_legacy_jobstores(
        tmp_path, project, store, live, no_backend_or_digest):
    root = tmp_path / "studies"
    ws = planted_study(root, "_scratch/motion", origin=project, stages=["production"])
    if store == "current":
        planted_run(ws, "production", job=JobState.RUNNING, collected=False)
    elif store == "legacy":
        _legacy_store(ws.root / ".myrmidon" / "jobs.sqlite")
    else:
        shutil.rmtree(ws.root / ".myrmidon")
    (root / ".active").write_text(json.dumps({"workspace": str(ws.root),
                                              "origin": str(project)}) + "\n")
    before = _snapshot(root)

    cards = study_cards(root, origin=str(project))
    attention_items(root, origin=None)

    assert _snapshot(root) == before
    assert [(c.path, c.scratch, c.jobs_live) for c in cards] == [("_scratch/motion", True, live)]


def _ask(ws):
    from myrmidon.orchestration.continuation import CONTINUE, STOP, Inbox

    return Inbox(ws.root).ask("study", "carry on past the token limit?", [], [CONTINUE, STOP])


def _stopped(ws):
    from myrmidon.orchestration.continuation import Inbox

    Inbox(ws.root).answer(_ask(ws).entry_id, "stop", by="researcher")


def _reported(ws):
    from myrmidon.core.provenance import ProvenanceEvent

    ws.ledger.append(ProvenanceEvent(tool="study_report", kind="call", ok=True))


def _measured(ws):
    planted_measurement(ws, "rmsd", mean=1.2, unit="Å", start_ps=100.0, end_ps=200.0)


def _pin_changed(ws):
    (ws.root / "conf.gro").write_text("edited after the approval\n")


def _unreadable(ws):
    (ws.root / "myrmidon.workspace.json").write_text(json.dumps({"format": 1}))


def _later_protocol(ws):
    (ws.root / "protocol.yaml").write_text("schema: 99\nstages: []\n")


EXTRAS = {"question": _ask, "stop": _stopped, "report": _reported, "measured": _measured,
          "pin_changed": _pin_changed, "unreadable": _unreadable,
          "later_protocol": _later_protocol}
RUNNING, ENDED = JobState.RUNNING, JobState.COMPLETED


# (mandate, runs of production as (job state, collected, collection ok), extras, state)
@pytest.mark.parametrize("mandate,runs,extras,state", [
    ("ready", [], (), "needs_you"),
    ("approved", [(RUNNING, False, True)], ("question",), "needs_you"),
    ("approved", [(RUNNING, False, True)], (), "running"),
    ("approved", [(ENDED, False, True)], (), "running"),
    ("approved", [(RUNNING, False, True)], ("report",), "running"),
    ("approved", [], ("pin_changed",), "blocked"),
    ("approved", [(ENDED, True, False)], ("report",), "blocked"),
    ("approved", [(ENDED, True, True)], ("stop",), "blocked"),
    ("approved", [(ENDED, True, True)], ("measured", "report"), "reported"),
    ("approved", [(ENDED, True, True)], ("measured",), "ready"),
    ("approved", [(ENDED, True, True)], (), "idle"),
    ("approved", [], (), "idle"),
    ("none", [], (), "draft"),
    ("approved", [], ("unreadable",), "unknown"),
    ("approved", [], ("later_protocol",), "unknown"),
])
def test_every_state_and_precedence(tmp_path, project, mandate, runs, extras, state,
                                    no_backend_or_digest):
    root = tmp_path / "studies"
    ws = planted_study(root, "motion", origin=project, stages=["production"],
                       observables={"rmsd": RMSD}, mandate=mandate)
    for job, collected, ok in runs:
        planted_run(ws, "production", job=job, collected=collected, ok=ok)
    for extra in extras:
        EXTRAS[extra](ws)

    card = study_card(ws.root, root)

    assert card.state == state
    assert bool(card.wait) == (state in ("needs_you", "blocked", "unknown"))


def test_attention_lists_only_human_blocking_items(tmp_path, project, no_backend_or_digest):
    from myrmidon.core.validation import Finding

    root = tmp_path / "studies"
    study = {name: planted_study(root, name, origin=origin, stages=["production"],
                                 mandate=mandate)
             for name, origin, mandate in [
                 ("a-approval", project, "ready"), ("_scratch/approval", project, "ready"),
                 ("b-question", project, "approved"), ("c-finding", project, "approved"),
                 ("d-running", project, "approved"), ("e-pinned", project, "approved"),
                 ("f-draft", project, "none"), ("foreign", tmp_path / "elsewhere", "ready")]}
    planted_run(study["b-question"], "production", job=RUNNING, collected=False)
    question = _ask(study["b-question"]).entry_id
    noted = Finding(id="SHORT_RUN", message="short")
    planted_run(study["c-finding"], "production", findings=[noted])
    planted_run(study["d-running"], "production", job=RUNNING, collected=False)
    _pin_changed(study["e-pinned"])

    items = attention_items(root, origin=str(project))
    cards = study_cards(root, origin=str(project))

    assert [(i.study, i.kind, i.source) for i in items] == [
        ("_scratch/approval", "approval", "mandate.yaml"),
        ("a-approval", "approval", "mandate.yaml"),
        ("b-question", "inbox", question)]
    assert all(i.owner == "researcher" and i.hint for i in items)
    assert [(c.path, c.state) for c in cards] == [
        ("_scratch/approval", "needs_you"), ("a-approval", "needs_you"),
        ("b-question", "needs_you"), ("d-running", "running"), ("e-pinned", "blocked"),
        ("c-finding", "ready"), ("f-draft", "draft")]
    assert [i.study for i in attention_items(root, origin=str(project), scratch=False)] == [
        "a-approval", "b-question"]
    assert "foreign" in [i.study for i in attention_items(root, origin=None)]


def test_answer_removes_question_while_sibling_job_continues(tmp_path, project,
                                                             no_backend_or_digest):
    from myrmidon.orchestration.continuation import Inbox

    root = tmp_path / "studies"
    ws = planted_study(root, "motion", origin=project, stages=["equilibrate", "production"])
    planted_run(ws, "equilibrate", job=RUNNING, collected=False)
    question = _ask(ws).entry_id
    before = study_card(ws.root, root)

    Inbox(ws.root).answer(question, "continue", by="researcher")
    after = study_card(ws.root, root)

    assert (before.state, [i.source for i in before.attention]) == ("needs_you", [question])
    assert (after.state, after.attention) == ("running", [])
    assert after.execution.jobs == before.execution.jobs and after.jobs_live == 1


def _board(ws, root):
    from myrmidon.config import MyrmidonConfig
    from myrmidon.core.tool import ToolContext
    from myrmidon.execution.simulated import SimulatedBackend

    ctx = ToolContext(config=MyrmidonConfig(studies_root=root), workspace=ws,
                      backend=SimulatedBackend())
    return study_board(ctx, root), ctx


WINDOW = {"quantity": "temperature", "tail_fraction": 0.25, "from_ps": 150.0, "to_ps": 200.0,
          "mean": 299.5, "standard_error": 0.4, "effective_samples": 12.0, "drift": -0.01,
          "units": {"mean": "K", "standard_error": "K", "drift": "K/ps"}}


def _inspected(ws, stage: str, facts: dict) -> str:
    """An inspection of ``stage``'s collected run on the ledger, its record stating
    ``facts`` and ``WINDOW`` of that run: the inspection's event."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.stage_run import StageRun

    run = StageRun.resolve(ws, stage=stage).run_id
    path = ws.stage(stage) / f"{run}.inspect.json"
    path.write_text(json.dumps({**facts, "run_id": run,
                                "over_requested_window": [{**WINDOW, "run": run}]}))
    return ws.ledger.append(ProvenanceEvent(
        tool="stage_inspect", params={"stage": stage},
        outputs=[ArtifactRef.from_path(path, "inspection", ws.root)]))


def test_study_board_exposes_stages_evidence_and_honesty(tmp_path, project, no_backend):
    from dataclasses import replace

    from myrmidon.core.validation import Theirs
    from myrmidon.orchestration.report import execution_digest

    root = tmp_path / "studies"
    ws = planted_study(root, "motion", origin=project, stages=["equilibrate", "production"],
                       observables={"rmsd": RMSD})
    planted_run(ws, "equilibrate", job=ENDED)
    drift = Theirs(id="DRIFT_UNEXPLAINED", message="energy drifts")
    planted_run(ws, "production", job=ENDED, findings=[drift])
    measured = planted_measurement(ws, "rmsd", mean=1.2, unit="Å", start_ps=100.0,
                                   end_ps=200.0)
    # what the inspection of the run that stands recorded of its end, by the keys the
    # stage's engine names first of such a run; a fact it does not name is no end value
    from myrmidon.engines.registry import adapter

    label, unit = adapter("gromacs").fact_labels["mean_temperature_k"]
    _inspected(ws, "production", {"mean_temperature_k": 299.7, "atoms": 9})

    board, ctx = _board(ws, root)
    digest = execution_digest(replace(ctx, backend=None))

    assert [(s.name, s.reached, s.target, s.checks) for s in board.stages] == [
        ("equilibrate", "collected, unmeasured", "100 steps", []),
        ("production", "collected, unmeasured", "100 steps", ["DRIFT_UNEXPLAINED"])]
    assert [(s.values, s.window, s.values_reason) for s in board.stages] == [
        ([], [], "not_inspected"),
        ([{"label": label, "value": 299.7, "unit": unit}], [WINDOW], "")]
    row = board.deliverables[0]
    recorded = digest["deliverables"]["rmsd"]
    assert (row.measured, row.source, row.quantities, row.window, row.uncertainty) == (
        True, measured, recorded["quantities"], recorded["window"], None)
    assert [f["id"] for f in board.open_findings] == ["DRIFT_UNEXPLAINED"]
    assert board.attention == []
    assert board.review.status == "absent"
    assert (board.spend.used, board.spend.in_flight, board.spend.ceiling) == (
        digest["core_h_used"], digest["core_h_in_flight"], 10.0)
    card = study_card(ws.root, root)
    assert board.model_dump(include=set(type(card).model_fields)) == card.model_dump()


def test_a_study_without_a_protocol_is_situated_by_the_files_it_was_given(tmp_path, project):
    from myrmidon.orchestration.lab import SUPPLIED_FILES, situation

    root = tmp_path / "studies"
    ws = planted_study(root, "new", origin=project, mandate="none")
    given = ws.root / "input"
    (given / "field.ff").mkdir(parents=True)
    for path in (given / "conf.gro", given / "field.ff/atoms.itp", ws.root / "sealed.txt"):
        path.write_text("supplied\n")
    ws.restrict_access(("sealed.txt",), blinded=False)
    _, ctx = _board(ws, root)

    def files():
        block = situation(ctx, "propose").splitlines()
        return next(line for line in block if line.startswith("- files")).split(": ", 1)[1]

    # neither the harness's records nor a sealed file's name
    assert files() == "input/conf.gro, input/field.ff/"
    for n in range(SUPPLIED_FILES):
        (given / f"pose-{n:02}.sdf").write_text("supplied\n")
    assert len(files().split(", ")) == SUPPLIED_FILES and " and 2 more" in files()


def test_the_situation_and_the_ledger_query_read_what_the_board_reads(tmp_path, project,
                                                                      no_backend):
    from myrmidon.core.validation import Theirs
    from myrmidon.orchestration.lab import LedgerQueryRequest, query_ledger, situation

    root = tmp_path / "studies"
    ws = planted_study(root, "motion", origin=project, stages=["equilibrate", "production"],
                       observables={"rmsd": RMSD})
    planted_run(ws, "equilibrate", job=ENDED)
    planted_run(ws, "production", job=ENDED, findings=[
        Theirs(id="DRIFT_UNEXPLAINED", message="energy drifts")])
    planted_measurement(ws, "rmsd", mean=1.2, unit="Å", start_ps=100.0, end_ps=200.0)
    _inspected(ws, "production", {"mean_temperature_k": 299.7})
    _inspected(ws, "equilibrate", {"mean_temperature_k": None})
    board, ctx = _board(ws, root)
    # a value the inspection recorded as null is no end value of the row
    assert (board.stages[0].values, board.stages[0].values_reason) == ([], "")

    def asked(what, **more):
        return query_ledger(ctx, LedgerQueryRequest(what=what, **more)).summary

    block = situation(ctx, "decide")
    assert block.splitlines()[1:6] == [
        "- stages collected: equilibrate, production; pending: none",
        "- deliverables measured: rmsd; outstanding: none",
        "- findings open: DRIFT_UNEXPLAINED on production",
        "- report: absent",
        "- core-hours: 3 used, 3 booked, 0 in flight, ceiling 10"]
    assert block.endswith("This request is for: decide\n\n")
    assert asked("findings").startswith("open DRIFT_UNEXPLAINED on production")
    assert asked("findings", status="resolved", stage="equilibrate") == "no findings recorded"
    assert asked("runs", stage="production").startswith("production: collected, unmeasured")
    assert (asked("review"), asked("decisions")) == (
        "no review of the proposal is recorded", "no decisions recorded")
    # a new session's record keeps, line by line, the latest of what is recorded that fits,
    # and counts the rest with the call that reads them; the decisions, each with its
    # reason, are given more room than the rest. The mandate is stated as its summary: the
    # ceiling with what is used and left, the criteria and the watch terms
    from myrmidon.core.evidence import DecisionRequest
    from myrmidon.core.mandate import read_mandate
    from myrmidon.core.studies import record_decision
    from myrmidon.orchestration.lab import HANDOFF_DECISIONS, HANDOFF_LINE, handoff

    made = [record_decision(ctx, DecisionRequest(
        category="analysis", subject=f"window {n}", choice="the second half " * 8,
        by="model", basis="the first half drifts")).provenance_id for n in range(40)]
    record = handoff(ctx, ["post_analysis: the window is unstated"])
    lines = dict(line[2:].split(": ", 1) for line in record.splitlines()[1:] if line)
    assert all(len(text) <= HANDOFF_LINE for name, text in lines.items()
               if name not in ("decisions", "stages"))
    # each stage's line states its end values as the board's row holds them
    from myrmidon.orchestration.lab import stage_end_text

    assert lines["stages"].split("; equilibrate ")[0] == (
        "production (molecular_dynamics): collected, unmeasured, target 100 steps "
        f"[{stage_end_text(board.stages[1])}]")
    # of a long protocol the line holds the latest stages that ran, each with its end
    # values, and counts the earlier ones and those not run
    from myrmidon.orchestration.lab import StageRow, _stages_line

    held = [{"label": "temperature " * 20, "value": 300.0, "unit": "K"}]
    long = [StageRow(name=f"ran_{n}", kind="molecular_dynamics", reached="collected",
                     target="", values=held) for n in range(26)] + [
        StageRow(name=f"waits_{n}", kind="molecular_dynamics", reached="not run", target="",
                 values_reason="not_run") for n in range(16)]
    shown = _stages_line(long).split("; ")
    assert len("; ".join(shown)) <= HANDOFF_DECISIONS and shown[-1] == "16 not run"
    assert [row.split(" ")[0] for row in shown[:-2]] == [
        f"ran_{n}" for n in range(25, 25 - len(shown[:-2]), -1)]
    assert len(shown) > 4 and shown[-2].startswith(f"{26 - len(shown[:-2])} earlier")
    assert HANDOFF_LINE < len(lines["decisions"]) <= HANDOFF_DECISIONS
    assert made[-1] in lines["decisions"] and made[0] not in lines["decisions"]
    assert lines["decisions"].startswith(f"{len(made) - lines['decisions'].count('ev-')} earlier")
    assert lines["decisions"].endswith(f"(model, {made[-1]}), reason: the first half drifts")
    assert read_mandate(ws).digest[:12] not in lines["mandate"]
    assert lines["mandate"].startswith("revision 1, ")
    assert "ceiling 10 core-h: 3 used, 0 in flight, 7 left; criteria: " in lines["mandate"]
    assert "; watch terms: " in lines["mandate"]
    assert (lines["last review"], lines["jobs not collected"]) == (
        "post_analysis: the window is unstated", "none")
    # a review of the proposal is read from the ledger, a transcript or none: its decision,
    # its findings, and whose acceptance of them for what reason
    from myrmidon.core import mandate as mandates

    mandates.record_review(ws, decision="revise", issues=["one start is too few"], digest="d")
    mandates.accept_review(ws, mandates.proposal_review(ws, read_mandate(ws)),
                           reason="the design of a first study", approver="researcher")
    rows = asked("review").splitlines()
    assert len(rows) == 2 and handoff(ctx).rstrip().splitlines()[-1] == (
        "- last review: " + "; ".join(row.removeprefix("- ") for row in rows))


def test_overnight_handoff_tracks_measurement_and_source(tmp_path, project, no_backend):
    from myrmidon.orchestration.continuation import Inbox
    from myrmidon.orchestration.lab import handoff

    root = tmp_path / "studies"
    stages = [f"stage{n}" for n in range(1, 10)]
    ws = planted_study(root, "shell", origin=project, stages=stages,
                       observables={"coordination": {"property": "rmsd", "target": "solute",
                                                     "over": "stage9"}})
    for stage in stages:
        planted_run(ws, stage, job=ENDED)
    last = list(ws.ledger.events())[-1].event_id
    question = _ask(ws).entry_id

    parked, _ = _board(ws, root)
    Inbox(ws.root).answer(question, "continue", by="researcher")
    unknown, _ = _board(ws, root)
    event = planted_measurement(ws, "coordination", mean=5.9, unit="", start_ps=1000.0,
                                end_ps=5000.0)
    measured, ctx = _board(ws, root)

    assert (parked.stages_done, parked.handoff["execution"].source) == (9, last)
    assert (parked.evidence.owed, parked.handoff["evidence"].source) == (
        ["coordination"], "protocol.yaml")
    assert (parked.state, parked.handoff["decision"].source) == ("needs_you", question)
    assert (unknown.state, unknown.attention, unknown.handoff["decision"].source) == (
        "idle", [], "")
    assert unknown.review.status == "absent"
    row = measured.deliverables[0]
    assert (row.quantities[0]["unit"], row.quantities[0]["statistics"], row.window) == (
        "", {"mean": 5.9}, {"start_ps": 1000.0, "end_ps": 5000.0, "sampled_ps": 4000.0})
    assert (measured.handoff["evidence"].source, measured.evidence.owed) == (event, [])
    assert measured.handoff["execution"].source == event
    fields = dict(line[2:].split(": ", 1) for line in handoff(ctx).splitlines()
                  if line.startswith("- "))
    assert "workflow" not in measured.handoff and "workflow" not in fields


def _report(ws):
    """A report written by the report's own call: its files and the event naming them."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    (ws.root / "report.md").write_text("# report\n")
    (ws.root / "report.json").write_text(json.dumps({"design": None, "claims": []}))
    ws.ledger.append(ProvenanceEvent(tool="study_report", kind="call", ok=True, outputs=[
        ArtifactRef.from_path(ws.root / name, "report", ws.root)
        for name in ("report.md", "report.json")]))


def test_changed_pins_and_stale_review(tmp_path, project, no_backend):
    from myrmidon.core.mandate import why_not_holding

    root = tmp_path / "studies"
    pinned = planted_study(root, "pinned", origin=project, stages=["production"])
    _pin_changed(pinned)
    card = study_card(pinned.root, root)
    assert (card.state, card.attention, card.wait) == ("blocked", [], why_not_holding(pinned))

    ws = planted_study(root, "motion", origin=project, stages=["production"],
                       observables={"rmsd": RMSD})
    planted_run(ws, "production", job=ENDED)
    _measured(ws)
    _report(ws)
    reviewed, _ = _board(ws, root)
    _measured(ws)
    stale, _ = _board(ws, root)
    assert (reviewed.review.status, reviewed.handoff["conclusion"].source) == (
        "current", "report.md")
    assert stale.review.status == "stale"
    assert stale.review.evidence_digest != reviewed.review.evidence_digest
    assert stale.handoff["conclusion"].source == "report.md" and stale.state == "reported"


def test_the_board_states_the_sandbox_its_sessions_ran_under(tmp_path, project, no_backend):
    """The board states the mode a session of this configuration is confined in, and every
    mode the sessions that reached the study ran under, an unconfined one included."""
    from myrmidon.core.provenance import session_start

    root = tmp_path / "studies"
    ws = planted_study(root, "confined", origin=project, stages=["production"])
    for mode in ("enforce", "off", "enforce"):
        ws.ledger.append(session_start("s", mode, "pi"))
    board, ctx = _board(ws, root)
    assert (board.sandbox, board.session_sandboxes) == (ctx.config.sandbox.mode,
                                                         ["enforce", "off"])


@pytest.mark.parametrize("source", ["sealed", "other", "other_sealed", "unreadable", "incomplete"])
def test_protected_stop(ws_ctx, source):
    from myrmidon.core.tool import REGISTRY
    from myrmidon.core.workspace import Workspace
    from myrmidon.orchestration.roles import Journal
    from myrmidon.orchestration.study import render_status

    ws = ws_ctx.workspace
    path = ws.state_dir / "transcripts" / "lead.jsonl"
    owner = ws
    if source.startswith("other"):
        owner = Workspace.create(ws.root.parent / "other", "other", origin=ws.origin)
        path.parent.mkdir(exist_ok=True)
        path.symlink_to(owner.root / path.relative_to(ws.root))
    log = Journal(owner.root / path.relative_to(ws.root))
    log.emit("phase", phase="needs_researcher", blocker="withheld observation")
    if source.endswith("sealed"):
        owner.restrict_access((str(log.path),), blinded=False)
        read = REGISTRY.call("file_read", ws_ctx, {"path": str(path)})
        assert not read.ok
    if source == "unreadable":
        path.write_text("{")
    if source == "incomplete":
        path.write_text(json.dumps({"kind": "review_stop"}))
    board = REGISTRY.call("study_status", ws_ctx, {})
    assert board.ok
    assert "withheld observation" not in board.model_dump_json() + render_status(ws)
    item, = board.console["attention"]
    assert item["owner"] == "researcher" and not item["hint"] and "sealed" in item["subject"]


@pytest.mark.parametrize("refresh", ["close", "write"])
def test_status_preserves_pins(ws_ctx, refresh):
    from myrmidon.core import mandate
    from myrmidon.orchestration.conductor import Conductor, WorkflowResult
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.roles import Journal
    from myrmidon.orchestration.study import write_status

    ws = ws_ctx.workspace
    path = ws.root / "STATUS.md"
    path.write_text("original")
    receipt = write_mandate(ws_ctx, MandateStatement(
        question="Relax", system_files=[path.name], ceiling_core_h=1))
    held = mandate.read_mandate(ws)
    assert receipt.status == "ready" and mandate.compute_digest(ws, held) == held.digest
    if refresh == "close":
        conductor = Conductor(ws_ctx, journal=Journal(ws.state_dir / "lead.jsonl"), bind=None)
        conductor._closed(WorkflowResult(status="needs_researcher"))
    else:
        write_status(ws)
    assert mandate.compute_digest(ws, held) == held.digest
    assert path.read_text() == "original"


@pytest.mark.parametrize("record", ["inbox.jsonl", "mandate.yaml"])
def test_protected_question(ws_ctx, record):
    from myrmidon.orchestration.continuation import CONTINUE, Inbox
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate
    from myrmidon.orchestration.study import render_status

    ws = ws_ctx.workspace
    secret = "Which interval?"
    if record == "inbox.jsonl":
        Inbox(ws.root).ask("analysis", secret, [], [CONTINUE])
    else:
        write_mandate(ws_ctx, MandateStatement(question="Measure", questions=[secret]))
    ws.restrict_access((record,), blinded=False)
    board = study_board(ws_ctx, ws.root.parent)
    assert secret not in board.model_dump_json() + render_status(ws)
    item, = board.attention
    assert item.owner == "researcher" and not item.hint and "sealed" in item.subject


def test_status_preserves_recorded_artifacts(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.study import write_status

    ws = ws_ctx.workspace
    path = ws.root / "STATUS.md"
    path.write_text("original")
    report = ArtifactRef.from_path(path, "report", ws.root)
    ws.ledger.append(ProvenanceEvent(tool="study_report", ok=True, outputs=[report]))
    write_status(ws)
    assert path.read_text() == "original"


def test_closed_workflow_keeps_protected_blocker_private(ws_ctx):
    from myrmidon.orchestration.conductor import Conductor, WorkflowResult
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    log = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    log.emit("phase", phase="needs_researcher", blocker="withheld observation")
    ws.restrict_access((str(log.path),), blinded=False)
    conductor = Conductor(ws_ctx, journal=log, bind=None)
    result = conductor._closed(WorkflowResult(status="needs_researcher",
                                               blocker="withheld observation"))
    assert "withheld observation" not in result.model_dump_json() + (
        ws.root / "STATUS.md").read_text()


def test_sealed_pin_does_not_disclose_a_change(ws_ctx):
    from myrmidon.orchestration.mandate import MandateStatement, write_mandate

    ws = ws_ctx.workspace
    pin = ws.root / "system"
    pin.write_text("original")
    write_mandate(ws_ctx, MandateStatement(question="Relax", system_files=[pin.name],
                                           ceiling_core_h=1))
    ws.restrict_access((pin.name,), blinded=False)
    before = study_card(ws.root, ws.root.parent)
    pin.write_text("changed")
    after = study_card(ws.root, ws.root.parent)
    assert before.attention == after.attention and before.wait == after.wait
    assert before.attention[0].kind == "sealed"


def test_status_preserves_linked_pin(ws_ctx):
    from myrmidon.core import mandate
    from myrmidon.core.simulation import Pin
    from myrmidon.orchestration.study import write_status

    ws = ws_ctx.workspace
    (ws.root / "system").write_text("original")
    (ws.root / "STATUS.md").unlink(missing_ok=True)
    (ws.root / "STATUS.md").symlink_to("system")
    held = mandate.write_mandate(ws, mandate.Mandate(
        question="Relax", system_pins=[Pin(path="STATUS.md", sha256="")],
        status="ready", ceiling_core_h=1))
    write_status(ws)
    assert mandate.compute_digest(ws, held) == held.digest


def test_review_does_not_depend_on_a_sealed_report(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration.report import review_snapshot
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    path = ws.root / "report.md"
    path.write_text("original")
    report = ArtifactRef.from_path(path, "report", ws.root)
    ws.ledger.append(ProvenanceEvent(tool="study_report", ok=True, outputs=[report]))
    log = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    log.emit("review_stop", checkpoint="post_analysis", reason="Review the data",
             digest=review_snapshot(ws_ctx, "post_analysis")["digest"])
    ws.restrict_access((path.name,), blinded=False)
    before = study_card(ws.root, ws.root.parent)
    path.write_text("changed")
    after = study_card(ws.root, ws.root.parent)
    assert before.attention == after.attention and before.attention[0].kind == "sealed"


def test_stop_does_not_derive_a_command_from_a_sealed_store(ws_ctx):
    from myrmidon.orchestration.roles import Journal

    ws = ws_ctx.workspace
    path = ws.state_dir / "jobs.sqlite"
    _legacy_store(path)
    log = Journal(ws.state_dir / "transcripts" / "lead.jsonl")
    log.emit("phase", phase="needs_researcher", blocker="Select an interval")
    ws.restrict_access((str(path),), blinded=False)
    item, = study_card(ws.root, ws.root.parent).attention
    assert item.kind == "sealed" and not item.hint
