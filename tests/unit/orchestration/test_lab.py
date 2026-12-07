"""The lab read: cards, attention and the study board from each study's own records,
with no model, no scheduler and nothing written."""

import json
import shutil
import sqlite3

import pytest
from tests.conftest import planted_measurement, planted_run, planted_study

from myrmidon.execution.backend import JobState
from myrmidon.orchestration.lab import attention_items, study_card, study_cards

RMSD = {"property": "rmsd", "target": "solute", "over": "production"}


@pytest.fixture
def project(tmp_path):
    return tmp_path / "project"


@pytest.fixture
def no_backend_or_digest(monkeypatch):
    """A lab read that polls a job, asks a backend, or builds the full digest or a review
    fails the test."""
    from myrmidon.execution.simulated import SimulatedBackend

    def forbidden(*args, **kwargs):
        pytest.fail("a lab read must not poll, digest or review")

    for target in ("myrmidon.execution.jobs.refresh",
                   "myrmidon.orchestration.report.execution_digest",
                   "myrmidon.orchestration.report.review_snapshot"):
        monkeypatch.setattr(target, forbidden)
    for method in ("poll", "elapsed_s", "submit"):
        monkeypatch.setattr(SimulatedBackend, method, forbidden)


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


EXTRAS = {"question": _ask, "stop": _stopped, "report": _reported, "measured": _measured,
          "pin_changed": _pin_changed, "unreadable": _unreadable}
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
    holds = Finding(id="DRIFT_UNEXPLAINED", message="energy drifts", holds_claims=True)
    warns = Finding(id="SHORT_RUN", message="short")
    finding = planted_run(study["c-finding"], "production", findings=[holds, warns])
    planted_run(study["d-running"], "production", job=RUNNING, collected=False)
    _pin_changed(study["e-pinned"])

    items = attention_items(root, origin=str(project))
    cards = study_cards(root, origin=str(project))

    collection = list(study["c-finding"].ledger.events())[-1].event_id
    assert [(i.study, i.kind, i.source) for i in items] == [
        ("_scratch/approval", "approval", "mandate.yaml"),
        ("a-approval", "approval", "mandate.yaml"),
        ("b-question", "inbox", question),
        ("c-finding", "finding", collection)]
    assert finding != collection and all(i.owner == "researcher" and i.hint for i in items)
    assert [(c.path, c.state) for c in cards] == [
        ("_scratch/approval", "needs_you"), ("a-approval", "needs_you"),
        ("b-question", "needs_you"), ("c-finding", "needs_you"), ("d-running", "running"),
        ("e-pinned", "blocked"), ("f-draft", "draft")]
    assert [i.study for i in attention_items(root, origin=str(project), scratch=False)] == [
        "a-approval", "b-question", "c-finding"]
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
