"""The lab read: cards, attention and the study board from each study's own records,
with no model, no scheduler and nothing written."""

import json
import shutil
import sqlite3

import pytest
from tests.conftest import planted_run, planted_study

from myrmidon.execution.backend import JobState
from myrmidon.orchestration.lab import study_card, study_cards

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

    assert _snapshot(root) == before
    assert [(c.path, c.scratch, c.jobs_live) for c in cards] == [("_scratch/motion", True, live)]
