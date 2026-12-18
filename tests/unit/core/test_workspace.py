"""Workspace layout, ledger append and read-back."""

from pathlib import Path

import pytest

from myrmidon.core.provenance import ProvenanceEvent, ProvenanceLedger, shquote
from myrmidon.core.workspace import Workspace


def test_ledger_roundtrip(tmp_path):
    ledger = ProvenanceLedger(tmp_path / "ledger.jsonl")
    ev1 = ProvenanceEvent(tool="gmx_pdb2gmx", command=["gmx", "pdb2gmx", "-f", "in.pdb"])
    ev2 = ProvenanceEvent(tool="study_open", command=None)
    ev3 = ProvenanceEvent(tool="stage_run", command=["gmx", "mdrun", "-deffnm", "md run"])
    for ev in (ev1, ev2, ev3):
        ledger.append(ev)

    events = list(ledger.events())
    assert [e.tool for e in events] == ["gmx_pdb2gmx", "study_open", "stage_run"]
    assert ledger.get(ev1.event_id).command == ev1.command
    assert ledger.get(ev2.event_id).command is None
    assert ledger.get(ev3.event_id).command == ["gmx", "mdrun", "-deffnm", "md run"]


def test_shquote():
    assert shquote("simple-arg_1.0") == "simple-arg_1.0"
    assert shquote("has space") == "'has space'"
    assert shquote("it's") == "'it'\\''s'"


# (what a study of the project names, where it resolves: in the study, the project, or the
# study beside it of the same project — never another project's, never a bare name searched
# across studies)
RESOLVES = [
    ("mine.txt", "{study}/mine.txt"),
    ("box/heat.gro", "{project}/box/heat.gro"),
    ("equil/01_npt/confout.gro", "{studies}/equil/01_npt/confout.gro"),
    ("theirs/01_npt/confout.gro", "{study}/theirs/01_npt/confout.gro"),
    ("confout.gro", "{study}/confout.gro"),
    ("equil/../../outside.txt", "{study}/equil/../../outside.txt"),  # never out of a study
    ("prod/mine.txt", "{study}/mine.txt"),  # the study's own name before a path of it
    ("prod/../../outside.txt", "{study}/prod/../../outside.txt"),
    ("prod/a/../../../outside.txt", "{study}/prod/a/../../../outside.txt"),
    ("prod/out/outside.txt", "{study}/prod/out/outside.txt"),  # a link out of the study
]


@pytest.mark.parametrize("named,resolves", RESOLVES)
def test_a_path_resolves_in_the_study_its_project_and_the_projects_studies(tmp_path, named,
                                                                           resolves):

    project, studies = tmp_path / "project", tmp_path / "studies"
    (project / "box").mkdir(parents=True)
    (project / "box" / "heat.gro").write_text("x")
    (tmp_path / "outside.txt").write_text("x")
    ws = Workspace.create(studies / "prod", "prod", origin=project)
    (ws.root / "mine.txt").write_text("x")
    (ws.root / "a").mkdir()
    (ws.root / "out").symlink_to(tmp_path)
    for name, origin in (("equil", project), ("theirs", tmp_path / "other")):
        made = Workspace.create(studies / name, name, origin=origin)
        (made.stage("npt") / "confout.gro").write_text("x")
    fill = {"study": ws.root, "project": project, "studies": studies.resolve()}
    assert ws.resolve(named) == Path(resolves.format(**fill))


# (a path in the study, its kind): what the harness alone writes, what it derives, the rest
KINDS = [("myrmidon.ledger.jsonl", "record"), ("mandate.yaml", "record"),
         ("inbox.jsonl", "record"), ("journal.jsonl", "record"),
         (".myrmidon/jobs.sqlite", "record"), ("STATUS.md", "view"),
         ("observations/observation-1.json", "view"), ("01_run/STATUS.md", "data"),
         ("workspace/notes.txt", "data"), ("../elsewhere.txt", "data")]


@pytest.mark.parametrize("path,kind", KINDS)
def test_a_study_file_is_a_record_a_view_or_data(tmp_path, path, kind):
    from myrmidon.core.workspace import study_file_kind

    assert study_file_kind(tmp_path / "study", Path(path)) == kind


@pytest.mark.parametrize("tool", ["file_check", "file_read"])
def test_a_miss_shows_the_search_in_order_and_only_accessible_matches(ctx, tmp_path, tool):
    from myrmidon.core.tool import REGISTRY

    project = tmp_path / "project"
    ws = ctx.workspace = Workspace.create(tmp_path / "studies" / "box", "box", origin=project)
    stage = ws.stage("run")
    (project / "heat.mdp").touch()
    (tmp_path / "heat.mdp").touch()
    (ws.root / "head.mdp").symlink_to(tmp_path / "heat.mdp")
    (stage / "heats.mdp").touch()
    obs = REGISTRY.call(tool, ctx, {"path": "het.mdp"})
    finding, = obs.findings
    assert finding.id == obs.error.code == "FILE_NOT_FOUND"
    assert finding.details["resolved"] == "het.mdp"
    assert finding.details["searched"] == [".", "project", stage.name]
    assert finding.details["matches"] == ["project/heat.mdp", f"{stage.name}/heats.mdp"]
    event = ws.ledger.get(obs.provenance_id)
    assert event.error == obs.error and event.findings == event.knowledge_refs == []


@pytest.mark.parametrize("reopen", [False, True])
def test_overlapping_proposals(ws_ctx, reopen):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from myrmidon.core.workspace import PROTOCOL_FILE

    ws = ws_ctx.workspace
    other = Workspace.open(ws.root) if reopen else ws
    protocol = ws.root / PROTOCOL_FILE
    protocol.write_text("original")
    started, finished = Event(), Event()

    def commit():
        started.set()
        with other.proposal() as changes:
            seen = protocol.read_text()
            other.proposal_file(protocol).write_text(seen + " committed")
            changes.pop_all()
        finished.set()

    with ThreadPoolExecutor(1) as pool:
        with ws.proposal():
            ws.proposal_file(protocol).write_text("uncommitted")
            second = pool.submit(commit)
            assert started.wait(5)
            finished.wait(0.1)
        second.result(timeout=5)
    assert protocol.read_text() == "original committed"
