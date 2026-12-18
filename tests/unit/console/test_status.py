"""One study's recorded work, waits and balances."""

import pytest
from tests.conftest import planted_run, planted_study

from myrmidon.console import THINGS
from myrmidon.execution.backend import JobState
from myrmidon.orchestration.continuation import CONTINUE, STOP, Inbox
from myrmidon.orchestration.lab import study_board
from myrmidon.server.relay import Ceiling, Relay


def test_status_follows_the_study_without_polling_or_reviewing(ctx, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A brief look must not poll or build a report")

    root = ctx.config.studies_root
    ws = ctx.workspace = planted_study(root, "motion", origin=tmp_path,
                                       stages=["heat", "sample", "extend"])
    planted_run(ws, "heat", job=JobState.COMPLETED)
    planted_run(ws, "sample", job=JobState.RUNNING, collected=False)
    relay = Relay({}, {}, "", "", Ceiling(120, 80), usage=tmp_path / "usage")
    relay.ceiling.settle(0, 40, 17)
    thing = THINGS["status"](ctx, relay=relay)
    for method in ("poll", "elapsed_s", "submit"):
        monkeypatch.setattr(ctx.backend, method, unexpected)
    with monkeypatch.context() as brief:
        brief.setattr("myrmidon.orchestration.report.execution_digest", unexpected)
        answer = thing.ask("show")
    assert answer.state["lifecycle"] == "running"
    assert answer.cost.core_h_spent == answer.cost.tokens_spent == 0
    assert answer.cost.core_h_left == "unknown"
    assert answer.cost.tokens_left == {"billed": 80, "uncached": 63}
    values = answer.out.values
    assert "stages" not in values
    assert values["jobs_live"] == 1
    assert values["last"]["stage"] == "heat"
    assert values["outstanding"] == ["sample", "extend"]
    assert values["waits_for"] == {"extend": "sample"}

    question = Inbox(ws.root).ask("study", "continue?", [], [CONTINUE, STOP])
    refused = thing.ask("do")
    assert refused.state["lifecycle"] == "needs_you"
    full = thing.ask("show", depth="full")
    board = study_board(ctx, root)
    assert full.state["lifecycle"] == board.state == "needs_you"
    assert full.state["wait"] == question.entry_id
    assert full.out.values["attention"][0]["source"] == question.entry_id
    assert full.out.values["jobs"] == [j.model_dump() for j in board.execution.jobs]
    assert full.out.values["last"] == board.execution.last.model_dump()
    assert [s["reached"] for s in full.out.values["stages"]] == [s.reached for s in board.stages]
    assert full.out.values["review"] == board.review.status
    assert full.out.values["synthetic"] == board.synthetic
    assert full.out.values["spend"] == board.spend.model_dump()


@pytest.mark.parametrize("depth", ["brief", "full"])
def test_status_withholds_other_studies_and_private_text(ctx, tmp_path, depth):
    root = ctx.config.studies_root
    other = planted_study(root, "sibling", origin=tmp_path, stages=["elsewhere"])
    ws = ctx.workspace = planted_study(root, "motion", origin=tmp_path, mandate="ready")
    question = Inbox(ws.root).ask("study", f"key=withheld {other.root}/notes", [], [STOP])
    answer = THINGS["status"](ctx).ask("show", depth=depth)
    assert answer.state["study"] == "."
    assert [(a["kind"], a["owner"], a["source"]) for a in answer.out.values["attention"]] == [
        ("approval", "researcher", "mandate.yaml"), ("inbox", "researcher", question.entry_id)]
    for private in (str(tmp_path), "sibling", "withheld"):
        assert private not in repr(answer)


def test_status_needs_the_sessions_study(ctx):
    answer = THINGS["status"](ctx).ask("show")
    finding, = answer.out.findings
    assert finding.id == "NO_STUDY" and finding.means and finding.suggestion
    assert answer.state["study"] is None and answer.next["describe"] is None


@pytest.mark.parametrize("relative", [True, False])
def test_status_does_not_repeat_an_outside_pin_or_rejected_path(ctx, tmp_path, relative):
    from myrmidon.core.mandate import read_mandate, write_mandate
    from myrmidon.core.simulation import Pin

    root = ctx.config.studies_root
    other = planted_study(root, "sibling", origin=tmp_path)
    ws = ctx.workspace = planted_study(root, "motion", origin=tmp_path)
    path = other.root / "private.input"
    path.write_text("input")
    name = str(path.relative_to(root)) if relative else str(path)
    mandate = read_mandate(ws)
    mandate.system_pins = [Pin(path=name, sha256="")]
    write_mandate(ws, mandate)
    path.unlink()
    thing = THINGS["status"](ctx)
    blocked = thing.ask("show")
    assert blocked.state["lifecycle"] == "blocked" and blocked.state["wait"]
    refused = thing.ask("show", path=name, api_key="withheld")
    assert {f.id for f in refused.out.findings} == {"INVALID_ARGUMENT"}
    for answer in (blocked, refused):
        assert "private.input" not in repr(answer)
        assert "withheld" not in repr(answer)


def test_full_status_keeps_individual_stage_records(ctx, tmp_path):
    names = [f"sample{i}" for i in range(12)]
    ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path, stages=names)
    answer = THINGS["status"](ctx).ask("show", depth="full")
    assert [row["name"] for row in answer.out.values["stages"]] == names


def test_unreadable_jobs_leave_the_compute_balance_unknown(ctx, tmp_path):
    from myrmidon.execution.jobstore import JOBSTORE_FILENAME

    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path)
    (ws.state_dir / JOBSTORE_FILENAME).write_bytes(b"unreadable")
    relay = Relay({}, {}, "", "", Ceiling(120, 80), usage=tmp_path / "usage")
    answer = THINGS["status"](ctx, relay=relay).ask("show")
    assert answer.state["lifecycle"] == "unknown"
    assert answer.out.findings[0].suggestion
    assert answer.out.values["jobs_live"] is None
    assert answer.cost.core_h_left == "unknown"
    assert answer.cost.tokens_left == {"billed": 120, "uncached": 80}


def test_first_run(ctx, tmp_path):
    from myrmidon.core.simulation import read_protocol, write_protocol

    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path,
                                       stages=["sample", "extend"])
    spec = read_protocol(ws)
    spec.stages[0].starts_from = "sample"
    write_protocol(ws, spec)
    answer = THINGS["status"](ctx).ask("show")
    assert answer.out.values["waits_for"] == {"extend": "sample"}


@pytest.mark.parametrize("depth", ["brief", "full"])
def test_long_protocol(ctx, tmp_path, depth):
    names = [f"stage{i:02}_production" for i in range(50)]
    ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path, stages=names)
    values = THINGS["status"](ctx).ask("show", depth=depth).out.values
    waits = dict(zip(names[1:], names[:-1], strict=True))
    for key, expected in (("outstanding", names), ("waits_for", list(waits))):
        shown = values[key]
        assert 0 < len(shown) < len(expected)
        assert list(shown) == expected[:len(shown)]
        assert values["more"][key] == len(expected) - len(shown)
    assert all(waits[k] == v for k, v in values["waits_for"].items())


def test_sealed_answers(ctx, tmp_path, monkeypatch):
    from pathlib import Path

    from myrmidon.server.console import session_tools

    ctx.config.session.console = True
    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path)
    pin = ws.root / "conf.gro"
    ws.restrict_access((pin.name,), blinded=False)
    read = Path.open
    reads = []

    def track(path, *args, **kwargs):
        if path == pin and "r" in (args[0] if args else kwargs.get("mode", "r")):
            reads.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track)

    def answers():
        return [THINGS[name](ctx).ask(verb, **arguments) for name, verb, arguments in (
            ("session", "show", {}), ("status", "show", {}), ("status", "show", {"depth": "full"}),
            ("machine", "describe", {}), ("design", "describe", {}), ("stage", "describe", {}),
            ("script", "preview", {"code": "pass", "walltime_min": 60}))]

    before = answers()
    pin.write_text("changed")
    changed = answers()
    pin.unlink()
    assert before == changed == answers()
    assert all(a.cost.core_h_left == "unknown" and pin.name not in repr(a) for a in before)
    pin.write_text("restored")
    registry, _ = session_tools(ctx, counters={})
    result = registry.call("command", ctx, dict(thing="session", action="show"))
    assert result.cost["core_h_left"] == "unknown"
    assert not registry.call("command", ctx, dict(thing="session")).ok
    assert not reads


@pytest.mark.parametrize("depth", ["brief", "full"])
@pytest.mark.parametrize("same_project", [True, False])
def test_linked_protocol(ctx, tmp_path, depth, same_project):
    root = ctx.config.studies_root
    other = planted_study(root, "sibling", origin=tmp_path if same_project else tmp_path / "other",
                          stages=["elsewhere"])
    ws = ctx.workspace = planted_study(root, "motion", origin=tmp_path)
    (ws.root / "protocol.yaml").symlink_to(other.root / "protocol.yaml")
    answer = THINGS["status"](ctx).ask("show", depth=depth)
    assert "elsewhere" not in repr(answer)
    assert answer.out.values.get("stages_total") is None
    assert answer.out.findings[0].suggestion


@pytest.mark.parametrize("record", ["protocol.yaml", "mandate.yaml", "inbox.jsonl"])
def test_sealed_record(ctx, tmp_path, record):
    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path,
                                       stages=["sample"], mandate="ready")
    question = Inbox(ws.root).ask("study", "continue?", [], [CONTINUE, STOP])
    ws.restrict_access((record,), blinded=False)
    answer = THINGS["status"](ctx).ask("show", depth="full")
    assert record not in repr(answer)
    assert question.entry_id not in repr(answer)
    assert answer.out.values.get("stages_total") is None
    assert answer.out.findings[0].suggestion


@pytest.mark.parametrize("target", ["conf.gro", "missing.gro"])
def test_linked_pin(ctx, tmp_path, target):
    root = ctx.config.studies_root
    other = planted_study(root, "sibling", origin=tmp_path)
    ws = ctx.workspace = planted_study(root, "motion", origin=tmp_path)
    pin = ws.root / "conf.gro"
    pin.unlink()
    pin.symlink_to(other.root / target)
    answer = THINGS["status"](ctx).ask("show")
    assert pin.name not in repr(answer)
    assert answer.cost.core_h_left == "unknown"
    assert answer.out.findings[0].suggestion


def test_visible_changes(ctx, tmp_path):
    from myrmidon.core.mandate import read_mandate, write_mandate
    from myrmidon.core.simulation import Pin

    ws = ctx.workspace = planted_study(ctx.config.studies_root, "motion", origin=tmp_path)
    other = ws.root / "other.gro"
    other.write_text("structure")
    mandate = read_mandate(ws)
    mandate.system_pins.append(Pin(path=other.name, sha256=""))
    write_mandate(ws, mandate)
    ws.restrict_access((other.name,), blinded=False)
    other.write_text("changed")
    (ws.root / "conf.gro").unlink()
    answer = THINGS["status"](ctx).ask("show")
    assert "conf.gro" in answer.state["wait"]
    assert other.name not in repr(answer)


@pytest.mark.parametrize("replace_record", [
    pytest.param(lambda path, other: path.symlink_to(other), id="linked"),
    pytest.param(lambda path, other: path.write_bytes(b"key=withheld"), id="malformed"),
])
def test_unreadable_report(ctx, tmp_path, replace_record):
    from tests.unit.orchestration.test_lab import _report

    root = ctx.config.studies_root
    other = planted_study(root, "sibling", origin=tmp_path)
    ws = ctx.workspace = planted_study(root, "motion", origin=tmp_path)
    _report(ws)
    _report(other)
    report = ws.root / "report.json"
    report.unlink()
    replace_record(report, other.root / report.name)
    answer = THINGS["status"](ctx).ask("show", depth="full")
    assert "review" not in answer.out.values
    assert answer.out.findings[0].suggestion
