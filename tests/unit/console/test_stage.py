"""Read the parameters of a preparation without compiling it again."""

import pytest
from tests.unit.console.test_script import _contents

from myrmidon.console import THINGS
from myrmidon.engines.file_origin import file_origin
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage


@pytest.fixture
def prepared(ws_ctx, nvt_system):
    result = prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt", overrides={"nstlog": 25}))
    assert result.ok, result.summary
    return result


@pytest.fixture
def attested(ws_ctx, prepared):
    return _record_output(ws_ctx, prepared)


def _record_output(ws_ctx, prepared):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import new_event_id

    ws = ws_ctx.workspace
    event = ws.ledger.get(prepared.provenance_id)
    path = ws.resolve(event.command[event.command.index("-po") + 1])
    output = ArtifactRef.from_path(path, "processed", ws.root)
    recorded = event.model_copy(update={"event_id": new_event_id(),
                                        "outputs": [*event.outputs, output]})
    ws.ledger.append(recorded)
    return recorded


def test_stage_compares_recorded_parameters(ws_ctx, prepared, attested, monkeypatch):
    from myrmidon.core import artifacts

    monkeypatch.setattr(artifacts, "PERSISTED_BYTES", 0)
    monkeypatch.setattr(artifacts, "SETTLED_NS", 0)
    ws = ws_ctx.workspace
    ws.state_dir.mkdir(exist_ok=True)
    before = _contents(ws)
    ws_ctx.process.calls.clear()
    thing = THINGS["stage"](ws_ctx)
    answer = thing.ask("show", stage="nvt")
    assert not answer.out.findings
    assert answer.state["event"] == attested.event_id
    assert answer.state["preparation"] == "prepared"
    assert answer.cost.core_h_spent == 0
    assert answer.cost.core_h_left == 5000
    path = prepared.files["mdp"]
    assert path in answer.out.files
    assert str(ws.root) not in repr(answer)
    assert answer.out.values["next_offset"] is not None
    rows = []
    while True:
        values = answer.out.values
        rows.extend(values["parameters"])
        if values["next_offset"] is None:
            break
        assert values["next_offset"] == len(rows)
        answer = thing.ask("show", stage="nvt", offset=len(rows))
    by_key = {row["key"]: row for row in rows}
    assert len(by_key) == len(rows) == values["total"]
    origins = file_origin(ws_ctx, path)
    for key in origins.keys:
        row = by_key[key.key]
        assert (row["requested"], row["origin"]) == (key.value, key.origin)
    assert by_key["nstlog"]["requested"] == "25"
    assert by_key["nstlog"]["effective"] == "1000"
    assert by_key["nstlog"]["difference"] == "changed"
    assert by_key["integrator"]["difference"] == "same"
    assert by_key["tinit"]["difference"] == "effective only"
    assert by_key["tinit"]["requested"] is None
    assert by_key["tinit"]["effective"] == "0"
    assert not ws_ctx.process.calls and _contents(ws) == before


def test_unprepared_stage_has_no_effective_values(ws_ctx, nvt_system):
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt")
    finding, = answer.out.findings
    assert finding.id == "STAGE_NOT_PREPARED" and finding.means and finding.suggestion
    assert answer.state["preparation"] == "not started"
    assert answer.next["describe"] is None


@pytest.mark.parametrize(("contents", "status"), [(b"", "empty"), (b"\xff", "unreadable")])
def test_unavailable_processed_output_keeps_the_request(ws_ctx, prepared, contents, status):
    command = prepared.command
    ws_ctx.workspace.resolve(command[command.index("-po") + 1]).write_bytes(contents)
    _record_output(ws_ctx, prepared)
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt", parameter="NSTLOG")
    row, = answer.out.values["parameters"]
    assert row["requested"] == "25" and row["origin"] == "user"
    assert row["effective"] is row["difference"] is None
    finding, = answer.out.findings
    assert finding.kind == "info" and finding.details["status"] == status


@pytest.mark.parametrize("role", ["input", "sidecar", "processed"])
@pytest.mark.parametrize("access", ["sealed", "outside"])
def test_parameter_files_are_confined(ws_ctx, prepared, role, access, tmp_path):
    ws = ws_ctx.workspace
    path = prepared.files["mdp"]
    output = prepared.command[prepared.command.index("-po") + 1]
    target = ws.resolve({"input": path, "sidecar": path + ".myrmidon.json",
                         "processed": output}[role])
    name = ws.relpath(target)
    if access == "sealed":
        ws.restrict_access((name,), blinded=False)
    else:
        outside = tmp_path / "withheld"
        target.rename(outside)
        target.symlink_to(outside)
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt")
    finding, = answer.out.findings
    assert finding.id == {"sealed": "FILE_SEALED", "outside": "ACCESS_OUTSIDE_SESSION"}[access]
    assert not answer.out.files and name not in repr(answer) and "withheld" not in repr(answer)


def test_missing_trace(ws_ctx, prepared, attested):
    ws_ctx.workspace.resolve(prepared.files["mdp"] + ".myrmidon.json").unlink()
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt", parameter="nstlog")
    row, = answer.out.values["parameters"]
    assert row["requested"] == "25" and row["origin"] == "unknown"
    assert row["difference"] == "changed"


def test_an_edit_is_distinct_from_the_processed_value(ws_ctx, prepared, attested):
    path = ws_ctx.workspace.resolve(prepared.files["mdp"])
    path.write_text(path.read_text() + "\nnstlog = 12\napi_key = withheld\n")
    stage = THINGS["stage"](ws_ctx)
    answer = stage.ask("show", stage="nvt", parameter="nstlog")
    assert answer.state["preparation"] == "prepared, stale"
    row, = answer.out.values["parameters"]
    assert (row["edit"], row["protocol_value"], row["requested"], row["effective"]) == (
        "changed", "25", "12", "1000")
    assert "withheld" not in repr(stage.ask("show", stage="nvt", parameter="api_key"))


@pytest.mark.parametrize("supplied_study", ["input.inp", "INPUT"], indirect=True)
def test_supplied_input(supplied_study):
    answer = THINGS["stage"](supplied_study).ask("show", stage="supplied")
    assert answer.out.values["total"] > 0
    assert {r["origin"] for r in answer.out.values["parameters"]} == {"user"}
    assert all(r["requested"] is not None and r["effective"] is None
               for r in answer.out.values["parameters"])


@pytest.fixture
def coupled(ws_ctx):
    from tests.conftest import _qmmm, coupled_study

    coupled_study(ws_ctx, [_qmmm("sample")])
    prepared = prepare_stage(ws_ctx, StagePrepareRequest(stage="sample"))
    assert prepared.ok, prepared.summary
    return prepared


def test_each_engine_has_its_own_parameter_source(ws_ctx, coupled):
    answer = THINGS["stage"](ws_ctx).ask("show", stage="sample", parameter="&SYSTEM/CELL")
    row, = answer.out.values["parameters"]
    sources = answer.out.values["sources"]
    assert row["requested"] and row["origin"] == "system"
    assert row["effective"] is row["difference"] is None
    assert sources[row["engine"]] == {"requested": coupled.files["cpmd_input"], "effective": None}
    assert sources["gromacs"]["requested"] == coupled.files["mdp"]
    assert sources["gromacs"]["effective"] is None


def test_a_new_render_does_not_inherit_the_previous_compile(ws_ctx, prepared):
    from myrmidon.execution.prepare import InputSetRequest, apply_inputset

    rendered = apply_inputset(ws_ctx, InputSetRequest(
        stage="nvt", output=prepared.files["mdp"], overrides={"nstlog": 50}))
    assert rendered.ok, rendered.summary
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt", parameter="nstlog")
    assert answer.state["event"] == rendered.provenance_id
    row, = answer.out.values["parameters"]
    assert row["requested"] == "50"
    assert row["effective"] is row["difference"] is None


@pytest.mark.parametrize("parameter", ["genvel", "GEN_VEL", "gen-vel"])
def test_catalog_key(ws_ctx, prepared, parameter):
    stage = THINGS["stage"](ws_ctx)
    answer = stage.ask("show", stage="nvt", parameter=parameter)
    row, = answer.out.values["parameters"]
    assert row["key"] == "gen-vel" and row["requested"] == "yes"


@pytest.mark.parametrize(("fixture", "stage", "role", "engine_name", "remaining"), [
    ("prepared", "nvt", "mdp", "gromacs", set()),
    ("coupled", "sample", "cpmd_input", "cpmd", {"gromacs"}),
])
def test_missing_input(ws_ctx, fixture, stage, role, engine_name, remaining, request):
    result = request.getfixturevalue(fixture)
    name = result.files[role]
    ws_ctx.workspace.resolve(name).unlink()
    answer = THINGS["stage"](ws_ctx).ask("show", stage=stage)
    assert answer.state["event"] == result.provenance_id
    assert {f.details["role"]: f.details["path"] for f in answer.out.findings
            if "role" in f.details} == {role: name}
    assert answer.out.values["sources"][engine_name]["missing"] == name
    assert {row["engine"] for row in answer.out.values["parameters"]} == remaining


@pytest.mark.parametrize(("fixture", "stage", "role", "key", "changed"), [
    pytest.param("prepared", "nvt", "mdp", "ref-t", "300 350", id="stage"),
    pytest.param("coupled", "sample", "cpmd_input", "&SYSTEM/CELL", "99 98 97", id="system"),
])
def test_source_edit(ws_ctx, fixture, stage, role, key, changed, request):
    from myrmidon.engines.file_origin import FileCheckRequest, check_file

    name = request.getfixturevalue(fixture).files[role]
    path = ws_ctx.workspace.resolve(name)
    thing = THINGS["stage"](ws_ctx)
    before, = thing.ask("show", stage=stage, parameter=key).out.values["parameters"]
    original = before["requested"]
    path.write_text(path.read_text().replace(original, changed))
    checked = check_file(ws_ctx, FileCheckRequest(path=name))
    assert key in checked.yours and checked.edited
    record = next(k for k in checked.keys if k["key"] == key)
    assert (record["origin"], record["status"], record["protocol_value"]) == (
        "user", "changed", original)
    row, = thing.ask("show", stage=stage, parameter=key).out.values["parameters"]
    assert (row["origin"], row["edit"], row["requested"], row["protocol_value"]) == (
        "user", "changed", changed, original)


def test_changed_system_source(ws_ctx, coupled):
    from myrmidon.core.lineage import system_file
    from myrmidon.core.simulation import read_protocol

    ws = ws_ctx.workspace
    source = ws.resolve(system_file(ws, read_protocol(ws), "cpmd_input", "sample"))
    source.write_text("")
    deck = ws.resolve(coupled.files["cpmd_input"])
    deck.write_text(deck.read_text().replace("20.5 1.1 0.9", "99 98 97"))
    answer = THINGS["stage"](ws_ctx).ask("show", stage="sample", parameter="&SYSTEM/CELL")
    row, = answer.out.values["parameters"]
    assert row["origin"] == "unknown" and "edit" not in row
    assert any(f.details.get("section") == "provenance" for f in answer.out.findings)


@pytest.mark.parametrize("replace", [
    pytest.param(lambda text: text.replace('"nstlog": "user"', '"nstlog": "falseSource"'),
                 id="mismatch"),
    pytest.param(lambda _: '{"api_key":"withheld"', id="unreadable"),
])
def test_provenance(ws_ctx, prepared, replace):
    name = prepared.files["mdp"] + ".myrmidon.json"
    side = ws_ctx.workspace.resolve(name)
    side.write_text(replace(side.read_text()))
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt", parameter="nstlog")
    row, = answer.out.values["parameters"]
    assert row["requested"] == "25" and row["origin"] == "unknown"
    assert [(f.id, f.details["file"]) for f in answer.out.findings
            if f.details.get("section") == "provenance"] == [("READER_DATA_UNREAD", name)]
    assert "falseSource" not in repr(answer) and "withheld" not in repr(answer)


@pytest.mark.parametrize(("fixture", "change", "status", "state"), [
    pytest.param("prepared", lambda p: p.write_text("nstlog = 777\n"),
                 "unattested", "prepared", id="unattested"),
    pytest.param("attested", lambda p: p.write_text("nstlog = 777\n"),
                 "mismatch", "prepared, stale", id="mismatch"),
    pytest.param("attested", lambda p: p.unlink(), "missing", "prepared, stale", id="missing"),
])
def test_output_identity(ws_ctx, fixture, change, status, state, request):
    command = request.getfixturevalue(fixture).command
    path = ws_ctx.workspace.resolve(command[command.index("-po") + 1])
    change(path)
    answer = THINGS["stage"](ws_ctx).ask("show", stage="nvt", parameter="nstlog")
    row, = answer.out.values["parameters"]
    assert row["effective"] is row["difference"] is None
    assert answer.out.values["sources"]["gromacs"]["effective"] is None
    source = answer.out.values["sources"]["gromacs"]
    assert source["processed"] == ws_ctx.workspace.relpath(path)
    assert source["status"] == status
    assert answer.state["preparation"] == state
