"""Read back the preprocessor's parameters from a stage's recorded preparation."""

import json
from pathlib import Path

import pytest
from tests.conftest import GROMACS_FIXTURES, NVT_STAGE

from myrmidon.core.artifacts import ArtifactRef, sha256_file
from myrmidon.core.evidence import StagePreparation
from myrmidon.core.observation import model_view
from myrmidon.core.provenance import new_event_id
from myrmidon.core.tool import REGISTRY, Refused
from myrmidon.engines.gromacs import run
from myrmidon.engines.gromacs.mdp import parse_mdp_file
from myrmidon.engines.inputs import resolve_in_ws
from myrmidon.engines.reading import Reading
from myrmidon.execution.jobs import existing_jobstore
from myrmidon.execution.prepare import StagePrepareRequest, prepare_stage
from myrmidon.orchestration.position import LedgerView, preparation_position

MDOUT = GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp"
RECORD_FIELDS = {"result_type", "stage", "protocol_digest"}
needs_reader = pytest.mark.xfail(
    not hasattr(run, "parameter_comparison"), strict=True, raises=AttributeError,
    reason="the engine cannot yet read back processed parameters")


@pytest.fixture
def prepared(ws_ctx, nvt_system):
    obs = prepare_stage(ws_ctx, StagePrepareRequest(stage="nvt"))
    assert obs.ok, obs.summary
    ws = ws_ctx.workspace
    event = ws.ledger.get(obs.provenance_id)
    argv = ws_ctx.process.argv("gromacs", "grompp")[-1]
    mdout = Path(argv[argv.index("-po") + 1])
    assert mdout.read_bytes() == MDOUT.read_bytes()
    return obs, event, mdout


@pytest.mark.xfail("processed_parameters" not in StagePreparation.model_fields, strict=True,
                   raises=AttributeError, reason="preparation records do not yet bind mdout")
def test_preparation_records_the_engine_parameters(ws_ctx, prepared):
    obs, event, mdout = prepared
    ws = ws_ctx.workspace
    ref = event.result.processed_parameters
    assert isinstance(ref, ArtifactRef)
    assert ws.resolve(ref.path) == mdout
    assert ref.sha256 == sha256_file(MDOUT)
    assert ref.size_bytes == MDOUT.stat().st_size
    assert mdout.parent == ws.resolve(obs.files["tpr"]).parent
    assert set(event.result.model_dump()) == RECORD_FIELDS | {"processed_parameters"}
    # The existing preparation is found from a captured ledger, without another compile.
    view = LedgerView.read(ws)
    position = preparation_position(ws, "nvt", view, [])
    assert position.state == "prepared"
    assert view.by_id[position.source_event].result.processed_parameters == ref


@needs_reader
def test_requested_and_processed_values(ws_ctx, prepared):
    obs, event, _ = prepared
    requested = parse_mdp_file(ws_ctx.workspace.resolve(obs.files["mdp"]))
    processed = parse_mdp_file(MDOUT)
    assert requested["nsteps"] == str(NVT_STAGE["steps"])
    assert requested["nsteps"] != processed["nsteps"]
    before = ws_ctx.workspace.ledger.path.read_bytes()
    calls = len(ws_ctx.process.calls)
    reading = run.parameter_comparison(ws_ctx, event)
    assert isinstance(reading, Reading) and not reading.unread
    assert set(reading.value) == requested.keys() | processed.keys()
    for key, row in reading.value.items():
        assert set(row) == {"requested", "processed", "differs"}
        assert row["requested"] == requested.get(key)
        assert row["processed"] == processed.get(key)
        if key not in requested or key not in processed:
            assert row["differs"] is None
        else:
            assert isinstance(row["differs"], bool)
            if requested[key] == processed[key]:
                assert row["differs"] is False
    assert reading.value["nsteps"]["differs"] is True
    assert reading.value["integrator"]["differs"] is False
    assert ws_ctx.workspace.ledger.path.read_bytes() == before
    assert len(ws_ctx.process.calls) == calls


@pytest.fixture
def legacy(ws_ctx, prepared):
    _, event, _ = prepared
    raw = event.model_dump(mode="json")
    raw["event_id"] = new_event_id()
    raw["result"] = {key: raw["result"][key] for key in RECORD_FIELDS}
    ledger = ws_ctx.workspace.ledger
    with ledger.path.open("a") as stream:
        stream.write(json.dumps(raw) + "\n")
    return ledger, ledger.get(raw["event_id"])


def test_old_preparation_is_read_without_rewriting(legacy):
    ledger, event = legacy
    before = ledger.path.read_bytes()
    assert isinstance(event.result, StagePreparation)
    assert ledger.get(event.event_id).result.stage == "nvt"
    assert ledger.path.read_bytes() == before


@needs_reader
def test_unverified_processed_parameters_are_unknown(ws_ctx, prepared, legacy):
    _, event, mdout = prepared
    ledger, old = legacy
    before = ledger.path.read_bytes()
    missing = run.parameter_comparison(ws_ctx, old)
    mdout.write_text(mdout.read_text() + "\nnsteps = 42\n")
    changed = run.parameter_comparison(ws_ctx, event)
    assert missing.value is None and changed.value is None
    assert missing.unread[0].reason and changed.unread[0].reason
    assert missing.unread[0].reason != changed.unread[0].reason
    assert ledger.path.read_bytes() == before


def test_preparation_keeps_its_public_view_and_does_not_book(ws_ctx, prepared):
    obs, event, mdout = prepared
    view = model_view(obs)
    assert view["data"]["preparation"] == {
        "stage": "nvt", "protocol_digest": event.result.protocol_digest}
    assert ws_ctx.workspace.relpath(mdout) not in {a.path for a in obs.artifacts}
    assert "processed_parameters" not in obs.files
    assert "parameter_comparison" not in {s.name for s in REGISTRY.specs()}
    store = existing_jobstore(ws_ctx.workspace)
    assert store is None or not store.list()


@pytest.mark.parametrize("code", ["FILE_SEALED", "ACCESS_OUTSIDE_SESSION"])
def test_processed_file_has_stage_access(ws_ctx, prepared, tmp_path, code):
    _, event, mdout = prepared
    ws = ws_ctx.workspace
    named = ws.relpath(mdout)
    if code == "FILE_SEALED":
        ws.restrict_access((named,), blinded=False)
    else:
        outside = tmp_path / "outside.mdp"
        mdout.rename(outside)
        mdout.symlink_to(outside)
    with pytest.raises(Refused) as refused:
        resolve_in_ws(ws_ctx, named)
    assert refused.value.findings[0].id == code
    if not hasattr(run, "parameter_comparison"):
        pytest.xfail("the engine reader does not yet exist to enforce stage access")
    with pytest.raises(Refused) as refused:
        run.parameter_comparison(ws_ctx, event)
    assert refused.value.findings[0].id == code
