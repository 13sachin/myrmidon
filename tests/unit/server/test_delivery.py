"""Shortened model results retain immutable, study-readable evidence."""

import hashlib
import json

import pytest

from myrmidon.core.observation import DeliveryBudget, Observation, model_view


def test_shortened_result_is_retrievable_with_all_extras_in_a_fresh_context(ws_ctx):
    from dataclasses import replace

    from myrmidon.core.tool import REGISTRY
    from myrmidon.core.workspace import Workspace
    from myrmidon.server.delivery import prepare_delivery

    obs = Observation(ok=True, summary='read input', provenance_id='ev-source',
                      rows=['unique last evidence'] * 2000)
    payload = prepare_delivery(obs, ws_ctx.workspace, DeliveryBudget(limit=4000, unit='bytes'))
    ref = payload['detail']
    # named under the study, without the machine's directories
    assert ref['path'].startswith(f"{ws_ctx.workspace.root.name}/observations/")
    path = ws_ctx.workspace.resolve(ref['path'])
    assert path.is_relative_to(ws_ctx.workspace.root / 'observations')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref['sha256']
    assert ref['source_event'] == 'ev-source'
    fresh = replace(ws_ctx, workspace=Workspace.open(ws_ctx.workspace.root))
    read = REGISTRY.call('file_read', fresh, {'path': ref['path'], 'max_chars': 100_000})
    assert read.ok and json.loads(read.summary) == model_view(obs)
    # another study of the project opened since: the reference still reads the same file
    assert REGISTRY.call('study_create', fresh, {'name': 'other', 'description': 'd'}).ok
    read = REGISTRY.call('file_read', fresh, {'path': ref['path'], 'max_chars': 100_000})
    assert read.ok and read.read_window['complete']
    assert read.summary.endswith(path.read_text())
    assert str(path.parent.parent.parent) not in read.summary


def test_without_a_study_an_oversized_result_is_shortened_and_names_no_file():
    from myrmidon.server.delivery import UNKEPT, prepare_delivery

    budget = DeliveryBudget(limit=4000, unit='characters')
    obs = Observation(ok=True, summary='catalog', rows=['x' * 1000] * 20)
    payload = prepare_delivery(obs, None, budget)
    assert budget.size(payload) <= budget.limit
    assert payload['delivery_notice'] == UNKEPT and 'detail' not in payload
    assert payload['omitted_fields'] == ['data']


def test_unrecorded_deliveries_get_unique_ids_without_fabricating_events(ws_ctx):
    from myrmidon.server.delivery import prepare_delivery

    obs = Observation(ok=True, summary='unchanged poll', record=False, rows=['x' * 1000] * 20)
    before = list(ws_ctx.workspace.ledger.events())
    budget = DeliveryBudget(limit=4000, unit='bytes')
    first = prepare_delivery(obs, ws_ctx.workspace, budget)['detail']
    original = ws_ctx.workspace.resolve(first['path']).read_bytes()
    second = prepare_delivery(obs, ws_ctx.workspace, budget)['detail']
    assert first['delivery_id'] != second['delivery_id']
    assert first['path'] != second['path']
    assert not first.get('source_event') and not second.get('source_event')
    assert ws_ctx.workspace.resolve(first['path']).read_bytes() == original
    assert list(ws_ctx.workspace.ledger.events()) == before


def test_detail_write_failure_keeps_result_and_makes_no_retrieval_claim(ws_ctx, monkeypatch):
    from myrmidon.server import delivery

    def fail(*args, **kwargs):
        raise OSError('storage unavailable')
    monkeypatch.setattr(delivery.os, 'link', fail)
    obs = Observation(ok=False, summary='input unreadable', rows=['x' * 1000] * 20)
    payload = delivery.prepare_delivery(obs, ws_ctx.workspace,
                                       DeliveryBudget(limit=4000, unit='bytes'))
    assert payload['ok'] is False and payload['data']['rows'] == obs.rows
    assert 'detail' not in payload
    assert payload['delivery_error']['code'] == 'OBSERVATION_DETAIL_WRITE_FAILED'
    assert 'storage unavailable' in payload['delivery_error']['message']
    assert not list((ws_ctx.workspace.root / 'observations').iterdir())


def test_unbounded_delivery_writes_nothing_and_quiet_fields_do_not_spill(ws_ctx):
    from myrmidon.server.delivery import prepare_delivery

    obs = Observation(ok=True, summary='read', rows=['x' * 1000] * 20,
                      private_value='not for delivery', quiet={'private_value'})
    assert prepare_delivery(obs, ws_ctx.workspace, None) == model_view(obs)
    assert not (ws_ctx.workspace.root / 'observations').exists()
    payload = prepare_delivery(obs, ws_ctx.workspace, DeliveryBudget(limit=4000, unit='bytes'))
    assert 'not for delivery' not in ws_ctx.workspace.resolve(payload['detail']['path']).read_text()


def test_large_detail_can_be_recalled_in_bounded_pages(ws_ctx):
    from myrmidon.core.tool import REGISTRY
    from myrmidon.server.delivery import prepare_delivery

    obs = Observation(ok=True, summary='read', rows=['氧' * 1000] * 150)
    payload = prepare_delivery(obs, ws_ctx.workspace, DeliveryBudget(limit=4000, unit='bytes'))
    offset = 0
    pieces = []
    while True:
        page = REGISTRY.call('file_read', ws_ctx, {'path': payload['detail']['path'],
                                                  'max_chars': 50_000, 'offset': offset})
        assert page.ok, page.summary
        window = page.read_window
        assert window['offset'] == offset and window['returned_chars'] <= 50_000
        pieces.append(page.summary[len(page.summary) - window['returned_chars']:])
        if window['complete']:
            break
        assert window['next_offset'] > offset
        offset = window['next_offset']
    assert len(pieces) > 2
    assert json.loads(''.join(pieces)) == model_view(obs)


def test_mcp_applies_the_supplied_budget_and_delivers_a_readable_reference(ws_ctx):
    import asyncio

    from myrmidon.server.mcp_server import build_server

    (ws_ctx.workspace.root / 'large.txt').write_text('input evidence ' * 4000)
    server = build_server(ctx=ws_ctx, delivery_budget=DeliveryBudget(limit=20480, unit='bytes'))
    result = asyncio.run(server.call_tool('file_read', {'path': 'large.txt', 'max_chars': 80_000}))
    wire = result.content[0].text
    assert len(wire.encode('utf-8')) <= 20480
    payload = json.loads(wire)
    ref = payload['detail']
    stored = ws_ctx.workspace.resolve(ref['path']).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == ref['sha256']
    assert json.loads(stored)['summary'] == 'input evidence ' * 4000
    recalled = asyncio.run(server.call_tool('file_read', {'path': ref['path'], 'max_chars': 256}))
    page = json.loads(recalled.content[0].text)
    assert page['ok'] and page['data']['read_window']['returned_chars'] == 256
    assert 'detail' not in page


def test_inline_finding_has_a_durable_reference_for_later_compaction(ws_ctx):
    from myrmidon.core.validation import Finding
    from myrmidon.server.delivery import prepare_delivery

    obs = Observation(ok=True, summary='read part of input', record=False,
                      findings=[Finding(id='READER_DATA_UNREAD', message='row unavailable',
                                        details={'file': 'system.itp', 'first_row': 'bad row'})])
    payload = prepare_delivery(obs, ws_ctx.workspace, None)
    assert payload['findings'] == model_view(obs)['findings']
    reference = payload['detail']
    assert reference['omitted_fields'] == []
    assert not reference.get('source_event')
    stored = ws_ctx.workspace.resolve(reference['path']).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == reference['sha256']
    assert json.loads(stored) == model_view(obs)


def test_adding_inline_reference_still_respects_a_supplied_budget(ws_ctx):
    from myrmidon.core.validation import Finding
    from myrmidon.server.delivery import prepare_delivery

    obs = Observation(ok=True, summary='read', rows=['value'] * 100,
                      findings=[Finding(id='UNREAD', message='row unavailable')])
    budget = DeliveryBudget(limit=DeliveryBudget(limit=1, unit='bytes').size(model_view(obs)),
                            unit='bytes')
    payload = prepare_delivery(obs, ws_ctx.workspace, budget)
    assert 'detail' in payload
    assert budget.size(payload) <= budget.limit


@pytest.mark.parametrize('state', ['checked_empty', 'unavailable'])
def test_mcp_shortening_keeps_reader_availability_distinct(ws_ctx, monkeypatch, state):
    import asyncio

    from myrmidon.core.tool import REGISTRY
    from myrmidon.core.validation import Finding
    from myrmidon.server.mcp_server import build_server

    findings = ([Finding(id='READER_UNAVAILABLE', message='reader could not inspect rows')]
                if state == 'unavailable' else [])
    obs = Observation(ok=True, summary='read input', findings=findings,
                      reader={'state': state, 'count': 0}, rows=['large context'] * 8000)
    monkeypatch.setattr(REGISTRY, 'call', lambda *a, **kw: obs)
    server = build_server(ctx=ws_ctx, delivery_budget=DeliveryBudget(limit=20480, unit='bytes'))
    result = asyncio.run(server.call_tool('file_read', {'path': 'input.txt'}))
    wire = result.content[0].text
    payload = json.loads(wire)
    assert len(wire.encode('utf-8')) <= 20480
    assert payload['data']['reader'] == {'state': state, 'count': 0}
    assert bool(payload.get('findings')) == (state == 'unavailable')
    full = json.loads(ws_ctx.workspace.resolve(payload['detail']['path']).read_text())
    assert full == model_view(obs)


@pytest.fixture
def figured(ws_ctx, monkeypatch):
    """A tool whose result carries a 2 kB PNG figure of the study, delivered within a budget."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.tool import REGISTRY
    from myrmidon.server import mcp_server

    figure = ws_ctx.workspace.stage("scripts") / "plot.png"
    figure.write_bytes(b"\x89PNG" + b"0" * 2000)
    obs = Observation(ok=True, summary="drew it", artifacts=[
        ArtifactRef.from_path(figure, "figure", root=ws_ctx.workspace.root)])
    monkeypatch.setattr(REGISTRY, "call", lambda name, ctx, params: obs)

    def delivered(budget):
        return mcp_server.delivered_call(REGISTRY.get("file_check"), ws_ctx, {"path": "x"},
                                         budget, mcp_server.Session())
    return delivered


def test_mcp_delivery_attaches_png_artifacts_within_budget(figured):
    result = figured(DeliveryBudget(limit=20_000, unit="characters"))
    assert [part.type for part in result] == ["text", "image"]


def test_mcp_delivery_omits_inline_image_when_budget_is_tight(figured):
    result = figured(DeliveryBudget(limit=1_500, unit="bytes"))
    assert ([part.type for part in result], json.loads(result[0].text)["artifacts"][0]["role"]
            ) == (["text"], "figure")


def test_image_omission_records_retrieval_reference(ws_ctx, monkeypatch):
    """A viewer's result with a sheet within the inline size and a figure over it: the sheet
    is sent, and the text says what was rendered, what was sent, and how the figure left out
    is drawn again within the size."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.tool import REGISTRY
    from myrmidon.server import delivery, mcp_server

    stage, root = ws_ctx.workspace.stage("viz"), ws_ctx.workspace.root
    for name, size in (("front.png", 100), ("side.png", 100), ("sheet.png", 2000),
                       ("figure.png", delivery.INLINE_IMAGE_MAX_BYTES + 1)):
        (stage / name).write_bytes(b"\x89PNG" + b"0" * size)
    obs = Observation(ok=True, summary="drew it", scene_id="scene_001", revision=3, artifacts=[
        ArtifactRef.from_path(stage / name, role, root=root) for name, role in (
            ("front.png", "panel"), ("side.png", "panel"), ("sheet.png", "snapshot"),
            ("figure.png", "figure"))])
    monkeypatch.setattr(REGISTRY, "call", lambda name, ctx, params: obs)

    text, *images = mcp_server.delivered_call(REGISTRY.get("file_check"), ws_ctx, {"path": "x"},
                                              None, mcp_server.Session())

    assert ([part.type for part in images], json.loads(text.text)["images"]) == (["image"], {
        "panels_rendered": 2, "images_sent": 1, "images_omitted": [{
            "path": ws_ctx.workspace.relpath(stage / "figure.png"),
            "size_bytes": delivery.INLINE_IMAGE_MAX_BYTES + 5, "why": "over_inline_size",
            "retrieve": {"viz_command": {"expected_revision": 3}}}]})


_DECISION = {"category": "method", "subject": "timestep", "choice": "2 fs", "by": "model"}


# (the call's arguments beyond the decision; whether it is recorded, else the field the
# refusal names; the keys the refusal states the object with a stray key takes). The
# registry, not the transport, reads what the call sent.
@pytest.mark.parametrize("extra, named, takes", [
    ({"basis": "one sentence"}, None, []),
    ({"basis": {"text": "wrong"}}, "basis.says", ["says", "references"]),
    ({"basis": "one sentence", "extra_key": "x"}, "extra_key",
     ["category", "subject", "choice", "by", "said", "basis"]),
], ids=["plain_sentence", "wrong_object", "unknown_argument"])
def test_a_tool_call_reaches_the_registry_as_sent(ws_ctx, extra, named, takes):
    import asyncio

    from myrmidon.server.mcp_server import build_server

    result = asyncio.run(build_server(ctx=ws_ctx).call_tool(
        "decision_record", {**_DECISION, **extra}))
    payload = json.loads(result.content[0].text)
    assert result.is_error is False
    if named is None:
        assert payload["ok"]
    else:
        error = payload["error"]
        assert (payload["ok"], error["code"], named in error["message"] + error["hint"]) == (
            False, "INVALID_PARAMS", True)
        assert [key in error["hint"] for key in takes] == [True] * len(takes)
        assert "Input should be a valid string" not in error["message"]


def test_mcp_clients_receive_full_tools_and_manage_their_own_loading(ctx):
    import asyncio

    from myrmidon.server.mcp_server import build_server, exposed_tools

    tools = asyncio.run(build_server(ctx=ctx).list_tools())
    specs = {spec.name: spec for spec in exposed_tools(ctx)}
    assert {t.name for t in tools} == specs.keys()
    assert "load_tools" not in specs
    for tool in tools:
        spec = specs[tool.name]
        assert tool.description == spec.description
        params = spec.params_model.model_json_schema()
        assert tool.input_schema["properties"].keys() == params["properties"].keys()
