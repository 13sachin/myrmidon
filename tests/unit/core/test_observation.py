import pytest

from myrmidon.core.observable import Measurement, Observable, Quantity
from myrmidon.core.observation import Observation, failed, model_view, read_result
from myrmidon.core.validation import Finding, Precondition

MEASUREMENT = Measurement.of(
    Observable(property="rmsd", target="ligand", over="production"),
    quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})],
    frames=101, data={"unit": "Å"})


@pytest.mark.parametrize('unit', ['bytes', 'characters'])
def test_bounded_delivery_keeps_a_late_critical_finding_and_exact_reference(unit):
    import json

    from myrmidon.core.observation import DeliveryBudget, delivery_view

    obs = Observation(ok=False, summary='Could not read all input',
        findings=[Finding(id='NOTE', message='ordinary information')] * 200 + [Precondition(
            id='INPUT_IDENTITY_MISSING', message='missing identity at the final row',
            details={'file': 'system.itp', 'first_row': '17 氧 unknown', 'count': 1})],
        rows=['氧' * 400] * 200)
    reference = {'path': 'observations/result.json', 'sha256': 'a' * 64,
                 'source_event': 'ev-read'}
    view = delivery_view(obs, budget=DeliveryBudget(limit=20480, unit=unit), detail=reference)
    serialized = json.dumps(view, ensure_ascii=False, indent=2)
    assert len(serialized.encode() if unit == 'bytes' else serialized) <= 20480
    assert json.loads(serialized)['ok'] is False
    assert 'INPUT_IDENTITY_MISSING' in serialized and 'system.itp' in serialized
    assert '17 氧 unknown' in serialized
    assert view['detail']['path'] == reference['path']
    assert view['detail']['sha256'] == reference['sha256']
    assert view['detail']['source_event'] == 'ev-read'
    assert 'data' in view['detail']['omitted_fields']
    assert view['finding_count'] == 201
    assert len(obs.findings) == 201 and len(obs.rows) == 200


def test_oversized_delivery_requires_a_recoverable_reference():
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    obs = Observation(ok=True, summary='read', table=['x' * 1000] * 100)
    with pytest.raises(ValueError, match='reference'):
        delivery_view(obs, budget=DeliveryBudget(limit=4000, unit='bytes'))


def test_bounded_delivery_preserves_checked_empty_and_unavailable_states():
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    for state in ['checked_empty', 'unavailable']:
        obs = Observation(ok=True, summary='read', inventory={'status': state, 'items': []},
                          table=['x' * 1000] * 100)
        view = delivery_view(obs, budget=DeliveryBudget(limit=4000, unit='bytes'),
                             detail={'path': 'observations/result.json', 'sha256': 'a' * 64})
        assert view['data']['inventory']['status'] == state


def test_delivery_budget_counts_the_text_the_server_sends():
    from myrmidon.core.observation import DeliveryBudget, delivered_text

    value = {'message': '氧 Å\n"quoted"', 'items': [True, 1.5, None]}
    wire = delivered_text(value).encode('utf-8')
    assert DeliveryBudget(limit=1000, unit='bytes').size(value) == len(wire)
    assert DeliveryBudget(limit=1000, unit='characters').size(value) == len(wire.decode())
    assert len(wire) > len(wire.decode())


def test_the_server_sends_a_result_as_the_text_its_budget_measures(ws_ctx):
    import asyncio
    import json

    from myrmidon.core.observation import delivered_text
    from myrmidon.server.mcp_server import build_server

    result = asyncio.run(build_server(ctx=ws_ctx).call_tool('study_open', {}))
    wire = result.content[0].text
    assert wire == delivered_text(json.loads(wire)) and result.structured_content is None


_REASONS = ['unknown', 'unknown_comparison', 'comparison_mismatch', 'state_unbound']


def _refused_claims() -> Observation:
    """A refusal of sixteen findings under one id, of four reasons, each repeating a long
    list of valid names as its suggestion."""
    from myrmidon.core.observation import refused

    names = ', '.join(f'deliverable_{n}' for n in range(60))
    return refused([Precondition(
        id='CLAIM_UNKNOWN_DELIVERABLE', needs=['claims'], suggestion=names,
        message=f'claim {n + 1} cites a name the protocol does not state',
        details={'claim': n, 'reason': _REASONS[n % 4]}) for n in range(16)])


# (the result, the budget, whether its error is delivered whole, the reasons of the findings
# shown, the claims they name): an error too long for the budget is itself shortened; one the
# budget holds stays whole while the findings beside it stay one entry each with shorter
# texts, and under a budget that cannot hold them so are grouped, one example of each reason
# beside the details of every finding of its group; a budget that holds fewer groups than
# there are counts the findings of the groups it leaves out, and shortens the error where
# that leaves out fewer of them
@pytest.mark.parametrize('obs, limit, whole, reasons, claims, unshown', [
    (failed('INPUT_PARSE_FAILED', 'bad input ' * 2000, 'choose the input file'), 4000, False,
     [], [], None),
    (_refused_claims(), 6000, True, sorted(_REASONS * 4), list(range(16)), None),
    (_refused_claims(), 5000, True, sorted(_REASONS), list(range(16)), 0),
    (_refused_claims(), 3000, True, _REASONS[:2], [0, 1, 4, 5, 8, 9, 12, 13], 8),
    (_refused_claims(), 2000, False, _REASONS[:2], [0, 1, 4, 5, 8, 9, 12, 13], 8),
], ids=['error_over_the_budget', 'findings_shortened', 'findings_grouped', 'groups_left_out',
        'error_shortened_before_more_left_out'])
def test_delivery_abbreviates_a_large_error_without_losing_its_code(obs, limit, whole, reasons,
                                                                    claims, unshown):
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    budget = DeliveryBudget(limit=limit, unit='bytes')
    view = delivery_view(obs, budget=budget,
                         detail={'path': 'observations/error.json', 'sha256': 'b' * 64})
    assert budget.size(model_view(obs)) > limit >= budget.size(view)
    assert view['error']['code'] == obs.error.code
    assert (view['error'] == model_view(obs)['error']) is whole
    assert ('error' in view['detail']['omitted_fields']) is not whole
    assert sorted(f['details']['reason'] for f in view.get('findings', [])) == reasons
    assert sorted(m['claim'] for f in view.get('findings', [])
                  for m in f.get('members', [f['details']])) == claims
    assert view.get('omitted_finding_count') == unshown
    assert view['ok'] is False


def _many(kind: str) -> Observation:
    """A refusal of many findings under one id and reason: forty that each name five files,
    or two hundred claims that each name a state and a stage."""
    from myrmidon.core.observation import refused

    if kind == 'files':
        return refused([Precondition(
            id='INPUT_FILE_MISSING', message=f'the files of replica {n} are missing',
            details={k: f'inputs/replica_{n}/production/segment_{n}/trajectory_{k}_{n}.dat'
                     for k in 'abcde'}) for n in range(40)])
    return refused([Precondition(
        id='CLAIM_UNKNOWN_DELIVERABLE', message=f'claim {n + 1} observes another state',
        details={'claim': n, 'reason': 'state_unbound', 'state': f'state_{n}',
                 'stage': f'stage_{n}'}) for n in range(200)])


# (the findings, the budget in characters, the members the one group lists): a group lists
# every member the budget holds, then as many as its allowance, then none; the result stays
# within the budget and counts each finding it neither shows nor lists
@pytest.mark.parametrize('kind, limit, listed', [
    ('files', 12_000, 32), ('claims', 12_000, 200), ('claims', 4000, 32),
    ('files', 3000, 4), ('claims', 800, 0),
])
def test_a_group_of_findings_is_listed_as_far_as_the_budget_holds(kind, limit, listed):
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    obs = _many(kind)
    budget = DeliveryBudget(limit=limit, unit='characters')
    view = delivery_view(obs, budget=budget,
                         detail={'path': 'observations/error.json', 'sha256': 'b' * 64})
    (group,) = view['findings']
    assert budget.size(model_view(obs)) > limit >= budget.size(view)
    assert len(group.get('members', [])) == listed
    assert group['count'] == view['finding_count'] == len(obs.findings)
    assert group.get('omitted_member_count', group['count'] - 1) == group['count'] - max(
        listed, 1)
    assert view['omitted_finding_count'] == group['count'] - max(listed, 1)


def test_impossible_delivery_budget_does_not_fabricate_a_valid_payload():
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    with pytest.raises(ValueError, match='critical evidence'):
        delivery_view(Observation(ok=True, summary='read'),
                      budget=DeliveryBudget(limit=1, unit='bytes'),
                      detail={'path': 'observations/result.json', 'sha256': 'a' * 64})


def test_inline_delivery_cannot_advertise_an_incomplete_reference():
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    with pytest.raises(ValueError, match='reference'):
        delivery_view(Observation(ok=True, summary='read'),
                      budget=DeliveryBudget(limit=4000, unit='bytes'),
                      detail={'path': 'observations/result.json'})


def test_a_result_is_read_back_as_the_type_its_name_states():
    assert read_result(MEASUREMENT.model_dump(mode="json")) == MEASUREMENT


def test_a_result_of_an_unknown_type_is_refused_on_read():
    with pytest.raises(ValueError):
        read_result({"result_type": "nothing known", "quantities": []})


# (a field of what the model is shown under data, its value): the extractor's own, the
# quantities, and what identifies the measurement
@pytest.mark.parametrize("field,value", [
    ("unit", "Å"), ("frames", 101), ("observable_digest", MEASUREMENT.observable_digest),
    ("quantities", [{"name": "rmsd", "unit": "Å", "statistics": {"mean": 1.5}}])])
def test_a_model_is_shown_a_results_fields_under_data(field, value):
    shown = model_view(Observation(ok=True, summary="measured", result=MEASUREMENT))
    assert shown["data"][field] == value


def test_measurement_progress_fits_within_delivery_view():
    """Four blocks of a series' progress are said whole within a client's budget."""
    from myrmidon.analysis.series import series_progress
    from myrmidon.core.observable import Series
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    progress = series_progress(Series(time_ps=[float(t) for t in range(1001)],
                                      values=[float(t % 7) for t in range(1001)]))
    measured = MEASUREMENT.model_copy(update={"quantities": [Quantity(
        name="rmsd", unit="Å", statistics={"mean": 1.5}, progress=progress)]})
    view = delivery_view(Observation(ok=True, summary="measured", result=measured),
                         budget=DeliveryBudget(limit=8000, unit="characters"),
                         detail={"path": "observations/x.json", "sha256": "a" * 64})
    assert view["data"]["quantities"][0]["progress"] == progress.model_dump(mode="json")




def test_bounded_delivery_keeps_every_scalar_of_data_before_its_tables():
    """A result over the budget keeps each number, boolean and text entry of its data,
    however many, and shortens its tables; only a budget those entries cannot fit holds
    them to the allowance."""
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    values = {f"value_{n}": n + 0.5 for n in range(68)} | {"converged": True, "unit": "K"}
    table = [{"step": n, "temperature_k": 300.0 + n} for n in range(2000)]
    obs = Observation(ok=True, summary="inspected", table=table, **values)
    reference = {"path": "observations/x.json", "sha256": "a" * 64}
    view = delivery_view(obs, budget=DeliveryBudget(limit=4000, unit="characters"),
                         detail=reference)
    assert {k: view["data"][k] for k in values} == values
    assert (view["data"]["table"]["count"], view["detail"]["omitted_fields"]) == (2000, ["data"])
    tight = delivery_view(obs, budget=DeliveryBudget(limit=1200, unit="characters"),
                          detail=reference)
    assert tight["data"]["omitted_keys"] == len(values) + 1 - 32


@pytest.mark.parametrize("unit", ["bytes", "characters"])
def test_bounded_delivery_gives_the_longest_text_the_room_the_rest_leaves(unit):
    """One long text beside a finding is cut once, to what the budget leaves after the rest
    of the result: the kept and whole lengths are stated, and the finding, the other
    entries and the reference arrive as they are."""
    from myrmidon.core.observation import DeliveryBudget, delivered_text, delivery_view, model_view

    text = "".join(f"line {n} 氧\n" for n in range(4000))
    finding = Precondition(id="INPUT_IDENTITY_MISSING", message="missing identity",
                           details={"file": "system.itp", "note": "n" * 600})
    obs = Observation(ok=True, summary="read", findings=[finding], text=text,
                      lines=["short"] * 12)
    reference = {"path": "observations/x.json", "sha256": "a" * 64}
    budget = DeliveryBudget(limit=12_000, unit=unit)
    view = delivery_view(obs, budget=budget, detail=reference)
    full = model_view(obs)
    kept = view["cut"]["kept_chars"]
    assert budget.size(view) <= 12_000 and len(delivered_text(view)) > 9_000
    assert view["cut"] == {"field": "data.text", "kept_chars": kept, "total_chars": len(text)}
    assert view["data"]["text"] == text[:kept] and kept >= (9_000 if unit == "characters"
                                                             else 6_000)
    assert budget.size({**view, "data": {**view["data"], "text": text[:kept + 1]}}) > 12_000
    assert (view["findings"], view["data"]["lines"]) == (full["findings"], full["data"]["lines"])
    assert view["detail"] == {**reference, "omitted_fields": ["data"]}

