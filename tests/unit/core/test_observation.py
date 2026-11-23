import pytest

from myrmidon.core.observable import Measurement, Observable, Quantity
from myrmidon.core.observation import Observation, failed, model_view, read_result, refused
from myrmidon.core.validation import Finding, Precondition

MEASUREMENT = Measurement.of(
    Observable(property="rmsd", target="ligand", over="production"),
    quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})],
    frames=101, data={"unit": "Å"})


def test_delivery_without_a_measured_budget_preserves_the_model_view():
    from myrmidon.core.observation import delivery_view

    obs = Observation(ok=True, summary='read', rows=list(range(10000)))
    assert delivery_view(obs) == model_view(obs)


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


def test_delivery_abbreviates_a_large_error_without_losing_its_code():
    from myrmidon.core.observation import DeliveryBudget, delivery_view

    obs = failed('INPUT_PARSE_FAILED', 'bad input ' * 2000, 'choose the input file')
    view = delivery_view(obs, budget=DeliveryBudget(limit=4000, unit='bytes'),
                         detail={'path': 'observations/error.json', 'sha256': 'b' * 64})
    assert view['error']['code'] == 'INPUT_PARSE_FAILED'
    assert 'detail omitted' in view['error']['message']
    assert 'error' in view['detail']['omitted_fields']
    assert view['ok'] is False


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


def test_an_observation_read_from_a_record_holds_its_typed_result():
    dumped = Observation(ok=True, summary="measured", result=MEASUREMENT).model_dump(mode="json")
    assert Observation.model_validate(dumped).result == MEASUREMENT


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


def test_what_the_ledger_keeps_of_a_measurement_is_its_view_of_the_result():
    kept = MEASUREMENT.measured()
    assert (kept["property"], kept["stage"], kept["frames"]) == ("rmsd", "production", 101)


def test_a_failure_states_its_code_and_the_move_that_changes_it():
    made = failed("THING_ABSENT", "no thing here", "give thing", log_tail="...")
    assert (made.ok, made.error.code, made.error.hint, made.log_tail) == (
        False, "THING_ABSENT", "give thing", "...")


def test_a_refusal_states_its_first_findings_id_and_the_parameters_it_needs():
    made = refused([Precondition(id="X_MISSING", message="no x", needs=["x", "y"]),
                    Finding(id="NOTED", message="noted")])
    assert (made.error.code, made.error.hint, [f.id for f in made.findings]) == (
        "X_MISSING", "set x or y", ["X_MISSING", "NOTED"])


def test_study_position_is_common_data_and_round_trips():
    changed = [{'subject': 'equilibrate', 'before': 'prepared', 'after': 'running',
                'source_event': 'ev-run'}]
    freshness = {'generated_at': '2026-01-01T00:00:00+00:00',
                 'last_event': {'event_id': 'ev-run', 'timestamp': '2025-12-31T23:59:00+00:00'},
                 'jobs': [{'job_id': '42', 'state': 'RUNNING',
                           'refresh_status': 'legacy_unknown'}]}
    obs = Observation(ok=True, summary='submitted', study='equilibrate running (job 42)',
                      changed=changed, freshness=freshness)
    shown = model_view(Observation.model_validate(obs.model_dump(mode='json')))
    assert shown['study'] == 'equilibrate running (job 42)'
    assert shown['changed'] == changed
    assert shown['freshness'] == freshness
    assert 'data' not in shown


def test_a_result_outside_a_study_has_no_position_fields():
    shown = model_view(Observation(ok=True, summary='available'))
    assert not {'study', 'changed', 'freshness'} & shown.keys()
