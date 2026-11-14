import pytest

from myrmidon.core.observable import Measurement, Observable, Quantity
from myrmidon.core.observation import Observation, failed, model_view, read_result, refused
from myrmidon.core.validation import Finding, Precondition

MEASUREMENT = Measurement.of(
    Observable(property="rmsd", target="ligand", over="production"),
    quantities=[Quantity(name="rmsd", unit="Å", statistics={"mean": 1.5})],
    frames=101, data={"unit": "Å"})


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
