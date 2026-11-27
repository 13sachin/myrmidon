"""Study position follows recorded evidence, without querying execution."""

from datetime import UTC, datetime

import pytest

from myrmidon.core.observation import JobState
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.jobstore import JobRecord


def _job(state=JobState.RUNNING, **meta):
    return JobRecord(job_id='job-a', backend='scheduler', handle='42',
                     spec=JobSpec(argv=['engine'], cwd='/work'), state=state,
                     submitted_at='2026-01-01T00:00:00+00:00',
                     meta={'event_id': 'ev-submit', **meta})


def _submission():
    return ProvenanceEvent(event_id='ev-submit', tool='submit',
                           knowledge_refs=['stage:equilibrate'])


@pytest.mark.parametrize('state,expected', [
    (JobState.QUEUED, 'queued'), (JobState.RUNNING, 'running'),
    (JobState.UNKNOWN, 'unknown'),
    (JobState.COMPLETED, 'ended, not collected'),
    (JobState.FAILED, 'ended, not collected'),
    (JobState.TIMEOUT, 'ended, not collected'),
    (JobState.CANCELLED, 'ended, not collected'),
])
def test_job_state_does_not_invent_collection(state, expected):
    from myrmidon.orchestration.position import run_positions

    runs = run_positions([_submission()], [_job(state)])
    assert len(runs) == 1
    assert (runs[0].stage, runs[0].submission, runs[0].state) == (
        'equilibrate', 'ev-submit', expected)
    assert runs[0].job_id == 'job-a'
    assert runs[0].source_event == 'ev-submit'


@pytest.mark.parametrize('ok,expected', [(True, 'collected, unmeasured'),
                                       (False, 'collected, failed')])
def test_collection_outcome_is_separate_from_scheduler_state(ok, expected):
    from myrmidon.orchestration.position import run_positions

    collection = ProvenanceEvent(event_id='ev-collect', tool='collect', ok=ok,
                                 knowledge_refs=['collects:ev-submit', 'ENGINE_OUTCOME'])
    run = run_positions([_submission(), collection], [_job(JobState.COMPLETED)])[0]
    assert run.state == expected
    assert run.source_event == 'ev-collect'
    assert run.findings == ('ENGINE_OUTCOME',)


def test_runs_remain_distinct_when_a_stage_is_submitted_again():
    from myrmidon.orchestration.position import run_positions

    first = _submission()
    collection = ProvenanceEvent(event_id='ev-collect', tool='collect',
                                 knowledge_refs=['collects:ev-submit'])
    second = first.model_copy(update={'event_id': 'ev-second'})
    newer = _job().model_copy(update={'job_id': 'job-b', 'meta': {'event_id': 'ev-second'}})
    runs = run_positions([first, collection, second], [_job(JobState.COMPLETED), newer])
    assert [(r.submission, r.state) for r in runs] == [
        ('ev-submit', 'collected, unmeasured'), ('ev-second', 'running')]


def test_a_failed_preview_is_not_a_failed_run():
    from myrmidon.orchestration.position import run_positions

    refused = ProvenanceEvent(tool='preview', kind='gate_refused', ok=False,
                               knowledge_refs=['stage:equilibrate'])
    assert run_positions([refused], []) == []


def test_collection_keeps_run_identity_when_job_store_is_absent():
    from myrmidon.orchestration.position import run_positions

    collection = ProvenanceEvent(event_id='ev-collect', tool='collect',
                                 knowledge_refs=['collects:ev-submit'])
    run = run_positions([_submission(), collection], [])[0]
    assert run.submission == 'ev-submit'
    assert run.job_id is None
    assert run.state == 'collected, unmeasured'


def test_freshness_does_not_invent_backend_observation_times():
    from myrmidon.orchestration.position import view_freshness

    generated = datetime(2026, 2, 1, tzinfo=UTC)
    event = _submission()
    view = view_freshness([event], [_job(JobState.COMPLETED)], generated)
    assert view.generated_at == generated.isoformat()
    assert view.last_event.event_id == event.event_id
    assert view.last_event.timestamp == event.timestamp.isoformat()
    assert view.jobs[0].refresh_status == 'legacy_unknown'
    assert view.jobs[0].observed_at is None


def test_freshness_preserves_last_observation_and_failed_refresh_separately():
    from myrmidon.orchestration.position import view_freshness

    observed = '2026-01-01T00:01:00+00:00'
    attempt = '2026-01-01T00:02:00+00:00'
    job = _job(observed_at=observed, last_refresh_attempt_at=attempt,
               refresh_status='failed', refresh_error='scheduler unreachable',
               backend_detail='last backend response', exit_signal=9)
    fresh = view_freshness([], [job]).jobs[0]
    assert fresh.state == 'RUNNING'
    assert fresh.observed_at == observed
    assert fresh.last_refresh_attempt_at == attempt
    assert fresh.refresh_status == 'failed'
    assert fresh.refresh_error == 'scheduler unreachable'
    assert (fresh.backend_detail, fresh.exit_signal) == ('last backend response', 9)


def _prepared(ws):
    from myrmidon.core.artifacts import ArtifactRef

    source = ws.root / 'coordinates.dat'
    target = ws.root / 'run.dat'
    source.write_text('coordinates\n')
    target.write_text('run input\n')
    event = ProvenanceEvent(tool='prepare', event_id='ev-prepare',
                            inputs=[ArtifactRef.from_path(source, 'structure', root=ws.root)],
                            outputs=[ArtifactRef.from_path(target, 'run_input', root=ws.root)],
                            knowledge_refs=['stage:equilibrate'])
    ws.ledger.append(event)
    return event


def test_prepared_stage_requires_recorded_artifact_not_a_directory(ws_ctx):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    ws.stage('equilibrate')
    view = preparation_position(ws, 'equilibrate', list(ws.ledger.events()), [])
    assert view.state == 'not started'
    assert view.source_event is None
    assert not view.files


def test_prepared_stage_carries_current_files_and_source_event(ws_ctx):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    view = preparation_position(ws, 'equilibrate', list(ws.ledger.events()), [])
    assert view.state == 'prepared'
    assert view.source_event == event.event_id
    assert view.files == tuple(event.outputs)
    assert not view.stale


def test_preparation_uses_the_captured_ledger_when_another_call_finishes(ws_ctx):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    captured = list(ws.ledger.events())
    ws.ledger.append(event.model_copy(update={'event_id': 'ev-newer'}))
    view = preparation_position(ws, 'equilibrate', captured, [])
    assert view.source_event == event.event_id


@pytest.mark.parametrize('path,remove', [('coordinates.dat', False), ('run.dat', False),
                                       ('run.dat', True)])
def test_preparation_retains_history_but_exposes_changed_or_missing_bytes(ws_ctx, path, remove):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    if remove:
        (ws.root / path).unlink()
    else:
        (ws.root / path).write_text('different bytes\n')
    view = preparation_position(ws, 'equilibrate', list(ws.ledger.events()), [])
    assert view.state == 'prepared, stale'
    assert view.source_event == event.event_id
    assert view.files == tuple(event.outputs)
    assert view.stale == (path,)


def test_a_tracked_submission_does_not_become_a_preparation(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    path = ws.root / 'submitted.dat'
    path.write_text('submitted\n')
    submitted = _submission().model_copy(update={
        'outputs': [ArtifactRef.from_path(path, 'run_input', root=ws.root)]})
    ws.ledger.append(submitted)
    view = preparation_position(ws, 'equilibrate', list(ws.ledger.events()), [_job()])
    assert view.state == 'not started'
    assert not view.files


def test_failed_preparation_does_not_replace_previous_success(ws_ctx):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    ws.ledger.append(ProvenanceEvent(tool='prepare', ok=False,
                                    knowledge_refs=['stage:equilibrate']))
    view = preparation_position(ws, 'equilibrate', list(ws.ledger.events()), [])
    assert view.state == 'prepared'
    assert view.source_event == event.event_id


def _measured_run():
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.mandate import Deliverable
    from myrmidon.core.observable import Measurement

    output = ArtifactRef(path='run/trajectory.dat', sha256='a' * 64,
                         role='trajectory', size_bytes=10)
    collection = ProvenanceEvent(event_id='ev-collect', tool='collect', outputs=[output],
                                 knowledge_refs=['collects:ev-submit'])
    deliverable = Deliverable(name='motion', property='rmsd', target='solute', over='equilibrate')
    measurement = Measurement.of(deliverable.observable(),
                                 deliverable='motion', inputs=[output])
    measured = ProvenanceEvent(event_id='ev-measure', tool='measure', result=measurement,
                               inputs=[output], mandate='approved')
    return [_submission(), collection, measured], deliverable


def test_measurement_is_associated_with_the_collected_run_it_read():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    found = run_measurements(events, [d], {'approved'}, None)
    assert found == {'ev-submit': {'motion': events[-1]}}


@pytest.mark.parametrize('change', ['unapproved', 'failed', 'wrong_bytes', 'wrong_stage',
                                  'wrong_definition', 'stage_mismatch'])
def test_measurement_must_match_approval_definition_and_run_inputs(change):
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    measured = events[-1]
    if change == 'unapproved':
        measured.mandate = 'other'
    elif change == 'failed':
        measured.ok = False
    elif change == 'wrong_bytes':
        measured.inputs = [measured.inputs[0].model_copy(update={'sha256': 'b' * 64})]
        measured.result.inputs = measured.inputs
    elif change == 'wrong_stage':
        d.over = 'production'
    elif change == 'wrong_definition':
        d.target = 'other'
    else:
        measured.knowledge_refs = ['DELIVERABLE_STAGE_MISMATCH']
    assert run_measurements(events, [d], {'approved'}, None) == {}


def test_newer_unmeasured_run_keeps_earlier_measurement_distinct():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    later = _submission().model_copy(update={'event_id': 'ev-later'})
    later_collection = events[1].model_copy(update={
        'event_id': 'ev-later-collect', 'knowledge_refs': ['collects:ev-later'],
        'outputs': [events[1].outputs[0].model_copy(update={'sha256': 'b' * 64})]})
    events.extend([later, later_collection])
    assert run_measurements(events, [d], {'approved'}, None) == {
        'ev-submit': {'motion': events[2]}}


def test_ambiguous_identical_run_outputs_do_not_assign_one_measurement_to_both():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    later = _submission().model_copy(update={'event_id': 'ev-later'})
    later_collection = events[1].model_copy(update={
        'event_id': 'ev-later-collect', 'knowledge_refs': ['collects:ev-later']})
    events[2:2] = [later, later_collection]
    assert run_measurements(events, [d], {'approved'}, None) == {}


def test_measured_run_still_exposes_unmet_deliverables_and_unassessed_sufficiency():
    from myrmidon.core.mandate import Deliverable
    from myrmidon.orchestration.position import run_measurements, run_positions

    events, d = _measured_run()
    missing = Deliverable(name='energy', property='potential_energy', over='equilibrate')
    deliverables = [d, missing]
    measurements = run_measurements(events, deliverables, {'approved'}, None)
    run = run_positions(events, [_job(JobState.COMPLETED)], measurements, deliverables)[0]
    assert run.state == 'measured, deliverables incomplete'
    assert run.measured == ('motion',)
    assert run.unmet == ('energy',)
    assert run.sufficiency == 'not assessed'
    assert run.source_event == 'ev-measure'


def test_measured_does_not_claim_scientific_sufficiency():
    from myrmidon.orchestration.position import run_measurements, run_positions

    events, d = _measured_run()
    measurements = run_measurements(events, [d], {'approved'}, None)
    run = run_positions(events, [_job(JobState.COMPLETED)], measurements, [d])[0]
    assert run.state == 'measured'
    assert run.measured == ('motion',)
    assert not run.unmet
    assert run.sufficiency == 'not assessed'


@pytest.mark.parametrize('fresh_join', [True, False])
@pytest.mark.parametrize('first_ok', [True, False])
def test_measurement_over_continued_segments_belongs_to_one_run(fresh_join, first_ok):
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    first_collection = events[1].model_copy(update={'ok': first_ok})
    continued = _submission().model_copy(update={
        'event_id': 'ev-continued', 'params': {'continue_run': True}})
    continued_output = events[1].outputs[0].model_copy(update={
        'path': 'continued/trajectory.dat', 'sha256': 'b' * 64})
    final_collection = events[1].model_copy(update={
        'event_id': 'ev-final', 'knowledge_refs': ['collects:ev-continued'],
        'outputs': [continued_output]})
    measurement = events[-1].model_copy(deep=True)
    measurement.inputs = [*first_collection.outputs, continued_output]
    measurement.result.inputs = measurement.inputs
    if fresh_join:
        measurement.knowledge_refs = ['joins:ev-submit', 'joins:ev-continued']
    history = [events[0], first_collection, continued, final_collection, measurement]
    assert run_measurements(history, [d], {'approved'}, None) == {
        'ev-continued': {'motion': measurement}}


def test_measurement_cannot_use_collection_with_changed_receipt_inputs():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    events[1].knowledge_refs.append('RECEIPT_INPUT_CHANGED')
    assert run_measurements(events, [d], {'approved'}, None) == {}


def test_reading_only_old_segment_does_not_measure_an_extended_run():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    continued = _submission().model_copy(update={
        'event_id': 'ev-continued', 'params': {'continue_run': True}})
    final_collection = events[1].model_copy(update={
        'event_id': 'ev-final', 'knowledge_refs': ['collects:ev-continued'],
        'outputs': [events[1].outputs[0].model_copy(update={
            'path': 'continued/trajectory.dat', 'sha256': 'b' * 64})]})
    events[2:2] = [continued, final_collection]
    assert run_measurements(events, [d], {'approved'}, None) == {}


@pytest.mark.parametrize('change,status,reason', [
    ('definition', 'stale', 'definition changed'),
    ('stage', 'stale', 'stage changed'),
    ('approval', 'not approved', 'approved mandate'),
    ('removed', 'not in current mandate', 'no current deliverable'),
    ('identity', 'run unresolved', 'input identity'),
    ('legacy', 'definition unknown', 'definition digest'),
])
def test_historical_measurements_remain_visible_when_not_current(change, status, reason):
    from myrmidon.orchestration.position import measurement_positions

    events, d = _measured_run()
    deliverables = [d]
    if change == 'definition':
        d.target = 'other'
    elif change == 'stage':
        d.over = 'production'
    elif change == 'approval':
        events[-1].mandate = 'previous'
    elif change == 'removed':
        deliverables = []
    elif change == 'identity':
        events[-1].inputs = []
    else:
        events[-1].measured = events[-1].result.measured()
        events[-1].measured.pop('observable_digest')
        events[-1].result = None
    views = measurement_positions(events, deliverables, {'approved'}, None)
    assert len(views) == 1
    assert views[0].event.event_id == 'ev-measure'
    assert views[0].deliverable == 'motion'
    assert views[0].stage == 'equilibrate'
    assert views[0].status == status
    assert reason in views[0].reason


def test_changed_measurement_input_retains_evidence_but_is_stale(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.orchestration.position import measurement_positions, run_measurements

    ws = ws_ctx.workspace
    events, d = _measured_run()
    path = ws.root / 'trajectory.dat'
    path.write_text('original\n')
    artifact = ArtifactRef.from_path(path, 'trajectory', root=ws.root)
    events[1].outputs = [artifact]
    events[-1].inputs = [artifact]
    events[-1].result.inputs = [artifact]
    path.write_text('changed\n')
    view = measurement_positions(events, [d], {'approved'}, None, ws=ws)[0]
    assert view.status == 'stale'
    assert 'trajectory.dat' in view.reason
    assert view.submission == 'ev-submit'
    assert view.event is events[-1]
    assert run_measurements(events, [d], {'approved'}, None, ws=ws) == {}


def _built_system(ws, directory=""):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.manifest import FileRead, Manifest, write_atomically

    root = ws.root / directory
    root.mkdir(parents=True, exist_ok=True)
    top, structure = root / 'system.top', root / 'system.gro'
    top.write_text('topology\n')
    structure.write_text('coordinates\n')
    outputs = [ArtifactRef.from_path(top, 'topology', root=ws.root),
               ArtifactRef.from_path(structure, 'structure', root=ws.root)]
    manifest = Manifest(n_atoms=24, files=[FileRead(role=a.role, path=ws.resolve(a.path).name,
                                                  sha256=a.sha256) for a in outputs]).sealed()
    write_atomically(top.with_name(top.name + '.system.json'), manifest)
    event = ProvenanceEvent(tool='assemble', outputs=outputs)
    ws.ledger.append(event)
    return event


def test_system_position_uses_recorded_files_and_existing_manifest(ws_ctx):
    from myrmidon.orchestration.position import system_position

    ws = ws_ctx.workspace
    event = _built_system(ws)
    view = system_position(ws, list(ws.ledger.events()))
    assert view.state == 'built'
    assert view.n_atoms == 24
    assert view.manifest_status == 'resolved'
    assert view.source_event == event.event_id


@pytest.mark.parametrize('change', ['coordinates', 'manifest', 'missing_manifest'])
def test_system_position_exposes_stale_or_unresolved_system_evidence(ws_ctx, change):
    from myrmidon.orchestration.position import system_position

    ws = ws_ctx.workspace
    event = _built_system(ws)
    if change == 'coordinates':
        (ws.root / 'system.gro').write_text('changed\n')
    elif change == 'manifest':
        (ws.root / 'system.top.system.json').write_text('bad JSON\n')
    else:
        (ws.root / 'system.top.system.json').unlink()
    view = system_position(ws, list(ws.ledger.events()))
    assert view.source_event == event.event_id
    if change == 'coordinates':
        assert view.state == 'built, stale'
        assert view.stale == ('system.gro',)
    else:
        assert view.manifest_status == 'unresolved'
        assert view.n_atoms is None


def test_unrecorded_system_files_cannot_establish_built_state(ws_ctx):
    from myrmidon.orchestration.position import system_position

    ws = ws_ctx.workspace
    _built_system(ws)
    view = system_position(ws, [])
    assert view.state == 'not built'
    assert view.source_event is None


def test_system_manifest_paths_are_relative_to_topology_not_workspace(ws_ctx):
    from myrmidon.orchestration.position import system_position

    ws = ws_ctx.workspace
    _built_system(ws, 'preparation/system')
    view = system_position(ws, list(ws.ledger.events()))
    assert view.state == 'built'
    assert not view.stale
    assert view.manifest_status == 'resolved'


@pytest.mark.parametrize("transformed", [False, True])
def test_preparation_spine_uses_typed_evidence_and_retains_molecular_state(ws_ctx, transformed):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import PreparedForm, SelectedLigand, StructurePreparation
    from myrmidon.orchestration.position import preparation_spine

    ws = ws_ctx.workspace
    paths = [ws.root / 'selected-one.pdb', ws.root / 'selected-two.pdb']
    for i, path in enumerate(paths):
        path.write_text(f'component {i}\n')
    outputs = [ArtifactRef.from_path(p, 'structure', root=ws.root) for p in paths]
    fetched = ProvenanceEvent(tool='obtain', result=StructurePreparation(phase='fetched'),
                               outputs=outputs)
    selected = ProvenanceEvent(tool='choose', outputs=outputs, result=StructurePreparation(
        phase='selected', chains=['A'], kept={'ion': 1}, ligands=[
            SelectedLigand(label=f'copy-{i}', path=a.path, sha256=a.sha256)
            for i, a in enumerate(outputs)]))
    prepared = ProvenanceEvent(tool='parameterise', inputs=outputs[:1],
                               result=PreparedForm(molecule='component', hydrogens=8,
                                                   net_charge=1, mode='keep'))
    events = [fetched, selected]
    if transformed:
        changed = ws.root / 'transformed.pdb'
        changed.write_text('transformed first component\n')
        ref = ArtifactRef.from_path(changed, 'structure', root=ws.root)
        events.append(ProvenanceEvent(tool='transform', inputs=outputs[:1], outputs=[ref]))
        prepared.inputs = [ref]
    events.append(prepared)
    for event in events:
        ws.ledger.append(event)
    view = preparation_spine(ws, events)
    assert view.fetched.event.event_id == fetched.event_id
    assert view.selected.event.event_id == selected.event_id
    assert view.selected.event.result.chains == ['A']
    assert [lig.state for lig in view.ligands] == ['parametrised', 'not parametrised']
    assert view.ligands[0].form.net_charge == 1
    assert view.ligands[0].form.hydrogens == 8
    assert view.ligands[0].source_event == prepared.event_id
    paths[0].write_text('changed selection\n')
    stale = preparation_spine(ws, events)
    assert stale.selected.state == 'selected, stale'
    assert stale.ligands[0].state == 'parametrised, stale'


def test_preparation_spine_does_not_guess_from_untyped_structure_outputs(ws_ctx):
    from myrmidon.orchestration.position import preparation_spine

    view = preparation_spine(ws_ctx.workspace, list(ws_ctx.workspace.ledger.events()))
    assert view.fetched is None
    assert view.selected is None
    assert view.ligands == ()


@pytest.mark.parametrize('collected', [False, True])
def test_prepared_forms_are_visible_without_a_recorded_selection(ws_ctx, collected):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.orchestration.position import preparation_spine

    ws = ws_ctx.workspace
    path = ws.root / 'supplied.pdb'
    path.write_text('supplied component\n')
    artifact = ArtifactRef.from_path(path, 'structure', root=ws.root)
    form = PreparedForm(molecule='component', hydrogens=6, net_charge=-1, mode='keep')
    source = ProvenanceEvent(tool='prepare', inputs=[artifact],
                             result=None if collected else form)
    events = [source]
    if collected:
        events.append(ProvenanceEvent(tool='collect', result=form,
                                      knowledge_refs=[f'collects:{source.event_id}']))
    for event in events:
        ws.ledger.append(event)
    view = preparation_spine(ws, events)
    assert view.selected is None
    assert not view.ligands
    assert len(view.forms) == 1
    assert view.forms[0].form == form
    assert view.forms[0].source_event == events[-1].event_id
    assert view.forms[0].state == 'parametrised'
    path.write_text('changed supplied component\n')
    assert preparation_spine(ws, events).forms[0].state == 'parametrised, stale'


def test_receipt_invalid_preparation_cannot_establish_a_prepared_form(ws_ctx):
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.orchestration.position import preparation_spine

    source = ProvenanceEvent(tool='prepare')
    collection = ProvenanceEvent(tool='collect', knowledge_refs=[
        f'collects:{source.event_id}', 'RECEIPT_INPUT_CHANGED'],
        result=PreparedForm(molecule='component', hydrogens=6, net_charge=0, mode='keep'))
    for event in [source, collection]:
        ws_ctx.workspace.ledger.append(event)
    view = preparation_spine(ws_ctx.workspace, [source, collection])
    assert not view.forms


@pytest.mark.parametrize('recorded,current,state', [
    ('same', 'same', 'prepared'),
    ('earlier', 'current', 'prepared, stale'),
    (None, 'current', 'prepared, mandate identity not recorded'),
])
def test_preparation_identity_is_compared_without_erasing_its_artifacts(
        ws_ctx, recorded, current, state):
    from myrmidon.core.evidence import StagePreparation
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    if recorded:
        event.result = StagePreparation(stage='equilibrate', mandate_digest=recorded)
        event.event_id = 'ev-bound-preparation'
        ws.ledger.append(event)
    view = preparation_position(ws, 'equilibrate', list(ws.ledger.events()), [],
                                mandate_digest=current)
    assert view.state == state
    assert view.files == tuple(event.outputs)
    assert view.source_event == event.event_id
    assert view.mandate_digest == recorded


def test_whole_study_position_has_no_invented_preparation_or_new_event(ws_ctx):
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    before = list(ws.ledger.events())
    view = position(ws)
    assert 'system not built' in view.study
    assert 'mandate not written' in view.study
    assert 'selection not recorded' in view.study
    assert list(ws.ledger.events()) == before
    assert view.workspace == str(ws.root.resolve())
    assert view.freshness.last_event.event_id == before[-1].event_id


def test_whole_study_position_reads_mandate_stages_without_polling(ws_ctx, monkeypatch):
    from myrmidon.core.mandate import Mandate, Method, Stage, write_mandate
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    write_mandate(ws, Mandate(question='Study motion', method=Method(stages=[
        Stage(name='equilibrate', kind='dynamics', ensemble='NVT',
              temperature_k=300, steps=100)])))
    ws.ledger.append(_submission())
    store = open_jobstore(ws)
    job_id = store.add('scheduler', '42', _job().spec, meta={'event_id': 'ev-submit'})
    store.update(job_id, JobState.RUNNING)

    def forbidden(*args, **kwargs):
        pytest.fail('a position view must not refresh execution')

    monkeypatch.setattr('myrmidon.execution.jobs.refresh', forbidden)
    view = position(ws)
    assert f'equilibrate running (job {job_id})' in view.study
    assert view.stages[0].runs[0].submission == 'ev-submit'
    assert view.freshness.jobs[0].refresh_status == 'legacy_unknown'
    assert 'mandate needs input' in view.study


def test_whole_study_position_retains_preparation_after_mandate_change(ws_ctx):
    from myrmidon.core.evidence import StagePreparation
    from myrmidon.core.mandate import Mandate, Method, Stage, write_mandate
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    mandate = write_mandate(ws, Mandate(question='Study motion', method=Method(stages=[
        Stage(name='equilibrate', kind='dynamics', ensemble='NVT',
              temperature_k=300, steps=100)])))
    event = _prepared(ws)
    event.result = StagePreparation(stage='equilibrate', mandate_digest=mandate.digest)
    event.event_id = 'ev-bound-preparation'
    ws.ledger.append(event)
    assert position(ws).stages[0].state == 'prepared'
    write_mandate(ws, mandate.model_copy(update={'question': 'Changed study question'}))
    view = position(ws)
    assert view.stages[0].state == 'prepared, stale'
    assert view.stages[0].preparation.files == tuple(event.outputs)


def test_position_changes_ignore_freshness_and_unrelated_ledger_events(ws_ctx):
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    before = position(ws)
    ws.ledger.append(ProvenanceEvent(tool='read_notes', kind='observe'))
    after = position(ws)
    assert before.freshness != after.freshness
    assert position_changes(before, after) == []


def test_position_changes_name_the_subject_and_its_source_event(ws_ctx):
    from myrmidon.core.evidence import StructurePreparation
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    before = position(ws)
    event = ProvenanceEvent(tool='obtain', result=StructurePreparation(phase='fetched'))
    ws.ledger.append(event)
    after = position(ws)
    changes = position_changes(before, after)
    assert [change.model_dump() for change in changes] == [{
        'subject': 'structure', 'before': 'not recorded', 'after': 'fetched',
        'source_event': event.event_id}]


def test_position_changes_do_not_compare_different_workspaces(ws_ctx):
    from dataclasses import replace

    from myrmidon.orchestration.position import position, position_changes

    after = position(ws_ctx.workspace)
    before = replace(after, workspace='/another/study')
    assert position_changes(before, after) == []
    assert position_changes(None, after) == []


def _position_mandate(ws):
    from myrmidon.core.mandate import Mandate, Method, Stage, write_mandate

    return write_mandate(ws, Mandate(question='Study motion', method=Method(stages=[
        Stage(name='equilibrate', kind='dynamics', ensemble='NVT',
              temperature_k=300, steps=100)])))


def test_blocked_stage_preserves_the_preparation_and_exact_refusal(ws_ctx):
    from myrmidon.core.observation import ToolError
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    _position_mandate(ws)
    prepared = _prepared(ws)
    error = ToolError(code='RESOURCE_LIMIT', message='requested 8; available 4')
    refused = ProvenanceEvent(tool='submit', ok=False, kind='gate_refused',
                               params={'stage': 'equilibrate'}, error=error)
    ws.ledger.append(refused)
    view = position(ws)
    assert view.stages[0].blocked == error
    assert 'blocked (RESOURCE_LIMIT: requested 8; available 4)' in view.study
    assert view.stages[0].preparation.source_event == prepared.event_id
    assert not view.stages[0].runs


def test_failed_preview_does_not_invent_failed_execution(ws_ctx):
    from myrmidon.core.observation import ToolError
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    _position_mandate(ws)
    ws.ledger.append(ProvenanceEvent(tool='preview', ok=False, kind='observe',
                                    params={'stage': 'equilibrate', 'preview': True},
                                    error=ToolError(code='INPUT_MISSING', message='input absent')))
    stage = position(ws).stages[0]
    assert stage.state.startswith('not started; blocked')
    assert not stage.runs


def test_new_preparation_clears_earlier_blocked_call(ws_ctx):
    from myrmidon.core.observation import ToolError
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    _position_mandate(ws)
    ws.ledger.append(ProvenanceEvent(tool='prepare', ok=False, params={'stage': 'equilibrate'},
                                    error=ToolError(code='INPUT_MISSING', message='input absent')))
    _prepared(ws)
    stage = position(ws).stages[0]
    assert stage.blocked is None
    assert stage.state.startswith('prepared')
    assert 'blocked' not in stage.state


def test_switching_position_display_does_not_reintroduce_preparation_as_progress(ws_ctx):
    from myrmidon.core.mandate import MANDATE_FILE
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    _position_mandate(ws)
    before = position(ws)
    (ws.root / MANDATE_FILE).unlink()
    after = position(ws)
    changes = position_changes(before, after)
    assert {c.subject for c in changes} == {'mandate', 'equilibrate'}
    removed = next(c for c in changes if c.subject == 'equilibrate')
    assert removed.after == 'removed from mandate'


def test_a_changed_mandate_is_a_semantic_change_even_when_status_stays_needs_input(ws_ctx):
    from myrmidon.core.mandate import write_mandate
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    mandate = _position_mandate(ws)
    before = position(ws)
    write_mandate(ws, mandate.model_copy(update={'question': 'A different question'}))
    after = position(ws)
    changes = position_changes(before, after)
    assert any(c.subject == 'mandate' for c in changes)


def test_rewriting_identical_preparation_is_not_semantic_progress(ws_ctx):
    from myrmidon.core.evidence import StructurePreparation
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    event = ProvenanceEvent(tool='obtain', result=StructurePreparation(phase='fetched'))
    ws.ledger.append(event)
    before = position(ws)
    ws.ledger.append(event.model_copy(update={'event_id': 'ev-identical'}))
    assert position_changes(before, position(ws)) == []


def test_new_structure_bytes_are_a_change_even_with_the_same_preparation_label(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import StructurePreparation
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    path = ws.root / 'structure.pdb'
    path.write_text('first structure\n')
    first = ProvenanceEvent(tool='obtain', result=StructurePreparation(phase='fetched'),
                            outputs=[ArtifactRef.from_path(path, 'structure', root=ws.root)])
    ws.ledger.append(first)
    before = position(ws)
    path.write_text('second structure\n')
    second = first.model_copy(update={'event_id': 'ev-new-structure', 'outputs': [
        ArtifactRef.from_path(path, 'structure', root=ws.root)]})
    ws.ledger.append(second)
    changed = position_changes(before, position(ws))
    assert len(changed) == 1
    assert changed[0].subject == 'structure'
    assert changed[0].source_event == second.event_id
    assert changed[0].before == changed[0].after == 'fetched'


@pytest.mark.parametrize('tool,params', [('file_write', {'path': 'notes.txt', 'content': 'notes'}),
                                       ('file_write', {})])
def test_a_result_carries_what_changed_and_not_the_whole_position(ws_ctx, tool, params):
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY

    obs = REGISTRY.call(tool, ws_ctx, params)
    shown = model_view(obs)
    assert shown['study']
    assert shown['freshness']['last_event']['event_id'] == list(
        ws_ctx.workspace.ledger.events())[-1].event_id
    assert 'study_position' not in shown.get('data', {})
    assert not any(f.id == 'STUDY_VIEW_FAILED' for f in obs.findings)


def test_a_result_names_the_stage_its_call_changed(ws_ctx, nvt_system):
    from myrmidon.core.tool import REGISTRY

    obs = REGISTRY.call('stage_prepare', ws_ctx, {'stage': 'nvt',
                                                  'structure': nvt_system['structure']})
    assert [change.subject for change in obs.changed] == ['nvt']


def test_a_question_already_in_the_inbox_is_not_written_again(ws_ctx):
    from myrmidon.core.observation import Observation
    from myrmidon.core.tool import WAITING
    from myrmidon.core.validation import Finding
    from myrmidon.orchestration.position import told_researcher
    from myrmidon.orchestration.spool import Inbox

    waits = Observation(ok=False, summary='waits', failure=WAITING, findings=[
        Finding(id='CHOICE_OPEN', message='Which shade?', details={'choice': 'shade:a'})])
    told_researcher(ws_ctx.workspace, waits)
    told_researcher(ws_ctx.workspace, waits)
    assert len(Inbox(ws_ctx.workspace.root).notices()) == 1


def test_study_open_carries_the_position(ws_ctx):
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY

    shown = model_view(REGISTRY.call('study_open', ws_ctx, {}))
    assert 'preparation' in shown['data']['study_position']


def test_registered_result_outside_study_has_no_study_position(ctx):
    from myrmidon.core.observation import model_view
    from myrmidon.core.tool import REGISTRY

    obs = REGISTRY.call('doctor', ctx, {})
    shown = model_view(obs)
    assert not {'study', 'changed', 'freshness'} & shown.keys()
    assert 'study_position' not in shown.get('data', {})


def test_study_creation_finalizes_the_new_workspace(ctx):
    from myrmidon.core.tool import REGISTRY

    obs = REGISTRY.call('study_create', ctx, {'name': 'created', 'description': 'test'})
    assert obs.ok and obs.study
    assert obs.freshness.last_event.event_id == obs.provenance_id
    assert obs.changed == []


def test_finalization_preserves_a_result_when_position_read_fails(ws_ctx, monkeypatch):
    from myrmidon.core.tool import REGISTRY

    def broken(*args):
        raise OSError('position unavailable')

    monkeypatch.setattr('myrmidon.orchestration.position.position', broken)
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'written'})
    assert obs.ok and obs.provenance_id
    assert (ws_ctx.workspace.root / 'notes.txt').read_text() == 'written'
    assert any(f.id == 'STUDY_VIEW_FAILED' for f in obs.findings)


def test_position_details_keep_distinct_runs_and_measurement_reasons(ws_ctx):
    from dataclasses import replace

    from myrmidon.orchestration.position import (
        MeasurementPosition,
        PreparationPosition,
        RunPosition,
        StagePosition,
        position,
        position_details,
    )

    events, _ = _measured_run()
    measured = MeasurementPosition(events[-1], 'motion', 'equilibrate', 'stale',
                                   'definition changed', 'first')
    runs = (RunPosition('equilibrate', 'first', 'measured', 'ev-measure'),
            RunPosition('equilibrate', 'extension', 'collected, unmeasured', 'ev-extension',
                        continues=True),
            RunPosition('equilibrate', 'new', 'running', 'ev-new', job_id='job-new'))
    stage = StagePosition('equilibrate', 'running', 'ev-new',
                          PreparationPosition('equilibrate', 'prepared'), runs, (measured,))
    view = replace(position(ws_ctx.workspace), stages=(stage,), measurements=(measured,))
    details = position_details(view)
    groups = details['stages'][0]['runs']
    assert [group['run'] for group in groups] == ['first', 'new']
    assert [r['submission'] for r in groups[0]['segments']] == ['first', 'extension']
    record = details['measurements'][0]
    assert record['source_event'] == 'ev-measure'
    assert record['status'] == 'stale'
    assert record['reason'] == 'definition changed'
    assert record['evidence']['observable_digest'] == events[-1].result.observable_digest


def test_finalized_change_names_the_call_that_changed_the_study(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import StructurePreparation
    from myrmidon.core.tool import REGISTRY

    ws = ws_ctx.workspace
    path = ws.root / 'structure.pdb'
    path.write_text('original\n')
    ws.ledger.append(ProvenanceEvent(tool='obtain', result=StructurePreparation(phase='fetched'),
                                    outputs=[ArtifactRef.from_path(
                                        path, 'structure', root=ws.root)]))
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'structure.pdb', 'content': 'changed'})
    assert obs.ok
    assert obs.changed
    assert all(change.source_event == obs.provenance_id for change in obs.changed)


def test_switching_workspace_finalizes_only_the_new_study(ws_ctx):
    from myrmidon.core.evidence import StructurePreparation
    from myrmidon.core.tool import REGISTRY

    previous = ws_ctx.workspace
    previous.ledger.append(ProvenanceEvent(tool='choose', result=StructurePreparation(
        phase='selected', chains=['A'])))
    obs = REGISTRY.call('study_create', ws_ctx, {'name': 'second', 'description': 'another study'})
    assert obs.ok
    assert ws_ctx.workspace.root != previous.root
    assert 'selection not recorded' in obs.study
    assert obs.changed == []
    assert obs.freshness.last_event.event_id == obs.provenance_id


def test_after_position_failure_returns_original_action_result(ws_ctx, monkeypatch):
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration import position as positions

    original = positions.position
    calls = 0

    def read(ws):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError('after-state unreadable')
        return original(ws)

    monkeypatch.setattr(positions, 'position', read)
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'notes.txt', 'content': 'recorded'})
    assert obs.ok and obs.provenance_id
    assert obs.study is None
    assert obs.error is None
    assert (ws_ctx.workspace.root / 'notes.txt').read_text() == 'recorded'
    assert any(f.id == 'STUDY_VIEW_FAILED' and 'after-state unreadable' in f.message
               for f in obs.findings)


@pytest.mark.parametrize('preview,refuse', [(True, False), (True, True), (False, True)])
def test_real_position_finalizer_covers_gate_and_preview_returns(ws_ctx, preview, refuse):
    from tests.unit.core.test_tool import _budget, _registry

    from myrmidon.orchestration.position import finalize_result

    ws_ctx.person = None
    reg = _registry(_budget if refuse else lambda *args: ([], []))
    reg.result_finalizer = finalize_result
    obs = reg.call('spend', ws_ctx, {'preview': preview})
    assert obs.study
    assert obs.ok == (not refuse)
    assert obs.freshness.last_event.event_id == obs.provenance_id
    assert not any(f.id == 'STUDY_VIEW_FAILED' for f in obs.findings)


def test_unrecorded_result_still_has_position_without_appending_an_event(ws_ctx):
    from myrmidon.core.tool import REGISTRY

    before = list(ws_ctx.workspace.ledger.events())
    obs = REGISTRY.call('session_summary', ws_ctx, {'since': 'all'})
    assert obs.ok and obs.study
    assert obs.provenance_id is None
    assert obs.changed == []
    assert list(ws_ctx.workspace.ledger.events()) == before


def test_measurement_from_another_approved_mandate_is_historical_not_current():
    from myrmidon.core.mandate import Mandate
    from myrmidon.orchestration.position import measurement_positions, run_measurements

    events, d = _measured_run()
    current = Mandate(question='Current study', deliverables=[d], digest='current')
    view = measurement_positions(events, [d], {'approved', 'current'}, None, current)[0]
    assert view.status == 'stale'
    assert 'mandate identity' in view.reason
    assert view.submission == 'ev-submit'
    assert run_measurements(events, [d], {'approved', 'current'}, None, current) == {}


def test_collected_run_history_preserves_the_engine_failure_message():
    from myrmidon.core.observation import ToolError
    from myrmidon.orchestration.position import run_positions

    error = ToolError(code='ENGINE_FAILED', message='iteration did not converge')
    collection = ProvenanceEvent(tool='collect', ok=False, error=error,
                                 knowledge_refs=['collects:ev-submit'])
    run = run_positions([_submission(), collection], [_job(JobState.FAILED)])[0]
    assert run.error == error
