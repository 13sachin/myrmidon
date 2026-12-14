"""Study position follows recorded evidence, without querying execution."""


import pytest

from myrmidon.core.observation import JobState
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.execution.backend import JobSpec
from myrmidon.execution.jobstore import JobRecord
from myrmidon.orchestration.position import LedgerView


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

    runs = run_positions(LedgerView([_submission()]), [_job(state)])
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
    run = run_positions(LedgerView([_submission(), collection]), [_job(JobState.COMPLETED)])[0]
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
    runs = run_positions(LedgerView([first, collection, second]), [_job(JobState.COMPLETED), newer])
    assert [(r.submission, r.state) for r in runs] == [
        ('ev-submit', 'collected, unmeasured'), ('ev-second', 'running')]


def test_a_failed_preview_is_not_a_failed_run():
    from myrmidon.orchestration.position import run_positions

    refused = ProvenanceEvent(tool='preview', kind='gate_refused', ok=False,
                               knowledge_refs=['stage:equilibrate'])
    assert run_positions(LedgerView([refused]), []) == []


def test_collection_keeps_run_identity_when_job_store_is_absent():
    from myrmidon.orchestration.position import run_positions

    collection = ProvenanceEvent(event_id='ev-collect', tool='collect',
                                 knowledge_refs=['collects:ev-submit'])
    run = run_positions(LedgerView([_submission(), collection]), [])[0]
    assert run.submission == 'ev-submit'
    assert run.job_id is None
    assert run.state == 'collected, unmeasured'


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
    view = preparation_position(ws, 'equilibrate', LedgerView.read(ws), [])
    assert view.state == 'not started'
    assert view.source_event is None
    assert not view.files


def test_prepared_stage_carries_current_files_and_source_event(ws_ctx):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    view = preparation_position(ws, 'equilibrate', LedgerView.read(ws), [])
    assert view.state == 'prepared'
    assert view.source_event == event.event_id
    assert view.files == tuple(event.outputs)
    assert not view.stale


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
    view = preparation_position(ws, 'equilibrate', LedgerView.read(ws), [])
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
    view = preparation_position(ws, 'equilibrate', LedgerView.read(ws), [_job()])
    assert view.state == 'not started'
    assert not view.files


def test_failed_preparation_does_not_replace_previous_success(ws_ctx):
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    ws.ledger.append(ProvenanceEvent(tool='prepare', ok=False,
                                    knowledge_refs=['stage:equilibrate']))
    view = preparation_position(ws, 'equilibrate', LedgerView.read(ws), [])
    assert view.state == 'prepared'
    assert view.source_event == event.event_id


def _measured_run():
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observable import Measurement, Observable, StateRef

    output = ArtifactRef(path='run/trajectory.dat', sha256='a' * 64,
                         role='trajectory', size_bytes=10)
    collection = ProvenanceEvent(event_id='ev-collect', tool='collect', outputs=[output],
                                 knowledge_refs=['collects:ev-submit'])
    deliverable = Observable(property='rmsd', target='solute', over='equilibrate',
                             reference_state=StateRef(kind='stage_start', stage='equilibrate'))
    measurement = Measurement.of(deliverable.model_copy(), deliverable='motion',
                                 inputs=[output])
    measured = ProvenanceEvent(event_id='ev-measure', tool='measure', result=measurement,
                               inputs=[output], mandate='approved')
    return [_submission(), collection, measured], deliverable


def test_measurement_is_associated_with_the_collected_run_it_read():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    found = run_measurements(events, {'motion': d}, {'approved'}, None)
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
    assert run_measurements(events, {'motion': d}, {'approved'}, None) == {}


def test_newer_unmeasured_run_keeps_earlier_measurement_distinct():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    later = _submission().model_copy(update={'event_id': 'ev-later'})
    later_collection = events[1].model_copy(update={
        'event_id': 'ev-later-collect', 'knowledge_refs': ['collects:ev-later'],
        'outputs': [events[1].outputs[0].model_copy(update={'sha256': 'b' * 64})]})
    events.extend([later, later_collection])
    assert run_measurements(events, {'motion': d}, {'approved'}, None) == {
        'ev-submit': {'motion': events[2]}}


def test_ambiguous_identical_run_outputs_do_not_assign_one_measurement_to_both():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    later = _submission().model_copy(update={'event_id': 'ev-later'})
    later_collection = events[1].model_copy(update={
        'event_id': 'ev-later-collect', 'knowledge_refs': ['collects:ev-later']})
    events[2:2] = [later, later_collection]
    assert run_measurements(events, {'motion': d}, {'approved'}, None) == {}


def test_measured_run_still_exposes_unmet_deliverables_and_unassessed_sufficiency():
    from myrmidon.core.observable import Observable
    from myrmidon.orchestration.position import run_measurements, run_positions

    events, d = _measured_run()
    missing = Observable(property='potential_energy', over='equilibrate')
    deliverables = {'motion': d, 'energy': missing}
    measurements = run_measurements(events, deliverables, {'approved'}, None)
    run = run_positions(LedgerView(events), [_job(JobState.COMPLETED)], measurements,
                        deliverables)[0]
    assert run.state == 'measured, deliverables incomplete'
    assert run.measured == ('motion',)
    assert run.unmet == ('energy',)
    assert run.sufficiency == 'not assessed'
    assert run.source_event == 'ev-measure'


def test_measured_does_not_claim_scientific_sufficiency():
    from myrmidon.orchestration.position import run_measurements, run_positions

    events, d = _measured_run()
    measurements = run_measurements(events, {'motion': d}, {'approved'}, None)
    run = run_positions(LedgerView(events), [_job(JobState.COMPLETED)], measurements,
                        {'motion': d})[0]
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
    assert run_measurements(history, {'motion': d}, {'approved'}, None) == {
        'ev-continued': {'motion': measurement}}


def test_measurement_cannot_use_collection_with_changed_receipt_inputs():
    from myrmidon.orchestration.position import run_measurements

    events, d = _measured_run()
    events[1].knowledge_refs.append('RECEIPT_INPUT_CHANGED')
    assert run_measurements(events, {'motion': d}, {'approved'}, None) == {}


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
    assert run_measurements(events, {'motion': d}, {'approved'}, None) == {}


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
    deliverables = {'motion': d}
    if change == 'definition':
        d.target = 'other'
    elif change == 'stage':
        d.over = 'production'
    elif change == 'approval':
        events[-1].mandate = 'previous'
    elif change == 'removed':
        deliverables = {}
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


def test_a_scripts_own_measurements_stand_for_no_deliverable():
    from myrmidon.orchestration.position import measurement_positions

    events, d = _measured_run()
    script = ProvenanceEvent(event_id='ev-script', tool='script_run', kind='call',
                             measured={'measurements': [{'name': 'motion', 'stage':
                                                         'equilibrate'}]})
    views = measurement_positions([*events, script], {'motion': d}, {'approved'}, None)
    assert [v.event.event_id for v in views] == ['ev-measure']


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
    view = measurement_positions(events, {'motion': d}, {'approved'}, None, ws=ws)[0]
    assert view.status == 'stale'
    assert 'trajectory.dat' in view.reason
    assert view.submission == 'ev-submit'
    assert view.event is events[-1]
    assert run_measurements(events, {'motion': d}, {'approved'}, None, ws=ws) == {}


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


# (the key the preparation's event recorded its identity under, as a ledger written before
# the protocol was the identity has it; that identity; the protocol's now; the state)
@pytest.mark.parametrize('key,recorded,current,state', [
    ('protocol_digest', 'same', 'same', 'prepared'),
    ('protocol_digest', 'earlier', 'current', 'prepared, stale'),
    ('mandate_digest', 'earlier', 'current', 'prepared, stale'),
    (None, None, 'current', 'prepared, protocol identity not recorded'),
])
def test_preparation_identity_is_compared_without_erasing_its_artifacts(
        ws_ctx, key, recorded, current, state):
    from myrmidon.core.evidence import StagePreparation
    from myrmidon.orchestration.position import preparation_position

    ws = ws_ctx.workspace
    event = _prepared(ws)
    if recorded:
        event.result = StagePreparation.model_validate({'stage': 'equilibrate', key: recorded})
        event.event_id = 'ev-bound-preparation'
        ws.ledger.append(event)
    view = preparation_position(ws, 'equilibrate', LedgerView.read(ws), [],
                                protocol_digest=current)
    assert view.state == state
    assert view.files == tuple(event.outputs)
    assert view.source_event == event.event_id
    assert view.protocol_digest == recorded


def test_whole_study_position_reads_mandate_stages_without_polling(ws_ctx, monkeypatch):
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    _position_mandate(ws)
    ws.ledger.append(_submission())
    store = open_jobstore(ws)
    job_id = store.add('scheduler', '42', _job().spec, meta={'event_id': 'ev-submit'})
    store.update(job_id, JobState.RUNNING)

    def forbidden(*args, **kwargs):
        pytest.fail('a position view must not refresh execution')

    monkeypatch.setattr('myrmidon.execution.jobs.refresh', forbidden)
    view = position(ws)
    assert view.stages[0].state == f'running (job {job_id})'
    assert view.stages[0].runs[0].submission == 'ev-submit'
    assert view.freshness.jobs[0].refresh_status == 'legacy_unknown'
    assert {s.subject: s.state for s in view.subjects}['mandate'] == 'needs input'


# (what is written again after the preparation; the stage's state then): a mandate's
# question is not what is simulated, a stage's temperature is
@pytest.mark.parametrize('changed,state', [('mandate', 'prepared'),
                                           ('protocol', 'prepared, stale')])
def test_whole_study_position_holds_preparation_to_the_protocol(ws_ctx, changed, state):
    from myrmidon.core.evidence import StagePreparation
    from myrmidon.core.mandate import write_mandate
    from myrmidon.core.simulation import protocol_digest, read_protocol, write_protocol
    from myrmidon.orchestration.position import position

    ws = ws_ctx.workspace
    mandate = _position_mandate(ws)
    event = _prepared(ws)
    event.result = StagePreparation(stage='equilibrate', protocol_digest=protocol_digest(ws))
    event.event_id = 'ev-bound-preparation'
    ws.ledger.append(event)
    assert position(ws).stages[0].state == 'prepared'
    if changed == 'mandate':
        write_mandate(ws, mandate.model_copy(update={'question': 'Changed study question'}))
    else:
        spec = read_protocol(ws)
        write_protocol(ws, spec.model_copy(update={'stages': [
            spec.stages[0].model_copy(update={'temperature_k': 310})]}))
    view = position(ws)
    assert view.stages[0].state == state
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
    """A protocol of one stage and a mandate awaiting its ceiling over it."""
    from myrmidon.core.mandate import Mandate, write_mandate
    from myrmidon.core.simulation import SimulationSpec, Stage, write_protocol

    write_protocol(ws, SimulationSpec(stages=[
        Stage(name='equilibrate', kind='molecular_dynamics', ensemble='NVT',
              temperature_k=300, steps=100)]))
    return write_mandate(ws, Mandate(question='Study motion'))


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
    from myrmidon.core.workspace import PROTOCOL_FILE
    from myrmidon.orchestration.position import position, position_changes

    ws = ws_ctx.workspace
    _position_mandate(ws)
    before = position(ws)
    (ws.root / PROTOCOL_FILE).unlink()
    after = position(ws)
    changes = position_changes(before, after)
    assert {c.subject for c in changes} == {'equilibrate'}
    removed = next(c for c in changes if c.subject == 'equilibrate')
    assert removed.after == 'removed from protocol'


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


def test_a_result_names_the_stage_its_call_changed(ws_ctx, nvt_system):
    from myrmidon.core.tool import REGISTRY

    obs = REGISTRY.call('stage_prepare', ws_ctx, {'stage': 'nvt',
                                                  'structure': nvt_system['structure']})
    assert [change.subject for change in obs.changed] == ['nvt']


def test_finalized_change_names_the_call_that_changed_the_study(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import StructurePreparation
    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace
    path = ws.root / 'structure.pdb'
    path.write_text('original\n')
    ws.ledger.append(ProvenanceEvent(tool='obtain', result=StructurePreparation(phase='fetched'),
                                    outputs=[ArtifactRef.from_path(
                                        path, 'structure', root=ws.root)]))
    store = open_jobstore(ws)
    ended = [store.add('scheduler', str(n), _job().spec, label=f'stage:run_{n}', meta={})
             for n in range(25)]
    for job_id in ended:
        store.update(job_id, JobState.COMPLETED)
    store.set_meta(ended[-1], collected=True)
    running = store.add('scheduler', '99', _job().spec, meta={})
    store.update(running, JobState.RUNNING)
    obs = REGISTRY.call('file_write', ws_ctx, {'path': 'structure.pdb', 'content': 'changed'})
    assert obs.ok
    assert obs.changed and obs.study
    assert all(change.source_event == obs.provenance_id for change in obs.changed)
    # a call that changes nothing states neither the study line nor a job that has ended
    read = REGISTRY.call('file_read', ws_ctx, {'path': 'structure.pdb'})
    assert read.ok and read.changed == [] and read.study is None
    assert ([job.job_id for job in read.freshness.jobs], read.freshness.jobs_ended) == (
        [running], 25)
    # of the jobs that ended, the latest not collected yet are named with their state
    assert [(job.job_id, job.name, job.state) for job in read.freshness.ended_uncollected] == [
        (ended[n], f'stage:run_{n}', 'COMPLETED') for n in range(19, 24)]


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


def test_measurement_from_another_approved_mandate_is_historical_not_current():
    from myrmidon.core.mandate import Mandate
    from myrmidon.orchestration.position import measurement_positions, run_measurements

    events, d = _measured_run()
    current = Mandate(question='Current study', digest='current')
    view = measurement_positions(events, {'motion': d}, {'approved', 'current'}, None, current)[0]
    assert view.status == 'stale'
    assert view.submission == 'ev-submit'
    assert run_measurements(events, {'motion': d}, {'approved', 'current'}, None, current) == {}


def test_collected_run_history_preserves_the_engine_failure_message():
    from myrmidon.core.observation import ToolError
    from myrmidon.orchestration.position import run_positions

    error = ToolError(code='ENGINE_FAILED', message='iteration did not converge')
    collection = ProvenanceEvent(tool='collect', ok=False, error=error,
                                 knowledge_refs=['collects:ev-submit'])
    run = run_positions(LedgerView([_submission(), collection]), [_job(JobState.FAILED)])[0]
    assert run.error == error
