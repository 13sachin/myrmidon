"""Pure study-position projections from recorded events and last-known job states.

Execution refreshes and collects; these views only describe evidence already recorded.
Run identities stay distinct even when several submissions name the same protocol stage.

``LedgerView`` is the one read of a study's ledger every view here and in the report and
summary is built from: the events in order and what is derived from them once — each by id,
the calls, the gate refusals, the engine versions, the call that collected each submission;
and what a measuring event states, and the latest that measured a deliverable. It holds no
judgment of its own and never writes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import cached_property

from myrmidon.core.artifacts import ATOM_EVIDENCE, ArtifactRef, sha256_cached
from myrmidon.core.contracts import canonical
from myrmidon.core.lineage import (
    COLLECTS,
    JOINS,
    RECEIPT_CHANGED,
    RECOVERY_SUBMISSION,
    STAGE,
    collection_chains,
    named_stage,
    stage_preparations,
)
from myrmidon.core.observation import (
    EndedJob,
    EventTime,
    JobFreshness,
    JobState,
    ToolError,
    ViewFreshness,
)
from myrmidon.core.provenance import ProvenanceEvent
from myrmidon.execution.jobstore import JobRecord


@dataclass(frozen=True)
class LedgerView:
    events: tuple[ProvenanceEvent, ...]

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))

    @classmethod
    def read(cls, ws) -> LedgerView:
        return cls(ws.ledger.events())

    @cached_property
    def by_id(self) -> dict[str, ProvenanceEvent]:
        return {e.event_id: e for e in self.events}

    @cached_property
    def order(self) -> dict[str, int]:
        """Each event's place in the ledger."""
        return {e.event_id: i for i, e in enumerate(self.events)}

    @cached_property
    def calls(self) -> list[ProvenanceEvent]:
        return [e for e in self.events if e.kind == "call"]

    @cached_property
    def refusals(self) -> list[ProvenanceEvent]:
        return [e for e in self.events if e.kind == "gate_refused"]

    @cached_property
    def engine_versions(self) -> dict[str, str]:
        """Each engine's version as the latest event that names it recorded."""
        versions: dict[str, str] = {}
        for e in self.events:
            versions.update(e.engine_versions)
        return versions

    @cached_property
    def myrmidon_version(self) -> str:
        """The harness version the latest event that names one ran."""
        return next((e.myrmidon_version for e in reversed(self.events) if e.myrmidon_version),
                    "")

    @cached_property
    def collections(self) -> dict[str, ProvenanceEvent]:
        """submission event id -> the latest call that collected it (``collects:<id>``)."""
        collected = {}
        for e in self.calls:
            for ref in e.knowledge_refs:
                if ref.startswith(COLLECTS):
                    collected[ref.removeprefix(COLLECTS)] = e
        return collected


def measured_of(ev) -> dict:
    """What a measuring event states: its typed measurement's view, or the view the event
    records where it carries no typed result."""
    return ev.result.measured() if ev.result is not None else ev.measured


def measures(stated: dict, name: str, d) -> bool:
    """Whether what a measuring event ``stated`` is of the protocol's observable ``name``
    (``d``): it names that deliverable, or names none and measured the same definition
    (``observable_digest``) over the same stage."""
    named = stated.get("deliverable")
    return named == name if named else (
        stated.get("observable_digest") == d.digest() and stated.get("stage") == d.over)


def deliverable_measurement(name: str, d, events, digests, since):
    """The latest non-provisional event that measured the observable under an approved
    revision, or the latest successful call of a tool-only deliverable since first approval."""
    found = [ev for ev in events if ev.ok and ev.kind == "call"
             and not getattr(ev.result, "provisional", False)
             and "DELIVERABLE_STAGE_MISMATCH" not in ev.knowledge_refs
             and (measures(measured_of(ev), name, d) and ev.mandate in digests
                  if d.property else ev.tool == d.tool
                  and since is not None and ev.timestamp >= since)]
    return found[-1] if found else None


@dataclass(frozen=True)
class RunPosition:
    stage: str
    submission: str
    state: str
    source_event: str
    job_id: str | None = None
    findings: tuple[str, ...] = ()
    measured: tuple[str, ...] = ()
    unmet: tuple[str, ...] = ()
    sufficiency: str = 'not assessed'
    continues: bool = False
    error: ToolError | None = None
    mandate: str = ''


def run_positions(view: LedgerView, jobs: list[JobRecord],
                  measurements: dict[str, dict[str, ProvenanceEvent]] | None = None,
                  observables: dict | None = None) -> list[RunPosition]:
    """Execution and collection separately, one entry per recorded stage submission.

    A job record or collection reference establishes a submission; a stage reference on
    its own does not (renders and refused previews also name stages). The scheduler's
    terminal state says nothing about collection or scientific success.
    """
    tracked = {j.meta['event_id']: j for j in jobs if j.meta.get('event_id')}
    collected = view.collections
    events = view.events
    out = []
    for event in view.calls:
        stage = named_stage(event)
        if not stage or not event.ok:
            continue
        job = tracked.get(event.event_id)
        collection = collected.get(event.event_id)
        if job is None and collection is None:
            continue
        source = event
        findings = ()
        if collection is not None:
            source = collection
            state = 'collected, unmeasured' if collection.ok else 'collected, failed'
            findings = tuple(ref for ref in collection.knowledge_refs
                             if not ref.startswith((COLLECTS, JOINS, STAGE, 'inputset:')))
        elif job.state.terminal:
            state = 'ended, not collected'
        else:
            state = job.state.value.lower()
        measured = (measurements or {}).get(event.event_id, {}) if (
            collection is not None and collection.ok) else {}
        unmet = tuple(name for name, d in (observables or {}).items()
                      if d.over == stage and name not in measured)
        if measured:
            state = 'measured, deliverables incomplete' if unmet else 'measured'
            ids = {e.event_id for e in measured.values()}
            source = next(e for e in reversed(events) if e.event_id in ids)
        out.append(RunPosition(stage=stage, submission=event.event_id, state=state,
                               source_event=source.event_id,
                               job_id=job.job_id if job is not None else None,
                               findings=findings, measured=tuple(measured), unmet=unmet,
                               continues=bool(event.params.get("continue_run")),
                               error=collection.error if collection is not None else None,
                               mandate=event.mandate))
    return out


#: the most ended jobs a view names as not collected yet, the latest to end
ENDED_LISTED = 5


def view_freshness(events: list[ProvenanceEvent], jobs: list[JobRecord],
                   generated_at: datetime | None = None) -> ViewFreshness:
    """Keep the time of rendering, the ledger and backend observations separate.

    Older job records have no observation time. Submission or completion timestamps
    cannot supply one; explicit legacy status keeps that uncertainty visible.
    """
    now = generated_at or datetime.now(UTC)
    latest = events[-1] if events else None
    ended = sorted((job for job in jobs if job.state.terminal and not job.meta.get('collected')),
                   key=lambda job: job.finished_at or job.submitted_at)
    return ViewFreshness(
        ended_uncollected=[EndedJob(job_id=job.job_id, name=job.label, state=job.state.value)
                           for job in ended[-ENDED_LISTED:]],
        generated_at=now.astimezone(UTC).isoformat(),
        last_event=EventTime(event_id=latest.event_id,
                             timestamp=latest.timestamp.astimezone(UTC).isoformat())
        if latest is not None else None,
        jobs=[JobFreshness(
            job_id=job.job_id, state=job.state.value,
            observed_at=job.meta.get('observed_at'),
            last_refresh_attempt_at=job.meta.get('last_refresh_attempt_at'),
            refresh_status=job.meta.get('refresh_status', 'legacy_unknown'),
            refresh_error=job.meta.get('refresh_error'),
            backend_detail=job.meta.get('backend_detail'),
            exit_signal=job.meta.get('exit_signal')) for job in jobs])


@dataclass(frozen=True)
class PreparationPosition:
    stage: str
    state: str
    source_event: str | None = None
    files: tuple[ArtifactRef, ...] = ()
    stale: tuple[str, ...] = ()
    protocol_digest: str | None = None


def preparation_position(ws, stage: str, view: LedgerView, jobs: list[JobRecord],
                         protocol_digest: str | None = None,
                         runs: list[RunPosition] | None = None) -> PreparationPosition:
    """The recorded stage inputs, retained as history when their identity changes.

    Reuse lineage's preparation boundary and latest-file-per-kind rule. Verify both the
    recorded files and the inputs of their writers, so a changed coordinate file cannot
    leave an old run input looking current merely because the latter still exists.
    """
    from myrmidon.core.evidence import StagePreparation

    events = view.events
    submitted = {r.submission for r in (runs if runs is not None
                                        else run_positions(view, jobs))}
    held = {}
    deferred = False
    stated = None  # the protocol the latest preparation says it read, whatever it wrote
    for event in stage_preparations(ws, stage, events=events):
        if event.event_id not in submitted:
            if isinstance(event.result, StagePreparation):
                stated = event.result
                deferred = any(f.id == "STAGE_RUN_INPUT_LATER" for f in event.findings)
            for artifact in event.outputs:
                held[canonical(artifact.role)] = (artifact, event)
    if not held:
        return PreparationPosition(stage=stage, state='not started')
    stale = []
    for artifact, event in held.values():
        # a file the call wrote over is its output now, not an input to hold it to
        written = {a.path for a in event.outputs}
        for ref in [*(i for i in event.inputs if i.path not in written), artifact]:
            path = ws.resolve(ref.path)
            if (not path.is_file() or sha256_cached(path) != ref.sha256) and ref.path not in stale:
                stale.append(ref.path)
    writers = {event.event_id for _, event in held.values()}
    latest = next(event for event in reversed(events) if event.event_id in writers)
    bound = next((event.result for event in reversed(events) if event.event_id in writers
                  and isinstance(event.result, StagePreparation)), None)
    state = 'prepared, stale' if stale else 'prepared'
    if protocol_digest is not None:
        identities = [*(e.result for _, e in held.values()), *([stated] if stated else [])]
        if any(isinstance(r, StagePreparation) and (
                r.protocol_digest != protocol_digest or r.stage != stage) for r in identities):
            state = 'prepared, stale'
        elif not any(isinstance(r, StagePreparation) for r in identities) and not stale:
            # a file a nested render wrote is bound by the preparation that made the call
            state = 'prepared, protocol identity not recorded'
    if state == 'prepared' and deferred:
        state = "awaiting run input"
    return PreparationPosition(stage=stage, state=state,
                               source_event=latest.event_id,
                               files=tuple(artifact for artifact, _ in held.values()),
                               stale=tuple(stale),
                               protocol_digest=bound.protocol_digest if bound else None)


@dataclass(frozen=True)
class MeasurementPosition:
    event: ProvenanceEvent
    deliverable: str
    stage: str
    status: str
    reason: str = ''
    submission: str | None = None


def _measurement_run(history, event, stage: str) -> str | None:
    """One run whose current segment files were measured, or unknown/ambiguous."""
    read = {(a.path, a.sha256) for a in event.inputs}
    candidates = []
    for chain in collection_chains(history, stage):
        segments = list(chain.values())
        while segments and not segments[-1][1].ok:
            segments.pop()
        if not segments:
            continue
        written = {a.path: a for _, collection in segments for a in collection.outputs}
        roles = {canonical(a.role) for a in written.values() if (a.path, a.sha256) in read}
        required = {(a.path, a.sha256) for a in written.values() if canonical(a.role) in roles}
        if required and required <= read:
            candidates.append(segments[-1][0].event_id)
    return candidates[0] if len(candidates) == 1 else None


def measurement_positions(events: list[ProvenanceEvent], observables: dict, digests: set[str],
                          since, mandate=None, ws=None) -> list[MeasurementPosition]:
    """Historical measurements and why each does or does not establish current progress.

    Keep the original event (including values and file identities) even when the current
    mandate asks a different question. Known stale evidence is distinct from absent
    evidence. A missing legacy definition or ambiguous run remains explicitly unresolved.
    """
    current_identity = mandate.digest if mandate is not None else None
    if mandate is not None and ws is not None:
        from myrmidon.core.mandate import compute_digest

        current_identity = compute_digest(ws, mandate)
    history, out = [], []
    for event in events:
        history.append(event)
        if event.kind != 'call' or getattr(event.result, "provisional", False):
            continue
        stated = measured_of(event)
        named = stated.get('deliverable', '')
        if stated and not named and 'measurements' in stated:
            continue  # a script's own measurements stand for no deliverable
        # a measurement that names no deliverable is of each whose definition it measured
        matches = ([(n, d) for n, d in observables.items()
                    if d.property and measures(stated, n, d)]
                   or [(named, observables.get(named))] if stated else
                   [(n, d) for n, d in observables.items()
                    if not d.property and d.tool == event.tool])
        for found, deliverable in matches:
            stage = stated.get('stage', '') or (deliverable.over if deliverable else '')
            name = named or found
            submission = _measurement_run(history, event, stage)
            status, reason = 'measured', ''
            if not event.ok:
                status, reason = 'failed', 'the measurement call failed'
            elif deliverable is None:
                status = 'not in current mandate'
                reason = 'no current deliverable names this result'
            elif 'DELIVERABLE_STAGE_MISMATCH' in event.knowledge_refs:
                status, reason = 'stale', 'the recorded measurement has a stage mismatch finding'
            elif deliverable_measurement(name, deliverable, [event], digests, since) is None:
                status, reason = 'not approved', 'not measured under an approved mandate'
            elif current_identity is not None and event.mandate != current_identity:
                status, reason = 'stale', 'the mandate identity changed'
            elif deliverable.property and stage != deliverable.over:
                status, reason = 'stale', 'the deliverable stage changed'
            elif deliverable.property and not stated.get('observable_digest'):
                status, reason = 'definition unknown', 'no recorded observable definition digest'
            elif (deliverable.property and stated['observable_digest'] !=
                  deliverable.digest()):
                status, reason = 'stale', 'the deliverable definition changed'
            elif submission is None:
                status = 'run unresolved'
                reason = 'recorded input identity does not identify one run'
            if ws is not None:
                changed = [a.path for a in event.inputs
                           if not ws.resolve(a.path).is_file() or
                           sha256_cached(ws.resolve(a.path)) != a.sha256]
                if changed:
                    status = 'stale'
                    reason = '; '.join(filter(None, [reason, 'files changed or missing: ' +
                                                    ', '.join(dict.fromkeys(changed))]))
            out.append(MeasurementPosition(event=event, deliverable=name, stage=stage,
                                           status=status, reason=reason, submission=submission))
    return out


def run_measurements(events: list[ProvenanceEvent], observables: dict, digests: set[str],
                     since, mandate=None, ws=None) -> dict[str, dict[str, ProvenanceEvent]]:
    """Current positive matches from the same projection that keeps stale history visible."""
    found: dict[str, dict[str, ProvenanceEvent]] = {}
    for view in measurement_positions(events, observables, digests, since, mandate, ws):
        if view.status == 'measured' and view.submission is not None:
            found.setdefault(view.submission, {})[view.deliverable] = view.event
    return found


@dataclass(frozen=True)
class SystemPosition:
    state: str = 'not built'
    source_event: str | None = None
    files: tuple[ArtifactRef, ...] = ()
    n_atoms: int | None = None
    manifest_status: str = 'unresolved'
    stale: tuple[str, ...] = ()


def system_position(ws, events: list[ProvenanceEvent]) -> SystemPosition:
    """Recorded system artifacts and their existing manifest; never rebuild a manifest."""
    from myrmidon.core.evidence import PreparedForm
    from myrmidon.core.manifest import manifest_location, read_manifest

    for event in reversed(events):
        if (not event.ok or event.kind != 'call' or named_stage(event) or
                isinstance(event.result, PreparedForm) or
                any(ref.startswith((COLLECTS, JOINS)) for ref in event.knowledge_refs)):
            continue
        topologies = [a for a in event.outputs if canonical(a.role) == 'topology']
        structures = [a for a in event.outputs if canonical(a.role) == 'structure']
        if not topologies or not structures:
            continue
        topology, structure = topologies[0], structures[0]
        manifest = read_manifest(manifest_location(ws, ws.resolve(topology.path)))
        stale = []
        refs = [(ws.resolve(a.path), a.sha256) for a in [*event.inputs, topology, structure]
                if a.role != 'atom_mapping']
        if manifest is not None:
            base = ws.resolve(topology.path).parent
            refs += [(base / a.path, a.sha256) for a in manifest.files]
        for path, digest in refs:
            label = ws.relpath(path)
            if (not path.is_file() or sha256_cached(path) != digest) and label not in stale:
                stale.append(label)
        # A sidecar is evidence for these files only when it names their recorded bytes.
        matches = manifest is not None and all(
            any(f.role == canonical(a.role) and f.sha256 == a.sha256 for f in manifest.files)
            for a in (topology, structure))
        return SystemPosition(state='built, stale' if stale else 'built',
                              source_event=event.event_id, files=(topology, structure),
                              n_atoms=manifest.n_atoms if matches else None,
                              manifest_status=manifest.status if matches else 'unresolved',
                              stale=tuple(stale))
    return SystemPosition()


@dataclass(frozen=True)
class StructurePosition:
    state: str
    event: ProvenanceEvent
    stale: tuple[str, ...] = ()


@dataclass(frozen=True)
class LigandPosition:
    label: str
    state: str
    source_event: str | None = None
    form: object = None


@dataclass(frozen=True)
class PreparationSpine:
    fetched: StructurePosition | None
    selected: StructurePosition | None
    ligands: tuple[LigandPosition, ...]
    system: SystemPosition
    forms: tuple[LigandPosition, ...] = ()


def _changed_artifacts(ws, artifacts) -> tuple[str, ...]:
    return tuple(dict.fromkeys(a.path for a in artifacts
                               if a.role not in ATOM_EVIDENCE and (
                                   not ws.resolve(a.path).is_file() or
                                   sha256_cached(ws.resolve(a.path)) != a.sha256)))


def preparation_spine(ws, events: list[ProvenanceEvent]) -> PreparationSpine:
    """Preparation facts by result kind, with molecular forms linked by recorded descent."""
    from myrmidon.core.evidence import PreparedForm, StructurePreparation
    from myrmidon.core.lineage import Lineage, lineage

    structures = {}
    forms = []
    by_id = {e.event_id: e for e in events if e.ok and e.kind == 'call'}
    for event in by_id.values():
        if isinstance(event.result, StructurePreparation):
            structures_written = [a for a in event.outputs if a.role != 'atom_mapping']
            stale = _changed_artifacts(ws, [*event.inputs, *structures_written])
            phase = event.result.phase
            structures[phase] = StructurePosition(
                state=phase + (', stale' if stale else ''), event=event, stale=stale)
        elif isinstance(event.result, PreparedForm) and RECEIPT_CHANGED not in event.knowledge_refs:
            source = Lineage._submission(event, by_id)
            forms.append((event, source))
    selected = structures.get('selected')
    ligands = []
    if selected is not None:
        for ligand in selected.event.result.ligands:
            # Lineage memoizes against one identity set; each selected copy is a new one.
            lin = lineage(ws)
            matched = [(event, source) for event, source in forms
                       if any(lin.node(a.path, a.sha256, {ligand.sha256}).reached
                              for a in source.inputs)]
            if not matched:
                ligands.append(LigandPosition(label=ligand.label, state='not parametrised'))
                continue
            event, source = matched[-1]
            stale = _changed_artifacts(ws, [ligand, *source.inputs, *event.outputs])
            ligands.append(LigandPosition(
                label=ligand.label, state='parametrised, stale' if stale else 'parametrised',
                source_event=event.event_id, form=event.result))
    recorded_forms = tuple(LigandPosition(
        label=event.result.molecule,
        state='parametrised, stale' if _changed_artifacts(
            ws, [*source.inputs, *event.outputs]) else 'parametrised',
        source_event=event.event_id, form=event.result) for event, source in forms)
    return PreparationSpine(fetched=structures.get('fetched'), selected=selected,
                            ligands=tuple(ligands), system=system_position(ws, events),
                            forms=recorded_forms)


@dataclass(frozen=True)
class PositionSubject:
    subject: str
    state: str
    source_event: str | None = None
    category: str = 'preparation'
    identity: str = ''


@dataclass(frozen=True)
class StagePosition:
    name: str
    state: str
    source_event: str | None
    preparation: PreparationPosition
    runs: tuple[RunPosition, ...]
    measurements: tuple[MeasurementPosition, ...]
    blocked: ToolError | None = None
    #: the latest run where it is the stage's present state (no preparation is newer)
    present: RunPosition | None = None
    #: whether that run was made under another mandate than the one that holds now
    prior_mandate: bool = False


@dataclass(frozen=True)
class StudyPosition:
    workspace: str
    study: str
    subjects: tuple[PositionSubject, ...]
    freshness: ViewFreshness
    preparation: PreparationSpine
    stages: tuple[StagePosition, ...]
    measurements: tuple[MeasurementPosition, ...]


def position(ws, view: LedgerView | None = None) -> StudyPosition:
    """One read-only study position, shared by tool results and derived status views."""
    from myrmidon.core.mandate import (
        MANDATE_FILE,
        allowances,
        approvals,
        compute_digest,
        project_allowance,
        read_mandate,
    )
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.jobs import existing_jobstore

    view = view or LedgerView.read(ws)
    events = view.events
    store = existing_jobstore(ws)
    jobs = store.list() if store is not None else []
    spine = preparation_spine(ws, events)
    mandate = read_mandate(ws)
    signed = approvals(ws)
    digests = {a.digest for a in signed}
    since = min((a.timestamp for a in signed if a.timestamp), default=None)
    current = compute_digest(ws, mandate) if mandate is not None else None
    grants = allowances(ws)
    allowance_digests = {a.digest for a in grants}
    grant = project_allowance(ws) if grants else None
    spec = read_protocol(ws)
    observables = spec.observables if spec is not None else {}
    measurements = measurement_positions(events, observables, digests, since, mandate, ws)
    matched = {}
    for measurement in measurements:
        if measurement.status == 'measured' and measurement.submission is not None:
            held = matched.setdefault(measurement.submission, {})
            held[measurement.deliverable] = measurement.event
    runs = run_positions(view, jobs, matched, observables)
    subjects = []
    stages = []
    order = view.order
    if spec is not None:
        under = spec.simulation_digest()
        for stage in spec.stages:
            prepared = preparation_position(ws, stage.name, view, jobs, under, runs)
            history = tuple(r for r in runs if r.stage == stage.name)
            state, source = prepared.state, prepared.source_event
            present, prior = None, False
            # a preparation for the replacement of the latest run leaves that run the
            # stage's present state until the replacement is submitted
            replacing = history and source in view.by_id and (
                f"{RECOVERY_SUBMISSION}{history[-1].submission}"
                in view.by_id[source].knowledge_refs)
            if history and (replacing
                            or order.get(history[-1].submission, -1) >= order.get(source, -1)):
                latest = present = history[-1]
                state, source = latest.state, latest.source_event
                if latest.job_id:
                    state += f' (job {latest.job_id})'
                if latest.mandate in allowance_digests:
                    prior = grant is None or latest.mandate != grant.digest
                    state += f'; project allowance {latest.mandate[:12]}'
                elif latest.mandate and latest.mandate != current:
                    prior = True
                    state += '; prior mandate'
            # a failed call is of the stage it names in its refs, else of its parameter: a
            # walk stopped at a later stage is that stage's, not the one it started at
            failures = [e for e in events if not e.ok and
                        (named_stage(e) or e.params.get('stage')) == stage.name
                        and order[e.event_id] > order.get(source, -1)]
            blocked = None
            if failures:
                last = failures[-1]
                blocked = last.error or ToolError(
                    code=next((r for r in last.knowledge_refs if ':' not in r), 'CALL_FAILED'),
                    message='recorded call failed; error detail not recorded')
                state += f'; blocked ({blocked.code}: {blocked.message})'
                source = last.event_id
            stages.append(StagePosition(
                name=stage.name, state=state, source_event=source, preparation=prepared,
                runs=history, measurements=tuple(m for m in measurements if m.stage == stage.name),
                blocked=blocked, present=present, prior_mandate=prior))
            subjects.append(PositionSubject(stage.name, state, source, category='stage',
                                            identity=stage.model_dump_json()))
    fetched = spine.fetched
    subjects.append(PositionSubject('structure', fetched.state if fetched else 'not recorded',
                                    fetched.event.event_id if fetched else None))
    selected = spine.selected
    state = 'not recorded'
    if selected is not None:
        evidence = selected.event.result
        names = [*evidence.chains, *(lig.label for lig in evidence.ligands),
                 *(f'{count} {name}' for name, count in evidence.kept.items())]
        state = selected.state + (f" ({', '.join(names)})" if names else '')
    subjects.append(PositionSubject('selection', state,
                                    selected.event.event_id if selected else None))
    forms = spine.ligands if selected else spine.forms
    for index, ligand in enumerate(forms):
        state = ligand.state
        if ligand.form is not None:
            state += f' ({ligand.form.net_charge:+d}, {ligand.form.hydrogens} H)'
        subjects.append(PositionSubject(f'ligand {index + 1} {ligand.label}', state,
                                        ligand.source_event))
    system = spine.system
    state = system.state
    if system.source_event:
        state += f', manifest {system.manifest_status}'
        if system.n_atoms is not None:
            state += f' ({system.n_atoms} atoms)'
    subjects.append(PositionSubject('system', state, system.source_event))
    if mandate is None:
        state = 'unreadable' if (ws.root / MANDATE_FILE).exists() else 'not written'
    elif current != mandate.digest:
        state = 'changed since written'
    elif mandate.status != 'ready':
        state = 'needs input'
    elif mandate.digest not in digests:
        state = 'awaiting approval'
    else:
        state = 'approved'
    approval = next((a for a in reversed(signed) if mandate and a.digest == mandate.digest), None)
    if grant:
        subjects.append(PositionSubject(
            'project allowance', f'{grant.digest[:12]} ({grant.ceiling_core_h:g} core-h, '
            f'at most {grant.max_job_core_h:g} per job)', None,
            category='allowance', identity=grant.digest))
    if not grant or mandate is not None:
        subjects.append(PositionSubject('mandate', state, approval.event_id if approval else None,
                                        category='mandate', identity=current or ''))
    by_id = view.by_id
    subjects = [replace(s, identity=s.identity + _event_identity(by_id.get(s.source_event)))
                for s in subjects]
    displayed = [s for s in subjects if s.category != 'preparation' or mandate is None]
    return StudyPosition(workspace=str(ws.root.resolve()),
                         study=' · '.join(f'{s.subject} {s.state}' for s in displayed),
                         subjects=tuple(subjects), freshness=view_freshness(events, jobs),
                         preparation=spine, stages=tuple(stages), measurements=tuple(measurements))


def position_changes(before: StudyPosition | None, after: StudyPosition):
    """Semantic transitions within one workspace; observation times are not progress."""
    from myrmidon.core.observation import PositionChange

    if before is None or before.workspace != after.workspace:
        return []
    previous = {(s.category, s.subject): s for s in before.subjects}
    current = {(s.category, s.subject): s for s in after.subjects}
    changes = []
    for key, subject in current.items():
        old = previous.get(key)
        if old is None or (old.state, old.identity) != (subject.state, subject.identity):
            changes.append(PositionChange(
                subject=subject.subject, before=old.state if old else None,
                after=subject.state, source_event=subject.source_event))
    for key, subject in previous.items():
        if key not in current and subject.category == 'stage':
            changes.append(PositionChange(subject=subject.subject, before=subject.state,
                                          after='removed from protocol'))
    return changes


def _event_identity(event: ProvenanceEvent | None) -> str:
    """Scientific evidence, without timestamps or a new ID for an identical result."""
    if event is None:
        return ''
    return json.dumps({
        'inputs': [(a.path, a.role, a.sha256) for a in event.inputs],
        'outputs': [(a.path, a.role, a.sha256) for a in event.outputs],
        'result': event.result.model_dump(mode='json') if event.result is not None else None,
        'measured': event.measured,
        'error': event.error.model_dump() if event.error is not None else None,
    }, sort_keys=True)


def position_details(view: StudyPosition) -> dict:
    """Retrievable evidence behind the concise line, with independent runs kept apart."""
    def files(value):
        data = asdict(value)
        data['files'] = [a.model_dump(mode='json') for a in value.files]
        return data

    def structure(value):
        if value is None:
            return None
        return {'state': value.state, 'source_event': value.event.event_id,
                'stale': list(value.stale), 'evidence': value.event.result.shown()}

    def form(value):
        return {'label': value.label, 'state': value.state, 'source_event': value.source_event,
                'form': value.form.shown() if value.form is not None else None}

    stages = []
    for stage in view.stages:
        groups = []
        for run in stage.runs:
            if not groups or not run.continues:
                groups.append({'run': run.submission, 'segments': []})
            segment = asdict(run)
            segment['error'] = run.error.model_dump() if run.error is not None else None
            groups[-1]['segments'].append(segment)
        stages.append({'name': stage.name, 'state': stage.state,
                       'source_event': stage.source_event, 'preparation': files(stage.preparation),
                       'runs': groups, 'measurement_events': [m.event.event_id
                                                             for m in stage.measurements],
                       'blocked': stage.blocked.model_dump() if stage.blocked else None})
    return {'preparation': {'fetched': structure(view.preparation.fetched),
                            'selected': structure(view.preparation.selected),
                            'ligands': [form(v) for v in view.preparation.ligands],
                            'forms': [form(v) for v in view.preparation.forms],
                            'system': files(view.preparation.system)},
            'stages': stages,
            'measurements': [{'source_event': m.event.event_id, 'deliverable': m.deliverable,
                              'stage': m.stage, 'status': m.status, 'reason': m.reason,
                              'submission': m.submission, 'evidence': measured_of(m.event)}
                             for m in view.measurements]}


def told_researcher(ws, obs) -> None:
    """What a stopped call leaves in the study's inbox for the researcher: for a call
    stopped twice in a row for one reason, what was tried and what stopped it. A notice: the
    answer comes back through the conversation, and one already there is not written
    again."""
    from myrmidon.orchestration.continuation import Inbox

    notes = [(str(f.details.get("tool", "study")), f.message)
             for f in obs.findings if f.id == "STOPPED_AGAIN"]
    if not notes:
        return
    inbox = Inbox(ws.root)
    held = {(e.subject, e.question) for e in inbox.notices()}
    for subject, text in notes:
        if (subject, text) not in held:
            inbox.notify(subject, text, cites=[obs.provenance_id] if obs.provenance_id else [])


def _call_freshness(before: ViewFreshness | None, after: ViewFreshness) -> ViewFreshness:
    """The freshness a result carries: a row for each job that can still change state or
    whose state the call changed, the count of the jobs that ended before the call, and of
    those the latest whose end is not collected yet, by name and state."""
    known = {job.job_id: job.state for job in before.jobs} if before is not None else {}
    final = {state.value for state in JobState if state.terminal}
    listed = [job for job in after.jobs
              if job.state not in final or known.get(job.job_id, job.state) != job.state]
    rows = {job.job_id for job in listed}
    return after.model_copy(update={
        "jobs": listed, "jobs_ended": len(after.jobs) - len(listed) or None,
        "ended_uncollected": [job for job in after.ended_uncollected
                              if job.job_id not in rows]})


def finalize_result(ctx, *, environment_reader=None):
    """Capture before the call and attach what the call changed without another action: the
    study line where the call changed the study's position, opened a study or reads its
    position; the jobs the call can still see change."""
    before = position(ctx.workspace) if ctx.workspace is not None else None

    def finish(obs):
        if ctx.workspace is None:
            return
        after = position(ctx.workspace)
        changes = position_changes(before, after)
        if obs.provenance_id:
            changes = [c.model_copy(update={"source_event": obs.provenance_id}) for c in changes]
        opened = before is None or before.workspace != after.workspace
        if changes or opened or obs.include_position:
            obs.study = after.study
        obs.changed = changes
        obs.freshness = _call_freshness(before.freshness if not opened else None,
                                        after.freshness)
        if obs.include_position:
            obs.study_position = position_details(after)
        from myrmidon.core.validation import Finding
        from myrmidon.orchestration.study import write_status

        try:
            told_researcher(ctx.workspace, obs)
        except Exception as exc:
            obs.findings.append(Finding(
                id='INBOX_UPDATE_FAILED',
                message=f'Could not write to the study inbox: {exc}',
                suggestion='Put the question to the researcher in the conversation.'))
        try:
            environment = environment_reader(ctx.engines) if environment_reader else None
            write_status(ctx.workspace, view=after, compute=getattr(ctx.config, 'compute', None),
                         environment=environment.value if environment is not None else None,
                         environment_findings=environment.findings('engine environment')
                         if environment is not None else ())
        except Exception as exc:
            obs.findings.append(Finding(
                id='STATUS_UPDATE_FAILED',
                message=f'Could not update STATUS.md: {exc}',
                suggestion='The recorded action remains available in the study ledger.'))

    return finish
