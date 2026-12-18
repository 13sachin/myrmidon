"""Compare a stage's rendered parameters with the engine's processed output."""

from pydantic import BaseModel, Field

from myrmidon.console.contract import Action, Out, Thing, display_value
from myrmidon.console.status import status
from myrmidon.core.access import SessionPolicy, authorize, require_unsealed
from myrmidon.core.artifacts import memory_hashes
from myrmidon.core.contracts import canonical
from myrmidon.core.simulation import protocol_digest
from myrmidon.core.tool import ToolContext, no_study
from myrmidon.core.validation import Finding, Precondition, schema_example
from myrmidon.engines.file_origin import (
    UNCHANGED,
    check_file,
    file_origin,
    record_status,
    sidecar_path,
)
from myrmidon.engines.registry import adapters
from myrmidon.execution.jobs import existing_jobstore
from myrmidon.execution.prepare import StagePrepareRequest
from myrmidon.knowledge.catalog import load
from myrmidon.orchestration.position import LedgerView, preparation_position

_PAGE = 24


class StageRequest(BaseModel, extra="forbid"):
    stage: str = Field(description=StagePrepareRequest.model_fields["stage"].description)
    parameter: str | None = None
    offset: int = Field(0, ge=0, description=f"First row of up to {_PAGE} parameters.")


def _parameters(engine, keys, effective, parameter):
    """Match keys in the engine's spelling. Compare the two texts, including empty values."""
    identity = load(engine.name).identity
    selected = identity(parameter) if parameter is not None else None
    processed = {identity(k): v for k, v in effective.items()}
    # A catalog keyword can cover multiple written options. Keep every input row.
    requested = [(identity(k.key), k) for k in keys]
    seen = {name for name, _ in requested}
    requested.extend((k, None) for k in processed if k not in seen)
    for name, key in requested:
        if selected is not None and name != selected:
            continue
        value = key.value if key else None
        actual = processed.get(name)
        difference = None
        if effective:
            if value is None:
                difference = "effective only" if actual is not None else None
            elif actual is None:
                difference = "requested only"
            else:
                difference = "same" if value == actual else "changed"
        row = dict(engine=engine.name, key=key.key if key else name,
                   requested=display_value(value, name) if value is not None else None,
                   origin=key.origin if key else engine.name,
                   effective=display_value(actual, name) if actual is not None else None,
                   difference=difference)
        if key and key.status != UNCHANGED:
            row.update(edit=key.status, protocol_value=display_value(key.protocol_value, name))
        yield row


@memory_hashes()
def _show(ctx, args, current):
    ws = ctx.workspace
    policy = SessionPolicy.of(ctx)
    own = SessionPolicy(study=ws.root)

    def check_read(path):
        target = authorize(policy, path, "read")
        require_unsealed(policy, target)
        return target

    def study_file(path):
        return check_read(authorize(own, path, "read"))

    view = LedgerView.read(ws)
    store = existing_jobstore(ws)
    held = preparation_position(ws, args.stage, view, store.list() if store else [],
                                protocol_digest(ws), check_read=check_read)
    current.update(stage=args.stage, preparation=held.state, event=held.source_event)
    event = view.by_id.get(held.source_event)
    readers = {canonical(role): (engine, renders) for engine in adapters() if engine.read_values
               for renders, (role, _) in engine.renders.items()}
    rows, files, findings = [], [], []
    sources = {}
    for artifact in held.files:
        reader = readers.get(canonical(artifact.role))
        if not reader:
            continue
        engine, renders = reader
        path = study_file(ws.root / artifact.path)
        name = artifact.path
        if not path.is_file():
            sources[engine.name] = dict(missing=name, effective=None)
            findings.append(Finding(
                id="FILE_NOT_FOUND", message=f"Missing {artifact.role} file {name}",
                sources=[name], details=dict(role=artifact.role, path=name)))
            continue
        side = sidecar_path(ws.root, name)
        study_file(side)
        writer = next(e for e in reversed(view.events) if e.ok and artifact in e.outputs)
        side_name = str(side.relative_to(ws.root))
        provenance = next((a for a in writer.outputs if a.path == side_name), None)
        origin = file_origin(ctx, name, renders=renders, provenance=provenance)
        findings.extend(f for f in origin.findings if f.details.get("section") == "provenance")
        files.append(name)
        processed = (engine.processed_parameters(event.command, path)
                     if engine.processed_parameters and event.command else None)
        source = sources[engine.name] = dict(requested=name, effective=None)
        effective = {}
        if processed:
            target = study_file(processed)
            output = ws.relpath(processed)
            recorded = next((a for a in event.outputs if ws.root / a.path == processed), None)
            reason = record_status(target, recorded)
            if reason is None:
                try:
                    effective = engine.read_values(target)
                    reason = None if effective else "empty"
                except (OSError, UnicodeError):
                    reason = "unreadable"
            if effective:
                files.append(output)
                source["effective"] = output
            elif reason == "unattested":
                source.update(processed=output, status=reason,
                              attestation="not attested by the record")
            else:
                source.update(processed=output, status=reason)
                findings.append(Finding(
                    id="STAGE_PARAMETERS_UNAVAILABLE",
                    message=f"{engine.name} processed parameters {output}: {reason}",
                    details=dict(engine=engine.name, path=output, status=reason)))
        rows.extend(_parameters(engine, origin.keys, effective, args.parameter))

    if not sources:
        return Out(findings=(Precondition(
            id="STAGE_NOT_PREPARED", message=f"{held.stage}: {held.state}",
            means=f"No input recorded for these roles: {', '.join(readers)}.", needs=["stage"],
            details=dict(stage=held.stage, preparation=held.state),
            suggestion="status show"),))
    end = args.offset + _PAGE
    return Out(values=dict(sources=sources, parameters=rows[args.offset:end], total=len(rows),
                           next_offset=end if end < len(rows) else None),
               files=tuple(files), findings=tuple(findings))


def stage(ctx: ToolContext, **counters) -> Thing:
    """Read the preparation and its study without running a preprocessor."""
    study = status(ctx, **counters)
    current = None

    def state(out):
        nonlocal current
        checked, current = current, None
        return checked if checked is not None else study.read_state(out)

    def show(args):
        nonlocal current
        if ctx.workspace is None:
            return Out(findings=tuple(no_study("stage").findings))
        view = Out()
        current = study.read_state(view)
        return view if view.findings else _show(ctx, args, current)

    return Thing("stage", {
        "show": Action(__doc__, show, StageRequest,
                       valid=schema_example(StageRequest.model_json_schema(), {}), refused={}),
    }, state={}, ctx=ctx, read_state=state, read_cost=study.read_cost,
        steps=(*study.steps, check_file.step))
