"""Compare a stage's rendered parameters with the engine's processed output."""

from pydantic import BaseModel, Field

from myrmidon.console.contract import Action, Out, Thing
from myrmidon.console.status import status
from myrmidon.core.access import SessionPolicy, authorize, require_unsealed
from myrmidon.core.artifacts import memory_hashes
from myrmidon.core.contracts import canonical
from myrmidon.core.simulation import protocol_digest
from myrmidon.core.tool import ToolContext, no_study
from myrmidon.core.validation import Finding, Precondition, received_value
from myrmidon.engines.file_origin import UNCHANGED, check_file, file_origin, sidecar_path
from myrmidon.engines.registry import adapters
from myrmidon.execution.jobs import existing_jobstore
from myrmidon.execution.prepare import StagePrepareRequest
from myrmidon.orchestration.position import LedgerView, preparation_position

_PAGE = 24


class StageRequest(BaseModel, extra="forbid"):
    stage: str = Field(description=StagePrepareRequest.model_fields["stage"].description)
    parameter: str | None = Field(None, description="One engine key. Omit to see all parameters.")
    offset: int = Field(0, ge=0, description="Start at this row, using next_offset to continue.")


def _parameters(engine, keys, effective, parameter):
    """Match keys in the engine's spelling. Compare the two texts, including empty values."""
    requested = {engine.key_form(k.key): k for k in keys}
    selected = engine.key_form(parameter) if parameter is not None else None
    for name in dict.fromkeys([*requested, *effective]):
        if selected is not None and name != selected:
            continue
        key = requested.get(name)
        value = key.value if key else None
        actual = effective.get(name)
        difference = None
        if effective:
            if value is None:
                difference = "effective only" if actual is not None else None
            elif actual is None:
                difference = "requested only"
            else:
                difference = "same" if value == actual else "changed"
        row = dict(engine=engine.name, key=key.key if key else name,
                   requested=received_value(value, name) if value is not None else None,
                   origin=key.origin if key else engine.name,
                   effective=received_value(actual, name) if actual is not None else None,
                   difference=difference)
        if key and key.status != UNCHANGED:
            row.update(edit=key.status, protocol_value=received_value(key.protocol_value, name))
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
    readers = {kind: engine for engine in adapters() if engine.read_values
               for kind, _ in engine.renders.values()}
    rows, files, findings = [], [], []
    sources = {}
    for artifact in held.files:
        engine = readers.get(canonical(artifact.role))
        if not engine:
            continue
        path = study_file(ws.root / artifact.path)
        if not path.is_file():
            continue
        name = ws.relpath(path)
        study_file(sidecar_path(ws.root, name))
        origin = file_origin(ctx, name, all_values=True)
        files.append(name)
        processed = (engine.processed_parameters(event.command, path)
                     if engine.processed_parameters and event.command else None)
        effective = {}
        if processed:
            processed = study_file(processed)
            try:
                effective = engine.read_values(processed)
            except (OSError, UnicodeError):
                effective = {}
            if effective:
                files.append(ws.relpath(processed))
        sources[engine.name] = dict(requested=name,
                                    effective=ws.relpath(processed) if effective else None)
        if not effective:
            findings.append(Finding(
                id="STAGE_PARAMETERS_UNAVAILABLE",
                message=f"No processed parameters are available for {name}.",
                means="The effective values and differences are unknown."))
        rows.extend(_parameters(engine, origin.keys, effective, args.parameter))

    if not sources:
        return Out(findings=(Precondition(
            id="STAGE_NOT_PREPARED", message="No rendered parameter file is available.",
            means="There is no recorded stage input to inspect.", needs=["stage"],
            suggestion="Name a stage with a prepared parameter file."),))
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
        "show": Action(__doc__, show, StageRequest, valid={"stage": "nvt"}, refused={},
                       rules=("Requested values and origins come from the current input and "
                              "its record. Effective values come from the output named by the "
                              "recorded compile command.",
                              "Differences compare parameter text. A null difference means "
                              "there is no comparison.")),
        "check": "Show reads the preparation without checking settings.",
        "preview": "Show reads an existing preparation. It cannot compile a draft.",
        "diff": "Show includes the difference for each parameter.",
        "explain": "Show includes each value's origin. Use parameter to select one key.",
        "try": "Inspecting the stage does not start a trial.",
        "do": "This view cannot prepare or run a stage.",
    }, state={}, ctx=ctx, read_state=state, read_cost=study.read_cost, steps=(check_file.step,))
