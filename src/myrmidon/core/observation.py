"""The observation: the feedback contract between harness and model.

Every tool returns one Observation — never raw stdout. Beside the fields every result has,
a tool states its own data as a typed :class:`Result` in ``result``, or as keyword fields
(``Observation(ok=True, summary=..., n_atoms=33497)``); the model is shown either under
``data``. Values in it are computed by harness code parsing engine output files; the model
composes interpretation around them but is never their source.
"""

from __future__ import annotations

import json
from collections import Counter
from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    SerializeAsAny,
    ValidationError,
    field_validator,
)

from myrmidon.core.artifacts import ATOM_EVIDENCE, ArtifactRef
from myrmidon.core.validation import Finding


class ToolError(BaseModel):
    """Why a call did not do what it was asked, in the words of what refused it: a code a
    reader can match, the message, and the one move that would change the outcome."""

    code: str
    message: str
    hint: str = ""
    argument_names: list[str] = Field(default_factory=list, exclude=True)

    @classmethod
    def from_validation(cls, exc: ValidationError, hint: str = "") -> ToolError:
        """Keep the validator's locations and messages without its input previews."""
        errors = exc.errors(include_input=False)
        lines = []
        names = set()
        for error in errors:
            path = ".".join(map(str, error["loc"]))
            if path:
                names.add(path)
            lines.append(f"{path}: {error['msg']}" if path else error["msg"])
        return cls(code="INVALID_PARAMS", message="\n".join(lines), hint=hint,
                   argument_names=sorted(names))


#: a result type's name -> its class, so a result read back from a record is the typed
#: object it was written from
RESULT_TYPES: dict[str, type[Result]] = {}


class Result(BaseModel):
    """What a tool's call found, as a declared type: a subclass states ``result_type`` as a
    name of its own and its fields, and is read back from a record by that name."""

    result_type: str

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs) -> None:
        name = cls.model_fields["result_type"].default
        if isinstance(name, str) and name:
            RESULT_TYPES[name] = cls

    def measured(self) -> dict:
        """What a ledger event's ``measured`` keeps of this result; empty for a result that
        measures nothing."""
        return {}

    def shown(self) -> dict:
        """The result as a model reads it, under an observation's ``data``."""
        return self.model_dump(mode="json", exclude={"result_type"}, exclude_none=True)


class LiveEvidence(Result):
    """Immutable evidence from one attempt while its outputs are still provisional."""

    result_type: Literal["live_evidence"] = "live_evidence"
    provisional: Literal[True] = True
    observation_id: str
    observed_at: str
    attempt_id: str
    stage: str
    segment: str
    state: str
    engine: str
    property: str | None = None
    available: bool
    reason: str | None = None
    sources: list[dict] = Field(default_factory=list)
    submitted_inputs: list[dict] = Field(default_factory=list)
    preparation: list[str] = Field(default_factory=list)
    collection: dict
    freshness: dict
    evidence: dict = Field(default_factory=dict)


def read_result(value):
    """A result as its record states it, typed by the name it carries; ValueError for a name
    no result type states."""
    if value is None or isinstance(value, Result):
        return value
    name = value.get("result_type") if isinstance(value, dict) else None
    if name not in RESULT_TYPES:
        raise ValueError(f"no result type {name!r}; known: {', '.join(sorted(RESULT_TYPES))}")
    return RESULT_TYPES[name].model_validate(value)


class PositionChange(BaseModel):
    """A semantic transition, tied to the event that made it visible."""

    subject: str
    before: str | None = None
    after: str
    source_event: str | None = None


class EventTime(BaseModel):
    event_id: str
    timestamp: str


class JobFreshness(BaseModel):
    """Backend observation time is distinct from submission and rendering time."""

    job_id: str
    state: str
    observed_at: str | None = None
    last_refresh_attempt_at: str | None = None
    refresh_status: Literal['observed', 'failed', 'not_refreshed', 'legacy_unknown']
    refresh_error: str | None = None
    backend_detail: str | None = None
    exit_signal: int | None = None


class EndedJob(BaseModel):
    """A job in a final state, by the name it was submitted under."""

    job_id: str
    name: str | None = None
    state: str


class ViewFreshness(BaseModel):
    generated_at: str
    last_event: EventTime | None = None
    jobs: list[JobFreshness] = Field(default_factory=list)
    # jobs in a final state that ``jobs`` leaves out
    jobs_ended: int | None = None
    # the latest jobs to end whose end no status call has collected yet
    ended_uncollected: list[EndedJob] = Field(default_factory=list)


class Observation(BaseModel):
    # a tool's own data rides in ``result``, or as extra fields; an extra field it did not
    # state reads as None
    model_config = ConfigDict(extra="allow")

    ok: bool
    summary: str  # 1-3 lines, model-facing
    study: str | None = None
    changed: list[PositionChange] = Field(default_factory=list)
    freshness: ViewFreshness | None = None
    error: ToolError | None = None  # set when the call was refused or could not run
    # what the engines' checks and the harness noticed, each with what it means: read,
    # decide, and record the reason; a refusal carries its stopping finding first
    findings: list[Finding] = Field(default_factory=list)
    # values the harness derived from the system's files instead of asking for them
    facts: list[str] = Field(default_factory=list)
    artifacts: list[ArtifactRef] = Field(default_factory=list)  # produced (outputs)
    # what the call found, as a declared type
    result: SerializeAsAny[Result] | None = None
    inputs: list[ArtifactRef] = Field(default_factory=list)  # consumed, hashed
    provenance_id: str | None = None
    command: list[str] | None = None  # exact argv when a binary ran
    log_tail: str | None = None  # truncated, only on failure
    # Original fields for the assignment receipt. Finalization still contributes its
    # usual freshness, changes and provenance to both versions.
    recorded_fields: dict = Field(default_factory=dict, exclude=True, repr=False)
    # Harness-only hint, never model-visible: False = do not write a ledger
    # event for this call (unchanged job polls). Failures are always recorded.
    record: bool = Field(default=True, exclude=True)
    # A step declaring preserved order must also witness it on this call.
    preserved_order: bool = Field(default=False, exclude=True)
    # Harness-only: the ledger event kind this call writes. "call" is an action;
    # "observe" is a look at something already running, which a summary counts
    # apart from the work.
    kind: str = Field(default="call", exclude=True)
    # Harness-only: why the registry could not carry the call out — "invalid_params",
    # "no_workspace", "gate_refused" or "raised" — and None when the tool ran, whatever it
    # reported. A diagnosis of a failed run is ok=False and ran: it is the right behaviour,
    # not a failed call.
    failure: str | None = Field(default=None, exclude=True)
    # Harness-only: True asks the result's finalizer for the study's whole position; a
    # result otherwise states what its call changed
    include_position: bool = Field(default=False, exclude=True)
    # Harness-only: durable knowledge this call drew on beyond its findings, recorded in
    # the event's knowledge_refs (an input set rendered, as `inputset:<id>@v<N>#<sha256>`)
    refs: list[str] = Field(default_factory=list, exclude=True)
    # Harness-only: data fields the model is not shown — kept for the code and the record,
    # and on disk beside the file the call wrote (a sidecar, the report)
    quiet: set[str] = Field(default_factory=set, exclude=True)

    def presented(self, **fields) -> Observation:
        """Change only the reply, retaining the original values for result digests."""
        original = {key: getattr(self, key) for key in fields}
        return self.model_copy(update={**fields,
                                       "recorded_fields": original | self.recorded_fields})

    @field_validator("result", mode="before")
    @classmethod
    def _typed(cls, value):
        return read_result(value)

    @field_validator("findings", mode="before")
    @classmethod
    def _kinds(cls, value):
        # read back from a record, each finding keeps the kind its severity names
        return [Finding.read(f) for f in value] if isinstance(value, list) else value

    def model_post_init(self, _context) -> None:
        for name, value in (self.model_extra or {}).items():
            self.model_extra[name] = _plain(value)

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, _plain(value) if name not in type(self).model_fields
                            else value)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name.startswith("_"):
                raise
            return None  # a data field this tool did not state


def failed(code: str, message: str, hint: str = "", *, summary: str | None = None,
           **data) -> Observation:
    """A call that ran and could not do what it was asked: a code unique to the cause, the
    message in the words of what failed (an engine's own first error line), and the one move
    that changes the outcome, empty when the harness knows none. ``data`` rides along as the
    observation's fields (``log_tail``, ``command``, ``artifacts``, ``findings``, ...)."""
    return Observation(ok=False, summary=summary or message,
                       error=ToolError(code=code, message=message, hint=hint), **data)


def refused(findings: list[Finding], *, summary: str | None = None, **data) -> Observation:
    """A call that cannot run as made: its first finding is the error (the code its id, the
    hint its suggestion, else the parameters any one of which resolves it), every finding
    kept."""
    first = findings[0]
    hint = first.suggestion or (f"set {' or '.join(first.needs)}" if first.needs else "")
    return Observation(ok=False, summary=summary or first.message,
                       error=ToolError(code=first.id, message=first.message, hint=hint),
                       findings=list(findings), **data)


def _plain(value):
    """A numpy value as the Python number or list it is, anywhere in a data field: a typed
    field once coerced it, and the JSON a model is shown cannot carry it."""
    if type(value).__module__ == "numpy" and hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def inputset_ref(set_id: str, version: int, sha256: str) -> str:
    """How a ledger event names the input set a file was rendered from."""
    return f"inputset:{set_id}@v{version}#{sha256}"


def parse_inputset_ref(ref: str) -> tuple[str, int, str] | None:
    """(id, version, sha256) of an ``inputset:`` ref; None for any other."""
    if not ref.startswith("inputset:"):
        return None
    body, _, sha = ref.removeprefix("inputset:").partition("#")
    set_id, _, version = body.partition("@v")
    try:
        return set_id, int(version), sha
    except ValueError:
        return None


def _strip_empty(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip_empty(v) for k, v in value.items()
                if v is not None and v != [] and v != {} and v != ""}
    if isinstance(value, list):
        return [_strip_empty(x) for x in value]
    return value


def model_view(obs: Observation) -> dict:
    """What a model is shown of an observation: the fields every result has, the tool's own
    under ``data`` (its typed result as that result shows itself), without the empty lists
    and maps a result carries by default. Presence
    still means something — an empty list a tool sets on purpose is indistinguishable from
    the default, and was never information. The transcript keeps the full dump."""
    dump = obs.model_dump(mode="json", exclude_none=True)
    for field in ("inputs", "artifacts"):
        dump[field] = [ref for ref in dump[field] if ref["role"] not in ATOM_EVIDENCE]
    dump.pop("result", None)
    data = {k: dump.pop(k) for k in list(dump) if k not in type(obs).model_fields
            and k not in obs.quiet}
    if obs.result is not None:
        data |= obs.result.shown()
    for k in obs.quiet:
        dump.pop(k, None)
    if data:
        dump["data"] = data
    return _strip_empty(dump)


def delivered_text(view: dict) -> str:
    """The one serialisation of a result as a client receives it: compact JSON, which a
    delivery budget measures and the server sends."""
    return json.dumps(view, ensure_ascii=False, separators=(",", ":"))


class DeliveryBudget(BaseModel):
    """A measured client limit, in its actual transport units."""

    limit: int = Field(gt=0)
    unit: Literal['bytes', 'characters']

    def size(self, value: dict) -> int:
        text = delivered_text(value)
        return len(text.encode('utf-8')) if self.unit == 'bytes' else len(text)


#: the least room for which the longest text of a result is cut alone, in characters; under
#: it every text is held to an allowance instead
_TEXT_ROOM = 1024


def _longest_text(value, path: tuple = ()) -> tuple[int, tuple]:
    """(length, path) of the longest text anywhere in a view; (0, ()) for none."""
    if isinstance(value, str):
        return len(value), path
    entries = (value.items() if isinstance(value, dict)
               else enumerate(value) if isinstance(value, list) else ())
    return max((_longest_text(v, (*path, k)) for k, v in entries),
               key=lambda found: found[0], default=(0, ()))


def _with_text(value, path: tuple, text: str):
    """A copy of a view with the text at ``path`` replaced."""
    if not path:
        return text
    if isinstance(value, dict):
        return {**value, path[0]: _with_text(value[path[0]], path[1:], text)}
    return [_with_text(v, path[1:], text) if i == path[0] else v for i, v in enumerate(value)]


def _longest_text_cut(full: dict, budget: DeliveryBudget, detail: dict | None,
                      unkept: str | None) -> dict | None:
    """A view in which the longest text alone is cut, to the room the rest of the result
    leaves, with the characters kept and the text's length stated; None where the rest
    leaves under ``_TEXT_ROOM``. An error's texts are not the one cut."""
    total, path = _longest_text({k: v for k, v in full.items() if k != 'error'})
    field = ".".join(str(p) for p in path)

    def view(kept: int) -> dict:
        out = _with_text(full, path, full_text[:kept])
        out["cut"] = {"field": field, "kept_chars": kept, "total_chars": total}
        if detail:
            out["detail"] = {**detail, "omitted_fields": [str(path[0])]}
            out["delivery_notice"] = (
                f"The first {kept} of {total} characters of {field}; file_read "
                f"path={detail['path']} reads the whole result.")
        else:
            out["omitted_fields"] = [str(path[0])]
            out["delivery_notice"] = unkept
        return out

    if total < _TEXT_ROOM:
        return None
    full_text = full
    for key in path:
        full_text = full_text[key]
    if budget.size(view(_TEXT_ROOM)) > budget.limit:
        return None
    low, high = _TEXT_ROOM, total  # the most characters that fit: the size grows with them
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if budget.size(view(middle)) <= budget.limit \
            else (low, middle - 1)
    return view(low)


def delivery_view(obs: Observation, *, budget: DeliveryBudget | None = None,
                  detail: dict | None = None, unkept: str | None = None) -> dict:
    """Pure structural projection; the caller persists full evidence before shortening.

    Without a measured limit the view is unchanged. An insufficient limit raises. An
    oversized result without a retrieval reference raises unless ``unkept`` says why
    nothing holds it whole: it is then shortened with that notice and names no file.
    A shortened view keeps every number, boolean and text entry of ``data`` and holds its
    tables and nested maps to the allowance; only where that cannot fit are its entries
    held to the allowance too. Where one text is what exceeds the limit, that text alone is
    cut, to the room the rest leaves, and everything else is delivered as it is. An error's
    code, message and hint stay whole wherever the rest can be held to an allowance beside
    them with every finding still told apart; its texts are shortened before a finding is
    left out. Findings stay one entry each (one for those that repeat
    word for word, counted), their texts held to the widest allowance that fits; only
    where that cannot fit are they grouped by severity, id
    and the reason their details state, one example of each group beside the details of
    every finding of the group (``members``), so each finding is still told apart. Where
    the allowance holds fewer members or groups than there are, a group counts the members
    it leaves out (``omitted_member_count``), the findings neither shown nor listed are
    counted (``omitted_finding_count``) and the notice states them beside the file that
    holds them.
    """
    full = model_view(obs)
    if budget is None:
        return full
    if detail is not None and (not detail.get('path') or not detail.get('sha256')):
        raise ValueError('delivery requires a complete persisted detail reference')
    candidate = ({**full, 'detail': {**detail, 'omitted_fields': []}} if detail else full)
    if budget.size(candidate) <= budget.limit:
        return candidate
    if (not detail or not detail.get('path') or not detail.get('sha256')) and not unkept:
        raise ValueError('oversized observation requires a persisted detail reference')
    cut = _longest_text_cut(full, budget, detail, unkept)
    if cut is not None:
        return cut

    groups: dict[tuple[str, str], dict] = {}
    for finding in full.get('findings', []):
        key = (finding['severity'], finding['id'],
               str((finding.get('details') or {}).get('reason', '')))
        if key not in groups:
            groups[key] = {**finding, 'count': 0, 'members': []}
        groups[key]['count'] += 1
        groups[key]['members'].append({k: v for k, v in (finding.get('details') or {}).items()
                                       if k != 'reason'})
    ordered = sorted(groups.values(), key=lambda f: (
        {'block': 0, 'warn': 1, 'info': 2}[f['severity']], f['id']))
    distinct = Counter(delivered_text(f) for f in full.get('findings', []))

    def compact(value, width, items, *, tables=False, depth=0, scalars=False):
        if isinstance(value, str):
            return value if len(value) <= width else value[:width] + '… [detail omitted]'
        if isinstance(value, list):
            examples = [compact(v, width, items, tables=tables, depth=depth + 1)
                        for v in value[:items]]
            if tables and len(value) > items:
                return {'count': len(value), 'examples': examples,
                        'omitted_count': len(value) - items}
            return examples
        if isinstance(value, dict):
            if depth > 8:
                return {'omitted_keys': len(value)}
            capped = [k for k in value if not scalars or isinstance(value[k], dict | list)]
            dropped = set(capped[max(16, items * 4):])
            out = {k: compact(value[k], width, items, tables=tables, depth=depth + 1)
                   for k in value if k not in dropped}
            if dropped:
                out['omitted_keys'] = len(dropped)
            return out
        return value

    def shown(finding, width, items):
        return {**compact({k: v for k, v in finding.items() if k not in ('count', 'members')},
                          width, items, tables=True),
                'id': finding['id'], 'severity': finding['severity']}

    tiers = [(512, 8), (256, 4), (128, 2), (64, 1)]
    # each finding alone at the widest allowance that fits, then one example a group beside
    # its members: all of them, then as many as the allowance holds, then none
    # every finding is told apart with the error shortened before any is left out beside
    # the error whole: the file the notice names holds the error's whole text. Of the views
    # that fit, the first that leaves out the fewest findings is the one delivered
    fewest: tuple[int, dict] | None = None
    for listing, whole, scalars, (width, items) in [
            (listing, whole, every, tier)
            for listing in (('each', 'all', 'some', 'none') if ordered else ('none',))
            for whole in ((True, False) if 'error' in full else (False,))
            for every in (True, False) for tier in tiers]:
        rest = {key: compact(value, width, items, tables=key == 'data',
                             scalars=scalars and key == 'data')
                for key, value in full.items() if key != 'findings'}
        if 'error' in full:
            rest['error'] = full['error'] if whole else {**rest['error'],
                                                         'code': full['error']['code']}
        if full.get('freshness', {}).get('jobs'):
            rest['job_count'] = len(full['freshness']['jobs'])
        listed = {'all': len(full.get('findings', [])), 'some': items * 4}.get(listing, 0)
        for each in [w for w, _ in tiers if w <= width] if listing == 'each' else [0]:
            view = dict(rest)
            if each:
                view['findings'] = [
                    {**shown(json.loads(f), each, items), **({'count': n} if n > 1 else {})}
                    for f, n in distinct.items()]
                view['finding_count'] = len(full['findings'])
            elif ordered:
                view['findings'] = []
                for f in ordered[:items]:
                    members = [compact(m, width, items, tables=True)
                               for m in f['members'][:listed]] if (
                                   f['count'] > 1 and any(f['members'])) else []
                    view['findings'].append({
                        **shown(f, width, items), 'count': f['count'],
                        **({'members': members,
                            'omitted_member_count': f['count'] - len(members)}
                           if members else {})})
                view['finding_count'] = len(full['findings'])
                view['finding_group_count'] = len(ordered)
                view['omitted_finding_groups'] = max(0, len(ordered) - items)
                view['omitted_finding_count'] = len(full['findings']) - sum(
                    len(f.get('members', [f])) for f in view['findings'])
            omitted = sorted(key for key in full if view.get(key) != full[key])
            unshown = view.get('omitted_finding_count')
            left_out = (f"{unshown} of {len(full['findings'])} findings are not shown"
                        if unshown else '')
            if detail:
                view['detail'] = {**detail, 'omitted_fields': omitted}
                view['delivery_notice'] = (
                    'Abbreviated; ' + (left_out + '; ' if left_out else '')
                    + f"file_read path={detail['path']} reads the whole result.")
            else:
                view['omitted_fields'] = omitted
                view['delivery_notice'] = f'{unkept} {left_out}.' if left_out else unkept
            if budget.size(view) <= budget.limit and (fewest is None
                                                      or (unshown or 0) < fewest[0]):
                fewest = (unshown or 0, view)
            if fewest is not None and not fewest[0]:
                return fewest[1]
    if fewest is not None:
        return fewest[1]
    raise ValueError('delivery budget cannot hold the critical evidence and detail reference')


class ProgressFact(BaseModel):
    value: float | bool | None = None
    unit: str | None = None
    source: str | None = None  # defaults to the progress source
    step: int | None = None
    unavailable_reason: str | None = None


class InnerProgress(BaseModel):
    label: str
    block: int  # byte offset of the block header in the source
    iteration: int | None = None
    limit: int | None = None
    step: int | None = None


MAX_TEMPERATURE_SAMPLES = 128


class TemperatureSample(BaseModel):
    """A complete temperature measurement and its step-matched reference, when available."""

    step: int
    measured_k: FiniteFloat
    reference_k: FiniteFloat | None = None
    time_ps: FiniteFloat | None = None
    unavailable_reason: str | None = None


class RunProgress(BaseModel):
    step: int | None = None
    time_ps: float | None = None
    ns_per_day: float | None = None
    ns_per_day_availability: Literal["historical"] | None = None
    attempt_id: str | None = None
    source: str | None = None
    segment: str | None = None
    start_offset: int | None = None
    observed_at: str | None = None
    last_source_change_at: str | None = None
    last_progress_change_at: str | None = None
    availability: Literal["measured", "unavailable", "historical"] = "unavailable"
    unavailable_reason: str | None = None
    sample_gap: str | None = None
    initial_step: int | None = None
    steps_completed: int | None = None
    steps_requested: int | None = None
    steps_remaining: int | None = None
    work_unit: str | None = None
    seconds_per_step: float | None = None
    projected_additional_steps: int | None = None
    inner: InnerProgress | None = None
    last_inner: InnerProgress | None = None
    facts: dict[str, ProgressFact] = Field(default_factory=dict)
    temperature_samples: list[TemperatureSample] = Field(
        default_factory=list, max_length=MAX_TEMPERATURE_SAMPLES,
        description="Complete temperature samples newly read on this poll in the current segment.",
    )
    previous: RunProgress | None = None


class JobState(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    # a scheduler kill at the walltime: a failure whose cause is already known, and the
    # one state that says so without reading the log
    TIMEOUT = "TIMEOUT"
    UNKNOWN = "UNKNOWN"

    @property
    def terminal(self) -> bool:
        return self in (
            JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED, JobState.TIMEOUT,
        )


class ToolTally(BaseModel):
    tool: str
    calls: int
    failed: int = 0


class JobTally(BaseModel):
    job_id: str
    label: str | None = None
    state: str
    submitted_at: str
    core_h_estimate: float | None = None
    core_h_actual: float | None = None


class InputSetSource(BaseModel):
    kind: str
    text: str
    locator: str | None = None
    sha256: str | None = None
    evidence: list[str] = Field(default_factory=list)


class InputSetHit(BaseModel):
    id: str
    title: str
    applicability: str
    system_class: str = ""  # the class of system its values hold for: read it before using
    scope: str = "project"  # what the inputset claims to be true for
    layer: str | None = None  # which layer it was actually found in
    version: int = 1
    renders: str | None = None  # the file kind these values are written into
    parameters: dict = Field(default_factory=dict)
    # What the input set refuses to supply and how to obtain it, and why each value it does
    # supply is what it is. Without these a caller can only discover a value's reason by
    # overriding it and reading the response — that is, by trying it.
    required_from_user: dict[str, str] = Field(default_factory=dict)
    rationale: dict[str, str] = Field(default_factory=dict)
    derivable: dict[str, str] = Field(default_factory=dict)
    sources: list[InputSetSource] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)  # the v1 text view
    pitfalls: list[str] = Field(default_factory=list)  # finding ids that bite this recipe
    validated_by: list[str] = Field(default_factory=list)
    notes: str = ""


class ProtocolHit(BaseModel):
    """One published pipeline, on the wire."""

    id: str
    title: str
    applicability: str
    system_class: str = ""  # the class of system its values hold for: read it before using
    scope: str = "project"
    layer: str | None = None
    version: int = 1
    given: list[str] = Field(default_factory=list)  # the file kinds the researcher brings
    # its stages as a mandate's method states them, each with its price here
    stages: list[dict] = Field(default_factory=list)
    deliverables: list[dict] = Field(default_factory=list)
    # the QM method and coupling its QM/MM stages were measured with, as a mandate's
    # hamiltonian states them
    hamiltonian: dict | None = None
    total_core_h: float = 0.0  # its stages priced on this machine, for no system in particular
    unpriced: list[str] = Field(default_factory=list)  # stages that total leaves out
    citations: list[str] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)
    notes: str = ""


class ReportValue(BaseModel):
    """One parsed value in a study report, with where it came from."""

    step: str
    label: str
    value: float | int | bool | str
    unit: str = ""
    quantity: str = ""  # what a measurement's statistic is of, when it states several
    event: str  # the ledger event of the call that produced it
    file: str  # the output it was parsed from


class SkillHit(BaseModel):
    name: str
    description: str = ""
    question: str = ""  # the researcher's sentence this skill is for


