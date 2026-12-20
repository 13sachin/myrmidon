"""Model-agnostic agent loop: the native way to drive the registry.

Same tools, same gates, same provenance as the MCP path — plus hard stops
(max turns, token budget, wall clock) and a full episode transcript.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event

from pydantic import BaseModel, Field

from myrmidon.core.observation import (
    DeliveryBudget,
    JobState,
    LiveEvidence,
    Observation,
    delivered_text,
    failed,
    model_view,
)
from myrmidon.core.study_spec import Workflow, workflow
from myrmidon.core.tool import REGISTRY, Refused, ToolContext, ToolRegistry
from myrmidon.core.validation import Precondition
from myrmidon.execution.files import PAGE_CHARS
from myrmidon.execution.jobs import WATCH_CANCEL_EVENT
from myrmidon.orchestration import pipeline
from myrmidon.orchestration.continuation import (
    LOCK_FILENAME,
    OPERATOR_TURN_LIMIT,
    _lock,
    claim_operator_turn,
)
from myrmidon.orchestration.prompts import default_system_prompt, read_attachment
from myrmidon.orchestration.roles import (
    BUDGET_STOPS,
    OPERATOR_SECONDS,
    OPERATOR_TOKEN_LIMIT,
    ROLE_SECONDS,
    RoleRequest,
    RoleResult,
    ScopedTools,
    StopReason,
    watch_reply,
)
from myrmidon.orchestration.spec import pinned_spec
from myrmidon.server.agent.pydantic_adapter import PydanticCompletion
from myrmidon.server.agent.transcript import (
    TRANSCRIPT_FORMAT,
    Transcript,
    digest,
    image_part,
    trace_history,
)
from myrmidon.server.delivery import prepare_delivery
from myrmidon.server.relay import DEFAULT_OUTPUT, AssignmentMeter
from myrmidon.server.tool_session import PERSON_ACTIONS, PERSON_ONLY
from myrmidon.tools.profiles import (
    LEAD_PHASE,
    OPERATOR_STAGE_FIELDS,
    by_name,
    lead_phases,
    operator_refusal,
    phases_showing,
    recovery_assignment,
    shown,
    tool_schemas,
)

#: what one tool result may take of the model's context, measured on the text it is sent
#: as (``delivered_text``). A skill or topic part (``knowledge/docs.py`` ``PART_CHARS``)
#: fits whole beside the listing it comes with; a longer result is sent abbreviated with
#: the study file that holds it whole (``server/delivery.py``)
RESULT_BUDGET = DeliveryBudget(limit=12_000, unit="characters")
#: the most of a summary, an error's code or its repair an old result keeps
BRIEF_CHARS = 300
#: tool results this many model calls old are sent as their outcome and summary line: the
#: whole stays in the history and the transcript, and the ledger has every number. The
#: calls are the session's own, the replies its history holds, so a session's first results
#: are whole whatever its transcript recorded before it. The boundary moves in steps of
#: this many calls, so the history a provider caches as a prefix changes once a step
#: rather than on every call
STUB_AFTER_CALLS = 6
#: the tools whose results stay whole in a session's history however old: the guidance a
#: session works by, which no call of it changes. A session is one phase of a study, which
#: bounds the text kept. The same call made again in the session is answered with the
#: model call that holds its result, unless it asks for the text ``again``
HELD_WHOLE = frozenset({"skill_lookup"})


def brief(content, read: bool = False) -> str:
    """A tool result as it is sent once it is old: its outcome, its summary, an error's code
    and repair, the ledger event of the call, and what reads it again: the file the study
    kept it whole in, else the ledger event that records the call, else, for the result
    of a tool that only reads (``read``), the same call. The brief of any other result
    names no such route: a call that changes the study is not one to make again for its
    text. A result that is not a JSON object (one cut at a size cap by an earlier version)
    keeps its first characters."""
    try:
        view = json.loads(content or "{}")
    except ValueError:
        view = None
    if not isinstance(view, dict):
        view = {"ok": None, "summary": str(content)}
    out = {"ok": view.get("ok"), "summary": str(view.get("summary") or "")[:BRIEF_CHARS]}
    error = view.get("error")
    if isinstance(error, dict) and (kept := {k: str(error[k])[:BRIEF_CHARS]
                                            for k in ("code", "hint") if error.get(k)}):
        out["error"] = kept
    if view.get("provenance_id"):
        out["provenance_id"] = view["provenance_id"]
    detail = view.get("detail")
    path = detail.get("path") if isinstance(detail, dict) else None
    event = view.get("provenance_id")
    out["stubbed"] = "an earlier result in brief" + (
        f"; file_read path={path} reads it whole" if path
        else f"; the study's ledger records the call as event {event}" if event
        else "; the same call reads it again" if read else "")
    return delivered_text(out)


def stubbed(messages: list[dict], briefs: dict[int, tuple[int, str]], call: int
            ) -> tuple[list[dict], int]:
    """The history as sent at model call ``call``: each tool result in ``briefs`` (its
    index -> the call it answered and its brief) from before the current step's boundary
    replaced by its brief. Returns it and how many were."""
    boundary = (call // STUB_AFTER_CALLS - 1) * STUB_AFTER_CALLS
    out, n = [], 0
    for i, msg in enumerate(messages):
        made, short = briefs.get(i, (call, ""))
        if made >= boundary:
            out.append(msg)
            continue
        out.append({**msg, "content": short})
        n += 1
    return out, n


def _unique_schemas(history: list[dict], sent: list[dict], tools: list[dict]) -> list[dict]:
    """Send each definition once, preferring the catalogue, then the latest result.

    Remove redundant successful lookup pairs, but retain failed calls and their
    diagnostics. Work on the outgoing messages only, leaving the transcript intact.
    """
    catalogue = {t["function"]["name"]: t["function"] for t in tools}
    seen = set()
    omit = set()
    for i in reversed(range(len(history))):
        message = history[i]
        if not (calls := message.get("tool_calls")):
            continue
        # Results follow calls in provider order, including within a single reply.
        for j, call in reversed(list(enumerate(calls, i + 1))):
            if j >= len(history) or history[j].get("tool_call_id") != call["id"]:
                continue
            # The original result identifies a lookup even when sent in brief.
            content = history[j]["content"]
            if '"tool_schema"' not in content:
                continue
            try:
                result = json.loads(content)
            except ValueError:  # Older transcripts can contain results cut mid-JSON.
                continue
            data = result.get("data") if isinstance(result, dict) else None
            if not isinstance(data, dict) or not (schema := data.get("tool_schema")):
                continue
            name = schema["name"]
            if name in seen and result.get("ok") and call["function"]["name"] == "catalog_lookup":
                omit.add(j)
            elif (name in seen or catalogue.get(name) == schema) and sent[j]["content"] == content:
                del data["tool_schema"]
                if not data:
                    del result["data"]
                sent[j] = {**sent[j], "content": delivered_text(result)}
            seen.add(name)
        keep = [call for j, call in enumerate(calls, i + 1) if j not in omit]
        if len(keep) < len(calls):
            if keep or message.get("content"):
                sent[i] = {**message, "tool_calls": keep}
            else:
                omit.add(i)
    return [m for i, m in enumerate(sent) if i not in omit]


#: a model request that timed out, or that the server failed (5xx, 429, a dropped
#: connection), is asked again after each of these waits, growing so an endpoint that stalls
#: for minutes is outlasted, each drawn at random from its upper half so the sessions an
#: outage stopped together do not return together: a slow endpoint answers most calls in a
#: few minutes, and one timeout must not cost an unattended episode. A refusal the request
#: itself earned (400 credit, 401/403 key, a bad parameter) is not retried: it would fail
#: the same way
MODEL_RETRY_WAITS_S = (10.0, 30.0, 90.0, 240.0)
#: how much of a provider's error body the episode keeps
PROVIDER_BODY_CHARS = 600


def transient(exc: BaseException) -> bool:
    """A model-request failure that asking again may cure: a timeout, a lost connection,
    a server error or rate limit; never a 4xx the request itself caused."""
    seen = exc
    while seen is not None:
        status = getattr(seen, "status_code", None)
        if status is None:
            status = getattr(getattr(seen, "response", None), "status_code", None)
        if isinstance(status, int):
            return status >= 500 or status in (408, 409, 429)
        if isinstance(seen, (TimeoutError, ConnectionError)) or type(seen).__name__ in (
                "APITimeoutError", "APIConnectionError", "TimeoutException", "ConnectError",
                "ReadTimeout", "RemoteProtocolError"):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def provider_error(exc: BaseException) -> tuple[int | None, str]:
    """The HTTP status a failed model request was answered with, and the body the provider
    sent with it, as the client or the adapter kept them; (None, "") for a failure no server
    answered (a timeout, a lost connection)."""
    seen = exc
    while seen is not None:
        response = getattr(seen, "response", None)
        status = getattr(seen, "status_code", None) or getattr(response, "status_code", None)
        if isinstance(status, int):
            body = getattr(seen, "body", None)
            if body is None:
                body = getattr(response, "text", "")
            body = body if isinstance(body, str) else json.dumps(body, default=str)
            return status, body[:PROVIDER_BODY_CHARS]
        seen = seen.__cause__ or seen.__context__
    return None, ""


#: what the model is told on the last turn an episode allows, where it is offered no tool
CLOSING_NOTE = ("This is your last turn and no tool can be called. Answer now from what you "
                "have read and done, and say what remains open.")


#: the model calls an episode still allows at which it is told, once, what is left
ALLOWANCE_NOTE_CALLS = 5
ALLOWANCE_NOTE = ("This session allows {calls} more model calls and {tokens} more tokens; "
                  "the last call offers no tool.")
#: and, where the episode is held to what its calls are billed, what that leaves
BILLED_NOTE = (" That figure counts each token of the session once. A call is billed its "
               "whole prompt and its answer: counted so, call by call, the session allows "
               "{billed} more tokens.")

class Episode(BaseModel):
    episode_id: str
    model: str
    task: str
    stop_reason: StopReason
    final_answer: str | None = None
    error: str | None = None  # model/transport failure text (never graded as an answer)
    #: the running job an episode that stopped ``WAITING`` looked at
    waiting_on: str | None = None
    watch: dict | None = None
    #: a failed model request's HTTP status and the body the provider sent with it (None: no
    #: server answered it), and how many times the request was asked again before it failed
    error_status: int | None = None
    error_body: str | None = None
    model_retries: int = 0
    # the sampling parameters every model call carried (empty: provider defaults)
    sampling: dict = Field(default_factory=dict)
    # the named endpoint that served it (server/endpoints.py); None: the provider's own server
    endpoint: str | None = None
    # False when the driver reports no usage (Cursor): the totals are unknown, not zero
    tokens_known: bool = True
    n_turns: int = 0
    n_tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: the tokens of the episode counted once: of each call, the part of its prompt the
    #: call before it neither sent nor answered, and its completion, reasoning included
    #: (a provider that does not state the reasoning among its output tokens leaves what
    #: the next call adds short by it). ``prompt_tokens`` sums every call's whole prompt,
    #: which is what the calls are billed
    new_tokens: int = 0
    #: of ``prompt_tokens``, those the provider states it read from its cache; 0 where it
    #: states none
    cached_tokens: int = 0
    transcript_path: str | None = None
    workspace: str | None = None
    wall_s: float = 0.0  # from the first model call to the answer, or the stop


#: what a tool sent by name states after its description
BY_NAME_NOTE = (" Listed by name: its parameters are not shown yet. A call with arguments "
                "is read by them as any call: one they accept runs. One they do not "
                "accept, and a call with no argument, run nothing and are answered with "
                "the fields they take.")


def named(schema: dict) -> dict:
    """A tool definition as sent by name: its name and description, saying so, with a
    parameter object that states no field."""
    fn = schema["function"]
    return {"type": "function",
            "function": {"name": fn["name"], "description": fn["description"] + BY_NAME_NOTE,
                         "parameters": {"type": "object", "additionalProperties": True}}}


def fields_of(schema: dict) -> dict:
    """What a tool definition's parameters take, in brief: each field's type and the
    fields a call must give."""
    params = schema["function"]["parameters"]

    def kind(field: dict) -> str:
        if "type" in field:
            return str(field["type"])
        options = field.get("anyOf") or field.get("oneOf") or [field]
        return " or ".join(dict.fromkeys(
            str(o.get("type") or o.get("$ref", "").rsplit("/", 1)[-1] or "any")
            for o in options))

    return {"fields": {name: kind(field)
                       for name, field in params.get("properties", {}).items()},
            "required": list(params.get("required", ()))}


def _dump_message(msg) -> dict:
    # reasoning is recorded with the response (`model_call`), never sent back
    return msg.model_dump(exclude_none=True, exclude={"reasoning"})


def _version(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None


class AgentLoop:
    def __init__(
        self,
        model: str,
        ctx: ToolContext,
        registry: ToolRegistry = REGISTRY,
        max_turns: int = 40,
        token_budget: int = 1_500_000,
        billed_budget: int | None = None,
        spend_limit: int | None = None,
        wall_clock_s: float = ROLE_SECONDS,
        transcript_dir: Path = Path("episodes"),
        completion_fn=None,
        unattended: bool = True,
        sampling: dict | None = None,
        connection: dict | None = None,
        endpoint: str | None = None,
        on_event=None,
        opening: dict | None = None,
        retry_waits: tuple[float, ...] | None = None,
        images: bool = False,
        tool_profile: str | None = None,
        assigned_stage: str | None = None,
        assigned_submission: str | None = None,
        mandate_digest: str | None = None,
    ):
        self.model = model
        # whether the model reads an image (session.image_capable): one that does not is
        # never sent one
        self.images = images
        self.retry_waits = tuple(MODEL_RETRY_WAITS_S if retry_waits is None else retry_waits)
        # where the calls go (api_base, api_key): passed on every call, never recorded —
        # unlike `sampling`, which the episode and the report carry
        self.connection = dict(connection or {})
        self.endpoint = endpoint
        # passed on every call and recorded on the episode; a provider that rejects one
        # fails the call visibly rather than running with its own default
        self.sampling = dict(sampling or {})
        self.tool_profile = tool_profile or ctx.config.tool_profile
        # A lead session offers the configured profile's tools for the pinned workflow's
        # phase. A session without a phase offers the whole profile.
        self.phase: str | None = None
        self._workflow: Workflow | None = None
        if self.tool_profile in ("critic", "operator"):
            config = ctx.config.model_copy(update={"tool_profile": self.tool_profile})
            ctx = replace(ctx, config=config, person=None, unattended=True, recovery=None)
            unattended = True
        if self.tool_profile == "operator":
            opening = None
            max_turns = min(max_turns, OPERATOR_TURN_LIMIT)
            token_budget = min(token_budget, OPERATOR_TOKEN_LIMIT)
            wall_clock_s = min(wall_clock_s, OPERATOR_SECONDS)
        self.ctx = ctx
        self.assigned_stage = assigned_stage
        self.assigned_submission = assigned_submission
        self.mandate_digest = mandate_digest
        self._acted = False
        # whether a look at a job still running ends the episode (``StopReason.WAITING``):
        # set by a caller that waits on jobs itself, so the model spends no turn polling
        self.stop_on_wait = False
        self._waiting_on: str | None = None
        self._waiting_watch: dict | None = None
        self._watch_event: dict | None = None
        self._watch_observations: list[str] = []
        self._watch_decided = False
        # the model makes these calls; nobody sees them as they happen
        ctx.unattended = unattended
        # a file is read a page at a time, each page whole within ``RESULT_BUDGET``
        ctx.page_chars = PAGE_CHARS
        self.registry = registry
        self._channel: ScopedTools | None = None
        self._meter: AssignmentMeter | None = None
        self.max_turns = max_turns
        # the episode's work: its tokens counted once (``Episode.new_tokens``)
        self.token_budget = token_budget
        # what the episode's calls may be billed, every prompt and completion summed; None:
        # held to ``token_budget`` and the turns alone
        self.billed_budget = billed_budget
        # the spend its caller still allows: every call's prompt and completion summed
        self.spend_limit = spend_limit
        self.wall_clock_s = wall_clock_s
        self.transcript_dir = transcript_dir
        if completion_fn is None:
            completion_fn = PydanticCompletion()
        self.completion_fn = completion_fn
        # sees every transcript event as it is written, plus "thinking" before each model
        # call (never written): what a terminal renders. Presentation only.
        self.on_event = on_event
        self.messages: list[dict] = []
        # index in self.messages of each tool result -> the reply of the session it
        # answered (the first is 1), and the result in brief
        self._briefs: dict[int, tuple[int, str]] = {}
        # the replies the session's history holds
        self._replies = 0
        # each call of a tool held whole made in this session (its name and arguments) ->
        # the model call its result answered and the hash that result states
        self._held: dict[tuple[str, str], tuple[int, str | None]] = {}
        self.transcript: Transcript | None = None
        self._schemas: list[dict] | None = None
        # the session's schema set, built once a session (``_all_tools``)
        self._offered: list[dict] | None = None
        # the tools of it sent by name -> each one's whole definition, those of them the
        # model's latest reply called, and the calls of them whose arguments the
        # parameters did not accept: answered with the fields, which stay whole
        self._whole: dict[str, dict] = {}
        self._asked: set[str] = set()
        self._answered_fields: set[str] = set()
        # a tool schema the first turn of a session is offered alone, with a call required
        # (session.build_loop gives the skill choice); skipped when the session's tools do
        # not include it, and on a resumed session, which made its choice already
        self.opening = opening
        self._opening_due = False
        # the trace (`model_call` events): how much of self.messages is recorded already,
        # the schema sets written to this transcript, and the requests made so far
        self._sent = 0
        self._schema_hashes: set[str] = set()
        self._calls = 0

    def run(self, task_prompt: str, system_prompt: str | None = None,
            attachments: Sequence[dict] = ()) -> Episode:
        """One question, one episode: what `myrmidon run` asks."""
        self.start(system_prompt)
        return self.ask(task_prompt, attachments)

    def start(self, system_prompt: str | None = None, transcript: Transcript | None = None,
              messages: list[dict] | None = None) -> None:
        """Begin a session, or — given the transcript and messages of one — resume it."""
        self.transcript = transcript or Transcript(self.transcript_dir)
        self.transcript.listener = self.on_event
        self._schemas = self._offered = None
        if messages is not None:
            self.messages = list(messages)
            events = self.transcript.events()
            self._schema_hashes = {e["sha256"] for e in events
                                   if e.get("kind") == "tool_schemas"}
            self._acted = any(e["kind"] == "operator_action" for e in events)
            self._calls = sum(1 for e in events if e.get("kind") == "model_call")
            # a resumed session's results are as old as the replies its history holds
            named = {call["id"]: call["function"]["name"] for m in self.messages
                     for call in m.get("tool_calls") or ()}
            self._replies, self._briefs, self._held = 0, {}, {}
            for i, m in enumerate(self.messages):
                self._replies += m.get("role") == "assistant"
                tool = named.get(m.get("tool_call_id"))
                if m.get("role") == "tool" and tool not in HELD_WHOLE:
                    self._briefs[i] = (self._replies, brief(m["content"], self._reads(tool)))
            self._emit_trace(resumed=True)
            self._record_resumed(events)
            return
        self._sent, self._schema_hashes, self._calls, self._briefs = 0, set(), 0, {}
        self._held, self._replies = {}, 0
        self._emit_trace(resumed=False)
        system = system_prompt or default_system_prompt()
        self.messages = [{"role": "system", "content": system}]
        self.transcript.emit("system", content=system)
        self._opening_due = self.opening is not None

    def ask(self, prompt: str, attachments: Sequence[dict] = (), *,
            watch_event: dict | None = None, cancel: Event | None = None) -> Episode:
        """The researcher's next message, worked until an answer or a stop. The last call
        the episode allows (the last turn of ``max_turns``, the call that reaches
        ``token_budget`` at the size of the one before it, the last that ``billed_budget``
        has room for after one more of the latest call's size, or the one call after a call
        that passed either) offers no tool and says so, so
        an episode at its limit ends ``MAX_TURNS`` or ``TOKEN_BUDGET`` with the model's
        account of where it stands as its answer, not on a call whose result nobody
        reads. ``ALLOWANCE_NOTE_CALLS`` calls before that it is told, once, the calls and
        tokens left.

        ``attachments`` are images of the study shown with the message
        (``transcript.image_part``): the history holds each as that reference, and the
        model's adapter reads the file whenever the message is sent. One the session may
        not show — its model reads no image (``VISUAL_INSPECTION_UNAVAILABLE``), or the
        file is not the image the reference names (``read_attachment``) — is refused here,
        before the message joins the history."""
        transcript = self.transcript
        attachments = list(attachments)
        if attachments and not self.images:
            raise Refused([Precondition(
                id="VISUAL_INSPECTION_UNAVAILABLE",
                message=f"{self.model} reads no image: {len(attachments)} attached",
                suggestion="ask without the images and say that none was inspected")])
        for part in attachments:
            read_attachment(self.ctx, part)
        content = [{"type": "text", "text": prompt}, *attachments] if attachments else prompt
        self.messages.append({"role": "user", "content": content})
        transcript.emit("user", content=prompt,
                        **({"attachments": attachments} if attachments else {}))
        if self._schemas is None:
            self._schemas = self._all_tools()
            transcript.emit("tools", n_tools=len(self._schemas),
                            schema_chars=len(json.dumps(self._schemas, sort_keys=True)))
        opening = self._opening_tool(self._schemas)
        self._opening_due = False
        started = time.monotonic()
        episode = Episode(
            episode_id=transcript.episode_id,
            model=self.model,
            task=prompt,
            stop_reason=StopReason.MAX_TURNS,
            transcript_path=str(transcript.path),
            sampling=self.sampling,
            endpoint=self.endpoint,
        )
        self._waiting_on = None
        self._waiting_watch = None
        self._watch_event = watch_event
        self._watch_decided = False
        self._watch_observations = [
            e["observation_id"] for e in transcript.events()
            if watch_event and e.get("watch_event_id") == watch_event["event_id"]
            and e.get("observation_id")
        ] if watch_event else []
        try:
            self._work(episode, started, cancel, opening)
        except KeyboardInterrupt:
            self._close_open_calls()
            episode.stop_reason = StopReason.INTERRUPTED
            transcript.emit("interrupted", n_turns=episode.n_turns)
        finally:
            if self._meter:
                self._copy_charge(episode)
            self._watch_event = None

        if self.ctx.workspace is not None:
            episode.workspace = str(self.ctx.workspace.root)
        transcript.emit("episode_end", stop_reason=episode.stop_reason.value,
                        n_turns=episode.n_turns,
                        **({"waiting_on": episode.waiting_on} if episode.waiting_on else {}))
        episode.wall_s = round(time.monotonic() - started, 1)
        return episode

    def _emit_trace(self, resumed: bool) -> None:
        """What served this session's calls, once at its start (and again on a resume)."""
        import myrmidon

        self.transcript.emit(
            "trace", format=TRANSCRIPT_FORMAT, resumed=resumed, model=self.model,
            endpoint=self.endpoint,
            adapter=type(self.completion_fn).__name__,
            versions={"myrmidon": myrmidon.__version__,
                      "pydantic-ai-slim": _version("pydantic-ai-slim")},
        )

    def _record_resumed(self, events: list[dict]) -> None:
        """A resumed session's history, as far as the transcript does not have it yet: the
        last answer (appended after its call) and any calls closed by an interrupt. A
        history that is not the one the trace implies is written out whole."""
        recorded = trace_history(events, check=False)
        n = len(recorded)
        if self.messages[:n] == recorded:
            payload = {"append": self.messages[n:]}
        else:
            payload = {"replace": self.messages}
        self.transcript.emit("resumed", n_messages=len(self.messages),
                             sha256=digest(self.messages), **payload)
        self._sent = len(self.messages)

    def _all_tools(self) -> list[dict]:
        """The profile's tool schemas, those of the session's phase where it has one, built
        once a session: every request that offers them carries the same set unchanged, and
        the transcript records it once. The tools the phase's profile sends by name
        (``by_name``) are in it as ``named`` until the session calls them. Such a call is
        read by the tool's parameters and run as any call, but for one with no argument,
        which runs nothing; the set then changes once, to
        that tool's whole definition in the same place (``_send_whole``)."""
        if self._offered is None:
            offered = tool_schemas(self.registry, self.ctx.engines, self.tool_profile,
                                   blinded=self.ctx.blinded)
            self._whole, self._asked = {}, set()
            if self.phase is not None:
                pinned = pinned_spec(self.ctx.workspace)
                self._workflow = workflow(pinned[1].design.kind) if pinned else None
                names = shown(LEAD_PHASE + self.phase, self._workflow)
                offered = [s for s in offered if s["function"]["name"] in names]
                called = {call["function"]["name"] for m in self.messages
                          for call in m.get("tool_calls") or ()}
                brief_names = by_name(LEAD_PHASE + self.phase) - called
                self._whole = {s["function"]["name"]: s for s in offered
                               if s["function"]["name"] in brief_names}
                offered = [named(s) if s["function"]["name"] in self._whole else s
                           for s in offered]
            self._offered = offered
        return self._offered

    def _send_whole(self) -> None:
        """The tools sent by name that the latest reply called are sent whole from the next
        request on, each in its place in the set; the transcript records the change."""
        if not self._asked:
            return
        for i, schema in enumerate(self._offered):
            if schema["function"]["name"] in self._asked:
                self._offered[i] = self._whole.pop(schema["function"]["name"])
        self.transcript.emit("tools", n_tools=len(self._offered), whole=sorted(self._asked),
                             schema_chars=len(json.dumps(self._offered, sort_keys=True)))
        self._asked = set()

    def _reads(self, name: str | None) -> bool:
        """Whether ``name`` is a registered tool that finds or reads and changes nothing."""
        return any(spec.navigation for spec in self.registry.specs() if spec.name == name)

    def _schema_ref(self, tools: list[dict]) -> str:
        """The schema set's hash; the set itself the first time this transcript sees it."""
        sha = hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest()
        if sha not in self._schema_hashes:
            self._schema_hashes.add(sha)
            self.transcript.emit("tool_schemas", sha256=sha, schemas=tools)
        return sha

    def _redacted(self, text: str) -> str:
        """A provider's words with the key they echo taken out, so no record holds it."""
        key = self.connection.get("api_key")
        return text.replace(key, "[api_key]") if key else text

    def _record_call(self, request: dict, turn: int, model_s: float, response=None,
                     error: str | None = None, held_jobs: Sequence[str] = ()) -> None:
        """One request to the model, verbatim: what was added to the history since the
        previous one, the schema set, the settings (never the connection), and the reply
        or the error. Every text the loop sends reaches the model through self.messages,
        so it is in some call's ``append`` without its sender having to record it."""
        self._calls += 1
        self._sent += len(request["append"])
        record = dict(call=self._calls, turn=turn, model=self.model,
                      model_s=round(model_s, 3), **request)
        if self._meter:
            record["assignment_id"] = self._meter.request.assignment_id
        if response is not None:
            choice = response.choices[0]
            msg = choice.message
            usage = getattr(response, "usage", None)
            if held_jobs:
                record["held_jobs"] = list(held_jobs)
            record["held_response" if held_jobs else "response"] = {
                "content": getattr(msg, "content", None),
                "tool_calls": [{"id": tc.id, "name": tc.function.name,
                                "arguments": tc.function.arguments}
                               for tc in getattr(msg, "tool_calls", None) or []],
                "reasoning": getattr(msg, "reasoning", None),
                "finish_reason": getattr(choice, "finish_reason", None),
                "provider_finish_reason": getattr(response, "provider_finish_reason", None),
                "usage": None if usage is None else {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "cached_tokens": getattr(usage, "cached_tokens", 0) or 0},
            }
        else:
            record["error"] = error
        self.transcript.emit("model_call", **record)

    def _notify(self, kind: str, **payload) -> None:
        if self.on_event is not None:
            self.on_event({"kind": kind, **payload})

    @contextmanager
    def _watch_model(self):
        """Poll approved jobs while the model has control, then join before running tools."""
        stopped_jobs: list[str] = []
        ctx = replace(self.ctx, person=None)
        first = (pipeline.watch_jobs(ctx, digest=self.mandate_digest)
                 if self.tool_profile not in ("critic", "operator") else ())
        if not first:
            yield stopped_jobs
            return

        finished = Event()
        watched = set(first)

        def watch():
            jobs = first
            interval = pipeline.poll_seconds_of(ctx)
            while jobs and not finished.is_set():
                watched.update(jobs)
                observations = []
                for job_id in jobs:
                    if finished.is_set():
                        return
                    observations.append(pipeline.job_status_of(
                        ctx, pipeline.JobStatusRequest(job_id=job_id), active=True))
                if finished.wait(pipeline.poll_delay(interval, observations)):
                    return
                jobs = pipeline.watch_jobs(ctx, digest=self.mandate_digest)

        with ThreadPoolExecutor(max_workers=1) as worker:
            running = worker.submit(watch)
            try:
                yield stopped_jobs
            finally:
                finished.set()
                running.result()
        store = pipeline.existing_jobstore(ctx.workspace)
        for job_id in sorted(watched):
            if pipeline.job_stopped(store, job_id):
                stopped_jobs.append(job_id)

    def _opening_tool(self, tools: Sequence[dict]) -> dict | None:
        if self._opening_due and any(
                s["function"]["name"] == self.opening["function"]["name"] for s in tools):
            return self.opening
        return None

    def _copy_charge(self, episode: Episode) -> None:
        for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "new_tokens"):
            setattr(episode, key, self._meter.usage[key])

    def _complete(self, *, messages, tools, **settings):
        """Apply the same admission to loop retries and provider adapter retries."""
        meter = self._meter
        kwargs = dict(model=self.model, messages=messages, tools=tools, **settings)
        if meter is None:
            return self.completion_fn(**kwargs)

        # Bound the serialized history and declarations by bytes, including images.
        prompt = len(json.dumps([messages, tools], default=str).encode()) + sum(
            len(read_attachment(self.ctx, part)) for message in messages
            if isinstance(message.get("content"), list) for part in message["content"]
            if part["type"] == "image")
        output = kwargs["max_tokens"]

        def invoke(provider):
            def send():
                response = provider()
                choice = response.choices[0]
                usage = getattr(response, "usage", None)
                said = {}
                # Synchronous adapters may return a complete message without a finish field.
                if getattr(choice, "finish_reason", "stop") in ("stop", "tool_calls"):
                    said = {key: getattr(usage, key) for key in (
                        "prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens",
                        "total_tokens") if hasattr(usage, key)}
                return 200, said, None, response

            return meter.forward(meter.hold(prompt, output), send)

        if isinstance(self.completion_fn, PydanticCompletion):
            return self.completion_fn(**kwargs, invoke=invoke)
        return invoke(lambda: self.completion_fn(**kwargs))

    def _work(self, episode: Episode, started: float, cancel: Event | None,
              opening_tool: dict | None) -> None:
        transcript, messages = self.transcript, self.messages
        # the prompt and completion of the latest call, what of them it added to the
        # episode, what it was billed, and whether the allowance left has been stated
        last_call, last_new, last_billed, told = 0, 0, 0, False

        while True:
            if self.tool_profile == "operator" and self._acted:
                episode.stop_reason = StopReason.COMPLETED
                break
            if episode.n_turns >= self.max_turns:
                episode.stop_reason = StopReason.MAX_TURNS
                break
            # a call that added more than the allowance had left is followed by the closing
            # call all the same; the caller's ceiling, and an allowance no call fits, end it
            spent = self._tokens_spent(episode)
            if spent is StopReason.TOKEN_CEILING or (spent and not episode.n_turns):
                episode.stop_reason = spent
                break
            if time.monotonic() - started >= self.wall_clock_s:
                episode.stop_reason = StopReason.WALL_CLOCK
                break

            if (self.tool_profile == "operator" and self.ctx.workspace is not None
                    and self.assigned_submission and self.mandate_digest
                    and not claim_operator_turn(self.ctx.workspace, self.mandate_digest,
                                                self.assigned_submission)):
                episode.stop_reason = StopReason.MAX_TURNS
                break

            history_chars = len(json.dumps(messages, default=str))  # the whole history
            self._notify("thinking", turn=episode.n_turns + 1)
            opening = opening_tool is not None and not episode.n_turns
            # the last call the episode allows, by its turns or by its tokens at what the
            # latest call added (known from the second call on: the first adds its whole
            # prompt), is the model's to answer on: a tool called on it would return to
            # nobody. So is the one call after the tokens are spent
            used = episode.new_tokens
            calls_left = self.max_turns - episode.n_turns
            if last_new:
                calls_left = min(calls_left, -(-(self.token_budget - used) // last_new))
            # what the calls are billed grows by a whole prompt a call: the calls of the
            # latest one's size that still fit, the last of them the closing one
            billed_left = None if self.billed_budget is None else self.billed_budget - (
                episode.prompt_tokens + episode.completion_tokens)
            if billed_left is not None and last_billed:
                calls_left = min(calls_left, billed_left // last_billed)
            closing = not opening and (calls_left <= 1 or spent is not None)
            closing_stop = (StopReason.MAX_TURNS if episode.n_turns == self.max_turns - 1
                            else StopReason.TOKEN_BUDGET)
            stated = None
            if closing:
                messages.append({"role": "user", "content": CLOSING_NOTE})
            elif (episode.n_turns and not opening and not told
                  and calls_left <= ALLOWANCE_NOTE_CALLS):
                told, stated = True, {"calls": calls_left, "tokens": self.token_budget - used}
                note = ALLOWANCE_NOTE
                if billed_left is not None:
                    stated["billed"], note = billed_left, note + BILLED_NOTE
                messages.append({"role": "user", "content": note.format(**stated)})
            tools, forced = ([opening_tool], {"tool_choice": "required"}) if opening \
                else ([] if closing else self._schemas, {})
            if self._meter:
                forced["max_tokens"] = self.sampling.get("max_tokens", DEFAULT_OUTPUT)
            request = dict(append=messages[self._sent:], tools=self._schema_ref(tools),
                           settings={**self.sampling, **forced})
            sent, n_stubbed = stubbed(messages, self._briefs, self._replies + 1)
            if self._channel:
                sent = _unique_schemas(messages, sent, tools)
            if n_stubbed:
                request["stubbed"] = n_stubbed
            # an image a message refers to is read from the study by the model's adapter
            study = {"ctx": self.ctx} if any(
                isinstance(m.get("content"), list) for m in sent) else {}
            waits = list(self.retry_waits)
            with self._watch_model() as stopped_jobs:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise KeyboardInterrupt
                    called = time.monotonic()
                    if self.tool_profile == "operator":
                        remaining = self.wall_clock_s - (called - started)
                        if remaining <= 0:
                            episode.stop_reason = StopReason.WALL_CLOCK
                            return
                        forced["timeout"] = min(self.sampling.get("timeout", remaining), remaining)
                        request["settings"] = {**self.sampling, **forced}
                    try:
                        response = self._complete(
                            messages=sent, tools=tools, **request["settings"],
                            **self.connection, **study,
                        )
                        if self._meter and response is None:
                            bound = self._meter.limit
                            if not bound:
                                raise KeyboardInterrupt
                            episode.stop_reason = (StopReason.TOKEN_CEILING
                                                   if bound == "study_tokens"
                                                   else StopReason.MAX_TURNS
                                                   if bound == "model_calls"
                                                   else StopReason.TOKEN_BUDGET)
                            return
                        error = None
                    except Exception as exc:
                        error, text = exc, self._redacted(str(exc))
                        self._record_call(request, episode.n_turns + 1,
                                          time.monotonic() - called, error=text)
                        # the history was sent with the failed request: a retry adds nothing
                        request = dict(request, append=[])
                        if waits and transient(exc) and \
                                time.monotonic() - started + waits[0] < self.wall_clock_s:
                            time.sleep(waits[0] * random.uniform(0.5, 1.0))
                            waits.pop(0)
                            episode.model_retries += 1
                            continue
                    break
            if error is not None:
                status, body = provider_error(error)
                body = self._redacted(body)
                episode.stop_reason = StopReason.MODEL_ERROR
                episode.error_status, episode.error_body = status, body or None
                episode.error = (f"model call failed after {episode.model_retries} "
                                 f"retr{'y' if episode.model_retries == 1 else 'ies'}"
                                 + (f" (HTTP {status})" if status else "") + f": {text}"
                                 + (f"; the provider said: {body}" if body else ""))
                transcript.emit("error", error=text, status=status,
                                retries=episode.model_retries)
                break

            model_s = time.monotonic() - called
            # A watch answer can arrive after the scheduler stops the job. Keep the
            # answer in history and check the event again before any stop request.
            held_jobs = stopped_jobs if self._watch_event is None else []
            self._record_call(request, episode.n_turns + 1, model_s, response=response,
                              held_jobs=held_jobs)
            episode.n_turns += 1
            self._replies += 1
            turn = episode.n_turns
            usage = getattr(response, "usage", None)
            call_prompt = call_completion = call_cached = None
            if usage is not None:
                call_prompt = getattr(usage, "prompt_tokens", 0) or 0
                call_completion = getattr(usage, "completion_tokens", 0) or 0
                call_cached = getattr(usage, "cached_tokens", 0) or 0
            if self._meter:
                before = episode.new_tokens
                last_billed = (self._meter.usage["prompt_tokens"]
                               + self._meter.usage["completion_tokens"]
                               - episode.prompt_tokens - episode.completion_tokens)
                self._copy_charge(episode)
                last_new = episode.new_tokens - before if before else 0
            elif usage is not None:
                episode.prompt_tokens += call_prompt
                episode.completion_tokens += call_completion
                episode.cached_tokens += call_cached
                added = max(0, call_prompt - last_call) + call_completion
                episode.new_tokens += added
                last_new = added if last_call else 0
                # Reasoning is not sent back in the next prompt.
                last_billed = call_prompt + call_completion
                last_call = last_billed - (getattr(usage, "reasoning_tokens", 0) or 0)
            if self._meter or usage is not None:
                transcript.emit(
                    "usage",
                    prompt_tokens=episode.prompt_tokens,
                    completion_tokens=episode.completion_tokens,
                    new_tokens=episode.new_tokens,
                    cached_tokens=episode.cached_tokens,
                )

            if held_jobs:
                episode.stop_reason = StopReason.JOB_STOPPED
                break
            if self._watch_event:
                if self._tokens_spent(episode):
                    episode.stop_reason = self._tokens_spent(episode)
                    break
                if time.monotonic() - started >= self.wall_clock_s:
                    episode.stop_reason = StopReason.WALL_CLOCK
                    break

            msg = response.choices[0].message
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            tool_calls = getattr(msg, "tool_calls", None)
            # the tools' time is added when they have run: one record per model call
            turn_record = dict(turn=turn, prompt_tokens=call_prompt,
                               completion_tokens=call_completion, cached_tokens=call_cached,
                               model_s=round(model_s, 3),
                               history_chars=history_chars,
                               tool_calls=len(tool_calls or []),
                               finish_reason=finish_reason,
                               **({"opening": True} if opening else {}),
                               **({"closing": True} if closing else {}),
                               **({"allowance_stated": stated} if stated else {}))
            if finish_reason == "length":
                transcript.emit("turn", **turn_record)
                # the model's outcome, not a transport failure: graded (as a failure, with
                # no answer), never counted as an error
                episode.stop_reason = StopReason.TRUNCATED
                transcript.emit("truncated", content=msg.content or "")
                break

            if tool_calls and closing:  # a call no tool was offered for: no answer
                transcript.emit("turn", **turn_record)
                episode.stop_reason = closing_stop
                break
            if tool_calls:
                tools_started = time.monotonic()
                messages.append(_dump_message(msg))
                for tc in tool_calls:
                    name = tc.function.name
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError as exc:
                        result_text = json.dumps(
                            {"ok": False, "summary": f"unparsable arguments: {exc}"}
                        )
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": result_text}
                        )
                        transcript.emit("tool_call", tool=name, tool_call_id=tc.id,
                                        result_text=result_text, error="bad-args", turn=turn)
                        continue
                    if name not in {s["function"]["name"] for s in tools}:
                        # a name the model was not given is its mistake to recover from,
                        # told like unparsable arguments; raising would end the episode as
                        # a harness error and excuse the model. A tool of another phase of
                        # the workflow is named with the phases that offer it
                        owners = [p for p in phases_showing(name, self._workflow)
                                  if p != self.phase] if (
                            self.phase and name not in {s["function"]["name"]
                                                        for s in self._schemas}) else []
                        summary = (f"{name} is offered in the {', '.join(owners)} phase of "
                                   f"this workflow; this request is in its {self.phase} phase, "
                                   "whose tools are those you were given. The workflow moves "
                                   f"on through its phases ({', '.join(lead_phases())}) after "
                                   "you end your turn: to running once the researcher approves "
                                   "the mandate, to analysis once the approved stages are "
                                   "collected; each request offers its phase's tools"
                                   if owners else f"unknown tool '{name}': call one of the "
                                   "tools you were given")
                        rejection = {"ok": False, "summary": summary}
                        if self._channel and name in PERSON_ACTIONS:
                            rejection.update(summary=PERSON_ONLY, who="researcher")
                        result_text = json.dumps(rejection)
                        messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": result_text}
                        )
                        transcript.emit("tool_call", tool=name, args=args, tool_call_id=tc.id,
                                        result_text=result_text,
                                        error="phase-scope" if owners else "unknown-tool",
                                        turn=turn)
                        continue
                    lock = None
                    assignment = None
                    try:
                        if self.tool_profile == "operator":
                            if (not self._channel and name in OPERATOR_STAGE_FIELDS
                                    and self.ctx.workspace):
                                lock = _lock(self.ctx.workspace.state_dir / LOCK_FILENAME)
                                assignment = recovery_assignment(
                                    self.ctx, self.assigned_stage, self.assigned_submission,
                                    self.mandate_digest, name, args, lock)
                            reason = self._operator_refusal(
                                name, args, assignment, episode, started)
                            if reason:
                                result_text = json.dumps({"ok": False, "summary": reason})
                                messages.append({"role": "tool", "tool_call_id": tc.id,
                                                 "content": result_text})
                                transcript.emit("tool_call", tool=name, args=args,
                                                tool_call_id=tc.id, result_text=result_text,
                                                error="role-scope", turn=turn)
                                continue
                        dispatch = (replace(self.ctx, recovery=assignment)
                                    if assignment else self.ctx)
                        result_text = self._execute(name, args, turn, started, episode, tc.id,
                                                    dispatch)
                    finally:
                        if lock:
                            lock.close()
                    if name not in HELD_WHOLE and tc.id not in self._answered_fields:
                        self._briefs[len(messages)] = (
                            self._replies, brief(result_text, self._reads(name)))
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": result_text}
                    )
                self._send_whole()
                transcript.emit("turn", **turn_record,
                                tools_s=round(time.monotonic() - tools_started, 3))
                if self._waiting_on:
                    episode.stop_reason, episode.waiting_on = StopReason.WAITING, self._waiting_on
                    episode.watch = self._waiting_watch
                    break
                continue

            # No tool calls: the answer. It stays in the history, so the researcher's next
            # message follows it
            transcript.emit("turn", **turn_record)
            answer = msg.content or ""
            transcript.emit("assistant", content=answer, **self._watch_wait(answer))
            messages.append(_dump_message(msg))
            episode.final_answer = answer
            # an answer on the closing turn is where the episode stood at its limit
            episode.stop_reason = closing_stop if closing else StopReason.COMPLETED
            break

    def _tokens_spent(self, episode: Episode) -> StopReason | None:
        """How the episode ends on its tokens, None while every limit holds: its caller's
        spend (``spend_limit``, every call's prompt and completion) before its own work
        (``token_budget``, each token once; ``billed_budget``, what its calls are billed)."""
        billed = episode.prompt_tokens + episode.completion_tokens
        if self.spend_limit is not None and billed >= self.spend_limit:
            return StopReason.TOKEN_CEILING
        if self.billed_budget is not None and billed >= self.billed_budget:
            return StopReason.TOKEN_BUDGET
        return StopReason.TOKEN_BUDGET if episode.new_tokens >= self.token_budget else None

    def _watch_wait(self, answer: str) -> dict:
        if self._watch_event is None or self._watch_decided:
            return {}
        return {"watch_event_id": self._watch_event["event_id"],
                "watch_decision": watch_reply(answer, self._watch_observations)}

    def _operator_refusal(self, name, args, assignment, episode, started):
        if self._acted:
            return "the assigned recovery action has already been attempted"
        if time.monotonic() - started >= self.wall_clock_s or self._tokens_spent(episode):
            return "the operator episode has reached its limit"
        return "" if self._channel else operator_refusal(name, args, assignment)

    def _execute(self, name: str, args: dict, turn: int, started: float,
                 episode: Episode, call_id: str, ctx: ToolContext) -> str:
        """One registry call, recorded in the transcript; what the model is shown."""
        transcript = self.transcript
        watch = self._watch_event
        watch_fields = {"watch_event_id": watch["event_id"]} if watch else {}
        binding = ((watch["job_id"], watch["event_id"])
                   if watch and name == "job_cancel" and isinstance(args, dict)
                   and args.get("job_id") == watch["job_id"] else None)
        repeated = binding is not None and self._watch_decided
        if binding and not repeated:
            watch_fields["watch_intent"] = {
                "action": "cancel", "reason": "The lead called job_cancel for this attempt.",
                "observations": list(dict.fromkeys(self._watch_observations)),
            }
        transcript.emit("tool_call", tool=name, args=args, turn=turn, tool_call_id=call_id,
                        **watch_fields)
        call_started = time.monotonic()
        key = ((name, json.dumps({k: v for k, v in args.items() if k != "again"},
                                 sort_keys=True, default=str))
               if name in HELD_WHOLE and isinstance(args, dict) else None)
        held = self._held.get(key) if key is not None else None
        token = WATCH_CANCEL_EVENT.set(binding)
        try:
            if repeated:
                job_id = binding[0]
                store = pipeline.existing_jobstore(self.ctx.workspace)
                state = store.get(job_id).state if store else JobState.UNKNOWN
                obs = failed("JOB_CANCEL_REFUSED", "A stop was already requested in this turn.",
                             f'Call job_status(job_id="{job_id}", wait_seconds=0) for the outcome.',
                             job_id=job_id, state=state.value, cancellation_status="refused")
            elif name in self._whole and not args:
                # a call with no argument, made without the parameters in view, is
                # answered with them whether or not they accept it: nothing runs unseen
                self._asked.add(name)
                self._answered_fields.add(call_id)
                obs = failed(
                    "INVALID_PARAMS",
                    f"{name} was called with no argument while it was listed by name: "
                    "nothing ran. `parameters` states the fields it takes; each later "
                    "request that offers tools states them in full.",
                    failure="invalid_params", record=False,
                    parameters=fields_of(self._whole[name]))
            elif held is not None and not args.get("again"):
                obs = Observation(
                    ok=True, record=False, held_at_model_call=held[0], sha256=held[1],
                    summary=f"this session holds the result of this call whole: it answered "
                    f"model call {held[0]} of the session; again=true returns it once more")
            else:
                self._watch_decided |= binding is not None
                obs = (self._channel.call(name, args) if self._channel
                       else self.registry.call(name, ctx, args))
                if name in self._whole:
                    self._asked.add(name)
                    if obs.failure == "invalid_params":
                        # the call was made without the parameters in view: it is
                        # answered with them, and that answer is never sent in brief
                        self._answered_fields.add(call_id)
                        obs.parameters = fields_of(self._whole[name])
                        obs.summary = (
                            f"{name} ran nothing: it was listed by name and its parameters "
                            "do not accept these arguments. `parameters` states the fields "
                            "they take; each later request that offers tools states them "
                            f"in full. {obs.summary}")
                if key is not None and obs.ok:
                    self._held[key] = (self._calls, getattr(obs, "sha256", None))
        except Exception as exc:  # the registry's own failure is the model's to hear about,
            # not the end of the researcher's chat
            obs = failed("RAISED", f"{type(exc).__name__}: {exc}", failure="raised",
                         summary=f"{name} raised {type(exc).__name__}: {exc}")
        finally:
            WATCH_CANCEL_EVENT.reset(token)
        if self.tool_profile == "operator" and name == "stage_run" and obs.ok and obs.job_id:
            self._acted = True
            transcript.emit("operator_action", stage=self.assigned_stage,
                            submission=self.assigned_submission)
        intent = watch_fields.pop("watch_intent", None)
        if (intent and getattr(obs, "cancellation_dispatched", None) is not False
                and (getattr(obs, "cancellation_status", None)
                     or obs.state and JobState(obs.state).terminal)):
            watch_fields["watch_decision"] = intent
        call_s = time.monotonic() - call_started
        episode.n_tool_calls += 1
        if (self.stop_on_wait and name == "job_status" and obs.ok and obs.job_id
                and obs.state in (JobState.RUNNING, JobState.QUEUED, JobState.UNKNOWN)
                and self._waiting_watch is None):
            self._waiting_on = obs.job_id
            self._waiting_watch = pipeline.pending_watch(obs)
        if (watch and isinstance(obs.result, LiveEvidence)
                and obs.result.attempt_id == watch["job_id"]):
            observation_id = obs.result.observation_id
            if observation_id:
                self._watch_observations.append(observation_id)
                watch_fields["observation_id"] = observation_id
        # A definition is presentation metadata. Keep it out of persisted study
        # evidence and attach it intact, including empty and null schema defaults.
        schema = obs.model_extra.pop("tool_schema", None) if self._channel else None
        dump = obs.model_dump(mode="json", exclude_none=True)
        # a result over the budget is kept whole in the study and sent abbreviated, with
        # the reference that reads it; without a study it is shortened with a note saying so
        payload = prepare_delivery(obs, self.ctx.workspace, RESULT_BUDGET)
        full = model_view(obs)
        if schema:
            for view in (payload, full):
                view.setdefault("data", {})["tool_schema"] = schema
        result_text = delivered_text(payload)
        transcript.emit(
            "tool_result",
            tool=name, tool_call_id=call_id, result_text=result_text,
            ok=obs.ok,
            provenance_id=obs.provenance_id,
            obs=dump,  # full observation: graders inspect values here
            turn=turn,
            wall_s=round(call_s, 3),
            # since the episode started: time from the question to this result
            elapsed_s=round(time.monotonic() - started, 3),
            result_chars=len(delivered_text(full)),  # before abbreviation
            abbreviated="delivery_notice" in payload,
            # why the registry did not run it; None: it ran
            failure=obs.failure,
            tags=sorted(self.registry.get(name).tags),
            **watch_fields,
        )
        return result_text

    def _close_open_calls(self) -> None:
        """After Ctrl-C: answer every tool call of the last model turn that has no result,
        without claiming whether it ran, and close the turn with a note that the question
        was dropped — or the model answers it along with the next one."""
        last = next((i for i in range(len(self.messages) - 1, -1, -1)
                     if self.messages[i].get("role") == "assistant"), None)
        if last is not None and self.messages[last].get("tool_calls"):
            answered = {m.get("tool_call_id") for m in self.messages[last + 1:]
                        if m.get("role") == "tool"}
            for tc in self.messages[last]["tool_calls"]:
                if tc["id"] not in answered:
                    self.messages.append({"role": "tool", "tool_call_id": tc["id"],
                        "content": json.dumps({"ok": False, "summary": "interrupted by the "
                            "researcher before a result came back: the call may or may "
                            "not have run — check the study (study_open) or job_status "
                            "before repeating it"})})
        self.messages.append({"role": "assistant", "content": "[Stopped by the researcher "
                              "before I finished. That request is dropped unless they ask "
                              "again.]"})


@dataclass(frozen=True, kw_only=True)
class NativeRequest(RoleRequest):
    """Native turn policy and the existing job and recovery bindings."""

    opening_tool: dict | None
    wall_clock_s: float

    @property
    def first_tools(self) -> tuple[dict, ...]:
        if self.opening_tool and any(t["function"]["name"] == self.opening_tool["function"]["name"]
                                     for t in self.tools):
            return (self.opening_tool,)
        return self.tools if self.limits.model_calls > 1 else ()


class NativeRunner:
    """One native conversation, with a separate request and result for each assignment."""

    def __init__(self, loop: AgentLoop, episodes: list[Episode] | None = None):
        self.loop = loop
        self.episodes = episodes

    def start(self, transcript: Transcript, instructions: str, *,
              history: list[dict] | None = None, fresh: bool = False) -> None:
        """A phase change keeps the transcript and starts with only the instructions."""
        if fresh:
            history = [{"role": "system", "content": instructions}]
        self.loop.start(instructions, transcript=transcript, messages=history)

    def prepare(self, request: RoleRequest) -> NativeRequest:
        """Bind the conversation's route and opening before the tool session starts."""
        loop = self.loop
        if request.role == "lead":
            loop.phase = request.phase
            pinned = pinned_spec(loop.ctx.workspace)
            loop._workflow = workflow(pinned[1].design.kind) if pinned else None
        route = f"{loop.endpoint}/{loop.model}" if loop.endpoint else loop.model
        bound = replace(request, model_route=route, result_limits={
            **RESULT_BUDGET.model_dump(), "page_chars": loop.ctx.page_chars})
        opening = loop.opening if loop._opening_due else None
        return NativeRequest(**vars(bound), opening_tool=opening, wall_clock_s=loop.wall_clock_s)

    def run(self, request: NativeRequest, cancel: Event) -> RoleResult:
        loop = self.loop
        loop.max_turns = request.limits.model_calls
        loop.token_budget = request.limits.session_tokens
        loop.spend_limit = request.limits.study_tokens
        loop.billed_budget = request.billed_tokens
        loop.wall_clock_s = request.wall_clock_s
        if request.limits.deadline is not None:
            loop.wall_clock_s = min(loop.wall_clock_s, request.limits.deadline - time.time())
        loop.stop_on_wait = request.stop_on_wait
        loop.mandate_digest = request.mandate_digest
        loop.assigned_submission = request.assigned_recovery
        if loop.transcript is None:
            loop.start(request.instructions)
        if request.channel:
            loop._offered = list(request.tools)
            if loop._schemas is not None:
                loop._schemas = loop._offered
        parts = [image_part(a.path, a.media_type, a.sha256) for a in request.attachments]
        before = loop._calls
        loop._channel = request.channel
        meter = None
        if request.journal:
            bounds = request
            if request.role == "lead" and not request.continued:
                # A fresh lead episode schedules its closing account from measured
                # growth and billing. On retry the remaining allowances are hard caps.
                bounds = replace(request, billed_tokens=None,
                                 limits=replace(request.limits, session_tokens=None))
            meter = loop._meter = AssignmentMeter(bounds, request.journal, cancel)
        try:
            episode = loop.ask(request.task, parts, watch_event=request.watch_event, cancel=cancel)
        finally:
            if meter:
                meter.close()
                loop._meter = None
            loop._channel = None
            loop.wall_clock_s = request.wall_clock_s
        stop = episode.stop_reason
        if request.review_digest and stop == StopReason.MAX_TURNS and episode.final_answer:
            # The last permitted call is reserved for the critic’s closing answer.
            outcome = "completed"
        elif stop in (*BUDGET_STOPS, StopReason.TOKEN_CEILING):
            outcome = "limit"
        elif stop in (StopReason.COMPLETED, StopReason.WAITING, StopReason.JOB_STOPPED):
            outcome = "completed"
        else:
            outcome = "failed"
        usage = episode.model_dump(include={"prompt_tokens", "completion_tokens", "cached_tokens",
                                            "new_tokens", "n_turns"})
        usage["model_calls"] = meter.usage["model_calls"] if meter else loop._calls - before
        if self.episodes is not None:
            self.episodes.append(episode)
        reason = meter.limit if meter and meter.limit else stop.value
        return RoleResult(outcome, reason, episode.final_answer, usage,
                          episode.transcript_path, episode.error, episode.waiting_on, episode.watch)
