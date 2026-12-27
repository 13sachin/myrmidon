"""The model relay: the one network address a confined client reaches.

    client ──► http://127.0.0.1:<port>/<endpoint>/<path>, the session token as its key
      ──► relay (outside the sandbox)
            ├─ no session token ──────────────────────► 401 RELAY_TOKEN_REQUIRED
            ├─ an endpoint outside the session ► 403 RELAY_HOST_NOT_CONFIGURED
            ├─ the active study's ledger repeats one refusal ► 429 REPEATED_REFUSAL_CIRCUIT_OPEN
            ├─ the active study has not advanced in so many requests
            │                                 ──────► 429 STALL_CIRCUIT_OPEN
            ├─ the request's tokens would pass the session's ceiling
            │                                 ──────► 429 TOKEN_CEILING_REACHED
            ├─ the session's uncached tokens are at their ceiling
            │                                 ──────► 429 UNCACHED_TOKEN_CEILING_REACHED
            └─ reserve its input and its capped output ──► the key added ──► the endpoint
                 ├─ no answer within the upstream timeout ► 504 UPSTREAM_TIMEOUT
                 ├─ the connection to it fails ───────────► 502 UPSTREAM_ERROR
                 └─ streamed back ──► the reservation settled to the usage the endpoint said

The key never enters the sandbox; the session token is worth nothing off this host or after the
session. A subscription session serves only the selected CLI's inference paths,
with its bearer credential read here before listening. The client sends its session token as
``Authorization: Bearer`` or ``x-api-key``. The relay puts
the endpoint's key in its place. An OpenAI-dialect answer's tool calls reach the client with
each argument written as the JSON text of an object or list read as that object or list
(``unwrap_tool_arguments``); its content streams through as it comes. Every request is
counted, the client's and any the shell sends, against the session's ceiling (``[session]
max_tokens``); the tokens an endpoint did not read from its prompt cache, which are what a
session costs, are counted against their own
(``max_uncached_tokens``). A model that has lost its way spends tokens without passing either
soon, so the relay also reads the active study before each of the model's turns
(``Relay.circuit``): turns that leave its ledger where it was (``max_stall_turns``, not counted
while a job of the study is queued or running), and turns refused with one error code since the
study last advanced (``max_repeated_refusals``), stop the session for the person. A refusal is
counted once per turn: calls made in parallel within a turn, and a step's refusal that the call
which ran it repeats, are one refusal. Only the person raises a ceiling or closes a circuit: a
``POST /_ceiling`` carrying the person's secret, never the session token. A ``POST
/_myrmidon/observation`` with the session token writes what the confined client captured of a
model delivery into ``<study>/observations/``, for a study under the studies root, which the
sandbox mounts read-only. Requests in flight hold their reservations. Messages and Chat
Completions take an output cap. Codex Responses reserve the default output allowance
and settle actual usage at the end of the stream. An endpoint that
stalls is cut off at the upstream timeout, and a client that hangs up mid-answer closes the
upstream stream at the next chunk.

    python -m myrmidon.server.relay     (its settings as one JSON line on stdin)

prints ``{"port": …, "endpoints": [{name, api, models, context_window, max_output_tokens,
vision}]}`` once it listens, and serves until the process that started it has exited.
"""

from __future__ import annotations

import base64
import bisect
import contextlib
import hashlib
import hmac
import json
import logging
import os
import shutil
import socket
import sqlite3
import stat
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from myrmidon.orchestration.roles import Journal, RoleRequest

TOKEN_CEILING_REACHED = "TOKEN_CEILING_REACHED"
UNCACHED_TOKEN_CEILING_REACHED = "UNCACHED_TOKEN_CEILING_REACHED"
STALL_CIRCUIT_OPEN = "STALL_CIRCUIT_OPEN"
REPEATED_REFUSAL_CIRCUIT_OPEN = "REPEATED_REFUSAL_CIRCUIT_OPEN"
RELAY_HOST_NOT_CONFIGURED = "RELAY_HOST_NOT_CONFIGURED"
RELAY_TOKEN_REQUIRED = "RELAY_TOKEN_REQUIRED"
UPSTREAM_TIMEOUT = "UPSTREAM_TIMEOUT"
UPSTREAM_ERROR = "UPSTREAM_ERROR"
OBSERVATION_REFUSED = "OBSERVATION_REFUSED"
#: what a confined client records through the relay: a model delivery and its retained index
OBSERVATION_KINDS = ("delivery-pi", "retained-pi")
#: the output a request may ask for when it names no cap of its own
DEFAULT_OUTPUT = 16384
#: bytes of a request per input token, counted low so the reservation is never short
BYTES_PER_TOKEN = 3
#: input tokens reserved for one attached image, whose bytes say nothing of its tokens
IMAGE_TOKENS = 10_000
CODEX_BASE = "https://chatgpt.com/backend-api/codex"
LOGIN_REFUSED = ("The ChatGPT login was refused. Run "
                 "`codex login -c cli_auth_credentials_store=file`, then run the study again.")
#: seconds the relay waits on an endpoint: to connect, between two chunks of its answer (a
#: client gives up on a silent stream at 300 s), to send the request, and for a pooled connection
UPSTREAM_TIMEOUT_S = {"connect": 30.0, "read": 330.0, "write": 60.0, "pool": 30.0}
#: the hop-by-hop and length headers a forwarded request or response does not carry over,
#: and the two a client's session token arrives in
_HOP = {"host", "authorization", "x-api-key", "content-length", "connection", "keep-alive",
        "transfer-encoding", "proxy-authorization", "accept-encoding"}
#: the dialect whose requests name ``/v1/messages`` and carry the key as ``x-api-key``
_ANTHROPIC = "anthropic-messages"
#: the paths a model's turn is asked on, in either dialect: what the circuits count and stop
_TURNS = ("chat/completions", "messages", "responses", "responses/compact")
_SUBSCRIPTION_PATHS = {
    "claude": ("v1/messages", "v1/messages/count_tokens"),
    "codex": ("responses", "responses/compact"),
}
#: what a Codex turn sends beside its model and input. An output cap is not among them: the
#: subscription route refuses one.
_RESPONSE_FIELDS = {"model", "input", "instructions", "tools", "tool_choice",
                    "parallel_tool_calls", "reasoning", "store", "stream", "include",
                    "prompt_cache_key", "text", "client_metadata"}
#: the namespace the relay offers the role's tools under, where the client asks for one
_NAMESPACE = {"type": "namespace", "name": "functions", "description": ""}
#: the settings a request may choose, each among the values it may take
_REASONING = {"summary": ("auto", "concise", "detailed", "none"), "context": ("all_turns",)}
_VERBOSITY = ("low", "medium", "high")
_INCLUDE = ("reasoning.encrypted_content",)
#: how a request may let the model choose among the role's tools
_TOOL_CHOICES = ("auto", "none", "required")
#: the tools whose calls read a study and leave it where it was
_LOOKS = frozenset({
    "study_open", "mandate_show", "protocol_preview", "session_summary", "doctor",
    "study_list", "study_attention", "study_status",
    "catalog_lookup", "knowledge_search", "skill_lookup", "lookup", "file_read", "file_check",
    "stage_inspect"})


@dataclass
class Ceiling:
    """The session's tokens: used, held by requests in flight, and the limit; and of those
    used, the ones no prompt cache answered, against their own limit."""

    limit: int
    uncached_limit: int
    used: int = 0
    uncached_used: int = 0
    held: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reserve(self, wanted: int, least: int) -> int:
        """Hold up to ``wanted`` tokens, at least ``least``; 0 when the ceiling leaves less."""
        with self.lock:
            left = self.limit - self.used - self.held
            if left < least:
                return 0
            granted = min(wanted, left)
            self.held += granted
            return granted

    def settle(self, held: int, used: int, uncached: int) -> None:
        with self.lock:
            self.held -= held
            self.used += used
            self.uncached_used += uncached

    def raise_to(self, limit: int, uncached_limit: int) -> None:
        with self.lock:
            self.limit = max(self.limit, limit)
            self.uncached_limit = max(self.uncached_limit, uncached_limit)


class AssignmentMeter:
    """Hold each inference before dispatch. Only a complete provider count releases it."""

    def __init__(self, request: RoleRequest, journal: Journal, cancel: threading.Event,
                 input_bound: Callable[[dict], int] | None = None, effort: str | None = None):
        self.request, self.journal, self.cancel = request, journal, cancel
        self.input_bound = input_bound
        self.effort = effort  # the reasoning effort a Responses request names
        self.made: set[str] = set()  # the call ids of the calls the endpoint made
        self.closed = False
        self.limit = ""
        self.failure = ""  # why the route refused the assignment, for a reason no cap states
        self.final_text = None
        self.usage = Counter(prompt_tokens=0, completion_tokens=0, cached_tokens=0,
                             new_tokens=0, model_calls=0)
        self._previous = 0
        self._size = 0
        self._measured = 0, 0  # the size and tokens of the last Responses input measured
        self._calls_read = set()  # the call ids of the Responses input already read
        self._pending = {}
        self._upstreams: set[socket.socket] = set()
        content = [{"type": "text", "text": request.task}]
        for attachment in request.attachments:
            encoded = base64.b64encode(attachment.content).decode()
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{attachment.media_type};base64,{encoded}"}})
        self.opening = [{"role": "system", "content": request.instructions},
                        {"role": "user", "content": content}]

    @property
    def first_tools(self) -> list:
        request = self.request
        if request.phase == "setup" and not request.round and not request.handoff:
            return [t for t in request.tools if t["function"]["name"] == "skill_lookup"]
        return list(request.tools)

    def trace(self, event: str, info: dict) -> None:
        """Track the socket before waiting for headers, including after TLS wrapping."""
        if event not in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            return
        connection = info["return_value"].get_extra_info("socket")
        with self.journal.locked():
            if self.closed or self.cancel.is_set():
                connection.shutdown(socket.SHUT_RDWR)
            else:
                self._upstreams.add(connection)

    def close(self) -> None:
        with self.journal.locked():
            self.closed = True
            for connection in self._upstreams:
                with contextlib.suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)
            self._upstreams.clear()

    def reserve(self, data: dict) -> tuple[int | None, dict]:
        """Validate a Chat Completions request, reserve against all balances under one lock,
        and return the reservation with the request to forward in its place.

        The client must open with the assignment's own messages and offer the role's tools.
        Each later message is one of the shapes a turn leaves (``_MESSAGES``), and carries
        text alone. The relay builds what is forwarded from the assignment and from the
        request's strings and settings, never an object of the client's."""
        request = self.request
        key = "max_completion_tokens" if "max_completion_tokens" in data else "max_tokens"
        output, messages = data.get(key, DEFAULT_OUTPUT), _listed(data["messages"], dict)
        if (data.keys() - {"model", "messages", "tools", key, "stream", "stream_options"}
                or data["model"] != request.model_route
                or messages[:2] != self.opening
                or any(m in self.opening for m in messages[2:])
                or type(output) is not int or output < 1):
            raise ValueError
        sent = {"model": request.model_route,
                "messages": self.opening + [_message(m) for m in messages[2:]]}
        if "tools" in data:
            sent["tools"] = next((own for own in ([], self.first_tools, list(request.tools))
                                  if own == data["tools"]), None)
            if sent["tools"] is None:
                raise ValueError
            if self._closing():
                sent["tool_choice"] = "none"
        sent[key] = output
        for usage in _shape(data.get("stream_options", {}), {"include_usage"}).values():
            _choice(usage, (False, True))
        if "stream" in data:
            sent["stream"] = _choice(data["stream"], (False, True))
            if sent["stream"]:
                sent["stream_options"] = {"include_usage": True}
        return self.hold(self.input_bound(sent), output,
                         trace=self._trace(sent["messages"], sent.get("tools", []))), sent

    def _closing(self) -> bool:
        """Whether the next call is the last a review has: it is kept for the decision, which
        a model still reading would otherwise never give."""
        return bool(self.request.review_digest) and (
            self.usage["model_calls"] + 1 >= self.request.limits.model_calls)

    def _trace(self, messages: list, tools: list) -> dict:
        def digest(value):
            return hashlib.sha256(json.dumps(value).encode()).hexdigest()

        return dict(model=self.request.model_route, messages_sha256=digest(messages),
                    tools_sha256=digest(tools)) if self.request.runner_info else {}

    def reserve_response(self, data: dict) -> tuple[int | None, dict]:
        """Validate a Responses request, reserve its input and ``DEFAULT_OUTPUT``, and return
        the reservation with the request to forward in its place.

        The client must offer the role's tools by name and nothing else, at the role's
        reasoning effort. It may simplify their schemas and resize or drop an image, so the
        assignment's own go to the model. Each later item is one of the shapes the model's
        turns leave (``_REPLY_ITEMS``), and carries text alone. What is forwarded the relay
        builds from the assignment and from the request's strings and settings, never an
        object of the client's: no item asks the endpoint to fetch, search or read anything
        outside the assignment."""
        request, items = self.request, data["input"]
        if (type(items) is not list or not items or data.keys() - _RESPONSE_FIELDS
                or data["model"] != request.model_route
                or data.get("store") is not False or data.get("stream") is not True):
            raise ValueError
        sent, opening = {"model": request.model_route}, []
        if data.get("tools"):
            sent["tools"] = self._offered(data["tools"])
        else:
            if "tools" in data:
                sent["tools"] = list(_listed(data["tools"], dict))
            if _kind(items[0]) == "additional_tools":
                listed, items = _shape(items[0], {"type", "tools", "id", "role"}), items[1:]
                role = {"role": _choice(listed["role"], ("developer",))} if "role" in listed else {}
                opening.append({"type": "additional_tools", **role,
                                "tools": self._offered(listed["tools"])})
            else:
                self._offered([])
        if "instructions" in data:
            sent["instructions"] = _choice(data["instructions"], (request.instructions,))
        elif isinstance(items[0], dict) and items[0].get("role") == "developer":
            (part,), items = _opening(items[0], "developer"), items[1:]
            opening.append({"type": "message", "role": "developer", "content": [
                _part(part, "input_text", equal=request.instructions)]})
        elif request.instructions:
            raise ValueError
        task, *given = _opening(items[0], "user")
        # an image the client could not read it replaces with a note: either is replaced
        # by the assignment's own
        images = [{"type": "input_image", "image_url": part["image_url"]["url"]}
                  for part in self.opening[1]["content"][1:]]
        if len(given) != len(images) or any(
                _kind(i) not in ("input_image", "input_text") for i in given):
            raise ValueError
        opening.append({"type": "message", "role": "user", "content": [
            _part(task, "input_text", equal=request.task), *images]})
        offered = {t["function"]["name"] for t in request.tools}
        replies = [self._reply(item, offered) for item in items[1:]]
        sent |= {"input": opening + replies, "store": False, "stream": True}
        if "reasoning" in data:
            reasoning = _shape(data["reasoning"], {"effort", *_REASONING})
            sent["reasoning"] = {key: _choice(value, _REASONING[key]) for key, value in
                                 reasoning.items() if key != "effort"}
            if "effort" in reasoning:
                sent["reasoning"]["effort"] = _choice(reasoning["effort"], (self.effort,))
        elif self.effort is not None:
            raise ValueError
        for key, value in data.items():
            if key in _SETTINGS:
                sent[key] = _SETTINGS[key](value)
        if self._closing():
            sent["tool_choice"] = "none"
        self._turned_away(replies)
        size = len(json.dumps(sent).encode()) - sum(len(i["image_url"]) for i in images)
        # The input only grows, so what was measured is kept and the bytes added are bounded.
        before, tokens = self._measured
        prompt = tokens + max(0, size - before) // BYTES_PER_TOKEN + 1
        if not tokens:
            prompt += IMAGE_TOKENS * len(images)
        call = self.hold(prompt, DEFAULT_OUTPUT,
                         trace=self._trace(sent["input"], self._offered(None)))
        self._size = size
        return call, sent

    def _offered(self, tools: list | None) -> list:
        """The role's tools, built as the relay offers them, where ``tools`` names them alone
        and in order, by themselves or under the namespace ``_NAMESPACE``; all of them for
        ``None``."""
        own = [{"type": "function", "strict": False, **t["function"]}
               for t in self.request.tools]
        if tools is None:
            return own
        tools = _listed(tools, dict)
        wrapped = len(tools) == 1 and _kind(tools[0]) == "namespace"
        if wrapped:
            wrapper = _shape(tools[0], {*_NAMESPACE, "tools"})
            if any(wrapper.get(key, value) != value for key, value in _NAMESPACE.items()):
                raise ValueError
            tools = _listed(wrapper["tools"], dict)
        if [(_kind(t), t.get("name")) for t in tools] != [("function", t["name"]) for t in own]:
            raise ValueError
        return [dict(_NAMESPACE, tools=own)] if wrapped else own

    def _reply(self, item, offered: set[str]) -> dict:
        """An item after the opening, rebuilt, unless it has no shape ``_REPLY_ITEMS`` lists:
        ValueError. A call names a tool the role is given, or is one the endpoint made."""
        kind = _kind(item)
        if kind not in _REPLY_ITEMS:
            raise ValueError
        built = _rebuilt(item, kind, _REPLY_ITEMS[kind])
        if not _REQUIRED[kind] <= built.keys():
            raise ValueError
        if kind.endswith("_call") and (built["name"] not in offered
                                       and built["call_id"] not in self.made):
            raise ValueError
        return built

    def _turned_away(self, items: list) -> None:
        """Note each new call of a tool the role is not given: its client answered it
        without asking, and the next request carries the call."""
        offered = {t["function"]["name"] for t in self.request.tools}
        for item in items:
            if item["type"] not in ("function_call", "custom_tool_call") or (
                    item["call_id"] in self._calls_read):
                continue
            self._calls_read.add(item["call_id"])
            if item["name"] in offered or self.request.channel is None:
                continue
            try:
                arguments = (json.loads(item["arguments"]) if "arguments" in item
                             else {"input": item["input"]})
            except ValueError:
                arguments = {}
            self.request.channel.unavailable(item["name"], arguments)

    def hold(self, prompt: int, output: int, *, trace: dict | None = None) -> int | None:
        """Reserve the input bound and enforced output cap for one attempt."""
        request, limits = self.request, self.request.limits
        if type(prompt) is not int or prompt < 0 or type(output) is not int or output < 1:
            raise ValueError
        with self.journal.locked(durable=True, cancel=self.cancel) as append:
            if self.closed or self.limit:
                return None
            from myrmidon.orchestration.conductor import tokens_used

            spent = tokens_used(self.journal.path.parent)
            previous = self._previous if not self._pending else 0
            held = dict(prompt_tokens=prompt, completion_tokens=output, model_calls=1,
                        new_tokens=max(0, prompt - previous) + output, cached_tokens=0)
            total = self.usage + Counter(held)
            if limits.deadline is not None and time.time() > limits.deadline:
                self.limit = "deadline"
                return None
            if over := self._over(total, spent + prompt + output):
                self.limit = next(iter(over))
                return None
            if self.cancel.is_set():
                return None
            call = total["model_calls"]
            append("relay_reservation", assignment_id=request.assignment_id,
                   call=call, usage=held, **(trace or {}))
            self._pending[call] = held, previous
            self.usage.update(held)
            self.final_text = None
            return call

    def _over(self, total: Counter, study: int) -> dict[str, int]:
        """How far ``total``, and the study's whole spend, pass each cap they exceed."""
        request, limits = self.request, self.request.limits
        billed = total["prompt_tokens"] + total["completion_tokens"]
        over = {}
        for name, used, cap in (
            ("model_calls", total["model_calls"], limits.model_calls),
            ("study_tokens", billed, limits.study_tokens),
            ("study_tokens", study, request.study_ceiling),
            ("session_tokens", total["new_tokens"], limits.session_tokens),
            ("billed_tokens", billed, request.billed_tokens),
            ("uncached_tokens", billed - total["cached_tokens"], limits.uncached_tokens),
            ("output_tokens", total["completion_tokens"], limits.output_tokens),
        ):
            if cap is not None and used > cap:
                over[name] = max(used - cap, over.get(name, 0))
        return over

    def forward(self, call: int | None, send: Callable):
        """Forward a live reservation once. An interrupted attempt keeps the hold."""
        if call is None:
            return None
        limits = self.request.limits
        # The hold is durable. A stop during the append or notification wins.
        with self.journal.locked():
            if limits.deadline is not None and time.time() >= limits.deadline:
                self.limit = "deadline"
            if self.closed or self.limit or self.cancel.is_set():
                return None
        status, said, answer, result = send()
        self.settle(call, status, said, answer)
        return result

    def settle(self, call: int, status: int, said: dict, answer: str | None) -> None:
        from myrmidon.orchestration.conductor import tokens_used

        with self.journal.locked(durable=True, cancel=self.cancel) as append:
            if self.closed:
                return
            held, previous = self._pending.pop(call)
            prompt, output = said.get("prompt_tokens"), said.get("completion_tokens")
            cached = said.get("cached_tokens")
            measured = (200 <= status < 300 and type(prompt) is int and prompt > 0
                        and type(output) is int and output > 0
                        and said.get("total_tokens", prompt + output) == prompt + output)
            charge = held
            if status == 401:  # refused before any inference
                charge = dict.fromkeys(held, 0) | {"model_calls": 1}
            if measured:
                charge = dict(prompt_tokens=prompt, completion_tokens=output,
                              cached_tokens=cached if type(cached) is int and
                              0 <= cached <= prompt else 0, model_calls=1,
                              new_tokens=max(0, prompt - previous) + output)
            self.usage.subtract(held)
            self.usage.update(charge)
            # A route without an output cap can pass a ceiling by the reply just measured.
            over = self._over(self.usage, tokens_used(self.journal.path.parent) + sum(
                charge[key] - held[key] for key in ("prompt_tokens", "completion_tokens")))
            append("relay_settlement", assignment_id=self.request.assignment_id,
                   call=call, status=status, measured=measured, cached_tokens=cached,
                   usage=charge, **({"overshoot": over} if over else {}))
            if call == self.usage["model_calls"]:
                if measured:
                    self._measured = self._size, prompt
                reasoning = said.get("reasoning_tokens", 0)
                self._previous = prompt + output - reasoning if measured else 0
                self.final_text = answer if 200 <= status < 300 else None


def _shape(value, keys: set[str], kind: str | None = None) -> dict:
    """``value`` when it is an object of no keys but ``keys`` (and of the type ``kind`` where
    given); else ValueError."""
    if not isinstance(value, dict) or value.keys() - keys or (
            kind is not None and value.get("type") != kind):
        raise ValueError
    return value


def _kind(value) -> str | None:
    """The type an object names, where it is an object naming one."""
    kind = value.get("type") if isinstance(value, dict) else None
    return kind if type(kind) is str else None


def _text(value) -> str:
    if type(value) is not str:
        raise ValueError
    return value


def _choice(value, allowed: tuple):
    """``value`` when it is one of ``allowed``, of its type exactly; else ValueError."""
    if not any(type(value) is type(a) and value == a for a in allowed):
        raise ValueError
    return value


def _listed(value, kind: type) -> list:
    """``value`` when it is a list of ``kind`` alone; else ValueError. The list is read, not
    forwarded."""
    if type(value) is not list or any(type(v) is not kind for v in value):
        raise ValueError
    return value


def _part(value, kind: str, key: str = "text", equal: str | None = None) -> dict:
    """A new ``{"type": kind, key: text}`` from an object of that shape alone, whose text is
    ``equal`` where given."""
    text = _text(_shape(value, {"type", key}, kind)[key])
    if equal is not None and text != equal:
        raise ValueError
    return {"type": kind, key: text}


def _parts(kind: str, empty: bool = False) -> Callable[[object], list | None]:
    """What builds a list of ``kind`` parts, and keeps ``None`` where ``empty``."""
    def build(value):
        if empty and value is None:
            return None
        return [_part(p, kind) for p in _listed(value, dict)]
    return build


def _none(value) -> list:
    """A new empty list for an empty one: the annotations a reply may carry."""
    if _listed(value, dict):
        raise ValueError
    return []


def _said(value) -> list:
    """The parts of the model's message: its text, or its refusal."""
    return [_part(p, "refusal", "refusal") if _kind(p) == "refusal" else _rebuilt(
        p, "output_text", {"text": _text, "annotations": _none}) for p in _listed(value, dict)]


def _output(value) -> str | list:
    return value if type(value) is str else _parts("input_text")(value)


def _opening(item, role: str) -> list:
    """The parts of an opening message from ``role``, read; its id is not kept."""
    message = _shape(item, {"type", "role", "content", "id"}, "message")
    if message["role"] != role or not _listed(message["content"], dict):
        raise ValueError
    return message["content"]


def _rebuilt(value, kind: str, keys: dict[str, Callable], tag: str = "type") -> dict:
    """A new object whose ``tag`` is ``kind`` with the keys of ``value``, each one ``keys``
    lists and each value built by its function from the client's; else ValueError."""
    value = _shape(value, {*keys, tag})
    if value.get(tag) != kind:
        raise ValueError
    return {tag: kind} | {key: keys[key](v) for key, v in value.items() if key != tag}


def _message(value: dict) -> dict:
    """A Chat Completions message after the opening, rebuilt, unless it has no shape
    ``_MESSAGES`` lists: ValueError."""
    role = _text(value["role"])
    if role not in _MESSAGES:
        raise ValueError
    built = _rebuilt(value, role, _MESSAGES[role], "role")
    if not _MESSAGE_REQUIRED[role] <= built.keys():
        raise ValueError
    return built


def _tool_calls(value) -> list:
    """The function calls of an assistant message, each with its id, name and arguments."""
    calls = [_shape(c, {"id", "type", "function"}, "function") for c in _listed(value, dict)]
    functions = [_shape(c["function"], {"name", "arguments"}) for c in calls]
    return [{"id": _text(c["id"]), "type": "function", "function": {
        "name": _text(f["name"]), "arguments": _text(f["arguments"])}}
        for c, f in zip(calls, functions, strict=True)]


def _reasoning_details(value) -> list:
    """The reasoning an endpoint gave with a reply, which the client returns to it."""
    kinds = [_kind(d) for d in _listed(value, dict)]
    if any(kind not in _DETAILS for kind in kinds):
        raise ValueError
    return [_rebuilt(d, kind, _DETAILS[kind]) for d, kind in zip(value, kinds, strict=True)]


def _text_or_none(value) -> str | None:
    return None if value is None else _text(value)


def _index(value) -> int:
    if type(value) is not int:
        raise ValueError
    return value


def _content(value) -> str | list:
    """A Chat Completions message's content: text, or parts of text alone."""
    return value if type(value) is str else _parts("text")(value)


#: what may follow the opening, by type: the model's own replies and the results of its
#: calls, each key with what builds its value from the client's
_REPLY_ITEMS = {
    "reasoning": {"id": _text, "summary": _parts("summary_text"),
                  "content": _parts("reasoning_text", empty=True),
                  "encrypted_content": _text_or_none,
                  "status": _text},
    "function_call": {"id": _text, "call_id": _text, "name": _text, "arguments": _text,
                      "status": _text},
    "custom_tool_call": {"id": _text, "call_id": _text, "name": _text, "input": _text,
                         "status": _text},
    "function_call_output": {"id": _text, "call_id": _text, "output": _output, "status": _text},
    "custom_tool_call_output": {"id": _text, "call_id": _text, "output": _output,
                                "status": _text},
    "message": {"id": _text, "role": lambda v: _choice(v, ("assistant",)), "content": _said,
                "phase": _text, "status": _text},
}
#: the keys each such item must carry
_REQUIRED = {"reasoning": set(), "message": {"role", "content"},
             "function_call": {"call_id", "name", "arguments"},
             "custom_tool_call": {"call_id", "name", "input"},
             "function_call_output": {"call_id", "output"},
             "custom_tool_call_output": {"call_id", "output"}}
#: the reasoning details an assistant message may return, by type
_DETAILS = {kind: {**keys, "id": _text_or_none, "format": _text_or_none, "index": _index}
            for kind, keys in {
                "reasoning.text": {"text": _text, "signature": _text_or_none},
                "reasoning.summary": {"summary": _text},
                "reasoning.encrypted": {"data": _text}}.items()}
#: what may follow a Chat Completions opening, by role, each key with what builds its value
_MESSAGES = {
    "assistant": {"content": lambda v: None if v is None else _content(v),
                  "tool_calls": _tool_calls, "reasoning": _text, "reasoning_content": _text,
                  "reasoning_text": _text, "reasoning_details": _reasoning_details},
    "tool": {"content": _content, "tool_call_id": _text, "name": _text},
}
#: the keys each such message must carry
_MESSAGE_REQUIRED = {"assistant": set(), "tool": {"content", "tool_call_id"}}
#: the settings a Responses request may carry beside its input, with what builds each
_SETTINGS = {
    "tool_choice": lambda v: _choice(v, _TOOL_CHOICES),
    "parallel_tool_calls": lambda v: _choice(v, (False, True)),
    "include": lambda v: [_choice(i, _INCLUDE) for i in _listed(v, str)],
    "prompt_cache_key": _text,
    "text": lambda v: {key: _choice(value, _VERBOSITY)
                       for key, value in _shape(v, {"verbosity"}).items()},
    "client_metadata": lambda v: {_text(key): _text(value) for key, value in _shape(
        v, set(v) if isinstance(v, dict) else set()).items()},
}


def advances(tool: str, kind: str, ok: bool) -> bool:
    """Whether a call moved its study on: one that succeeded and is no look."""
    return ok and kind == "call" and tool not in _LOOKS


def repeated_refusals(events: list[tuple[int, object]]) -> Counter:
    """The turns in which each code was refused, of the (turn, code) of the events since
    the study last advanced; "" is no refusal. Calls made in parallel within a turn are
    one refusal."""
    return Counter(code for _, code in {(turn, code) for turn, code in events if code})


@dataclass
class Relay:
    """What the relay forwards to and holds: each endpoint's base URL and key by name, and
    the dialect of those that do not speak OpenAI chat completions, the session token, the
    person's secret, the ceiling, where it writes the count, and the limits of the circuits
    that stop a session whose active study stalls or repeats a refusal."""

    bases: dict[str, str]
    keys: dict[str, str] = field(repr=False)
    token: str = field(repr=False)
    person: str = field(repr=False)
    ceiling: Ceiling
    apis: dict[str, str] = field(default_factory=dict)
    usage: Path | None = None
    transport: object = None  # an httpx transport, for a test's fake endpoint
    upstream_timeout: dict[str, float] = field(default_factory=lambda: dict(UPSTREAM_TIMEOUT_S))
    studies_root: Path | None = None  # where a confined client's observations may be written
    #: the requests the active study may take without advancing, and the refusals with one
    #: error code its ledger may hold since it last advanced
    max_stall_turns: int = 25
    max_repeated_refusals: int = 4
    #: the study watched and the place of the event that last advanced it, with the requests
    #: forwarded since; the study and ledger length the person last resumed at; the ledger
    #: last read, by its path, size and modification time; the study and its ledger's length
    #: at each turn the relay saw, which bound the events each turn's calls wrote
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _advanced: tuple[Path, int] | None = field(default=None, repr=False)
    _turns: int = field(default=0, repr=False)
    _resumed: tuple[Path, int] | None = field(default=None, repr=False)
    _read: tuple = field(default=(), repr=False)
    _marks: tuple[Path | None, list[int]] = field(default=(None, []), repr=False)

    subscription: str = ""
    _renewed: bool = field(default=False, repr=False)
    account_id: str = ""
    meter: AssignmentMeter | None = None

    def use_subscription(self, client: str) -> None:
        """Serve only this client's inference API. No login material crosses the socket."""
        from myrmidon.config import codex_login
        from myrmidon.server.endpoints import load_secrets, secrets_path

        if client == "claude":
            base, api = "https://api.anthropic.com", _ANTHROPIC
            key = load_secrets().get("CLAUDE_CODE_OAUTH_TOKEN")
            if not key:
                raise ValueError(f"Run `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN "
                                 f"in {secrets_path()}.")
        elif client == "codex":
            base, api = CODEX_BASE, "openai-responses"
            try:
                tokens = json.loads(codex_login().read_text())["tokens"]
                key = tokens["access_token"]
                self.account_id = tokens.get("account_id") or ""
                if not isinstance(key, str) or not key:
                    raise ValueError
            except (OSError, ValueError, KeyError, TypeError):
                raise ValueError("Sign in with ChatGPT using "
                                 "`codex login -c cli_auth_credentials_store=file`.") from None
        else:
            raise ValueError(f"Unknown subscription client {client!r}")
        self.subscription = client
        self.bases, self.apis, self.keys = {client: base}, {client: api}, {client: key}

    def renew_login(self) -> bool:
        """Read the login file once more, for a token its owner renewed since the session
        began. The relay never refreshes or writes it."""
        client = self.subscription
        if not client or self._renewed:
            return False
        self._renewed, before = True, self.keys[client]
        try:
            self.use_subscription(client)
        except ValueError:
            return False
        return self.keys[client] != before

    def record(self) -> None:
        if self.usage is None:
            return
        tmp = self.usage.with_suffix(".tmp")
        ceiling = self.ceiling
        tmp.write_text(json.dumps({
            "tokens": ceiling.used, "uncached_tokens": ceiling.uncached_used,
            "cached_tokens": ceiling.used - ceiling.uncached_used,
            "limit": ceiling.limit, "uncached_limit": ceiling.uncached_limit}))
        os.replace(tmp, self.usage)

    def _progress(self) -> tuple[Path, list[tuple[str, bool, str]]] | None:
        """The active study of the project the relay was started in and each event of its
        ledger as (tool, whether it advanced the study, the error code of a refusal or "");
        None when no study is active or what names it cannot be read. A study advances by a
        call that succeeded and is no look: a preview, a poll that saw a job change state and
        a session's start are recorded under other kinds, a job's collection as a call."""
        from myrmidon.core.provenance import LEDGER_FILENAME, ProvenanceLedger
        from myrmidon.core.studies import active_workspace_path

        try:
            study = active_workspace_path(self.studies_root, Path.cwd())
            if study is None:
                return None
            ledger = study / LEDGER_FILENAME
            stat = ledger.stat()
            key = (ledger, stat.st_size, stat.st_mtime_ns)
            if self._read[:1] != (key,):
                self._read = (key, [
                    (ev.tool, advances(ev.tool, ev.kind, ev.ok),
                     ev.error.code if ev.error is not None and not ev.ok else "")
                    for ev in ProvenanceLedger(ledger).events()])
            return study, self._read[1]
        except Exception:  # noqa: BLE001 — files other processes write: unread, never fatal
            return None

    def circuit(self) -> tuple[str, str] | None:
        """The circuit that stops a request now, as (code, message); else None, with the
        request counted against the active study's stall. Nothing stops, and nothing is
        counted, without a study whose ledger and job store can be read."""
        if self.studies_root is None:
            return None
        with self._lock:
            read = self._progress()
            if read is None:
                return None
            study, events = read
            if self._marks[0] != study:
                self._marks = (study, [])
            marks = self._marks[1]
            if not marks or marks[-1] != len(events):
                marks.append(len(events))
            last = max((n for n, (_, advanced, _) in enumerate(events) if advanced), default=-1)
            if self._advanced != (study, last):
                self._advanced, self._turns = (study, last), 0
            since = last + 1
            if self._resumed is not None and self._resumed[0] == study:
                since = max(since, self._resumed[1])
            # a turn's calls lie between two marks. Events before the first were written
            # before the relay saw a turn: each is its own, but for a step's refusal that
            # the next event, another tool's, repeats, the call that ran the step
            turns = [bisect.bisect_right(marks, n) or -n - 1 for n in range(len(events))]
            echoed = False
            for n in range(len(events) - 1):
                (tool, _, code), (after, _, again) = events[n], events[n + 1]
                echoed = (not echoed and turns[n] < 0 and turns[n + 1] < 0 and bool(code)
                          and code == again and tool != after)
                if echoed:
                    turns[n] = turns[n + 1]
            refused = repeated_refusals([
                (turns[n], events[n][2]) for n in range(since, len(events))]).most_common(1)
            if refused and refused[0][1] >= self.max_repeated_refusals:
                code, count = refused[0]
                return REPEATED_REFUSAL_CIRCUIT_OPEN, (
                    f"study {study.name}: {count} turns were refused with {code} since the "
                    f"study last advanced (max_repeated_refusals = "
                    f"{self.max_repeated_refusals}). Tell the researcher what is refused and "
                    "why; the person resumes the session with /tokens")
            try:
                if _live_jobs(study):
                    return None
            except sqlite3.Error:
                return None
            if self._turns >= self.max_stall_turns:
                tool = events[last][0] if last >= 0 else "nothing"
                return STALL_CIRCUIT_OPEN, (
                    f"study {study.name}: {self._turns} requests since {tool} last advanced "
                    f"it, with no job queued or running (max_stall_turns = "
                    f"{self.max_stall_turns}). Tell the researcher where the study stands; "
                    "the person resumes the session with /tokens")
            self._turns += 1
            return None

    def resume(self) -> None:
        """The person's word that the session goes on: the stall is counted from here, and
        the refusals from the ledger's end."""
        with self._lock:
            read = self._progress() if self.studies_root is not None else None
            self._turns = 0
            self._resumed = (read[0], len(read[1])) if read is not None else None

    def handler(self):
        """Bind the same HTTP protocol to a listener or one connected socket."""
        class Handler(_Handler):
            pass

        Handler.relay = self
        return Handler

    def serve(self, port: int = 0) -> ThreadingHTTPServer:
        """Listen on the loopback address only; the caller runs ``serve_forever``."""
        server = ThreadingHTTPServer(("127.0.0.1", port), self.handler())
        server.daemon_threads = True
        return server


def _live_jobs(study: Path) -> bool:
    """Whether the study's job store holds a job that is queued or running, read without
    writing to it: the relay never makes or changes a study's store."""
    from myrmidon.core.observation import JobState
    from myrmidon.core.workspace import STATE_DIRNAME
    from myrmidon.execution.jobstore import JOBSTORE_FILENAME

    store = study / STATE_DIRNAME / JOBSTORE_FILENAME
    if not store.is_file():
        return False
    with contextlib.closing(sqlite3.connect(f"{store.as_uri()}?mode=ro", uri=True,
                                           timeout=1.0)) as conn:
        return conn.execute("SELECT 1 FROM jobs WHERE state IN (?, ?) LIMIT 1", (
            JobState.QUEUED.value, JobState.RUNNING.value)).fetchone() is not None


def _upstream(base: str, rest: str, api: str) -> str:
    """Where a request's path goes under its endpoint's base URL. An Anthropic client names
    ``/v1/messages`` itself, so a base URL ending in ``/v1`` is not given the ``/v1`` twice."""
    if api == _ANTHROPIC and rest.startswith("v1/"):
        base = base.removesuffix("/v1")
    return f"{base}/{rest}"


def _note(line: bytes, said: dict[str, int]) -> None:
    """Keep the usage one line of an answer states (a server-sent event's data, or the whole
    JSON body). A count stated again replaces the one before it: an OpenAI stream states its
    usage in its last chunk, and Anthropic's ``message_delta`` restates the output that
    ``message_start`` counted first, beside the input it need not repeat."""
    line = line.strip().removeprefix(b"data:").strip()
    if not (line.startswith(b"{") and b'"usage"' in line):
        return
    try:
        data = json.loads(line)
    except ValueError:
        return
    if data.get("type") == "message_start":
        data = data.get("message")
    elif data.get("type") == "response.completed":
        data = data.get("response")
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return
    said.update({k: v for k, v in usage.items() if isinstance(v, int)})
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        said["cached_tokens"] = details["cached_tokens"]


def _spent(said: dict[str, int], api: str) -> tuple[int, int] | None:
    """(tokens, uncached tokens) of an answer by the usage it stated, None when it stated
    none. Anthropic counts what it read from and wrote to its prompt cache apart from
    ``input_tokens``; OpenAI counts what it read from the cache within ``prompt_tokens``."""
    if api == _ANTHROPIC:
        found = [said[k] for k in ("input_tokens", "cache_creation_input_tokens",
                                   "output_tokens") if k in said]
        cached = said.get("cache_read_input_tokens", 0)
        return (sum(found) + cached, sum(found)) if found or cached else None
    total = said.get("total_tokens")
    if total is None:
        found = [said[k] for k in ("prompt_tokens", "completion_tokens", "input_tokens",
                                   "output_tokens") if k in said]
        if not found:
            return None
        total = sum(found)
    return total, total - min(total, said.get("cached_tokens", 0))


def _text_alone(schema) -> bool:
    """Whether a JSON schema takes a string alone (or a string or nothing)."""
    if not isinstance(schema, dict):
        return False
    if "anyOf" in schema:
        return all(_text_alone(b) or b.get("type") == "null" for b in schema["anyOf"]
                   if isinstance(b, dict))
    return schema.get("type") == "string"


def _text_arguments(request: dict) -> dict[str, frozenset[str]]:
    """Each tool's arguments that an OpenAI-dialect request's tool schemas type as a string
    alone, by the tool's name: their text is the argument, however much it reads as JSON."""
    found: dict[str, frozenset[str]] = {}
    for offered in request.get("tools") or []:
        function = offered.get("function") if isinstance(offered, dict) else None
        if isinstance(function, dict):
            properties = (function.get("parameters") or {}).get("properties") or {}
            found[str(function.get("name"))] = frozenset(
                k for k, v in properties.items() if _text_alone(v))
    return found


def _unwrapped(value):
    """``value`` with each string that holds a JSON object or list read as it, at any depth."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("{", "["):
            try:
                read = json.loads(text)
            except ValueError:
                return value
            if isinstance(read, dict | list):
                return _unwrapped(read)
        return value
    if isinstance(value, dict):
        return {k: _unwrapped(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unwrapped(v) for v in value]
    return value


def unwrap_tool_arguments(arguments_json: str, text: frozenset[str] = frozenset()) -> str:
    """A tool call's arguments (the JSON text of an object) with each string value that holds
    a JSON object or list read as that object or list, at any depth: an open model served
    through an OpenAI-compatible endpoint tends to hand a nested argument over as the JSON
    text holding it, which an MCP client then refuses against the tool's schema. The top-level
    arguments named in ``text``, which the tool types as a string alone, keep their text;
    arguments that are not JSON are left as sent."""
    try:
        arguments = json.loads(arguments_json)
    except (TypeError, ValueError):
        return arguments_json
    if isinstance(arguments, dict):
        read = {k: v if k in text else _unwrapped(v) for k, v in arguments.items()}
    else:
        read = _unwrapped(arguments)
    return arguments_json if read == arguments else json.dumps(read)


def _unwrap_completion(body: bytes, text: dict[str, frozenset[str]]) -> bytes:
    """An OpenAI-dialect chat completion with each tool call's arguments unwrapped; any
    other body as it came."""
    try:
        data = json.loads(body)
    except ValueError:
        return body
    changed = False
    for choice in (data.get("choices") if isinstance(data, dict) else None) or []:
        for call in ((choice.get("message") or {}).get("tool_calls") or []
                     if isinstance(choice, dict) else []):
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and isinstance(function.get("arguments"), str):
                read = unwrap_tool_arguments(function["arguments"],
                                             text.get(function.get("name"), frozenset()))
                changed |= read != function["arguments"]
                function["arguments"] = read
    return json.dumps(data).encode() if changed else body


class _ToolCallStream:
    """An OpenAI-dialect stream passed on line by line, its content as it comes; its
    ``tool_calls`` deltas are held from the first until their choice finishes (or the stream
    ends), then sent as one chunk with each call's arguments assembled and unwrapped. A
    chunk left with nothing once its deltas are held is not sent."""

    def __init__(self, text: dict[str, frozenset[str]]):
        self.text = text
        self.calls: dict[int, dict[int, dict]] = {}  # by choice, by the call's index
        self.first: dict = {}  # the first chunk that carried a call: its id, model, ...
        self.pending = b""
        self.dropped = False  # a data line was held: its blank line goes too

    def feed(self, chunk: bytes) -> bytes:
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        return b"".join(self._line(line) for line in lines)

    def close(self) -> bytes:
        held = b"".join(self._flush(n) for n in list(self.calls))
        return held + self.pending

    def _line(self, line: bytes) -> bytes:
        bare = line.strip()
        if self.dropped and not bare:
            self.dropped = False
            return b""
        self.dropped = False
        payload = bare.removeprefix(b"data:").strip()
        if payload == b"[DONE]":
            return b"".join(self._flush(n) for n in list(self.calls)) + line + b"\n"
        if not bare.startswith(b"data:") or (b'"tool_calls"' not in payload and not self.calls):
            return line + b"\n"
        try:
            data = json.loads(payload)
        except ValueError:
            return line + b"\n"
        choices = (data.get("choices") if isinstance(data, dict) else None) or []
        out, held = b"", False
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            n, delta = choice.get("index", 0), choice.get("delta") or {}
            if delta.get("tool_calls"):
                held = True
                self.first = self.first or data
                for call in delta.pop("tool_calls"):
                    self._hold(n, call)
            if choice.get("finish_reason"):
                out += self._flush(n)
        if not held:
            return out + line + b"\n"
        if data.get("usage") or any(
                c.get("finish_reason")
                or any(v is not None for v in (c.get("delta") or {}).values())
                for c in choices if isinstance(c, dict)):
            return out + b"data: " + json.dumps(data).encode() + b"\n"
        self.dropped = True
        return out

    def _hold(self, n: int, call: dict) -> None:
        slot = self.calls.setdefault(n, {}).setdefault(call.get("index", 0), {
            "id": "", "type": "function", "function": {"name": "", "arguments": ""}})
        slot["id"] = call.get("id") or slot["id"]
        slot["type"] = call.get("type") or slot["type"]
        function = call.get("function") or {}
        slot["function"]["name"] += function.get("name") or ""
        slot["function"]["arguments"] += function.get("arguments") or ""

    def _flush(self, n: int) -> bytes:
        calls = self.calls.pop(n, None)
        if not calls:
            return b""
        for slot in calls.values():
            function = slot["function"]
            function["arguments"] = unwrap_tool_arguments(
                function["arguments"], self.text.get(function["name"], frozenset()))
        chunk = {k: self.first[k] for k in ("id", "object", "created", "model",
                                           "system_fingerprint") if k in self.first}
        chunk["choices"] = [{"index": n, "delta": {"tool_calls": [
            {"index": i, **slot} for i, slot in sorted(calls.items())]}, "finish_reason": None}]
        return b"data: " + json.dumps(chunk).encode() + b"\n\n"


class _ResponseStream:
    """A Responses stream passed on event by event. Its last event (the response completed,
    failed or incomplete) is held for ``close``, so that the call is settled before the
    client learns that it ended. The usage that event states is what the call is charged;
    an end that states none leaves the call unreported, charged what it held."""

    _ENDS = ("response.completed", "response.failed", "response.incomplete")

    def __init__(self):
        self.pending = self.event = self.last = b""
        self.usage: dict = {}
        self.answer: str | None = None
        self.ended = False
        #: the call ids of the calls the endpoint made, which the next request may carry
        self.made: set[str] = set()
        self._texts: list[tuple[str, str]] = []
        self._calls = False

    def feed(self, chunk: bytes) -> bytes:
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        out = b""
        for line in lines:
            self.event += line + b"\n"
            if line.startswith(b"data:"):
                self._read(json.loads(line[5:]))
            if not line.strip():
                if self.ended:
                    self.last = self.event
                else:
                    out += self.event
                self.event = b""
        return out

    def close(self) -> bytes:
        return self.last + self.event + self.pending

    def _read(self, data: dict) -> None:
        if data["type"] == "response.output_item.done":
            item = data["item"]
            if item["type"] == "message":
                self._texts.append((item.get("phase") or "", "".join(
                    part.get("text", "") for part in item["content"])))
            if item["type"].endswith("_call"):
                self._calls = True
                if isinstance(item.get("call_id"), str):
                    self.made.add(item["call_id"])
        elif data["type"] in self._ENDS:
            self.ended = True
            usage = data["response"].get("usage")
            if isinstance(usage, dict):
                stated = {
                    "prompt_tokens": usage.get("input_tokens"),
                    "completion_tokens": usage.get("output_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "cached_tokens": (usage.get("input_tokens_details") or {}).get(
                        "cached_tokens")}
                self.usage = {k: v for k, v in stated.items() if v is not None}
            final = [text for phase, text in self._texts if phase != "commentary"]
            if data["type"] == "response.completed" and self._texts and not self._calls:
                self.answer = "\n\n".join(final or [text for _, text in self._texts])


@contextlib.contextmanager
def _private_request():
    """Keep the upstream status line and wire traces out of logs for this request only."""
    worker = threading.get_ident()

    def other_thread(record: logging.LogRecord) -> bool:
        return record.thread != worker

    with contextlib.ExitStack() as stack:
        for name in ("httpx", "httpcore.http11", "httpcore.http2"):
            logger = logging.getLogger(name)
            logger.addFilter(other_thread)
            stack.callback(logger.removeFilter, other_thread)
        yield


def _redact(chunk: bytes, secret: bytes) -> tuple[bytes, bytes]:
    """Return safe bytes and only the suffix that might start a token in the next chunk."""
    if not secret:
        return chunk, b""
    clean = chunk.replace(secret, b"[redacted]")
    start = clean.find(secret[:1], max(0, len(clean) - len(secret) + 1))
    while start != -1:
        if secret.startswith(clean[start:]):
            return clean[:start], clean[start:]
        start = clean.find(secret[:1], start + 1)
    return clean, b""


class _Handler(BaseHTTPRequestHandler):
    relay: Relay
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # the relay's stderr is not the client's
        pass

    def _refuse(self, status: int, code: str, message: str) -> None:
        self._answer(status, {"error": {"code": code, "type": code, "message": message}})

    def _answer(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self) -> None:
        self._forward(b"")

    def do_POST(self) -> None:
        body = self._body()
        if self.path == "/_ceiling":
            self._raise(body)
            return
        if self.path == "/_myrmidon/observation":
            self._observe(body)
            return
        self._forward(body)

    def _raise(self, body: bytes) -> None:
        given = self.headers.get("X-Myrmidon-Person", "")
        if not (self.relay.person and hmac.compare_digest(given, self.relay.person)):
            self._refuse(403, RELAY_TOKEN_REQUIRED, "only the person raises the session's "
                         "token ceiling")
            return
        sent = json.loads(body or b"{}")
        ceiling = self.relay.ceiling
        ceiling.raise_to(int(sent.get("max_tokens", 0)), int(sent.get("max_uncached_tokens", 0)))
        self.relay.resume()
        self.relay.record()
        self._answer(200, {"max_tokens": ceiling.limit,
                           "max_uncached_tokens": ceiling.uncached_limit})

    def _authorized(self) -> bool:
        if self.relay.meter and self.relay.meter.closed:
            self._refuse(401, RELAY_TOKEN_REQUIRED, "Assignment ended")
            return False
        for given in (self.headers.get("Authorization", "").removeprefix("Bearer ").strip(),
                      self.headers.get("x-api-key", "").strip()):
            if given and hmac.compare_digest(given.encode(), self.relay.token.encode()):
                return True
        self._refuse(401, RELAY_TOKEN_REQUIRED, "a request to the relay carries the session's "
                     "token")
        return False

    def _observe(self, body: bytes) -> None:
        """Write ``{"study", "kind", "text"}`` as ``<study>/observations/<kind>-<uuid>.json``,
        linked into place so no file is overwritten or seen half-written; answer its path and
        the SHA-256 of its text."""
        if not self._authorized():
            return
        try:
            sent = json.loads(body or b"{}")
            kind, text = sent["kind"], sent["text"]
            json.loads(text)
        except (ValueError, KeyError, TypeError):
            self._refuse(400, OBSERVATION_REFUSED, "an observation is JSON "
                         '{"study", "kind", "text"} whose text is JSON')
            return
        if kind not in OBSERVATION_KINDS:
            self._refuse(400, OBSERVATION_REFUSED, f"an observation's kind is one of "
                         f"{list(OBSERVATION_KINDS)}, not {kind!r}")
            return
        root = self.relay.studies_root.resolve() if self.relay.studies_root else None
        study = (root / str(sent.get("study") or "")).resolve() if root else None
        inside = study is not None and study != root and study.is_relative_to(root)
        directory = study / "observations" if inside and study.is_dir() else None
        if directory is not None:
            directory.mkdir(exist_ok=True)
        if directory is None or directory.resolve() != directory:  # nor a link out of it
            self._refuse(403, OBSERVATION_REFUSED, f"{sent.get('study')!r} is not a study "
                         "under the studies root")
            return
        path = directory / f"{kind}-{uuid.uuid4()}.json"
        fd, temporary = tempfile.mkstemp(dir=directory, prefix=".delivery-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(text)
            os.link(temporary, path)
        finally:
            os.unlink(temporary)
        self._answer(200, {"path": str(path),
                           "sha256": hashlib.sha256(text.encode()).hexdigest()})

    def _forward(self, body: bytes) -> None:
        relay = self.relay
        if not self._authorized():
            return
        name, _, rest = self.path.lstrip("/").partition("/")
        if self.path.startswith("http") or name not in relay.bases:
            self._refuse(403, RELAY_HOST_NOT_CONFIGURED, f"{name or self.path!r} is not an "
                         f"endpoint of this session ({', '.join(sorted(relay.bases))})")
            return
        if relay.meter is not None:
            self._conducted(relay.meter, name, rest, body)
            return
        path = rest.partition("?")[0]
        if relay.subscription and (self.command != "POST" or
                                   path not in _SUBSCRIPTION_PATHS[relay.subscription]):
            self._refuse(403, RELAY_HOST_NOT_CONFIGURED, "Only inference requests are allowed")
            return
        turn = self.command == "POST" and path.endswith(_TURNS)
        open_circuit = relay.circuit() if turn else None
        if open_circuit is not None:
            self._refuse(429, *open_circuit)
            return
        api = relay.apis.get(name, "openai-completions")
        held, body, prompt, text = self._reserve(body, api)
        if held is None:
            return
        status, used, end = 0, None, None
        try:
            status, used, end = self._send(_upstream(relay.bases[name], rest, api), name, api,
                                           body, text)
        finally:
            # an answer that states no usage, or is cut off before its end, costs what was
            # held, none of it cached, but a refusal or a failure upstream generated nothing:
            # its input alone
            if used is None:
                used = (held, held) if 200 <= status < 300 else (prompt, prompt)
            relay.ceiling.settle(held, *used)
            relay.record()
        if end is not None:  # the count is written before the client sees its answer end
            try:
                end()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

    def _conducted(self, meter: AssignmentMeter, name: str, rest: str, body: bytes) -> None:
        relay, api = self.relay, self.relay.apis.get(name, "openai-completions")
        responses = api == "openai-responses"
        path = "responses" if responses else "chat/completions"
        if self.command != "POST" or rest != path:
            self._refuse(403, RELAY_HOST_NOT_CONFIGURED, f"Only {path} requests are allowed")
            return
        try:
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError
            call, data = (meter.reserve_response if responses else meter.reserve)(data)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            meter.failure = "ASSIGNMENT_SCOPE"
            self._refuse(403, "ASSIGNMENT_SCOPE", "Request outside the assignment")
            return
        refused = []  # whether the endpoint refused the login for this request

        def send():
            self.reported = {}
            self.answer = None
            self.fragments = []
            self.finished = self.done = False
            request = (f"{relay.bases[name]}/{rest}", name, api, json.dumps(data).encode(),
                       {} if responses else _text_arguments(data))
            status, _, end = self._send(*request)
            if status == 401 and relay.renew_login():
                status, _, end = self._send(*request)
            if status == 401 and relay.subscription:
                meter.failure = LOGIN_REFUSED
                refused.append(status)
            if responses:
                meter.made |= self.stream.made
                return status, self.stream.usage, self.stream.answer, end
            complete = end and self.finished and self.done
            return status, self.reported if complete else {}, self.answer if complete else None, end

        end = meter.forward(call, send)
        if end:
            try:
                end()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
        elif refused:
            self._refuse(403, "LOGIN_REFUSED", LOGIN_REFUSED)
        elif meter.limit:
            try:
                self._refuse(429, meter.limit, "Assignment allowance exhausted")
            finally:
                meter.cancel.set()
        elif not self.close_connection:
            self._refuse(401, RELAY_TOKEN_REQUIRED, "Assignment ended")

    def _capture(self, line: bytes) -> None:
        """A terminal reply must match the provider's final, untruncated text."""
        line = line.strip().removeprefix(b"data:").strip()
        if line == b"[DONE]":
            self.done = True
        if not line.startswith(b"{"):
            return
        data = json.loads(line)
        usage = data.get("usage")
        if isinstance(usage, dict):
            self.reported = dict(usage)
            self.reported["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens", usage.get("cached_tokens"))
            self.reported["reasoning_tokens"] = (usage.get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0)
        for choice in data.get("choices", []):
            if choice.get("finish_reason") in ("stop", "tool_calls"):
                self.finished = True
            message = choice.get("message") or choice.get("delta") or {}
            self.fragments.append(message.get("content") or "")
            if choice.get("finish_reason") == "stop" and not message.get("tool_calls"):
                self.answer = "".join(self.fragments)

    def _chunk(self, data: bytes) -> None:
        """One chunk of the answer to the client; none for no bytes, which would end it."""
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def _reserve(self, body: bytes, api: str
                 ) -> tuple[int | None, bytes, int, dict[str, frozenset[str]]]:
        """The request's input and its output cap held against the ceiling, the cap written
        into the request, the input's estimate, and the arguments its tools type as a string
        alone; (None, …) once refused."""
        ceiling = self.relay.ceiling
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            if self.relay.subscription:
                self._refuse(400, "INVALID_REQUEST", "Expected a JSON object")
                return None, body, 0, {}
            return 0, body, 0, {}
        text = _text_arguments(data) if api != _ANTHROPIC else {}
        prompt = len(body) // BYTES_PER_TOKEN + 1
        if ceiling.uncached_used >= ceiling.uncached_limit:
            self._refuse(429, UNCACHED_TOKEN_CEILING_REACHED, f"the session's uncached token "
                         f"ceiling ({ceiling.uncached_limit}) is reached: "
                         f"{ceiling.uncached_used} of the {ceiling.used} tokens used were not "
                         "read from a prompt cache. The person raises it with /tokens N "
                         "UNCACHED_N")
            return None, body, prompt, text
        key = "max_completion_tokens" if "max_completion_tokens" in data else "max_tokens"
        # Codex sends Responses requests without a completion cap. Reserve the full
        # allowance or refuse the turn. Chat Completions fields break this protocol.
        responses = api == "openai-responses"
        counting = self.path.partition("?")[0].endswith("/messages/count_tokens")
        asked = DEFAULT_OUTPUT if responses else int(data.get(key) or DEFAULT_OUTPUT)
        if counting:
            asked = 0
        held = ceiling.reserve(prompt + asked, prompt + (asked if responses or counting else 1))
        if not held:
            self._refuse(429, TOKEN_CEILING_REACHED, f"the session's token ceiling "
                         f"({ceiling.limit}) is reached: {ceiling.used} used, {ceiling.held} "
                         "held by requests in flight. The person raises it with /tokens N")
            return None, body, prompt, text
        if responses or counting or (self.relay.subscription and data.get(key) == held - prompt):
            return held, body, prompt, text
        data[key] = held - prompt
        if data.get("stream") and api != _ANTHROPIC:  # Anthropic's stream states its usage
            data.setdefault("stream_options", {})["include_usage"] = True
        return held, json.dumps(data).encode(), prompt, text

    def _send(self, url: str, name: str, api: str, body: bytes,
              text: dict[str, frozenset[str]]
              ) -> tuple[int, tuple[int, int] | None, Callable[[], object] | None]:
        """Forward with the endpoint's key, carried as its dialect carries one, and stream
        the answer back, an OpenAI-dialect answer's tool-call arguments unwrapped (a JSON
        answer whole, a stream's calls once each is complete; ``text`` names the arguments
        that keep their text); its status, the (tokens, uncached tokens) it says it used (None when
        it says nothing), and the call that ends the answer to the client, left to the caller
        (None once the connection is lost). An endpoint that times out or fails before
        answering is refused as 504/502; one cut off mid-answer, or a client that hangs up,
        ends the connection with the upstream stream closed, and what the answer had stated
        by then is no count of it: an Anthropic stream states its output last."""
        import httpx

        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
        if self.relay.meter:  # an assignment's client says nothing to the endpoint but its body
            headers = {"Content-Type": "application/json"}
        secret = self.relay.keys.get(name, "")
        if self.relay.subscription:
            headers = {k: v for k, v in headers.items() if k.lower() != "chatgpt-account-id"}
            if self.relay.account_id:
                headers["ChatGPT-Account-Id"] = self.relay.account_id
        headers.update({"x-api-key": secret} if api == _ANTHROPIC and not self.relay.subscription
                       else {"Authorization": f"Bearer {secret}"})
        extensions = {"trace": self.relay.meter.trace} if self.relay.meter else None
        status, said = 0, {}
        credential, suffix = secret.encode(), b""
        self.stream = stream = _ResponseStream()
        try:
            with (
                _private_request(),
                httpx.Client(transport=self.relay.transport, trust_env=self.relay.meter is None,
                             timeout=httpx.Timeout(**self.relay.upstream_timeout)) as client,
                client.stream(self.command, url, headers=headers, content=body,
                              extensions=extensions) as answer,
            ):
                if answer.status_code == 401 and self.relay.meter and self.relay.subscription:
                    return 401, None, None
                self.send_response(answer.status_code)
                for key, value in answer.headers.items():
                    if key.lower() in _HOP or key.lower() == "content-encoding":
                        continue
                    if secret and secret.lower() in key.lower():
                        continue
                    self.send_header(key, value.replace(secret, "[redacted]") if secret else value)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                status, pending = answer.status_code, b""
                kind = answer.headers.get("content-type", "") if api == "openai-completions" else ""
                if not (self.relay.meter and api == "openai-responses" and status < 300):
                    stream = _ToolCallStream(text) if "event-stream" in kind else None
                whole: list[bytes] | None = [] if "json" in kind else None
                for chunk in answer.iter_bytes():
                    if whole is not None:
                        whole.append(chunk)
                    else:
                        data = stream.feed(chunk) if stream else chunk
                        safe, suffix = _redact(suffix + data, credential)
                        self._chunk(safe)
                    *lines, pending = (pending + chunk).split(b"\n")
                    for line in lines:
                        _note(line, said)
                        if self.relay.meter and stream and stream is not self.stream:
                            self._capture(line)
                    if self.stream.last:
                        break  # an endpoint may hold the connection open after its answer
                _note(pending, said)
                if whole is not None:
                    suffix = _unwrap_completion(b"".join(whole), text)
                    if self.relay.meter:
                        self._capture(suffix)
                        self.done = True
                elif stream is not None:
                    suffix += stream.close()
                    if self.relay.meter and stream is not self.stream:
                        self._capture(pending)
                tail = suffix.replace(credential, b"[redacted]") if credential else suffix
                return status, _spent(said, api), lambda: (
                    self._chunk(tail), self.wfile.write(b"0\r\n\r\n"))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return status, None, None
        except Exception as exc:
            # Provider errors can contain credentials. Never log the exception or its body.
            if status:  # the answer has begun: the client sees it cut off
                self.close_connection = True
                return status, None, None
            timeout = isinstance(exc, httpx.TimeoutException)
            code = 504 if timeout else 502
            why = (f"endpoint {name!r} {'did not answer in time' if timeout else 'failed'}: "
                   f"{type(exc).__name__}")
            return code, None, lambda: self._refuse(
                code, UPSTREAM_TIMEOUT if timeout else UPSTREAM_ERROR, why)


def _until_orphaned(parent: int, server: ThreadingHTTPServer) -> None:
    import time

    while os.getppid() == parent:
        time.sleep(0.5)
    server.shutdown()


def _remove_state(path: Path) -> None:
    """Remove a disposable tree, including directories the client left inaccessible."""
    try:
        path.lstat()
    except FileNotFoundError:
        return  # the client never started
    try:
        shutil.rmtree(path)
    except PermissionError:
        # Restore traversal before descending. Never chmod file links or follow a
        # directory symlink out of the session.
        path.chmod(0o700, follow_symlinks=False)
        for _, directories, _, fd in os.fwalk(path):
            for name in directories:
                if stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                    os.chmod(name, 0o700, dir_fd=fd, follow_symlinks=False)
        shutil.rmtree(path)


def main() -> int:
    """Read the settings, load the endpoints and their keys, listen, say where, serve."""
    from myrmidon.server.endpoints import cached_models, load_endpoints, load_secrets

    settings = json.loads(sys.stdin.readline())
    parent = int(settings.get("parent") or os.getppid())
    subscription = settings.get("subscription")
    endpoints = {} if subscription else load_endpoints()
    secrets = load_secrets() if endpoints else {}
    given = settings.get("keys") or {}
    keys = {n: given.get(ep.key_env) or secrets.get(ep.key_env) or os.environ.get(ep.key_env, "")
            for n, ep in endpoints.items()}
    relay = Relay(bases={n: ep.api_base for n, ep in endpoints.items()}, keys=keys,
                  apis={n: ep.api for n, ep in endpoints.items()},
                  token=settings["token"], person=settings.get("person", ""),
                  ceiling=Ceiling(int(settings["max_tokens"]),
                                  int(settings["max_uncached_tokens"])),
                  usage=Path(settings["usage"]) if settings.get("usage") else None,
                  studies_root=(Path(settings["studies_root"]) if settings.get("studies_root")
                                else None),
                  max_stall_turns=int(settings["max_stall_turns"]),
                  max_repeated_refusals=int(settings["max_repeated_refusals"]))
    if subscription:
        try:
            relay.use_subscription(subscription)
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
            return 1
    server = relay.serve()
    os.environ.update({ep.key_env: keys[n] for n, ep in endpoints.items() if keys[n]})
    listed = [{"name": n, "api": ep.api, "context_window": ep.context_window,
               "max_output_tokens": ep.max_output_tokens, "vision": ep.vision,
               "models": cached_models(ep)}
              for n, ep in sorted(endpoints.items())]
    sys.stdout.write(json.dumps({"port": server.server_address[1], "endpoints": listed}) + "\n")
    sys.stdout.flush()
    threading.Thread(target=_until_orphaned, args=(parent, server), daemon=True).start()
    status = 0
    try:
        relay.record()
        server.serve_forever()
    finally:
        if subscription:
            # Keep the usage record for the tool server after the client exits.
            for name in ("client", "tmp"):
                path = Path(settings["usage"]).parent / name
                try:
                    _remove_state(path)
                except OSError as exc:
                    print(f"Cannot remove session state {path}: {exc.strerror}", file=sys.stderr)
                    status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
