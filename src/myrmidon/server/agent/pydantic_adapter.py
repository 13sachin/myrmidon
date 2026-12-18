"""PydanticAI as the native loop's model adapter: messages in, one model call, a reply out.

`AgentLoop` owns the episode — limits, the transcript, tool calls through the registry —
and calls its ``completion_fn`` once per turn with OpenAI-shaped
messages and tool schemas. ``PydanticCompletion`` is that function: it rebuilds the
history as PydanticAI messages, makes the request through ``pydantic_ai.direct``, and
answers in the shape the loop reads (``choices[0].message``, ``finish_reason``,
``usage``). The loop is unaware of the framework: an episode is graded, measured and
replayed the same whatever answers it.

No domain logic lives here: no tool is executed, nothing is validated, no number is
judged. An image a user message refers to (``transcript.image_part``) becomes the
provider's binary content here and nowhere else (``read_attachment``): the history and the
transcript hold the reference. A named endpoint (``server/endpoints.py``) becomes
PydanticAI's OpenAI-compatible provider; without one, the model string is PydanticAI's own
(``anthropic:claude-sonnet-5-5``, ``openai:gpt-4o``; ``openai/gpt-4o`` is accepted).
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

from pydantic import BaseModel

from myrmidon.core.access import SessionPolicy, authorize, file_search, require_unsealed
from myrmidon.core.tool import Refused
from myrmidon.core.validation import Explanation, Precondition

#: how long one model request may take before it is abandoned; without it a hung request
#: holds a session for the OpenAI client's own default (ten minutes, then retries).
#: Long enough for a reasoning model to write a full 8192-token reply.
CALL_TIMEOUT_S = 180.0
#: the OpenAI client's own retries after a failed request (its default is 2): none, for the
#: agent loop asks again with growing waits and counts each (loop.py, MODEL_RETRY_WAITS_S)
CALL_RETRIES = 0

#: PydanticAI's normalized finish reasons, in the OpenAI words the transcript records
_FINISH = {"tool_call": "tool_calls"}
#: sampling keys PydanticAI's ModelSettings takes; anything else is refused, not dropped
_SETTINGS = {"max_tokens", "temperature", "top_p", "seed", "timeout", "presence_penalty",
             "frequency_penalty", "stop_sequences", "parallel_tool_calls"}

#: the image media types a request carries, each with the bytes a file of it starts with: a
#: raster image a model's server reads as pixels. A vector drawing is text to it, so none is
#: sent as an image
IMAGE_SIGNATURES = {"image/png": b"\x89PNG\r\n\x1a\n"}
#: the largest image one request carries, in bytes
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024


def read_attachment(ctx, part: dict) -> bytes:
    """The content of the image ``part`` refers to (``transcript.image_part``), when the
    session may read the file, it is an image of the stated type within the size a request
    carries, and its content is the one the part's digest names; else a refusal with the
    reason as its finding's id."""
    path, media_type = part["path"], part["media_type"]

    def refuse(code: str, message: str, suggestion: str):
        return Refused([Precondition(id=code, message=f"{path}: {message}",
                                     suggestion=suggestion)])

    signature = IMAGE_SIGNATURES.get(media_type)
    if signature is None:
        raise refuse("ATTACHMENT_TYPE_UNSUPPORTED",
                     f"an image of type {media_type} is not shown to a model "
                     f"({', '.join(IMAGE_SIGNATURES)} is)", "attach the figure's PNG")
    if ctx.workspace is None:
        raise Refused([Explanation(
            id="FILE_NOT_FOUND", message=f"{path}: no study is open to hold the image",
            means="The attachment has no study directory to resolve from.",
            details=dict(received=path, expected="an open study", resolved=None,
                         searched=[], matches=[]),
            suggestion="open the study the figure belongs to")])
    policy = SessionPolicy.of(ctx)
    candidate = ctx.workspace.root / path
    target = authorize(policy, candidate, "read", named=path)
    if not target.is_file():
        raise Refused([Explanation(
            id="FILE_NOT_FOUND", message=f"{path}: the study holds no such file",
            means="The image cannot be attached.",
            details=file_search(policy, path, candidate, [candidate.parent]),
            suggestion="attach a figure the study's report lists")])
    require_unsealed(policy, target)
    size = target.stat().st_size
    if size > MAX_ATTACHMENT_BYTES:
        raise refuse("ATTACHMENT_TOO_LARGE",
                     f"{size} bytes, over the {MAX_ATTACHMENT_BYTES} one request carries",
                     "save the figure at a lower resolution")
    data = target.read_bytes()
    if not data.startswith(signature):
        raise refuse("ATTACHMENT_TYPE_UNSUPPORTED",
                     f"the file's content is not {media_type}", "attach the figure's PNG")
    found = hashlib.sha256(data).hexdigest()
    if found != part["sha256"]:
        raise refuse("ATTACHMENT_DIGEST_MISMATCH",
                     f"its content ({found[:12]}) is not the one attached "
                     f"({str(part['sha256'])[:12]})",
                     "attach the figure as the study holds it")
    return data


class _Function(BaseModel):
    name: str
    arguments: str


class _ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: _Function


class _Message(BaseModel):
    """The assistant message as the loop reads it and puts back into its history."""

    role: str = "assistant"
    content: str | None = None
    tool_calls: list[_ToolCall] | None = None
    # what a reasoning model wrote before answering: recorded, never sent back
    reasoning: str | None = None


def pydantic_model_name(model: str) -> str:
    """PydanticAI's ``provider:name`` for a model given either way."""
    if ":" not in model and model.startswith("openai/"):
        return "openai:" + model.split("/", 1)[1]
    return model


def to_pydantic_messages(messages: list[dict], ctx=None) -> list:
    """OpenAI-shaped history -> PydanticAI messages. Consecutive system, user and tool
    messages form one request, as PydanticAI expects; a tool result is matched to its
    call's tool name by id. A user message's image part is read from the study ``ctx`` is
    in (``read_attachment``) and sent as binary content."""
    from pydantic_ai.messages import (
        BinaryContent,
        ModelRequest,
        ModelResponse,
        SystemPromptPart,
        TextPart,
        ToolCallPart,
        ToolReturnPart,
        UserPromptPart,
    )

    out: list = []
    pending: list = []
    names: dict[str, str] = {}

    def flush():
        if pending:
            out.append(ModelRequest(parts=list(pending)))
            pending.clear()

    def shown(content):
        if isinstance(content, str):
            return content
        return [part["text"] if part["type"] == "text" else BinaryContent(
                    data=read_attachment(ctx, part), media_type=part["media_type"])
                for part in content]

    for msg in messages:
        role = msg["role"]
        if role == "system":
            pending.append(SystemPromptPart(content=msg["content"]))
        elif role == "user":
            pending.append(UserPromptPart(content=shown(msg["content"])))
        elif role == "tool":
            call_id = msg["tool_call_id"]
            pending.append(ToolReturnPart(tool_name=names.get(call_id, ""),
                                          content=msg["content"], tool_call_id=call_id))
        elif role == "assistant":
            flush()
            parts: list = []
            if msg.get("content"):
                parts.append(TextPart(content=msg["content"]))
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                names[tc["id"]] = fn["name"]
                parts.append(ToolCallPart(tool_name=fn["name"], args=fn["arguments"],
                                          tool_call_id=tc["id"]))
            out.append(ModelResponse(parts=parts or [TextPart(content="")]))
        else:
            raise ValueError(f"unknown message role {role!r}")
    flush()
    return out


def tool_definitions(tools: list[dict]) -> list:
    """The loop's OpenAI-style tool schemas as PydanticAI tool definitions."""
    from pydantic_ai.tools import ToolDefinition

    return [ToolDefinition(name=t["function"]["name"],
                           description=t["function"].get("description"),
                           parameters_json_schema=t["function"]["parameters"])
            for t in tools]


#: the usage details by which providers state the reasoning part of a reply's output tokens
_REASONING_DETAILS = ("reasoning_tokens", "thinking_tokens", "thoughts_tokens")


def from_pydantic_response(response) -> SimpleNamespace:
    """A PydanticAI ModelResponse in the shape ``AgentLoop`` reads."""
    from pydantic_ai.messages import TextPart, ThinkingPart, ToolCallPart

    text = "".join(p.content for p in response.parts if isinstance(p, TextPart))
    reasoning = "".join(p.content for p in response.parts if isinstance(p, ThinkingPart))
    calls = [_ToolCall(id=p.tool_call_id, function=_Function(
                 name=p.tool_name, arguments=p.args_as_json_str()))
             for p in response.parts if isinstance(p, ToolCallPart)]
    message = _Message(content=text or None, tool_calls=calls or None,
                       reasoning=reasoning or None)
    finish = response.finish_reason
    usage = response.usage
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=_FINISH.get(finish, finish))],
        # the server's own word for it, before PydanticAI normalised it
        provider_finish_reason=(response.provider_details or {}).get("finish_reason"),
        # the reasoning among the output tokens, under the name each provider family
        # reports it by, and the prompt tokens the provider read from its cache; each 0
        # where the provider states none
        usage=SimpleNamespace(prompt_tokens=usage.input_tokens,
                              completion_tokens=usage.output_tokens,
                              cached_tokens=usage.cache_read_tokens or 0,
                              reasoning_tokens=sum(usage.details.get(name, 0)
                                                   for name in _REASONING_DETAILS)),
    )


class PydanticCompletion:
    """``completion_fn`` for ``AgentLoop``, backed by PydanticAI.

    ``model`` overrides the model the loop names (tests pass a ``FunctionModel``). The
    endpoint's ``api_base``/``api_key`` arrive with every call; the
    model object is built once for them and reused. Every request carries
    ``call_timeout_s``; one that runs out raises ``TimeoutError``, which the loop records
    as a model error (`run` exits 3, a chat question stops).
    """

    def __init__(self, model=None, call_timeout_s: float | None = CALL_TIMEOUT_S):
        self._model = model
        self.call_timeout_s = call_timeout_s
        self._built: dict[tuple, object] = {}
        # models whose server refuses a required tool call ("only 'auto' tool choice is
        # supported"): asked with auto choice from then on
        self._auto_only: set[tuple] = set()

    def _resolve(self, name: str, api_base: str | None, api_key: str | None):
        if self._model is not None:
            return self._model
        if api_base is None:
            return pydantic_model_name(name)
        key = (name, api_base)
        if key not in self._built:
            from openai import AsyncOpenAI
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.openai import OpenAIProvider

            from myrmidon.server.endpoints import served_model_id

            client = AsyncOpenAI(base_url=api_base, api_key=api_key, max_retries=CALL_RETRIES)
            self._built[key] = OpenAIChatModel(
                served_model_id(name), provider=OpenAIProvider(openai_client=client))
        return self._built[key]

    def __call__(self, *, model: str, messages: list[dict], tools: list[dict],
                 api_base: str | None = None, api_key: str | None = None, ctx=None,
                 **sampling):
        from pydantic_ai.direct import model_request_sync
        from pydantic_ai.models import ModelRequestParameters

        # "required": the reply must be a tool call (the loop's opening turn) — where the
        # server allows it to be required; otherwise the turn's single tool is the only ask
        must_call = sampling.pop("tool_choice", None) == "required" \
            and (model, api_base) not in self._auto_only
        unknown = set(sampling) - _SETTINGS
        if unknown:
            raise ValueError(f"sampling parameters PydanticAI does not take: {sorted(unknown)}")
        settings = dict(sampling)
        if self.call_timeout_s and "timeout" not in settings:
            settings["timeout"] = self.call_timeout_s
        def request(required: bool):
            return model_request_sync(
                self._resolve(model, api_base, api_key),
                to_pydantic_messages(messages, ctx),
                model_settings=settings or None,
                model_request_parameters=ModelRequestParameters(
                    function_tools=tool_definitions(tools), allow_text_output=not required),
            )

        try:
            try:
                response = request(must_call)
            except Exception as exc:
                if not must_call or _is_timeout(exc):
                    raise
                # the server would not require a call: ask again as it allows, and remember
                self._auto_only.add((model, api_base))
                response = request(False)
        except Exception as exc:
            if _is_timeout(exc):
                raise TimeoutError(f"no reply from the model within "
                                   f"{settings.get('timeout')} s") from exc
            raise
        return from_pydantic_response(response)


def _is_timeout(exc: BaseException) -> bool:
    """A request that ran out of time, however the client layers report it."""
    import httpx

    seen = exc
    while seen is not None:
        if isinstance(seen, (TimeoutError, httpx.TimeoutException)) or \
                type(seen).__name__ == "APITimeoutError":
            return True
        seen = seen.__cause__ or seen.__context__
    return False

