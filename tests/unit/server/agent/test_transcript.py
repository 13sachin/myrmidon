"""Every request to the model is in the transcript, and rebuilds exactly."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
from pydantic_ai.messages import BinaryContent, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from myrmidon.core.tool import Refused
from myrmidon.server.agent import pydantic_adapter
from myrmidon.server.agent.loop import AgentLoop, StopReason
from myrmidon.server.agent.pydantic_adapter import (
    PydanticCompletion,
    _Function,
    _Message,
    _ToolCall,
    to_pydantic_messages,
)
from myrmidon.server.agent.session import build_loop
from myrmidon.server.agent.transcript import (
    TraceError,
    Transcript,
    image_part,
    model_calls,
    trace_history,
)
from myrmidon.server.agent.workflow import _saved_history
from myrmidon.server.endpoints import Endpoint


class Recorder:
    """A model that keeps an exact copy of every request and answers from a script."""

    def __init__(self, replies, seen=None):
        self.replies = list(replies)
        self.seen = [] if seen is None else seen

    def __call__(self, model, messages, tools, **kw):
        settings = {k: v for k, v in kw.items() if k not in ("api_base", "api_key")}
        self.seen.append({"model": model, "messages": copy.deepcopy(messages),
                          "tools": copy.deepcopy(tools), "settings": settings})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


_ids = iter(range(1000))


def reply(content=None, calls=(), reasoning=None):
    msg = _Message(content=content, reasoning=reasoning, tool_calls=[
        _ToolCall(id=f"call_{next(_ids)}", function=_Function(name=n, arguments=a))
        for n, a in calls] or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if calls else "stop")],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        provider_finish_reason="tool_calls" if calls else "stop")


def _sent(seen):
    """What the model was given, through JSON as the transcript holds it."""
    return json.loads(json.dumps(seen, sort_keys=True))


def _rebuilt(path):
    calls = model_calls([json.loads(line) for line in path.read_text().splitlines()])
    return calls, _sent([{k: c[k] for k in ("model", "messages", "tools", "settings")}
                         for c in calls])


def test_a_trace_that_does_not_add_up_is_refused(ws_ctx, tmp_path):
    loop = AgentLoop("m", ws_ctx, transcript_dir=tmp_path,
                     completion_fn=Recorder([reply("Done.")]))
    loop.run("q")
    events = [e for e in loop.transcript.events() if e["kind"] != "tool_schemas"]
    with pytest.raises(TraceError, match="never wrote"):
        model_calls(events)


def test_interrupted_parallel_tool_calls_restore_each_result_once(ws_ctx, tmp_path):
    class ProcessLost(BaseException):
        """Stop after a durable event, bypassing normal interrupt cleanup."""

    completed_path = "completed.txt"
    missing_path = "missing.txt"
    completed_text = "The first call read this from the workspace."
    (ws_ctx.workspace.root / completed_path).write_text(completed_text)
    batch = reply(calls=[
        ("file_read", json.dumps({"path": path}))
        for path in (completed_path, missing_path)
    ])
    completed_id, missing_id = (tc.id for tc in batch.choices[0].message.tool_calls)

    def interrupt_second_call(event):
        if event["kind"] == "tool_call" and event["args"]["path"] == missing_path:
            raise ProcessLost

    loop = AgentLoop("m", ws_ctx, transcript_dir=tmp_path, completion_fn=Recorder([batch]),
                     on_event=interrupt_second_call)
    with pytest.raises(ProcessLost):
        loop.run("Read both files.")
    (completed,) = [m for m in loop.messages if m["role"] == "tool"]
    assert completed_text in completed["content"]

    transcript = Transcript(tmp_path, episode_id=loop.transcript.episode_id)
    restored = _saved_history(transcript)
    assert [m["role"] for m in restored[:5]] == ["system", "user", "assistant", "tool", "tool"]
    assert [tc["id"] for tc in restored[2]["tool_calls"]] == [completed_id, missing_id]
    restored_results = [m for m in restored if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in restored_results] == [completed_id, missing_id]
    assert json.loads(restored_results[0]["content"]) == json.loads(completed["content"])
    marker = json.loads(restored_results[1]["content"])
    assert marker["ok"] is False
    assert marker["interrupted"] is True

    resumed = AgentLoop("m", ws_ctx, transcript_dir=tmp_path,
                        completion_fn=Recorder([reply("I checked what was recorded.")]))
    resumed.start(transcript=transcript, messages=restored)
    assert _saved_history(transcript) == restored
    assert resumed.ask("What was recorded?").stop_reason is StopReason.COMPLETED
    assert _saved_history(transcript) == resumed.messages


def test_the_key_never_reaches_the_transcript(ws_ctx, tmp_path):
    key = "sk-test-0123456789"
    loop = AgentLoop("m", ws_ctx, transcript_dir=tmp_path,
                     connection={"api_base": "https://x.invalid/v1", "api_key": key},
                     completion_fn=Recorder([RuntimeError(f"401: bad key {key}")]))
    loop.run("q")
    text = loop.transcript.path.read_text()
    assert key not in text and "x.invalid" not in text
    (call,) = model_calls(loop.transcript.events())
    assert call["error"] == "401: bad key [api_key]"


PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
FIGURE = "workspace/figures/trace.png"


def _held(ctx, data, path=FIGURE):
    """A file of the study, and its digest."""
    target = ctx.workspace.root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class Provider:
    """A model behind the PydanticAI adapter that keeps the images each request carried."""

    def __init__(self):
        self.images = []
        self.completion = PydanticCompletion(model=FunctionModel(self._answer))

    def _answer(self, messages, info):
        self.images.append([
            (item.data, item.media_type) for message in messages for part in message.parts
            if isinstance(part, UserPromptPart) and not isinstance(part.content, str)
            for item in part.content if isinstance(item, BinaryContent)])
        return ModelResponse(parts=[TextPart(content="Read.")])


@pytest.mark.parametrize("n_images", [0, 1], ids=["text_only", "image"])
def test_a_history_resumes_with_the_images_its_messages_refer_to(ws_ctx, tmp_path, n_images):
    """The image reaches the provider as its bytes and media type; the history, each
    rebuilt request and the trace hold its reference as plain JSON, and a session resumed
    from them sends the same bytes again. A history of texts alone resumes as it is."""
    parts = [image_part(FIGURE, "image/png", _held(ws_ctx, PNG))] * n_images
    provider = Provider()
    loop = AgentLoop("m", ws_ctx, transcript_dir=tmp_path, images=True,
                     completion_fn=provider.completion)
    first = loop.run("Review the trace.", attachments=parts)
    assert first.stop_reason is StopReason.COMPLETED, first.error
    assert provider.images == [[(PNG, "image/png")] * n_images]
    assert [p for m in loop.messages if isinstance(m["content"], list)
            for p in m["content"] if p["type"] == "image"] == parts
    assert json.loads(json.dumps(loop.messages)) == loop.messages  # no provider object
    events = loop.transcript.events()
    asked = loop.messages[:2]
    assert model_calls(events)[0]["messages"] == asked
    assert trace_history(events) == asked

    resumed = AgentLoop("m", ws_ctx, transcript_dir=tmp_path, images=True,
                        completion_fn=provider.completion)
    resumed.start(transcript=Transcript(tmp_path, episode_id=loop.transcript.episode_id),
                  messages=json.loads(json.dumps(loop.messages)))
    again = resumed.ask("And its axes?")
    assert again.stop_reason is StopReason.COMPLETED, again.error
    assert provider.images[1] == [(PNG, "image/png")] * n_images
    events = resumed.transcript.events()
    assert model_calls(events)[-1]["messages"] == resumed.messages[:-1]
    assert trace_history(events)[:3] == loop.messages


@pytest.mark.parametrize("stated,cached", [
    (RequestUsage(input_tokens=50_000, cache_read_tokens=30_000, output_tokens=400), 30_000),
    (RequestUsage(input_tokens=50_000, output_tokens=400), 0),
], ids=["cached", "none_stated"])
def test_a_replys_usage_states_the_tokens_read_from_the_cache(ws_ctx, tmp_path, stated, cached):
    """The prompt tokens a provider states it read from its cache are recorded with the
    call, with its turn and in the episode's running total; a provider that states none
    records 0."""
    completion = PydanticCompletion(model=FunctionModel(
        lambda messages, info: ModelResponse(parts=[TextPart(content="Read.")], usage=stated)))
    loop = AgentLoop("m", ws_ctx, transcript_dir=tmp_path, completion_fn=completion)
    episode = loop.run("Which stages ran?")
    events = loop.transcript.events()
    (call,), (turn,), (total,) = ([e for e in events if e["kind"] == kind]
                                  for kind in ("model_call", "turn", "usage"))
    assert call["response"]["usage"] == {"prompt_tokens": 50_000, "completion_tokens": 400,
                                         "cached_tokens": cached}
    assert (turn["cached_tokens"], total["cached_tokens"], episode.cached_tokens) == (
        cached, cached, cached)


OTHER, VECTOR = "workspace/figures/other.png", "workspace/figures/trace.svg"
# (what the study holds and where; the part's path, media type and the content its digest is
# of; whether the session's model reads images; the size a request carries; the refusal)
UNSHOWN = [
    ("digest", PNG, FIGURE, FIGURE, "image/png", PNG + b"edited", True, 1024,
     "ATTACHMENT_DIGEST_MISMATCH"),
    ("oversize", PNG, FIGURE, FIGURE, "image/png", PNG, True, len(PNG) - 1,
     "ATTACHMENT_TOO_LARGE"),
    ("vector", SVG, VECTOR, VECTOR, "image/svg+xml", SVG, True, 1024,
     "ATTACHMENT_TYPE_UNSUPPORTED"),
    ("text_named_png", SVG, FIGURE, FIGURE, "image/png", SVG, True, 1024,
     "ATTACHMENT_TYPE_UNSUPPORTED"),
    ("absent", PNG, FIGURE, OTHER, "image/png", PNG, True, 1024, "FILE_NOT_FOUND"),
    ("outside_session", PNG, FIGURE, "../../../trace.png", "image/png", PNG, True, 1024,
     "ACCESS_OUTSIDE_SESSION"),
    ("text_only_session", PNG, FIGURE, FIGURE, "image/png", PNG, False, 1024,
     "VISUAL_INSPECTION_UNAVAILABLE"),
]


@pytest.mark.parametrize("held,at,path,media_type,attached,vision,limit,code",
                         [row[1:] for row in UNSHOWN], ids=[row[0] for row in UNSHOWN])
def test_an_image_that_cannot_be_shown_is_refused_before_the_model_is_asked(
        ws_ctx, tmp_path, monkeypatch, held, at, path, media_type, attached, vision, limit,
        code):
    _held(ws_ctx, held, at)
    monkeypatch.setattr(pydantic_adapter, "MAX_ATTACHMENT_BYTES", limit)
    monkeypatch.setenv("STUB_KEY", "stub")
    provider = Provider()
    loop = build_loop(ws_ctx, "m", completion_fn=provider.completion, opening=None,
                      transcript_dir=tmp_path,
                      endpoint=Endpoint(name="stub", api_base="https://stub.invalid/v1",
                                        key_env="STUB_KEY", vision=vision))
    part = image_part(path, media_type, hashlib.sha256(attached).hexdigest())
    with pytest.raises(Refused) as refused:
        loop.run("Review the trace.", attachments=[part])
    assert [f.id for f in refused.value.findings] == [code]
    assert [m["role"] for m in loop.messages] == ["system"]
    assert provider.images == []


def test_an_image_replaced_since_it_was_attached_is_not_sent_in_its_place(ws_ctx, tmp_path):
    part = image_part(FIGURE, "image/png", _held(ws_ctx, PNG))
    provider = Provider()
    loop = AgentLoop("m", ws_ctx, transcript_dir=tmp_path, images=True,
                     completion_fn=provider.completion)
    loop.run("Review the trace.", attachments=[part])
    _held(ws_ctx, PNG + b"redrawn")
    with pytest.raises(Refused) as refused:
        to_pydantic_messages(loop.messages, ws_ctx)
    assert [f.id for f in refused.value.findings] == ["ATTACHMENT_DIGEST_MISMATCH"]
    assert loop.ask("And its axes?").stop_reason is StopReason.MODEL_ERROR
    assert len(provider.images) == 1
