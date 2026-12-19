"""What `myrmidon run` is built from: where its transcript goes, the loop on the model
adapter, the endpoint and model used last."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from myrmidon.core.studies import SESSIONS_DIRNAME as SESSIONS_DIR
from myrmidon.server.agent.loop import AgentLoop
from myrmidon.server.endpoints import DIRECT_PROVIDER


@dataclass(frozen=True)
class RoleModel:
    model: str
    endpoint: object = None

    def override(self, model=None, endpoint=None) -> RoleModel:
        return RoleModel(model or self.model, self.endpoint if endpoint is None else endpoint)


def sessions_root(studies_root: Path) -> Path:
    root = Path(studies_root).expanduser()
    return (root if root.is_absolute() else Path.cwd() / root) / SESSIONS_DIR


def run_transcripts(ctx) -> Path:
    """Where `myrmidon run` writes its transcript: in the study it starts in, beside the
    job store (``.myrmidon/transcripts/``), so the record stays with what it did; with no
    study open yet, under the studies root (``.sessions/runs/``). Never the working
    directory."""
    from myrmidon.core.workspace import STATE_DIRNAME

    if ctx.workspace is not None:
        return ctx.workspace.root / STATE_DIRNAME / "transcripts"
    return sessions_root(ctx.config.studies_root) / "runs"


def image_capable(endpoint=None) -> bool:
    """Whether the models of a session on ``endpoint`` (a name from endpoints.toml, or an
    ``Endpoint``) read images: what the endpoint's entry states (``vision``); with none,
    the provider's own server, whose models do. A session whose model does not is shown
    no image (``AgentLoop.images``), and what it reviews it has not seen."""
    if endpoint == DIRECT_PROVIDER:
        return True
    if isinstance(endpoint, str):
        from myrmidon.server.endpoints import get_endpoint

        endpoint = get_endpoint(endpoint)
    return endpoint.vision if endpoint else True


def build_loop(ctx, model: str, endpoint=None, registry=None, completion_fn=None,
               call_timeout_s: float | None = None, **loop_kwargs) -> AgentLoop:
    """The unattended loop on the PydanticAI adapter, reaching ``endpoint`` (a name from
    endpoints.toml, or an ``Endpoint``) when one is given; ``loop_kwargs`` are the
    caller's hooks and limits (``on_event``, ``max_turns``, ``token_budget``, ...). The
    loop shows its model images where ``image_capable`` says the endpoint's read them."""
    from myrmidon.core.tool import REGISTRY

    profile = loop_kwargs.get("tool_profile", ctx.config.tool_profile)
    if profile in ("critic", "operator"):
        loop_kwargs.setdefault("opening", None)
    if endpoint == DIRECT_PROVIDER:
        endpoint = None
    connection = name = None
    if endpoint:
        if isinstance(endpoint, str):
            from myrmidon.server.endpoints import get_endpoint

            endpoint = get_endpoint(endpoint)
        connection, name = endpoint.call_kwargs(), endpoint.name
    loop_kwargs.setdefault("images", image_capable(endpoint))
    if completion_fn is None:
        from myrmidon.server.agent.pydantic_adapter import CALL_TIMEOUT_S, PydanticCompletion

        completion_fn = PydanticCompletion(call_timeout_s=call_timeout_s or CALL_TIMEOUT_S)
    if "opening" not in loop_kwargs and (registry or REGISTRY) is REGISTRY:
        # the harness's runs start by choosing a skill; a baseline has none to choose
        from myrmidon.knowledge.docs import skill_opening

        loop_kwargs["opening"] = skill_opening()
    return AgentLoop(model=model, ctx=ctx, registry=registry or REGISTRY,
                     completion_fn=completion_fn, connection=connection, endpoint=name,
                     **loop_kwargs)


def default_endpoint() -> str | None:
    """The only endpoint defined, when there is exactly one."""
    from myrmidon.server.endpoints import load_endpoints

    endpoints = load_endpoints()
    return next(iter(endpoints)) if len(endpoints) == 1 else None


# --- the model used last: so `run` and `tick --model` need no flags ---------------------

PREFS_NAME = "agent.json"


class AgentPrefs(BaseModel):
    """The endpoint and model `run` used last. A preference, not a setting: a `--model`
    given on the command line always wins. Beside the machine config; it holds no secret."""

    endpoint: str | None = None
    model: str | None = None


def prefs_path() -> Path:
    from myrmidon.server.bootstrap import config_path

    return config_path().parent / PREFS_NAME


def load_prefs() -> AgentPrefs:
    path = prefs_path()
    try:
        return AgentPrefs.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return AgentPrefs()


def save_prefs(endpoint: str | None, model: str) -> None:
    path = prefs_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(AgentPrefs(endpoint=endpoint, model=model).model_dump_json(indent=1))
        os.replace(tmp, path)
    except OSError:
        pass  # a preference that cannot be saved is given again next time
