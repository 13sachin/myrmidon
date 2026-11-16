"""MCP server: exposes the tool registry to any MCP client (Claude Code, ...).

One registration path: each field of a ToolSpec's pydantic params model is one MCP
argument, so the model fills a flat argument list rather than one nested object (an
open model serving tool calls through an OpenAI-compatible endpoint tends to hand a
nested object over as a JSON string, which the client then refuses); the handler funnels
through ToolRegistry.call, so validation, gates and provenance apply identically to MCP
callers and the native agent loop.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import socket
import typing
from pathlib import Path
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from myrmidon.config import MyrmidonConfig
from myrmidon.core.observation import DeliveryBudget
from myrmidon.core.provenance import new_event_id, session_end, session_start
from myrmidon.core.tool import REGISTRY, ToolContext, ToolSpec
from myrmidon.engines.discovery import discover
from myrmidon.execution.local import LocalBackend
from myrmidon.knowledge.inputsets import InputSetStore
from myrmidon.knowledge.protocols import ProtocolStore
from myrmidon.knowledge.tool_profiles import exposed


def build_backend(config: MyrmidonConfig):
    if config.backend == "slurm":
        from myrmidon.execution.slurm import SlurmBackend

        return SlurmBackend(
            config.slurm,
            env_script=str(config.env_script) if config.env_script else None,
        )
    return LocalBackend(mpirun=config.mpirun_bin)


def build_context(config: MyrmidonConfig | None = None) -> ToolContext:
    config = config or MyrmidonConfig.load()
    import myrmidon.tools as basic
    from myrmidon.core.envscript import apply_env_script, ensure_own_bin_on_path

    basic.register_all()
    # the engines may come from module loads: source the machine's env script before
    # discovery so the client need not have; console scripts of this
    # environment (mimicpy) resolve even when launched by absolute path
    env_status = apply_env_script(config.env_script)
    ensure_own_bin_on_path()
    return ToolContext(
        config=config,
        workspace=None,
        backend=build_backend(config),
        engines=discover(config),
        inputsets=InputSetStore.with_layers(config.knowledge_layers),
        protocols=ProtocolStore.with_layers(config.knowledge_layers),
        env_script=env_status.as_dict(),
    )


def _lenient_type(annotation, metadata=()):
    """A field's type, its constraints on it, widened by the string spellings ``lenient``
    reads: the constraints stay on the type they were written for."""
    from myrmidon.core.tool import takes_list, takes_none

    own = Annotated[(annotation, *metadata)] if metadata else annotation
    if takes_list(annotation) or (takes_none(annotation) and annotation is not str
                                  and str not in typing.get_args(annotation)):
        return own | str
    return own


class Session:
    """The session this server serves: its id, the sandbox its client runs under and the
    client's name, recorded once in each study the session reaches (``session_start``)."""

    def __init__(self, session: str = "", sandbox: str = "none", client: str = ""):
        import uuid

        self.event = session_start(session or uuid.uuid4().hex[:12], sandbox, client)
        self.reached: set[Path] = set()

    def mark(self, ctx: ToolContext) -> None:
        ws = ctx.workspace
        if ws is not None and ws.root not in self.reached:
            self.reached.add(ws.root)
            ws.ledger.append(self.event.model_copy(update={"event_id": new_event_id()}))

    def close(self, usage: Path | None) -> None:
        """Record the session's end, with the tokens the relay counted (its ``usage`` file),
        in each study it reached."""
        from myrmidon.core.workspace import Workspace

        try:
            tokens = json.loads(usage.read_text())["tokens"] if usage else None
        except (OSError, ValueError, KeyError):
            tokens = None
        for root in self.reached:
            Workspace.open(root).ledger.append(
                session_end(self.event.params["session"], tokens))


def _make_handler(spec: ToolSpec, ctx: ToolContext, delivery_budget: DeliveryBudget | None = None,
                  session: Session | None = None):
    """A handler whose signature is the params model's fields, one keyword argument
    each, carrying the field's type, default and description; the SDK reads the
    signature to build the tool's input schema."""
    model = spec.params_model
    defaults = {name: field.get_default(call_default_factory=True)
                for name, field in model.model_fields.items() if not field.is_required()}
    session = session or Session()

    def handler(**kwargs) -> dict:
        # the SDK passes every field, its default included: what the call left at its
        # default is passed as left out, so a tool can tell what the call stated
        stated = {k: v for k, v in kwargs.items() if k not in defaults or v != defaults[k]}
        session.mark(ctx)  # the study the call is made in, or one it opens or makes
        obs = REGISTRY.call(spec.name, ctx, stated)
        session.mark(ctx)
        from myrmidon.server.delivery import prepare_delivery

        return prepare_delivery(obs, ctx.workspace, delivery_budget)

    parameters = []
    for name, field in model.model_fields.items():
        default = (inspect.Parameter.empty if field.is_required()
                   else field.get_default(call_default_factory=True))
        # the field's constraints travel in its metadata; its default is the parameter's.
        # The schema also admits the string spellings the registry reads as meant
        # (core/tool.py `lenient`), so a client's own check does not refuse them first
        annotation = Annotated[(_lenient_type(field.annotation, field.metadata),
                                Field(description=field.description))]
        parameters.append(inspect.Parameter(
            name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotation))
    handler.__signature__ = inspect.Signature(parameters, return_annotation=dict)
    handler.__name__ = spec.name
    handler.__doc__ = spec.description
    return handler


def exposed_tools(ctx: ToolContext) -> list[ToolSpec]:
    """What this server shows the model: the config's `tool_profile`, narrowed to the tools
    whose engines are present on this machine. A tool outside it is not reachable by the
    model."""
    return exposed(REGISTRY, ctx.engines, ctx.config.tool_profile)


def approx_tokens(spec: ToolSpec) -> int:
    """What one tool costs the model per turn, roughly: its schema and description."""
    blob = json.dumps(spec.params_model.model_json_schema()) + spec.description
    return len(blob) // 4


def build_server(config: MyrmidonConfig | None = None, ctx: ToolContext | None = None,
                 workspace: Path | None = None,
                 delivery_budget: DeliveryBudget | None = None,
                 session: Session | None = None) -> MCPServer:
    ctx = ctx or build_context(config)
    session = session or Session()
    ctx.model_driven = True  # the server's calls are the client's model's
    if workspace is not None:
        from myrmidon.core.workspace import Workspace

        ctx.workspace = Workspace.open(Path(workspace))
    mcp = MCPServer("myrmidon")
    for spec in exposed_tools(ctx):
        mcp.add_tool(
            _make_handler(spec, ctx, delivery_budget, session), name=spec.name,
            description=spec.description
        )
    return mcp


#: the longest path a Unix socket address holds (``sun_path`` is 108 bytes, its last a NUL)
SOCKET_PATH_MAX = 107


def listen(path: Path) -> socket.socket:
    """The session's socket, bound at ``path`` and readable by this user alone. Bound before
    the server is built, so whoever started the server waits only for the bind."""
    if len(os.fsencode(path)) > SOCKET_PATH_MAX:
        raise ValueError(f"socket path {path} is longer than a Unix socket address holds "
                         f"({SOCKET_PATH_MAX} bytes)")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    try:
        listener.bind(str(path))
    finally:
        os.umask(old)
    listener.listen(1)
    return listener


def serve_socket(mcp: MCPServer, listener: socket.socket, parent: int,
                 poll: float = 0.5) -> None:
    """Serve the session's one client connection on ``listener``: the same session the
    stdio transport serves, the connection being this process's stdin and stdout. One
    session, one server: it returns when that connection ends, or, before one comes, when
    ``parent``, the process that started the server (read before the bind it waited for),
    has exited. The socket file goes with it."""
    listener.settimeout(poll)
    path = listener.getsockname()
    try:
        while os.getppid() == parent:
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            with conn:
                conn.setblocking(True)
                os.dup2(conn.fileno(), 0)
                os.dup2(conn.fileno(), 1)
            mcp.run()
            return
    finally:
        listener.close()
        with contextlib.suppress(OSError):
            os.unlink(path)
