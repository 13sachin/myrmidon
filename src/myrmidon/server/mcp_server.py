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
import functools
import inspect
import json
import operator
import os
import socket
import threading
import types
import typing
import uuid
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent
from pydantic import Field

from myrmidon.config import MyrmidonConfig
from myrmidon.core.observation import DeliveryBudget, delivered_text
from myrmidon.core.provenance import new_event_id, session_end, session_start
from myrmidon.core.tool import REGISTRY, ToolContext, ToolSpec
from myrmidon.engines.discovery import discover
from myrmidon.execution.local import LocalBackend
from myrmidon.knowledge.inputsets import InputSetStore
from myrmidon.knowledge.methods import ProtocolStore
from myrmidon.tools.profiles import exposed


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
    from myrmidon.execution.envscript import apply_env_script, ensure_own_bin_on_path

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


def _items_widened(annotation):
    """A type whose list items and mapping values that are typed objects also admit the
    string holding one, as ``lenient`` reads it."""
    from pydantic import BaseModel

    def held(item):
        return (item | str if isinstance(item, type) and issubclass(item, BaseModel)
                else _items_widened(item))

    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        return functools.reduce(operator.or_, map(_items_widened, args))
    if origin is list and args:
        return list[held(args[0])]
    if origin is dict and len(args) == 2:
        return dict[args[0], held(args[1])]
    return annotation


def _lenient_type(annotation, metadata=()):
    """A field's type, its constraints on it, widened by the string spellings ``lenient``
    reads: the constraints stay on the type they were written for."""
    from myrmidon.core.tool import takes_list, takes_none, takes_object

    widened = _items_widened(annotation)
    own = Annotated[(widened, *metadata)] if metadata else widened
    if takes_list(annotation) or takes_object(annotation) or (
            takes_none(annotation) and annotation is not str
            and str not in typing.get_args(annotation)):
        return own | str
    return own


class Session:
    """The session this server serves: its id, the sandbox its client runs under and the
    client's name, recorded once in each study the session reaches (``session_start``)."""

    def __init__(self, session: str = "", sandbox: str = "none", client: str = ""):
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


def deliverable_images(obs, workspace, text_len: int, budget: DeliveryBudget | None
                       ) -> tuple[list[ImageContent], dict | None]:
    """(each PNG snapshot or figure of ``obs`` that goes inline as MCP image content, the
    record of what was sent and what was left out): server/delivery.py ``inline_images``
    chooses, by the file's size, the count and the client's budget beside the text."""
    from myrmidon.server.delivery import inline_images

    sent, record = inline_images(obs, workspace, text_len, budget)
    return [ImageContent(type="image", data=data, mime_type="image/png")
            for data in sent], record


def delivered_call(spec: ToolSpec, ctx: ToolContext, arguments: dict,
                   delivery_budget: DeliveryBudget | None, session: Session
                   ) -> list[TextContent | ImageContent]:
    """One call through the registry, as the model receives it: the observation's text
    within the delivery budget, and the images it delivers."""
    session.mark(ctx)  # the study the call is made in, or one it opens or makes
    obs = REGISTRY.call(spec.name, ctx, arguments)
    session.mark(ctx)
    from myrmidon.server.delivery import prepare_delivery

    # the text is the server's own: handed on as a mapping, the conversion indents it
    payload = prepare_delivery(obs, ctx.workspace, delivery_budget)
    text = delivered_text(payload)

    def size(of: str) -> int:
        return (len(of.encode("utf-8")) if delivery_budget is not None
                and delivery_budget.unit == "bytes" else len(of))

    images, record = deliverable_images(obs, ctx.workspace, size(text), delivery_budget)
    if record is not None:
        # what was sent as an image and what was left out, said in the text itself
        said = delivered_text({**payload, "images": record})
        if delivery_budget is None or (size(said) + sum(len(i.data) for i in images)
                                       <= delivery_budget.limit):
            text = said
    return [TextContent(type="text", text=text), *images]


class _RegistryServer(MCPServer):
    """An MCP server whose own tools' arguments reach the registry as the client sent
    them: the registry reads the spellings it accepts and refuses the rest as
    ``INVALID_PARAMS`` with the field and its accepted forms, and an argument the tool does
    not take is refused rather than dropped. The published schemas stay the handlers'."""

    def __init__(self, name: str, ctx: ToolContext, delivery_budget: DeliveryBudget | None,
                 session: Session):
        super().__init__(name)
        self._myrmidon = (ctx, delivery_budget, session, {})

    def register(self, spec: ToolSpec) -> None:
        ctx, budget, session, specs = self._myrmidon
        specs[spec.name] = spec
        self.add_tool(_make_handler(spec, ctx, budget, session), name=spec.name,
                      description=spec.description, structured_output=False)

    async def call_tool(self, name: str, arguments: dict[str, Any], context=None):
        ctx, budget, session, specs = self._myrmidon
        if name not in specs:
            return await super().call_tool(name, arguments, context)
        import anyio
        from mcp.types import CallToolResult

        blocks = await anyio.to_thread.run_sync(
            delivered_call, specs[name], ctx, dict(arguments or {}), budget, session)
        return CallToolResult(content=blocks, is_error=False)


def _make_handler(spec: ToolSpec, ctx: ToolContext, delivery_budget: DeliveryBudget | None,
                  session: Session):
    """A handler whose signature is the params model's fields, one keyword argument
    each, carrying the field's type, default and description; the SDK reads the
    signature to build the tool's input schema."""
    model = spec.params_model
    defaults = {name: field.get_default(call_default_factory=True)
                for name, field in model.model_fields.items() if not field.is_required()}

    def handler(**kwargs) -> str | list[TextContent | ImageContent]:
        # the SDK passes every field, its default included: what the call left at its
        # default is passed as left out, so a tool can tell what the call stated
        stated = {k: v for k, v in kwargs.items() if k not in defaults or v != defaults[k]}
        blocks = delivered_call(spec, ctx, stated, delivery_budget, session)
        return blocks if len(blocks) > 1 else blocks[0].text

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
    handler.__signature__ = inspect.Signature(parameters, return_annotation=str)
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
    if workspace is not None:
        from myrmidon.core.workspace import Workspace

        ctx.workspace = Workspace.open(Path(workspace))
    mcp = _RegistryServer("myrmidon", ctx, delivery_budget, session)
    for spec in exposed_tools(ctx):
        mcp.register(spec)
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
    listener.listen(8)
    return listener


def _end_with(parent: int, poll: float = 0.5) -> None:
    """End the session's connection once ``parent`` has exited, though a process that
    inherited the connection still holds it open."""
    import time

    while os.getppid() == parent:
        time.sleep(poll)
    with contextlib.suppress(OSError):
        socket.socket(fileno=os.dup(0)).shutdown(socket.SHUT_RDWR)


def listen_loopback(port_file: Path) -> socket.socket:
    """The session's server on a loopback TCP port, written to ``port_file`` once bound (a
    confined client makes no Unix-domain socket, and its client does not hand a connection
    made for it to the bridge it starts); a connection is served only once it has said the
    session's token."""
    listener = socket.create_server(("127.0.0.1", 0))
    tmp = port_file.with_suffix(".tmp")
    tmp.write_text(str(listener.getsockname()[1]))
    os.replace(tmp, port_file)
    return listener


def _said_token(conn: socket.socket, token: str, limit: int = 256) -> bool:
    """Whether a connection's first line, read a byte at a time so nothing after it is
    taken, is the session's token."""
    import hmac

    conn.settimeout(1)  # the bridge says it at once; a silent stranger holds no one up long
    line = b""
    try:
        while not line.endswith(b"\n") and len(line) < limit:
            byte = conn.recv(1)
            if not byte:
                return False
            line += byte
    except OSError:
        return False
    return hmac.compare_digest(line.strip(), token.encode())


def serve_socket(mcp: MCPServer, listener: socket.socket, parent: int, token: str = "",
                 remove: Path | None = None, poll: float = 0.5) -> None:
    """Serve the session's one client connection on ``listener`` (one that says ``token``
    first, when there is one): the same session the stdio transport serves, the connection
    being this process's stdin and stdout. One session, one server: it returns when that
    connection ends, or, before one comes, when ``parent``, the process that started the
    server, has exited. ``remove`` (its socket or port file) goes with it."""
    listener.settimeout(poll)
    try:
        while os.getppid() == parent:
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            if token and not _said_token(conn, token):
                conn.close()
                continue
            with conn:
                conn.setblocking(True)
                os.dup2(conn.fileno(), 0)
                os.dup2(conn.fileno(), 1)
            threading.Thread(target=_end_with, args=(parent,), daemon=True).start()
            mcp.run()
            return
    finally:
        listener.close()
        if remove is not None:
            with contextlib.suppress(OSError):
                os.unlink(remove)


#: a request on the person's channel that does not carry the session's secret
APPROVAL_NOT_PERSON = "APPROVAL_NOT_PERSON"
#: an approval whose challenge was never issued, or was used already
APPROVAL_CHALLENGE_UNKNOWN = "APPROVAL_CHALLENGE_UNKNOWN"
#: an approval for a digest other than the one its challenge was issued with
APPROVAL_DIGEST_NOT_SHOWN = "APPROVAL_DIGEST_NOT_SHOWN"
#: the commands a view on the person's channel runs, as their first words
VIEWS = (("statusline",), ("status",), ("plan", "show"), ("inbox",), ("answer",),
         ("study", "open"))
#: how the person's yes reached the harness, as the approval records it
VIA = ("--via", "pi-extension")


class PersonChannel:
    """The person's acts in a session, on a channel of their own (``serve_person``), each
    carrying the session's secret, which the launcher handed the client's extension on a
    pipe it read once: a view of the study, an answer, and the approval. The approval is
    bound to the study and digest the person was shown and to a challenge issued with that
    view and used once. A request without the secret is refused (APPROVAL_NOT_PERSON): the model's
    shell reaches the socket and holds no secret. ``run`` runs a harness command outside the
    sandbox and returns (exit code, stdout, stderr)."""

    def __init__(self, secret: str, run):
        self.secret = secret
        self.run = run
        self.issued: dict[str, tuple[str, str]] = {}  # challenge -> (study, digest) shown
        self.lock = threading.Lock()

    @staticmethod
    def _refused(code: str, message: str) -> dict:
        return {"ok": False, "code": code, "message": message}

    def handle(self, request: dict) -> dict:
        import hmac

        if not (self.secret and hmac.compare_digest(str(request.get("secret", "")),
                                                    self.secret)):
            return self._refused(APPROVAL_NOT_PERSON, "this channel takes the person's acts, "
                                 "and the request does not carry the session's secret")
        act = request.get("act")
        if act == "view":
            argv = [str(a) for a in request.get("argv", [])]
            if not any(tuple(argv[:len(v)]) == v for v in VIEWS):
                return self._refused("VIEW_UNKNOWN", f"not a view: {' '.join(argv)}")
            return self._ran(argv)
        if act == "approval":
            found = self._ran(["approve", "--show", "--json", *VIA])
            try:
                digest = json.loads(found["stdout"])["digest"]
            except (ValueError, KeyError, TypeError):
                return found
            challenge = uuid.uuid4().hex
            with self.lock:
                self.issued[challenge] = (str(json.loads(found["stdout"]).get("study", "")),
                                          digest)
            return {**found, "challenge": challenge}
        if act == "approve":
            with self.lock:
                shown = self.issued.pop(str(request.get("challenge", "")), None)
            if shown is None:
                return self._refused(APPROVAL_CHALLENGE_UNKNOWN, "this approval's challenge "
                                     "was not issued with a view, or was used already")
            study, digest = shown
            if request.get("digest") != digest:
                return self._refused(APPROVAL_DIGEST_NOT_SHOWN, "the approval names a digest "
                                     "other than the one the person was shown")
            return self._ran(["approve", *(["--study", study] if study else []), "--digest",
                              digest, "--yes", *VIA, "--json"])
        return self._refused("ACT_UNKNOWN", f"not an act of the person: {act!r}")

    def _ran(self, argv: list[str]) -> dict:
        code, out, err = self.run(argv)
        return {"ok": code == 0, "status": code, "stdout": out, "stderr": err}


def run_harness(project: Path):
    """A runner for the person's channel: this install's CLI, in the project, outside the
    sandbox."""
    import subprocess

    from myrmidon.server.install import server_command

    command, args = server_command()
    program = [command, *args[:args.index("serve")]] if "serve" in args else [command]

    def run(argv: list[str]) -> tuple[int, str, str]:
        out = subprocess.run([*program, *argv], cwd=project, capture_output=True, text=True,
                             timeout=600, stdin=subprocess.DEVNULL)
        return out.returncode, out.stdout, out.stderr

    return run


def serve_person(channel: PersonChannel, port_file: Path) -> threading.Thread:
    """Answer the person's channel on a loopback TCP port (a confined client makes no
    Unix-domain socket; the session's secret, not the port, makes a request the person's),
    the port written to ``port_file``; one JSON request and answer per connection, on a
    thread of its own for as long as the server lives."""
    listener = socket.create_server(("127.0.0.1", 0))
    tmp = port_file.with_suffix(".tmp")
    tmp.write_text(str(listener.getsockname()[1]))
    os.replace(tmp, port_file)

    def answer(conn: socket.socket) -> None:
        conn.settimeout(30)  # anyone on the host reaches the port; a silent one is let go
        with conn, conn.makefile("rwb") as stream:
            try:
                request = json.loads(stream.readline() or b"{}")
            except (ValueError, OSError):
                return
            reply = channel.handle(request if isinstance(request, dict) else {})
            stream.write(json.dumps(reply).encode() + b"\n")
            stream.flush()

    def loop() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=answer, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread
