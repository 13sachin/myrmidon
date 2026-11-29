"""The model relay: the one network address a confined client reaches.

    client ──► http://127.0.0.1:<port>/<endpoint>/<path>, Authorization: Bearer <session token>
      ──► relay (outside the sandbox)
            ├─ no session token ──────────────────────► 401 RELAY_TOKEN_REQUIRED
            ├─ an endpoint endpoints.toml does not name ► 403 RELAY_HOST_NOT_CONFIGURED
            ├─ the request's tokens would pass the session's ceiling
            │                                 ──────► 429 TOKEN_CEILING_REACHED
            └─ reserve its input and its capped output ──► the key added ──► the endpoint
                 ├─ no answer within the upstream timeout ► 504 UPSTREAM_TIMEOUT
                 ├─ the connection to it fails ───────────► 502 UPSTREAM_ERROR
                 └─ streamed back ──► the reservation settled to the usage the endpoint said

The key never enters the sandbox; the session token is worth nothing off this host or after
the session. Every request is counted, the client's and any the shell sends, against the
session's ceiling (``[session] max_tokens``), which only the person raises: a ``POST
/_ceiling`` carrying the person's secret, never the session token. A ``POST
/_myrmidon/observation`` with the session token writes what the confined client captured of a
model delivery into ``<study>/observations/``, for a study under the studies root, which the
sandbox mounts read-only. A request's output is
capped to what the ceiling leaves before it is forwarded, and requests in flight hold their
reservations, so concurrent requests cannot pass the ceiling together. A request's reservation
is settled however it ends: an endpoint that stalls is cut off at the upstream timeout, and a
client that hangs up mid-answer closes the upstream stream at the next chunk.

    python -m myrmidon.server.relay     (its settings as one JSON line on stdin)

prints ``{"port": …, "endpoints": [{name, models, context_window, vision}]}`` once it listens, and
serves until the process that started it has exited.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOKEN_CEILING_REACHED = "TOKEN_CEILING_REACHED"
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
#: seconds the relay waits on an endpoint: to connect, between two chunks of its answer (a
#: client gives up on a silent stream at 300 s), to send the request, and for a pooled connection
UPSTREAM_TIMEOUT_S = {"connect": 30.0, "read": 330.0, "write": 60.0, "pool": 30.0}
#: the hop-by-hop and length headers a forwarded request or response does not carry over
_HOP = {"host", "authorization", "content-length", "connection", "keep-alive",
        "transfer-encoding", "proxy-authorization", "accept-encoding"}


@dataclass
class Ceiling:
    """The session's tokens: used, held by requests in flight, and the limit."""

    limit: int
    used: int = 0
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

    def settle(self, held: int, used: int) -> None:
        with self.lock:
            self.held -= held
            self.used += used

    def raise_to(self, limit: int) -> None:
        with self.lock:
            self.limit = max(self.limit, limit)


@dataclass
class Relay:
    """What the relay forwards to and holds: each endpoint's base URL and key by name, the
    session token, the person's secret, the ceiling, and where it writes the count."""

    bases: dict[str, str]
    keys: dict[str, str]
    token: str
    person: str
    ceiling: Ceiling
    usage: Path | None = None
    transport: object = None  # an httpx transport, for a test's fake endpoint
    upstream_timeout: dict[str, float] = field(default_factory=lambda: dict(UPSTREAM_TIMEOUT_S))
    studies_root: Path | None = None  # where a confined client's observations may be written

    def record(self) -> None:
        if self.usage is None:
            return
        tmp = self.usage.with_suffix(".tmp")
        tmp.write_text(json.dumps({"tokens": self.ceiling.used, "limit": self.ceiling.limit}))
        os.replace(tmp, self.usage)

    def serve(self, port: int = 0) -> ThreadingHTTPServer:
        """Listen on the loopback address only; the caller runs ``serve_forever``."""
        relay = self

        class Handler(_Handler):
            pass

        Handler.relay = relay
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        server.daemon_threads = True
        return server


def _usage(data: dict) -> int | None:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if isinstance(total, int):
        return total
    parts = [usage.get(k) for k in ("prompt_tokens", "completion_tokens", "input_tokens",
                                    "output_tokens")]
    found = [p for p in parts if isinstance(p, int)]
    return sum(found) if found else None


def _said(line: bytes, used: int | None) -> int | None:
    """The usage one line of an answer states (a server-sent event's data, or the whole JSON
    body), else what was found before it."""
    line = line.strip().removeprefix(b"data:").strip()
    if not (line.startswith(b"{") and b'"usage"' in line):
        return used
    try:
        found = _usage(json.loads(line))
    except ValueError:
        return used
    return used if found is None else found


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
        self.relay.ceiling.raise_to(int(json.loads(body or b"{}").get("max_tokens", 0)))
        self.relay.record()
        self._answer(200, {"max_tokens": self.relay.ceiling.limit})

    def _authorized(self) -> bool:
        given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if hmac.compare_digest(given, self.relay.token):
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
                         f"endpoint of endpoints.toml ({', '.join(sorted(relay.bases))})")
            return
        held, body, prompt = self._reserve(body)
        if held is None:
            return
        status, used = 0, None
        try:
            status, used = self._send(f"{relay.bases[name]}/{rest}", name, body)
        finally:
            # an answer that states no usage costs what was held, but a refusal or a failure
            # upstream generated nothing: its input alone
            spent = used if used is not None else held if 200 <= status < 300 else prompt
            relay.ceiling.settle(held, spent)
            relay.record()

    def _reserve(self, body: bytes) -> tuple[int | None, bytes, int]:
        """The request's input and its output cap held against the ceiling, the cap written
        into the request, and the input's estimate; (None, …) once refused."""
        ceiling = self.relay.ceiling
        if not body:
            return 0, body, 0
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return 0, body, 0
        prompt = len(body) // BYTES_PER_TOKEN + 1
        key = "max_completion_tokens" if "max_completion_tokens" in data else "max_tokens"
        asked = int(data.get(key) or DEFAULT_OUTPUT)
        held = ceiling.reserve(prompt + asked, prompt + 1)
        if not held:
            self._refuse(429, TOKEN_CEILING_REACHED, f"the session's token ceiling "
                         f"({ceiling.limit}) is reached: {ceiling.used} used, {ceiling.held} "
                         "held by requests in flight. The person raises it with /tokens N")
            return None, body, prompt
        data[key] = held - prompt
        if data.get("stream"):
            data.setdefault("stream_options", {})["include_usage"] = True
        return held, json.dumps(data).encode(), prompt

    def _send(self, url: str, name: str, body: bytes) -> tuple[int, int | None]:
        """Forward with the endpoint's key, stream the answer back; its status and the tokens
        it says it used (None when it says nothing). An endpoint that times out or fails
        before answering is refused as 504/502; one cut off mid-answer, or a client that hangs
        up, ends the connection with the upstream stream closed."""
        import httpx

        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
        headers["Authorization"] = f"Bearer {self.relay.keys.get(name, '')}"
        status, used = 0, None
        try:
            with httpx.Client(transport=self.relay.transport,
                              timeout=httpx.Timeout(**self.relay.upstream_timeout)) as client, \
                    client.stream(self.command, url, headers=headers, content=body) as answer:
                self.send_response(answer.status_code)
                for key, value in answer.headers.items():
                    if key.lower() not in _HOP and key.lower() != "content-encoding":
                        self.send_header(key, value)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                status, pending = answer.status_code, b""
                for chunk in answer.iter_bytes():
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    *lines, pending = (pending + chunk).split(b"\n")
                    for line in lines:
                        used = _said(line, used)
                self.wfile.write(b"0\r\n\r\n")
                return status, _said(pending, used)
        except httpx.TransportError as exc:
            if status:  # the answer has begun: the client sees it cut off
                self.close_connection = True
                return status, used
            timeout = isinstance(exc, httpx.TimeoutException)
            code = 504 if timeout else 502
            self._refuse(code, UPSTREAM_TIMEOUT if timeout else UPSTREAM_ERROR,
                         f"endpoint {name!r} {'did not answer in time' if timeout else 'failed'}: "
                         f"{type(exc).__name__}")
            return code, None
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return status, used


def _until_orphaned(parent: int, server: ThreadingHTTPServer) -> None:
    import time

    while os.getppid() == parent:
        time.sleep(0.5)
    server.shutdown()


def main() -> int:
    """Read the settings, load the endpoints and their keys, listen, say where, serve."""
    from myrmidon.server.endpoints import cached_models, load_endpoints, load_secrets

    settings = json.loads(sys.stdin.readline())
    parent = int(settings.get("parent") or os.getppid())
    endpoints = load_endpoints()
    secrets = load_secrets()
    given = settings.get("keys") or {}
    keys = {n: given.get(ep.key_env) or secrets.get(ep.key_env) or os.environ.get(ep.key_env, "")
            for n, ep in endpoints.items()}
    relay = Relay(bases={n: ep.api_base for n, ep in endpoints.items()}, keys=keys,
                  token=settings["token"], person=settings.get("person", ""),
                  ceiling=Ceiling(int(settings["max_tokens"])),
                  usage=Path(settings["usage"]) if settings.get("usage") else None,
                  studies_root=(Path(settings["studies_root"]) if settings.get("studies_root")
                                else None))
    server = relay.serve()
    os.environ.update({ep.key_env: keys[n] for n, ep in endpoints.items() if keys[n]})
    listed = [{"name": n, "context_window": ep.context_window, "vision": ep.vision,
               "models": cached_models(ep)} for n, ep in sorted(endpoints.items())]
    sys.stdout.write(json.dumps({"port": server.server_address[1], "endpoints": listed}) + "\n")
    sys.stdout.flush()
    threading.Thread(target=_until_orphaned, args=(parent, server), daemon=True).start()
    relay.record()
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
