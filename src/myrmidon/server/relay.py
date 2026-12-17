"""The model relay: the one network address a confined client reaches.

    client ──► http://127.0.0.1:<port>/<endpoint>/<path>, Authorization / x-api-key: <token>
      ──► relay (outside the sandbox)
            ├─ no session token ──────────────────────► 401 RELAY_TOKEN_REQUIRED
            ├─ an endpoint endpoints.toml does not name ► 403 RELAY_HOST_NOT_CONFIGURED
            ├─ repeated refusals or stalled study ────► 429 *_CIRCUIT_OPEN
            ├─ total or uncached token ceiling reached ► 429 *TOKEN_CEILING_REACHED
            └─ reserve its input and its capped output ──► the key added ──► the endpoint
                 ├─ no answer within the upstream timeout ► 504 UPSTREAM_TIMEOUT
                 ├─ the connection to it fails ───────────► 502 UPSTREAM_ERROR
                 └─ streamed back ──► the reservation settled to the usage the endpoint said

The key never enters the sandbox; the session token is worth nothing off this host or after
the session. Every request is counted, the client's and any the shell sends, against the
session's ceilings (``[session] max_tokens`` and ``max_uncached_tokens``) and study progress
circuit breakers (``max_stall_turns`` and ``max_repeated_refusals``), which only the person
raises or resets: a ``POST /_ceiling`` carrying the person's secret, never the session token.
A ``POST /_myrmidon/observation`` with the session token writes what the confined client
captured of a model delivery into ``<study>/observations/``, for a study under the studies
root, which the sandbox mounts read-only.

    python -m myrmidon.server.relay     (its settings as one JSON line on stdin)

prints ``{"port": …, "endpoints": [{name, api, models, context_window, vision}]}`` once it
listens, and serves until the process that started it has exited.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import sqlite3
import sys
import tempfile
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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
#: seconds the relay waits on an endpoint: to connect, between two chunks of its answer (a
#: client gives up on a silent stream at 300 s), to send the request, and for a pooled connection
UPSTREAM_TIMEOUT_S = {"connect": 30.0, "read": 330.0, "write": 60.0, "pool": 30.0}
#: the hop-by-hop, length and client-credential headers never carried over upstream
_HOP = {"host", "authorization", "x-api-key", "content-length", "connection", "keep-alive",
        "transfer-encoding", "proxy-authorization", "accept-encoding"}
#: tools and lifecycle rows whose ok=True ledger events inspect rather than advance a study
_READ_ONLY_TOOLS = frozenset({
    "study_open", "mandate_show", "protocol_preview", "session_summary", "doctor",
    "catalog_lookup", "knowledge_search", "skill_lookup", "lookup", "file_read",
    "file_check", "stage_inspect", "session_start", "session_end",
})
_MAX_JSON_FALLBACK_BYTES = 524_288


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _upstream_url(base: str, rest: str) -> str:
    """Join ``base`` and ``rest`` without doubling ``/v1`` when both carry it."""
    base = base.rstrip("/")
    if base.endswith("/v1") and (rest == "v1" or rest.startswith(("v1/", "v1?"))):
        return f"{base[:-3]}/{rest}"
    return f"{base}/{rest}" if rest else base


def _is_advancing(ev: dict) -> bool:
    """Whether a ledger event advances the study's state."""
    tool = ev.get("tool")
    kind = ev.get("kind", "call")
    if tool == "job_status":
        if kind != "call":
            return False
        if ev.get("ok") is True:
            return True
        refs = ev.get("knowledge_refs") or ()
        return any(isinstance(r, str) and r.startswith("collects:") for r in refs)
    if ev.get("ok") is not True or kind != "call":
        return False
    return isinstance(tool, str) and bool(tool) and tool not in _READ_ONLY_TOOLS


def _error_code(ev: dict) -> str:
    err = ev.get("error")
    if isinstance(err, dict) and err.get("code"):
        return str(err["code"])
    findings = ev.get("findings")
    if isinstance(findings, list) and findings and isinstance(findings[0], dict):
        return str(findings[0].get("id") or "")
    return ""


def _has_active_job(study: Path) -> bool:
    """Whether ``.myrmidon/jobs.sqlite`` holds an active (queued/pending/running) job."""
    db = study / ".myrmidon" / "jobs.sqlite"
    if not db.is_file():
        return False
    try:
        uri = f"{db.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=1.0) as conn:
            row = conn.execute(
                "SELECT 1 FROM jobs WHERE UPPER(state) IN ('QUEUED', 'PENDING', 'RUNNING') "
                "LIMIT 1"
            ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


@dataclass
class Ceiling:
    """The session's tokens: total and uncached used, held by requests in flight, and limits."""

    limit: int
    uncached_limit: int | None = None
    used: int = 0
    uncached_used: int = 0
    cached_used: int = 0
    held: int = 0
    uncached_held: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def reserve(self, prompt: int, asked: int) -> tuple[int, int, str | None]:
        """Hold ``prompt`` plus capped output against total and uncached ceilings."""
        with self.lock:
            left = self.limit - self.used - self.held
            if left < prompt + 1:
                return 0, 0, TOKEN_CEILING_REACHED
            max_out = min(asked, left - prompt)
            if self.uncached_limit is not None:
                uncached_left = self.uncached_limit - self.uncached_used - self.uncached_held
                if uncached_left < 1:
                    return 0, 0, UNCACHED_TOKEN_CEILING_REACHED
                max_out = min(max_out, uncached_left)
            held_total = prompt + max_out
            held_uncached = max_out if self.uncached_limit is not None else 0
            self.held += held_total
            self.uncached_held += held_uncached
            return held_total, held_uncached, None

    def settle(self, held_total: int, held_uncached: int,
               used_total: int, used_uncached: int | None = None) -> None:
        if used_uncached is None:
            used_uncached = used_total
        used_uncached = max(0, min(used_total, used_uncached))
        with self.lock:
            self.held -= held_total
            self.uncached_held -= held_uncached
            self.used += used_total
            self.uncached_used += used_uncached
            self.cached_used += used_total - used_uncached

    def raise_to(self, limit: int = 0, uncached_limit: int = 0) -> None:
        with self.lock:
            if uncached_limit > 0:
                self.uncached_limit = max(self.uncached_limit or 0, uncached_limit)
                self.limit = max(self.limit, uncached_limit)
            if limit > 0:
                if (uncached_limit <= 0 and self.uncached_limit is not None
                        and (limit <= self.limit or self.uncached_used >= self.uncached_limit)):
                    self.uncached_limit = max(self.uncached_limit, limit)
                self.limit = max(self.limit, limit)


@dataclass
class _Usage:
    """Token usage accumulated across an OpenAI or Anthropic response (SSE or JSON)."""

    anthropic: bool = False
    input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0
    oai_total: int | None = None
    oai_cached: int = 0

    def feed_dict(self, data: object) -> None:
        if not isinstance(data, dict):
            return
        msg = data.get("message")
        if data.get("type") == "message_start" and isinstance(msg, dict):
            usage = msg.get("usage")
            is_anth = True
        else:
            usage = data.get("usage")
            is_anth = data.get("type") in ("message_delta", "message")
        if not isinstance(usage, dict):
            return
        has_oai = any(_is_int(usage.get(k))
                      for k in ("total_tokens", "prompt_tokens", "completion_tokens"))
        has_anth = is_anth or (not has_oai and any(
            _is_int(usage.get(k)) for k in (
                "input_tokens", "output_tokens",
                "cache_creation_input_tokens", "cache_read_input_tokens",
            )
        ))
        if has_anth:
            self.anthropic = True
            for attr in ("input_tokens", "cache_creation_input_tokens",
                         "cache_read_input_tokens", "output_tokens"):
                val = usage.get(attr)
                if _is_int(val):
                    setattr(self, attr, int(val))
            return
        if has_oai:
            raw_total = usage.get("total_tokens")
            total = (int(raw_total) if _is_int(raw_total)
                     else sum(int(usage[k]) for k in ("prompt_tokens", "completion_tokens")
                              if _is_int(usage.get(k))))
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if not _is_int(cached):
                cached = usage.get("prompt_cache_hit_tokens")
            if not _is_int(cached):
                cached = usage.get("cached_tokens")
            self.oai_total = total
            self.oai_cached = max(0, min(total, int(cached))) if _is_int(cached) else 0

    def feed_line(self, line: bytes) -> None:
        line = line.strip().removeprefix(b"data:").strip()
        if not (line.startswith(b"{") and b'"usage"' in line):
            return
        with contextlib.suppress(ValueError):
            self.feed_dict(json.loads(line))

    def counts(self) -> tuple[int, int] | None:
        """``(total_tokens, uncached_tokens)``, or ``None`` when no usage was stated."""
        if self.anthropic:
            uncached = (self.input_tokens + self.cache_creation_input_tokens
                        + self.output_tokens)
            return uncached + self.cache_read_input_tokens, uncached
        if self.oai_total is not None:
            return self.oai_total, self.oai_total - self.oai_cached
        return None


@dataclass
class Relay:
    """What the relay forwards to and holds: each endpoint's base URL, API dialect and key by
    name, the session token, the person's secret, the ceilings and circuit breakers."""

    bases: dict[str, str]
    keys: dict[str, str]
    token: str
    person: str
    ceiling: Ceiling
    apis: dict[str, str] = field(default_factory=dict)
    usage: Path | None = None
    transport: object = None  # an httpx transport, for a test's fake endpoint
    upstream_timeout: dict[str, float] = field(default_factory=lambda: dict(UPSTREAM_TIMEOUT_S))
    studies_root: Path | None = None  # where a confined client's observations may be written
    origin: Path | None = None  # project directory this session belongs to
    max_stall_turns: int = 25
    max_repeated_refusals: int = 4
    _circuit_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _ledger_cache: dict[str, tuple[int, int, list[tuple[bool, str, bool]]]] = field(
        default_factory=dict, repr=False)
    _reset_index: dict[Path, int] = field(default_factory=dict, repr=False)
    _seen_study: Path | None = field(default=None, repr=False)
    _seen_adv: int = field(default=-1, repr=False)
    _stall_turns: int = field(default=0, repr=False)

    def record(self) -> None:
        if self.usage is None:
            return
        payload = {
            "tokens": self.ceiling.used,
            "uncached_tokens": self.ceiling.uncached_used,
            "cached_tokens": self.ceiling.cached_used,
            "limit": self.ceiling.limit,
            "uncached_limit": self.ceiling.uncached_limit,
        }
        tmp = self.usage.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, self.usage)

    def _active_study(self) -> Path | None:
        if self.studies_root is None:
            return None
        root = self.studies_root.resolve()
        pointer = root / ".active"
        try:
            text = pointer.read_text().strip()
        except OSError:
            return None
        if not text:
            return None
        written_in: Path | None = None
        if text.startswith("{"):
            try:
                data = json.loads(text)
                raw = str(data.get("workspace") or "")
                origin = data.get("origin")
                written_in = Path(origin) if origin else None
            except (ValueError, TypeError, AttributeError):
                return None
        else:
            raw = text
        if not raw:
            return None
        path = Path(raw).resolve()
        if not path.is_dir() or path == root or not path.is_relative_to(root):
            return None
        if self.origin is not None and written_in is not None:
            proj = self.origin.resolve()
            there = written_in.resolve()
            if there != proj and not there.is_relative_to(proj):
                return None
        return path

    def _read_ledger(self, study: Path) -> list[tuple[bool, str, bool]]:
        ledger = study / "myrmidon.ledger.jsonl"
        try:
            stat = ledger.stat()
        except OSError:
            return []
        key = str(ledger)
        cached = self._ledger_cache.get(key)
        if cached is not None and (cached[0], cached[1]) == (stat.st_size, stat.st_mtime_ns):
            return cached[2]
        rows: list[tuple[bool, str, bool]] = []
        try:
            with ledger.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(ev, dict):
                        ok = bool(ev.get("ok", True))
                        rows.append((ok, "" if ok else _error_code(ev), _is_advancing(ev)))
        except OSError:
            return []
        self._ledger_cache[key] = (stat.st_size, stat.st_mtime_ns, rows)
        return rows

    def check_circuits(self) -> tuple[str, str] | None:
        """Return ``(error_code, message)`` if a study circuit breaker is open, else ``None``."""
        with self._circuit_lock:
            study = self._active_study()
            if study is None:
                self._seen_study = None
                self._seen_adv = -1
                self._stall_turns = 0
                return None
            rows = self._read_ledger(study)
            last_adv = max((i for i, r in enumerate(rows) if r[2]), default=-1)
            reset_at = self._reset_index.get(study, 0)
            window_start = max(last_adv + 1, reset_at)
            counts: Counter[str] = Counter(
                code for ok, code, _ in rows[window_start:] if not ok and code
            )
            for code, count in counts.most_common():
                if count >= self.max_repeated_refusals:
                    return (
                        REPEATED_REFUSAL_CIRCUIT_OPEN,
                        f"study {study.name!r} recorded {count} refused calls with error code "
                        f"{code} since the last advancing event (limit "
                        f"{self.max_repeated_refusals}); stop retrying and report to the "
                        "researcher, who can resume with /tokens",
                    )
            if study != self._seen_study or last_adv != self._seen_adv:
                self._seen_study = study
                self._seen_adv = last_adv
                self._stall_turns = 0
            if _has_active_job(study):
                self._stall_turns = 0
                return None
            if self._stall_turns >= self.max_stall_turns:
                return (
                    STALL_CIRCUIT_OPEN,
                    f"{self._stall_turns} turns elapsed in study {study.name!r} since the "
                    f"last state-advancing ledger event with no active job (limit "
                    f"{self.max_stall_turns}); the researcher can resume with /tokens",
                )
            return None

    def note_forwarded(self) -> None:
        """Count one forwarded model request when an active study has no active job."""
        with self._circuit_lock:
            study = self._active_study()
            if study is not None and not _has_active_job(study):
                self._stall_turns += 1

    def reset_circuits(self) -> None:
        """Reset stall turns and advance the refusal baseline to the current ledger tail."""
        with self._circuit_lock:
            self._stall_turns = 0
            study = self._active_study()
            if study is not None:
                rows = self._read_ledger(study)
                self._reset_index[study] = len(rows)
                self._seen_study = study
                self._seen_adv = max((i for i, r in enumerate(rows) if r[2]), default=-1)

    def serve(self, port: int = 0) -> ThreadingHTTPServer:
        """Listen on the loopback address only; the caller runs ``serve_forever``."""
        relay = self

        class Handler(_Handler):
            pass

        Handler.relay = relay
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        server.daemon_threads = True
        return server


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
        try:
            sent = json.loads(body or b"{}")
        except ValueError:
            sent = {}
        if not isinstance(sent, dict):
            sent = {}
        max_tokens = int(sent.get("max_tokens") or 0)
        max_uncached = int(sent.get("max_uncached_tokens") or 0)
        self.relay.ceiling.raise_to(max_tokens, max_uncached)
        self.relay.reset_circuits()
        self.relay.record()
        self._answer(200, {"max_tokens": self.relay.ceiling.limit,
                           "max_uncached_tokens": self.relay.ceiling.uncached_limit})

    def _authorized(self) -> bool:
        bearer = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        api_key = self.headers.get("x-api-key", "").strip()
        for given in (bearer, api_key):
            if given and self.relay.token and hmac.compare_digest(given, self.relay.token):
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
        tripped = relay.check_circuits()
        if tripped is not None:
            self._refuse(429, tripped[0], tripped[1])
            return
        api = relay.apis.get(name, "openai-completions")
        held, held_uncached, body, prompt = self._reserve(body, api)
        if held is None:
            return
        relay.note_forwarded()
        status, counts = 0, None
        try:
            status, counts = self._send(_upstream_url(relay.bases[name], rest), name, api, body)
        finally:
            # an answer that states no usage costs what was held, but a refusal or a failure
            # upstream generated nothing: its input alone
            if counts is not None:
                spent, spent_uncached = counts
            elif 200 <= status < 300:
                spent, spent_uncached = held, held
            else:
                spent, spent_uncached = prompt, prompt
            relay.ceiling.settle(held, held_uncached, spent, spent_uncached)
            relay.record()

    def _reserve(self, body: bytes, api: str) -> tuple[int | None, int, bytes, int]:
        """The request's input and its output cap held against the ceilings, the cap written
        into the request, and the input's estimate; ``(None, …)`` once refused."""
        ceiling = self.relay.ceiling
        if not body:
            return 0, 0, body, 0
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return 0, 0, body, 0
        prompt = len(body) // BYTES_PER_TOKEN + 1
        key = ("max_tokens" if api == "anthropic-messages"
               else "max_completion_tokens" if "max_completion_tokens" in data
               else "max_tokens")
        asked = int(data.get(key) or DEFAULT_OUTPUT)
        held, held_uncached, refused_code = ceiling.reserve(prompt, asked)
        if refused_code == TOKEN_CEILING_REACHED:
            self._refuse(429, TOKEN_CEILING_REACHED, f"the session's token ceiling "
                         f"({ceiling.limit}) is reached: {ceiling.used} used, {ceiling.held} "
                         "held by requests in flight. The person raises it with /tokens N")
            return None, 0, body, prompt
        if refused_code == UNCACHED_TOKEN_CEILING_REACHED:
            self._refuse(
                429, UNCACHED_TOKEN_CEILING_REACHED,
                f"the session's uncached token ceiling ({ceiling.uncached_limit}) is reached: "
                f"{ceiling.uncached_used} uncached used, {ceiling.uncached_held} held in "
                "flight. The person raises it with /tokens uncached N (or /tokens N)",
            )
            return None, 0, body, prompt
        data[key] = held - prompt
        if data.get("stream") and api != "anthropic-messages":
            data.setdefault("stream_options", {})["include_usage"] = True
        return held, held_uncached, json.dumps(data).encode(), prompt

    def _send(self, url: str, name: str, api: str,
              body: bytes) -> tuple[int, tuple[int, int] | None]:
        """Forward with the endpoint's key, stream the answer back; its status and the
        ``(total, uncached)`` tokens it says it used (``None`` when it says nothing)."""
        import httpx

        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP}
        secret = self.relay.keys.get(name, "")
        if api == "anthropic-messages":
            headers["x-api-key"] = secret
        else:
            headers["Authorization"] = f"Bearer {secret}"
        status, acc = 0, _Usage()
        raw_parts: list[bytes] = []
        raw_len = 0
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
                is_sse = "event-stream" in answer.headers.get("content-type", "").lower()
                for chunk in answer.iter_bytes():
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    if not is_sse and raw_len <= _MAX_JSON_FALLBACK_BYTES:
                        raw_parts.append(chunk)
                        raw_len += len(chunk)
                    *lines, pending = (pending + chunk).split(b"\n")
                    for line in lines:
                        acc.feed_line(line)
                self.wfile.write(b"0\r\n\r\n")
                acc.feed_line(pending)
                if acc.counts() is None and raw_parts and raw_len <= _MAX_JSON_FALLBACK_BYTES:
                    joined = b"".join(raw_parts).strip()
                    if joined.startswith(b"{") and b'"usage"' in joined:
                        with contextlib.suppress(ValueError):
                            acc.feed_dict(json.loads(joined))
                return status, acc.counts()
        except httpx.TransportError as exc:
            if status:  # the answer has begun: the client sees it cut off
                self.close_connection = True
                return status, acc.counts()
            timeout = isinstance(exc, httpx.TimeoutException)
            code = 504 if timeout else 502
            self._refuse(code, UPSTREAM_TIMEOUT if timeout else UPSTREAM_ERROR,
                         f"endpoint {name!r} {'did not answer in time' if timeout else 'failed'}: "
                         f"{type(exc).__name__}")
            return code, None
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            return status, acc.counts()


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
    uncached_raw = settings.get("max_uncached_tokens")
    ceiling = Ceiling(
        limit=int(settings["max_tokens"]),
        uncached_limit=int(uncached_raw) if uncached_raw is not None else None,
    )
    relay = Relay(
        bases={n: ep.api_base for n, ep in endpoints.items()},
        apis={n: ep.api for n, ep in endpoints.items()},
        keys=keys,
        token=settings["token"],
        person=settings.get("person", ""),
        ceiling=ceiling,
        usage=Path(settings["usage"]) if settings.get("usage") else None,
        studies_root=(Path(settings["studies_root"]) if settings.get("studies_root") else None),
        origin=Path(settings["origin"]) if settings.get("origin") else None,
        max_stall_turns=int(settings.get("max_stall_turns") or 25),
        max_repeated_refusals=int(settings.get("max_repeated_refusals") or 4),
    )
    server = relay.serve()
    os.environ.update({ep.key_env: keys[n] for n, ep in endpoints.items() if keys[n]})
    listed = [{"name": n, "api": ep.api, "context_window": ep.context_window,
               "vision": ep.vision, "models": cached_models(ep)}
              for n, ep in sorted(endpoints.items())]
    sys.stdout.write(json.dumps({"port": server.server_address[1], "endpoints": listed}) + "\n")
    sys.stdout.flush()
    threading.Thread(target=_until_orphaned, args=(parent, server), daemon=True).start()
    relay.record()
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
