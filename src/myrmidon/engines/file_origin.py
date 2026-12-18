"""Where each value in an engine file came from, and what the user changed.

The values a researcher reads and edits are the engine's own files,
which they already know. `inputset_apply` renders one and leaves a sidecar naming the
origin of every key; when the researcher opens the file and changes a number, this module
is what notices. A value the input set states is a finding the report carries, with the
input set's rationale beside it; a key the input set never mentions is an addition.

Nothing in the file is myrmidon's — no marker, no lock. The record is in the sidecar and
the diff is computed when it is needed, so editing the file in any editor works.
``check_file`` puts this beside what the file's engine makes of it, for ``file_check``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from myrmidon.core.access import SessionPolicy, authorize, missing_file, require_unsealed, visible
from myrmidon.core.artifacts import ArtifactRef, Splice, apply_splices, sha256_cached
from myrmidon.core.observation import Observation, refused
from myrmidon.core.simulation import read_protocol
from myrmidon.core.sourcing import parameter_source
from myrmidon.core.tool import recorded
from myrmidon.core.validation import Finding, decide
from myrmidon.core.workspace import PROTOCOL_FILE
from myrmidon.engines.inputs import resolve_in_ws, searched, system_file
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import InputCheck, adapter_rendering, adapters, renderer_of

UNCHANGED, CHANGED, ADDED, REMOVED = (
    "unchanged", "changed", "added", "removed"
)


class KeyOrigin(BaseModel):
    """One parameter of one file, and who put it there."""

    key: str
    value: str | None = None  # as the file has it now
    origin: str  # inputset:<id>@v<N> | user | unknown
    status: str = UNCHANGED
    protocol_value: str | None = None  # what the inputset said, when it differs
    rationale: str | None = None

    @property
    def line(self) -> str:
        if self.status in (UNCHANGED, ADDED):
            return f"{self.key} = {self.value} ({self.origin})"
        if self.status == REMOVED:
            return f"{self.key} removed (inputset said {self.protocol_value})"
        return f"{self.key} = {self.value} (yours; inputset said {self.protocol_value})"


class FileOrigin(BaseModel):
    """The answer to "where did this file's numbers come from"."""

    path: str
    provenance: str  # inputset | user_input | authored | derived | unknown
    sourced: bool
    detail: str
    inputset: str | None = None
    keys: list[KeyOrigin] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)

    def by_status(self, status: str) -> list[KeyOrigin]:
        return [k for k in self.keys if k.status == status]

    @property
    def yours(self) -> list[KeyOrigin]:
        """What this file says is the user's: changed or added."""
        return [k for k in self.keys if k.status in (CHANGED, ADDED)]

    @property
    def edited(self) -> bool:
        return bool(self.yours or self.by_status(REMOVED))


def sidecar_path(root: Path, relpath: str) -> Path:
    return root / (relpath + ".myrmidon.json")


def read_sidecar(root: Path, relpath: str, *, include_supplied: bool = False
                 ) -> Reading[dict | None]:
    """Input-set or supplied provenance, with unread evidence distinct from absence."""
    path = sidecar_path(root, relpath)
    read = Reading(None)
    if not path.is_file():
        return read
    text = ""
    try:
        text = path.read_text()
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("provenance must be an object")
        if include_supplied and data.get("written_by") == "supplied_input":
            return Reading(data)
        if data.get("written_by") != "inputset_apply":
            return read  # Another writer's sidecar is not input-set provenance.
        if not isinstance(data.get("inputset"), str) or not data["inputset"]:
            raise ValueError("inputset must be a nonempty name")
        for key in ("values", "origin"):
            if key in data and not isinstance(data[key], dict):
                raise ValueError(f"{key} must be an object")
        read.value = data
    except (OSError, ValueError) as exc:
        # A stage can show a parse error without quoting unverified file contents.
        row = text.splitlines()[0] if text and not include_supplied else str(path)
        read.skip("provenance", row, str(exc))
    return read


def _same(a, b) -> bool:
    """Is the file's text the input set's value? Numbers compare as numbers."""
    left, right = str(a).strip(), str(b).strip()
    if left.lower() == right.lower():
        return True

    def token(word):
        try:
            return float(word)
        except ValueError:
            # No data lost: compare a nonnumeric token as text.
            return word.lower()

    return list(map(token, left.split())) == list(map(token, right.split()))


def _kind(record: dict | None, path: Path) -> str | None:
    """The renderer of a file: the one its sidecar records, else the one whose suffix the
    file carries."""
    return (record or {}).get("renders") or renderer_of(path)


def _current_values(root: Path, relpath: str, renders: str | None) -> dict[str, str] | None:
    """The file as it is now, keyed the way the input set keys it, read back by the engine
    that renders it; None when the file is absent or no engine renders it and reads it
    back."""
    path = root / relpath
    if not path.is_file() or renders is None:
        return None
    engine = adapter_rendering(renders)
    if engine is None or engine.read_values is None:
        return None
    return engine.read_values(path)


def rewrite_for_run(source: Path, target: Path, text: str, by: str = "harness") -> Path:
    """Write ``text`` as the copy of a rendered file one run reads (its own directory's
    paths, the restart it reads, the steps a continuation has left), with the source's
    sidecar beside it and every key the rewrite set, changed or dropped recorded as ``by``'s:
    an edit by hand is what differs from that record, and the harness's own lines are none.
    ``target`` may be ``source`` itself. Returns ``target``."""
    side = source.with_name(source.name + ".myrmidon.json")
    record = json.loads(side.read_text()) if side.is_file() else None
    kind = _kind(record, source)
    before = _current_values(source.parent, source.name, kind) or {}
    target.write_text(text)
    if record is None:
        return target
    if record.get("written_by") == "inputset_apply":
        after = _current_values(target.parent, target.name, kind) or {}
        values, origin = dict(record.get("values") or {}), dict(record.get("origin") or {})
        for key in before.keys() - after.keys():
            values.pop(key, None)
            origin.pop(key, None)
        for key, value in after.items():
            if key not in before or not _same(before[key], value):
                values[key], origin[key] = value, by
        record |= {"values": values, "origin": origin, "system_keys": [
            k for k in record.get("system_keys") or [] if k in after]}
    target.with_name(target.name + ".myrmidon.json").write_text(json.dumps(record, indent=1))
    return target


def copy_supplied(source: Path, target: Path, expected: str, *, edit: dict | None = None,
                splices: list[Splice] | None = None) -> Path:
    """Copy approved user bytes, recording any explicit execution-only byte replacement and
    the caller's own keys as byte splices (``core/artifacts.py::apply_splices``).

    The caller owns the grammar of both. This owner verifies the source and every replaced
    span, writes a new file exclusively, and records the actual hashes and the splices, so the
    copy replays from the approved bytes (``core/artifacts.py::derived_from``).
    """
    from hashlib import sha256

    if edit is not None and splices:
        raise ValueError("an execution edit is made on a prepared copy, never with splices")
    original = source.read_bytes()
    if sha256(original).hexdigest() != expected:
        raise ValueError(f"supplied source changed: {source}")
    content = apply_splices(original, splices) if splices else original
    if edit is not None:
        offset = edit["offset"]
        old, new = bytes.fromhex(edit["old_hex"]), bytes.fromhex(edit["new_hex"])
        if offset < 0 or original[offset:offset + len(old)] != old:
            raise ValueError("execution edit does not match its source span")
        content = original[:offset] + new + original[offset + len(old):]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(content)
    record = {"written_by": "supplied_input", "origin": "user", "source": str(source),
              "source_sha256": expected, "sha256": sha256(content).hexdigest(),
              "execution_edit": edit,
              **({"splices": [s.record() for s in splices]} if splices else {})}
    with sidecar_path(target.parent, target.name).open("x") as stream:
        json.dump(record, stream, indent=1)
    return target


def _normalize(key: str, kind: str) -> str:
    """The key as the engine that renders ``kind`` reads it, so two spellings of one
    parameter (``DispCorr`` and ``dispcorr`` to GROMACS) are not an addition and a
    removal."""
    return adapter_rendering(kind).key_form(key)


def _spec_of(ctx, protocol_id: str, key: str):
    """The stage template's or input set's own word on this parameter, if this machine has
    it: what it carries is the key's rationale."""
    from myrmidon.knowledge.methods import TemplateStore, flattened

    templates = TemplateStore.default()
    try:
        return flattened(templates.get(protocol_id), templates)[0].get(key)
    except (KeyError, ValueError):
        # No data lost: Optional template lookup falls back to inputset lookup; absent rationale
        # remains absent.
        pass
    store = getattr(ctx, "inputsets", None)
    try:
        return store.get(protocol_id).parameters.get(key) if store is not None else None
    except (KeyError, AttributeError):
        # No data lost: Optional template lookup falls back to inputset lookup; absent rationale
        # remains absent.
        return None


def record_status(path: Path, recorded: ArtifactRef | None) -> str | None:
    """The gap between a file and its record, or None for the recorded bytes."""
    if not path.is_file():
        return "missing"
    if not recorded or not recorded.sha256:
        return "unattested"
    if sha256_cached(path) != recorded.sha256:
        return "mismatch"
    return None


def _system_values(ctx, data, kind, reading):
    """Read the system deck through the renderer's stage selection."""
    ws = ctx.workspace
    policy = SessionPolicy.of(ctx)
    spec = read_protocol(ws) if visible(policy, ws.root / PROTOCOL_FILE) else None
    engine = adapter_rendering(kind)
    role, _ = engine.renders[kind]
    name = system_file(ctx, spec, role, data.get("stage")) if spec else None
    if name and visible(policy, path := ws.resolve(name)):
        status = record_status(path, ws.ledger.last_output(name))
        if status is None:
            return {_normalize(k, kind): v for k, v in engine.read_values(path).items()}
    else:
        status = "unavailable"
    reading.skip("provenance", role, status)
    return {}


def file_origin(ctx, relpath: str, *, renders: str | None = None,
                provenance: ArtifactRef | None = None) -> FileOrigin:
    """Trace edits. A recorded renderer also identifies supplied and system values."""
    workspace = ctx.workspace
    root = Path(workspace.root)
    sidecar = sidecar_path(root, relpath).resolve()
    if sidecar.is_file():
        require_unsealed(SessionPolicy.of(ctx), sidecar)
    reading = read_sidecar(root, relpath, include_supplied=renders is not None)
    side_name = str(sidecar_path(Path(), relpath))
    if renders and not reading.unread and (status := record_status(sidecar, provenance)):
        reading.skip("provenance", side_name, status)
        reading.value = None
    data = reading.value
    if renders and reading.unread:
        origin = FileOrigin(path=relpath, provenance="unknown", sourced=False, detail="",
                            findings=reading.findings(side_name))
    else:
        source = parameter_source(workspace, relpath)
        origin = FileOrigin(
            path=relpath, provenance=source.provenance, sourced=source.sourced,
            detail=source.detail, inputset=source.inputset,
            findings=reading.findings(str(sidecar_path(root, relpath))),
        )
    if data is None or data["written_by"] == "supplied_input":
        if renders is not None:
            current = _current_values(root, relpath, renders)
            source_name = data["origin"] if data else "unknown"
            origin.keys = [KeyOrigin(key=k, value=v, origin=source_name)
                           for k, v in (current or {}).items()]
        return origin

    written = data.get("values") or {}
    origins = data.get("origin") or {}
    protocol_id = data.get("inputset")
    kind = renders or _kind(data, Path(relpath))
    current = _current_values(root, relpath, kind)
    if current is None:
        origin.detail += " — the file itself is gone"
        return origin
    by_norm = {_normalize(k, kind): v for k, v in current.items()}

    system = data.get("system_keys") or []
    inherited = _system_values(ctx, data, kind, reading) if system else {}
    seen: set[str] = set()
    for key in dict.fromkeys([*written, *system]):
        name = _normalize(key, kind)
        seen.add(name)
        now = by_norm.get(name)
        if key in written:
            value = written[key]
            source_name = origins.get(key, "unknown")
        else:
            value = inherited.get(name)
            if value is None:
                if renders and now is not None:
                    origin.keys.append(KeyOrigin(key=key, value=now, origin="unknown"))
                continue
            source_name = "system"
        same = now is not None and _same(now, value)
        if same and key not in written and not renders:
            continue
        spec = _spec_of(ctx, protocol_id, key) if key in written else None
        rationale = getattr(spec, "rationale", None)
        if now is None:
            origin.keys.append(KeyOrigin(
                key=key, origin=source_name, status=REMOVED,
                protocol_value=str(value), rationale=rationale,
            ))
        elif same:
            origin.keys.append(KeyOrigin(
                key=key, value=str(now), origin=source_name,
                status=UNCHANGED, rationale=rationale,
            ))
        else:
            origin.keys.append(KeyOrigin(
                key=key, value=str(now), origin="user",
                status=CHANGED,
                protocol_value=str(value), rationale=rationale,
            ))
    for key, value in current.items():
        name = _normalize(key, kind)
        if name in seen:
            continue
        origin.keys.append(KeyOrigin(
            key=key, value=str(value), origin="user", status=ADDED
        ))
    origin.findings = reading.findings(side_name) + findings_for(origin)
    return origin


def findings_for(origin: FileOrigin) -> list[Finding]:
    """What the diff means for a gate: a stated value is a decision, an addition is noted,
    a removal is a decision."""
    out: list[Finding] = []
    changed = origin.by_status(CHANGED)
    if changed:
        out.append(Finding(
            id="INPUTSET_VALUE_FIXED",
            message=f"{origin.path} was edited after it was rendered: "
            + "; ".join(k.line for k in changed)
            + "".join(
                f". {k.key}: {k.rationale}" for k in changed if k.rationale
            ),
            assumption="the inputset states these values; the edit replaces one that "
            "something validated",
            suggestion="keep the edit and record why with decision_record, or render the file "
            "again from the input set",
        ))
    removed = origin.by_status(REMOVED)
    if removed:
        out.append(Finding(
            id="INPUTSET_VALUE_REMOVED",
            message=f"{origin.path} has lost " + "; ".join(k.line for k in removed),
            assumption="the engine would default what the inputset stated",
            suggestion="put the key back, or record why with decision_record",
        ))
    added = origin.by_status(ADDED)
    if added:
        out.append(Finding(
            id="INPUTSET_VALUE_ADDED",
            message=f"{origin.path} has {len(added)} key(s) the inputset never mentions: "
            + ", ".join(k.key for k in added),
        ))
    return out


def edit_findings(ctx, relpath: str) -> list[Finding]:
    """What a gate needs to know about a file that was edited after it was rendered.

    Empty when no inputset rendered the file: then there is nothing to diff against,
    and ``parameter_source`` has already said so.
    """
    return file_origin(ctx, relpath).findings


def render(origin: FileOrigin) -> str:
    lines = [f"{origin.path} — {origin.detail}"]
    counts: dict[str, int] = {}
    for key in origin.keys:
        counts[key.status] = counts.get(key.status, 0) + 1
    if counts:
        lines.append(", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
        lines.append("")
    for key in origin.keys:
        mark = " " if key.status == UNCHANGED else "*"
        lines.append(f" {mark} {key.line}")
    if origin.findings:
        lines.append("")
        for finding in origin.findings:
            lines.append(f"  {finding.severity:<5} {finding.id}: {finding.message}")
    return "\n".join(lines)


class FileCheckRequest(BaseModel):
    path: str = Field(description="the engine input file (.mdp, a CPMD input, or any file "
                      "an input set rendered): relative to the study or its project "
                      "directory, or absolute")
    tpr: str = Field(default="", description="for a CPMD/MiMiC input: the .tpr it will run "
                     "with, so the QM/MM coupling can be checked against it")


@recorded("file_check", counts_as_work=False)
def check_file(ctx, params: FileCheckRequest, *, rules: Sequence = ()) -> Observation:
    """One engine input file checked without running it, for ``file_check``: what its
    engine makes of it under the researcher's lock ``rules`` (omitted, the locks are
    checked at submission) (``EngineAdapter.input_findings``, with ``tpr`` the run input a
    QM/MM input couples to), where each value came from and what changed by hand since it
    was rendered. A look, never a step; refused for its first blocking finding."""
    path, tpr = params.path, params.tpr
    # what the session may not read is refused whether or not it exists
    directories = []
    policy = SessionPolicy.of(ctx)
    candidate = ctx.workspace.resolve(path, searched=directories)
    target = authorize(policy, candidate, "read", named=path)
    if not target.is_file():
        return missing_file(policy, path, candidate, directories,
                            f"no file at {path} in {searched(ctx)}", path=path)
    real = resolve_in_ws(ctx, path)
    # the engine whose input it is says what it makes of it
    check = next((found for engine in adapters() if engine.input_findings
                  and (found := engine.input_findings(ctx, path, real, tpr, rules))),
                 InputCheck("other", "file", [], []))
    kind, warnings, checked = check.kind, list(check.findings), list(check.checked)
    origin = file_origin(ctx, path)
    known = {w.id for w in warnings}
    warnings += [w for w in origin.findings if w.id not in known]
    checked = [*checked, "parameter_source"]
    decision = decide(warnings)
    obs = Observation(
        ok=not decision.blocking,
        summary=f"{check.label} check of {path}: {len(decision.blocking)} blocking, "
        f"{len(decision.advisory)} advisory across: {', '.join(checked)}\n"
        + render(origin),
        path=path,
        file_kind=kind,
        findings=[*decision.blocking, *decision.unapproved, *decision.advisory],
        provenance=origin.provenance,
        sourced=origin.sourced,
        inputset=origin.inputset,
        keys=[k.model_dump() for k in origin.keys],
        yours=[k.key for k in origin.yours],
        edited=origin.edited,
    )
    if decision.blocking:  # the first blocking finding is what the file is refused for
        obs.error = refused(decision.blocking).error
    obs.kind = "observe"  # a look at a file: counted apart from the work, never a node
    return obs
