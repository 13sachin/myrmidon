"""Replay a fixed study through the public tool registry and the lead's first request."""

import json
import subprocess
import sys
import uuid
from datetime import datetime
from hashlib import sha256
from itertools import count
from pathlib import Path
from types import SimpleNamespace

from myrmidon.core import provenance, tool, workspace
from myrmidon.core.observation import delivered_text
from myrmidon.core.tool import REGISTRY
from myrmidon.engines.file_origin import rewrite_for_run
from myrmidon.execution import scripts
from myrmidon.orchestration import position, study
from myrmidon.server.agent import loop
from myrmidon.server.agent.prompts import workflow_system_prompt
from myrmidon.server.delivery import prepare_delivery

EXPECTED = Path(__file__).parents[1] / "fixtures" / "typed_calls.json"
ALLOWED_OPENING = (
    "Left this request: 8 turns, 3600 s, 900 tokens counted once, 1800 billed. "
    "Billed left across roles/resumes=3000 | last turn billed=unknown | new job core-h=unknown"
)


class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls.fromtimestamp(0, tz)

    @staticmethod
    def monotonic():
        return 0.0


def _replay(ctx, tmp_path, monkeypatch, engine):
    for module in (workspace, provenance, position, study):
        monkeypatch.setattr(module, "datetime", Clock)
    for module in (tool, scripts, loop):
        monkeypatch.setattr(module, "time", Clock)
    ids = count(1)
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=next(ids) << 108))
    monkeypatch.setattr(scripts, "sys", SimpleNamespace(executable="python"))
    ctx.config.sandbox.mode = "off"
    ctx.person = None
    root = tmp_path / "study"
    ctx.activate(workspace.Workspace.create(root, "study"))
    meta = root / workspace.META_FILENAME
    meta.write_text(json.dumps({**ctx.workspace.meta, "reserved_files": [str(root / "held")]}))
    (root / "held").write_text("reserved")
    (root / "alias").symlink_to("held")
    (root / "work").mkdir()
    (root / "work/data").write_text("local")
    (root / "data").write_text("root")
    (root / "run.py").write_text("print(1)")
    engine.answer("script", stdout="1")
    engine.then("script", returncode=1, stderr="SyntaxError: invalid syntax")
    engine.then("script")

    def digest(data):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        return sha256(data.replace(bytes(tmp_path), b"<root>")).hexdigest()

    def opening(messages, tools, **kwargs):
        limits, prompt = messages[-1]["content"].split("\n", 1)
        trace["limits"] = limits
        trace["opening"] = digest([*messages[:-1], {**messages[-1], "content": prompt}])
        trace["lead"] = [s["function"]["name"] for s in tools]
        trace["lead_schema"] = digest(tools)
        raise AssertionError("offline")

    schemas = loop.tool_schemas(REGISTRY, ctx.engines, "all")
    trace = {"tools": [s["function"]["name"] for s in schemas],
             "schemas": {s["function"]["name"]: digest(s) for s in schemas}}
    lead = loop.AgentLoop("offline", ctx, completion_fn=opening, transcript_dir=tmp_path / "calls",
                          max_turns=8, token_budget=900, billed_budget=1800, spend_limit=3000)
    lead.phase = "setup"
    lead.run("Read data.", workflow_system_prompt())

    def call(case, name="script_run", **args):
        obs = REGISTRY.call(name, ctx, args)
        answer = prepare_delivery(obs, ctx.workspace, loop.RESULT_BUDGET)
        if ref := answer.get("detail"):
            data = (tmp_path / ref["path"]).read_bytes()
            assert ref["sha256"] == sha256(data).hexdigest()
            ref["sha256"] = digest(data)
        trace[case] = [obs.error.code if obs.error else obs.ok, digest(obs.model_dump_json()),
                       digest(delivered_text(answer))]

    call("write", "file_write", path="notes", content="one")
    call("read", "file_read", path="notes")
    call("invalid", "file_read", path="notes", offset=-1)
    call("sealed", "file_read", path="alias")
    call("outside", "file_read", path="../other")
    call("escape", "file_write", path="../other", content="two")
    call("source")
    call("conflict", script="run.py", code="pass")
    call("results", script="run.py")
    call("glue", script="run.py", kind="glue")
    call("precedence", script="missing.py", inputs=["absent"], walltime_min=999)
    call("ambiguous", code="pass", cwd="work", inputs=["data"])
    call("directory", code="pass", inputs=["work"], preview=True)
    call("dependency", code="pass", after=["unknown"])
    call("denied", script="../other")
    call("reserved", code="pass", inputs=["alias"])
    call("sibling", code="pass", studies=["unknown"])
    call("valid", code="print(1)")
    call("syntax", code="if")
    call("collection", code="pass", outputs=["missing"])
    source = root / "input.mdp"
    source.write_text("dt = 1\nnsteps = 3\n")
    call("plain", "file_check", path=source.name)
    side = root / "input.mdp.myrmidon.json"
    side.write_text(json.dumps({"written_by": "inputset_apply", "inputset": "example",
                                "values": {"dt": 2, "nsteps": 3}, "origin": {"dt": "default"}}))
    rewrite_for_run(source, root / "run.mdp", "dt = 1\nnsteps = 4\n")
    call("rewritten", "file_check", path="run.mdp")
    side.write_text("{")
    call("unread", "file_check", path=source.name)
    trace["files"] = {str(p.relative_to(root)): (
        "link " + str(p.readlink()) if p.is_symlink() else
        digest(p.read_bytes()) if p.is_file() else "directory") for p in root.rglob("*")}
    return trace


def test_typed_calls(tmp_path):
    # Tool modules register on import. Collection of unrelated tests must not
    # select the order in which the registry presents them to the lead.
    result = subprocess.run([sys.executable, "-m", "tests.workflow.test_typed_calls",
                             str(tmp_path)], cwd=EXPECTED.parents[2], check=True,
                            stdout=subprocess.PIPE)
    actual = json.loads(result.stdout)
    assert actual == json.loads(EXPECTED.read_text()) | {"limits": ALLOWED_OPENING}


if __name__ == "__main__":
    import pytest
    from tests.conftest import EngineStub, ctx

    root, process = Path(sys.argv[1]), EngineStub()
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        context = ctx.__wrapped__(root, process, None)
        print(json.dumps(_replay(context, root, patch, process)))
