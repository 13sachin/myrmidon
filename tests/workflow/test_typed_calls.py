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

# Only the delivered text changes. Stored refusals and their detail files stay fixed.
ALLOWED_DELIVERIES = {
    "invalid": "b036487b84d8f75c260e7ea98ecdf6b6d2319a66247b229bd35e874cd13f4472",
    "sealed": "3105f275cb8ef3bd4b84b84121618f955a07e0b94ee6190144d18177b5861716",
    "outside": "ef2d833c08ad9287e2dc1de32483b5e69d3759a54c233e36b471ce0625202c51",
    "escape": "265dcad80784b7d78396fa3437edc8e4024892f5e7819d4eac33806c3b771788",
    "source": "9aff5684adfa3900b8f4b1829c0ec430071e2717d8b279d8e6c1c620cc3091fa",
    "conflict": "a5aa6fd15d96fe27430c587291c030453d4641aabe55a39ecf0eda127b16baa6",
    "results": "737df748b06cd07f37e92db9867970c21bec6b9668928e41fbae7a7ea28c2fb8",
    "glue": "b1ee7b14b4dc4d6f03733d48e20b402610bde36b0b8fd20cf03fb52099a0c0d7",
    "precedence": "37fc986c978be3d34cc570d0f1ce1eb9a58a2d654aabffac78db1584d234c7b8",
    "ambiguous": "9b76c4a3f2e8f0fb4a2d33f4886e19f33735d5ff60816e90b7c34366646e3b2d",
    "dependency": "ccd40567fb1fea69255bce82f214c82026c39466e1ef5bfe944a93077d8e7b81",
    "denied": "ed53ca5ce16d9924f1da6c5e775b327d92d9f7f31877542a53d6d7a5ea7417e3",
    "reserved": "91753eacad8e841988bf906472a5cebe61cc59698108ebf1d19aae9050fd0834",
    "sibling": "5a248aa4ea46a002819a3cce621a1dbe9003d36fadcfbedc080b7d470ab10cac"
}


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
        answer = prepare_delivery(obs, ctx, loop.RESULT_BUDGET)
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
    expected = json.loads(EXPECTED.read_text()) | {"limits": ALLOWED_OPENING}
    for case, delivered in ALLOWED_DELIVERIES.items():
        expected[case][2] = delivered
    assert actual == expected


if __name__ == "__main__":
    import pytest
    from tests.conftest import EngineStub, ctx

    root, process = Path(sys.argv[1]), EngineStub()
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        context = ctx.__wrapped__(root, process, None)
        print(json.dumps(_replay(context, root, patch, process)))
