"""Checking a script leaves the study untouched. Only doing the work records a call."""

import json
from pathlib import Path

import pytest

from myrmidon.console import THINGS
from myrmidon.execution.accounting import estimate_core_h
from myrmidon.execution.backend import Resources
from myrmidon.execution.jobs import existing_jobstore


def _contents(ws):
    return {p.relative_to(ws.root): p.read_bytes() if p.is_file() else None
            for p in ws.root.rglob("*")}


@pytest.mark.parametrize("call,problems", [
    (dict(code="pass", cwd=".", outputs=2), {"INVALID_ARGUMENT", "ACCESS_OUTSIDE_SESSION"}),
    (dict(kind="glue", script="pass\npass", inputs=["absent"], after=["unknown"]),
     {"SCRIPT_NOT_A_PATH", "SCRIPT_GLUE_NO_OUTPUT", "INPUT_MISSING_0", "AFTER_UNKNOWN_JOB"}),
    (dict(script="missing.py", inputs=["missing", "another"], studies=["other"]),
     {"SCRIPT_MISSING", "SCRIPT_ANALYSIS_NO_RESULTS", "INPUT_MISSING_0", "INPUT_MISSING_1",
      "SCRIPT_STUDY_UNKNOWN"}),
    (dict(code="if :", kind="glue", wait_seconds=-1, walltime_mni=2),
     {"SCRIPT_GLUE_NO_OUTPUT", "INVALID_ARGUMENT", "SCRIPT_SYNTAX"}),
    (dict(script="broken.py", results="values.json"), {"SCRIPT_SYNTAX"}),
    (dict(code="pass", ntasks=2, inputs=["../outside", "missing"]),
     {"SCRIPT_TASKS_UNCONFINED", "ACCESS_OUTSIDE_SESSION", "INPUT_MISSING_1"}),
])
def test_check_collects_independent_problems_without_running(ws_ctx, call, problems):
    ws = ws_ctx.workspace
    (ws.root / "broken.py").write_text("return 3")
    before = _contents(ws)
    answer = THINGS["script"](ws_ctx).ask("check", **call)
    blocked = [f for f in answer.out.findings if f.kind != "info"]
    assert {f.id for f in blocked} == problems
    assert all(f.means and f.suggestion and {"received", "expected"} <= f.details.keys()
               for f in blocked)
    assert _contents(ws) == before and not ws_ctx.process.calls


@pytest.mark.parametrize("minutes,placement", [(3, "session"), (17, "job")])
def test_preview_is_priced_and_do_has_one_record(ws_ctx, minutes, placement):
    ctx, ws = ws_ctx, ws_ctx.workspace
    ctx.config.session.max_minutes = 4
    ctx.process.answer("script", stdout="done")
    thing = THINGS["script"](ctx)
    call = dict(code="print('done')", args=["sample"], walltime_min=minutes)
    before = _contents(ws)
    preview = thing.ask("preview", **call)
    values = preview.out.values
    assert _contents(ws) == before and not ctx.process.calls
    assert values["placement"] == placement
    assert values["command"][-1] == "sample"
    assert not Path(values["cwd"]).is_absolute()
    assert preview.cost.core_h_spent == 0
    expected = estimate_core_h(Resources(walltime_min=minutes), ctx.config.compute)
    assert values["core_h_estimate"] == (expected if placement == "job" else 0)
    assert bool(values["booking"]) == (placement == "job")
    answer = thing.ask("do", **call)
    event, = (ev for ev in ws.ledger.events() if ev.tool == "script_run")
    assert event.ok
    assert event.event_id == answer.state["event"] == answer.out.values["provenance_id"]
    interpreter, script, *args = event.command
    assert answer.out.values["command"] == [Path(interpreter).name,
                                            str(Path(script).relative_to(ws.root)), *args]
    assert answer.out.values["core_h_estimate"] == values["core_h_estimate"]
    assert answer.out.files == tuple(a.path for a in event.outputs)
    assert preview.state["event"] is None
    if placement == "job":
        record = existing_jobstore(ws).get(answer.out.values["job_id"])
        assert answer.state["job"] == record.state.value
        assert answer.cost.core_h_spent == "unknown"
        assert record.meta["booking"] == values["booking"]


def test_script_approval(ws_ctx):
    ws_ctx.person = None
    thing = THINGS["script"](ws_ctx)
    call = dict(code="pass", walltime_min=ws_ctx.config.session.max_minutes + 1)
    for verb in ("check", "preview", "do"):
        answer = thing.ask(verb, **call)
        stop = next(f for f in answer.out.findings if f.kind == "warn")
        assert stop.id == "MANDATE_ABSENT" and stop.means and stop.suggestion
        assert stop.details["received"] and stop.details["expected"]
    assert existing_jobstore(ws_ctx.workspace) is None and not ws_ctx.process.calls
    event, = (ev for ev in ws_ctx.workspace.ledger.events() if ev.tool == "script_run")
    assert not event.ok and event.error.code == stop.id


def test_description_and_sizing_follow_the_current_session(ws_ctx):
    thing = THINGS["script"](ws_ctx)
    ws_ctx.config.session.max_minutes = 2
    description = thing.ask("describe").out.values
    assert description["limits"]["max_minutes"] == 2
    assert "preview" not in description["actions"]["do"]["arguments"]["properties"]
    for example in description["examples"]:
        answer = thing.ask("check", **json.loads(example))
        assert not answer.out.findings
        assert answer.did.arguments["walltime_min"] == 2
        assert answer.did.defaults["walltime_min"] == "ScriptRequest.sized"
    assert description["declarations"]["script"]["analysis"] == ["results"]
    assert description["declarations"]["code"]["analysis"] == []
    assert description["declarations"]["code"]["glue"] == ["outputs"]
    assert ws_ctx.workspace.workspace_dir.name in description["access"]["write"]
    assert not ws_ctx.process.calls


@pytest.mark.parametrize("verb", ["check", "preview", "do"])
def test_a_program_needs_an_open_study(ctx, verb):
    result = THINGS["script"](ctx).ask(verb, code="pass")
    refusal, = result.out.findings
    assert refusal.id == "NO_STUDY" and refusal.means and refusal.suggestion
    assert result.cost.core_h_spent == 0 and not ctx.process.calls


def test_preview_does_not_settle_an_ended_job(ws_ctx, nvt_system, monkeypatch):
    from myrmidon.core.mandate import holding
    from myrmidon.execution.backend import JobSpec, JobState
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace
    approval = holding(ws)
    store = open_jobstore(ws)
    monkeypatch.setattr(ws_ctx.backend, "elapsed_s", lambda handle, spec: 1800)
    job = store.add(ws_ctx.backend.name, "first", JobSpec(argv=[], cwd=ws.root),
                    meta={"mandate": approval.digest, "core_h_estimate": 1})
    store.update(job, JobState.COMPLETED)
    before = store.get(job)
    preview = THINGS["script"](ws_ctx).ask("preview", code="pass", walltime_min=60)
    assert preview.cost.core_h_left == approval.ceiling_core_h - 0.5
    assert store.get(job) == before


def test_check_lists_each_inaccessible_output_and_the_input_it_can_still_check(ws_ctx):
    answer = THINGS["script"](ws_ctx).ask(
        "check", code="pass", outputs=["../../one/a", "../../two/b"],
        inputs=[1, "missing.dat"])
    issues = answer.out.findings
    assert {f.id for f in issues} == {"INVALID_ARGUMENT", "INPUT_MISSING_1",
                                      "ACCESS_OUTSIDE_SESSION"}
    paths = [f.details["received"] for f in issues if f.id == "ACCESS_OUTSIDE_SESSION"]
    assert len(set(paths)) == 2


def test_check_respects_a_sealed_inline_target_and_keeps_other_findings(ws_ctx):
    ws = ws_ctx.workspace
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access(("held",), blinded=False)
    (ws.workspace_dir / "analysis.py").symlink_to(held)
    answer = THINGS["script"](ws_ctx).ask("check", code="pass", cwd="workspace",
                                         inputs=["missing"])
    assert {f.id for f in answer.out.findings} == {"FILE_SEALED", "INPUT_MISSING_0"}
    assert held.read_text() == "reserved" and not ws_ctx.process.calls


@pytest.mark.parametrize("call,code", [
    (dict(code="if :", walltime_min=60), "SCRIPT_SYNTAX"),
    (dict(code="pass", inputs=["workspace"]), "INPUT_MISSING_0"),
    (dict(code="pass", cwd="workspace", outputs=["held"]), "FILE_SEALED"),
    (dict(code="pass", cwd="workspace", results="held"), "FILE_SEALED"),
    (dict(code="pass", walltime_min=60, partition="a,b"), "SLURM_PARTITION_LIST"),
])
def test_invalid_form_never_runs(ws_ctx, call, code):
    ws = ws_ctx.workspace
    ws_ctx.config.backend = "slurm"
    (ws.workspace_dir / "held").touch()
    ws.restrict_access(("workspace/held",), blinded=False)
    thing = THINGS["script"](ws_ctx)
    answers = [thing.ask(verb, **call) for verb in ("check", "preview", "do")]
    assert [code in {f.id for f in a.out.findings} for a in answers] == [True] * 3
    assert existing_jobstore(ws) is None and not ws_ctx.process.calls
    assert not answers[-1].state["ok"]


def test_preview_does_not_cache_approved_inputs(ws_ctx, nvt_system, monkeypatch):
    from myrmidon.core import artifacts

    ws = ws_ctx.workspace
    (ws.root / "large").write_bytes(b"x" * artifacts.PERSISTED_BYTES)
    monkeypatch.setattr(artifacts, "SETTLED_NS", 0)
    before = _contents(ws)
    answer = THINGS["script"](ws_ctx).ask("preview", code="pass", inputs=["large"],
                                         walltime_min=60)
    assert answer.out.values["booking"]
    assert _contents(ws) == before


def test_refused_arguments_keep_credentials_out_of_the_answer(ws_ctx):
    args = {"env": {"TOKEN": ["hidden"]}, "kind": "x" * 100_000}
    answer = THINGS["script"](ws_ctx).ask("check", **args)
    assert "hidden" not in repr(answer)
    assert answer.did.arguments["kind"]["length"] == len(args["kind"])
    assert answer.did.arguments["env"] == {"type": "dict", "length": 1}


@pytest.mark.parametrize("verb", ["check", "preview", "do"])
def test_ceiling_includes_unsettled_usage(ws_ctx, monkeypatch, verb):
    from tests.conftest import NVT_STAGE, approved_study, planted_complex

    from myrmidon.core.tool import REGISTRY
    from myrmidon.execution.backend import JobSpec, JobState
    from myrmidon.execution.jobstore import open_jobstore

    files = planted_complex(ws_ctx)
    held = approved_study(ws_ctx, files["structure"], files["topology"], [NVT_STAGE],
                          ceiling_core_h=2)
    ws_ctx.person = None
    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    job = store.add(ws_ctx.backend.name, "first", JobSpec(argv=[], cwd=ws.root),
                    meta={"mandate": held.digest, "core_h_estimate": 1})
    store.update(job, JobState.COMPLETED)
    monkeypatch.setattr(ws_ctx.backend, "elapsed_s", lambda handle, spec: 3660)
    call = dict(code="pass", walltime_min=60)
    answer = THINGS["script"](ws_ctx).ask(verb, **call)
    assert "MANDATE_CEILING" in {f.id for f in answer.out.findings}
    billed = store.get(job).meta.get("core_h_billed")
    reference = REGISTRY.call("script_run", ws_ctx, call)
    assert reference.error.code == "MANDATE_CEILING"
    assert answer.cost.core_h_left == pytest.approx(0.983)
    assert billed == (1.017 if verb == "do" else None)
    assert len(store.list()) == 1
