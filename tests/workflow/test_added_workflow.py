"""A workflow of another distribution carries a study from its spec to a refereed report."""

import json
import sys
from pathlib import Path

import pytest
import yaml
from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted

from myrmidon.server.agent.workflow import WorkflowRunner

#: the workflow's package, installed for the test as a distribution of its own
TOY = Path(__file__).parent / "toy_workflow"

APPROVES = FakeMessage(content=json.dumps({"decision": "approve", "issues": []}))
#: the lead's analysis: the figure the workflow's report rests on, by the plot it names
FIGURE = """\
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import myrmidon_study

study = myrmidon_study.open()
figure, axes = plt.subplots()
axes.plot([0, 1], [0, 1])
study.save_figure(figure, "relaxation.png", evidence={
    "plot": "relaxation_trace", "sources": [study.stage("relax")["log"]]})
"""


@pytest.fixture(autouse=True)
def installed_workflows(tmp_distribution, monkeypatch):
    """Set up discovery before the workspace fixture registers tools."""
    from myrmidon import workflows

    monkeypatch.setattr(workflows, "BUILT_IN", {
        k: v for k, v in workflows.BUILT_IN.items() if not v.startswith("myrmidon.workflows.qmmm:")
    })
    monkeypatch.setitem(sys.modules, "myrmidon.workflows.qmmm", None)
    tmp_distribution({"myrmidon.workflows": {"toy": "toy_workflow:WORKFLOW"}},
                     {f"toy_workflow/{path.relative_to(TOY)}": path.read_text()
                      for path in TOY.rglob("*") if path.suffix in (".py", ".yaml")})


@pytest.mark.parametrize("with_claim", [False, True], ids=["rows", "relaxation-claim"])
def test_a_workflow_added_as_a_package_is_discovered_compiled_run_and_reported(
        ws_ctx, tmp_path, with_claim):
    """A workflow no framework module names, registered by a distribution's entry point, is
    found by its kind with the starting spec it ships; its spec is validated by its own
    model and its undecided field listed; decided, the spec compiles to a protocol stating
    the workflow's design, which the approval shows in the workflow's lines; approved, the
    walk runs its stages, and the report holds the workflow's rows, its record and the
    figure it names."""
    from tests.conftest import GROMACS_FIXTURES, compiles, planted_complex, sign

    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import PROTOCOL_FILE, PROTOCOL_SCHEMA, read_protocol
    from myrmidon.core.study_spec import spec_model, undecided, workflow, workflow_data
    from myrmidon.engines import process
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.report import ClaimVerdict, claim_findings, claim_results

    ctx, ws = ws_ctx, ws_ctx.workspace
    ctx.config.sandbox.mode = "off"
    planted_complex(ctx)
    compiles(ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    engines = ctx.process
    ctx.process = lambda engine, argv, cwd, stdin, env, timeout: (
        process.run(None, engine, argv, cwd, env=env, timeout=timeout) if engine == "script"
        else engines(engine, argv, cwd, stdin, env, timeout))

    held = workflow("toy")
    shipped, = (path for path in workflow_data("specs", "*.yaml") if path.name == "toy.yaml")
    stated = yaml.safe_load(shipped.read_text())
    started = spec_model(stated).model_validate(stated)
    assert (type(started) is held.spec, undecided(started)) == (True, ["relaxation.steps"])

    stated["relaxation"]["steps"] = 500
    path, eps = tmp_path / "spec.yaml", tmp_path / "eps"
    path.write_text(yaml.safe_dump(stated))
    proposed = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                              critic_completion_fn=scripted(APPROVES), spec=path
                              ).run(stated["aim"])
    assert proposed.awaits_approval, (proposed.status, proposed.blocker)
    written = yaml.safe_load((ws.root / PROTOCOL_FILE).read_text())
    protocol = read_protocol(ws)
    assert protocol.guided_design() == {"sequence": ["minimise", "relax"]}
    assert (written["schema"], written["workflow"], [stage.name for stage in protocol.stages],
            set(held.design_lines(protocol, "")[0]) <= {
                line.strip() for line in mandates.protocol_lines(protocol)}) == (
        PROTOCOL_SCHEMA, {"kind": "toy", "design": {"minimise": "minimise", "relax": "relax"}},
        ["minimise", "relax"], True)

    sign(ctx)
    claim = {"claim": "Relaxation was submitted", "status": "supported", "evidence": "relax"}
    claims = [claim] if with_claim else []
    result = WorkflowRunner(
        "lead", ctx, transcript_dir=eps,
        lead_completion_fn=scripted(
            FakeMessage(tool_calls=[FakeToolCall("script_run", {"code": FIGURE,
                                                               "walltime_min": 2})]),
            FakeMessage(tool_calls=[FakeToolCall("study_report", {"claims": claims})]),
            FakeMessage(content="Done.")),
        critic_completion_fn=scripted(APPROVES)).run(stated["aim"], resume=True)

    record = json.loads((ws.root / "report.json").read_text())
    lines, rows = held.report_rows(ws, spec_model(stated).model_validate(stated), protocol,
                                   list(ws.ledger.events()), frozenset(), None)
    assert (result.status, sorted(job.label for job in open_jobstore(ws).list()
                                  if job.label.startswith("stage:")),
            [verdict.checkpoint for verdict in
             proposed.critic_verdicts + result.critic_verdicts]) == (
        "completed", ["stage:minimise", "stage:relax"], ["pre_spend", "post_analysis"])
    assert (record["toy"], rows, [figure["role"] for figure in record["figures"]],
            set(lines) <= set((ws.root / "report.md").read_text().splitlines())) == (
        rows, {"submitted": {"minimise": True, "relax": True}}, ["relaxation_trace"], True)

    evidence = record["claim_evidence"]["relax"]
    assert ws.ledger.get(evidence["event"]).params["stage"] == evidence["stage"] == "relax"
    assert record.get("claim_results", []) == [
        {"claim": 0, "kind": "submission", "event": evidence["event"], "criteria": {}}
        for _ in claims]
    if with_claim:
        assert evidence["event"] in (ws.root / "report.md").read_text()
        unbound = ClaimVerdict(**{**claim, "evidence": {
            "kind": "within_state", "state": "warm", "stage": "relax", "deliverable": "heat"}})
        refused = claim_findings(ws, [unbound])
        result, = claim_results(ws, [unbound], {})
        assert ([f.id for f in refused], result["reason"], result["estimate"]) == (
            ["TOY_RELAXATION_REQUIRED"], "missing_relaxation", None)


def test_design_uses_an_installed_workflows_form_and_compiler(ws_ctx):
    from myrmidon.console import THINGS
    from myrmidon.orchestration.spec import starting_specs

    thing = THINGS["design"](ws_ctx)
    form = thing.ask("describe", kind="toy").out.values
    assert form["templates"]["toy"] == ["relaxation.steps"]
    assert form["schema"]["$defs"]["Relaxation"]["required"] == ["steps"]
    draft = yaml.safe_load(starting_specs()["toy"].read_text())
    assert thing.ask("check", spec=draft).out.findings[0].needs == ["relaxation.steps"]
    draft["relaxation"]["steps"] = 100
    preview = thing.ask("preview", spec=draft)
    assert [s["stage"] for s in preview.out.values["stages"]] == ["minimise", "relax"]
    assert preview.out.values["stages"][1]["steps"] == 100


def test_design_reports_each_problem_from_the_installed_compiler(ws_ctx, monkeypatch):
    from myrmidon.console import THINGS
    from myrmidon.core.study_spec import CompiledSpec
    from myrmidon.orchestration.spec import starting_specs

    def incomplete(ctx, spec, systems, archived):
        return CompiledSpec(problems=["relaxation.steps: missing", "aim: missing"])

    monkeypatch.setattr("myrmidon.orchestration.spec.compile_spec", incomplete)
    draft = yaml.safe_load(starting_specs()["toy"].read_text())
    draft["relaxation"]["steps"] = 100
    for action in ("check", "preview", "do"):
        answer = THINGS["design"](ws_ctx).ask(action, spec=draft)
        assert [f.needs for f in answer.out.findings] == [["relaxation.steps"], ["aim"]]
