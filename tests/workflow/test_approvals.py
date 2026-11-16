"""A study under the researcher's approval, end to end: prepared, run on the approved system
and values, a crash kept as a deviation, what the gate refuses, and the report reading the
trace."""

import json
from pathlib import Path

import pytest
from tests.conftest import GROMACS_FIXTURES, compiles, sign
from tests.unit.findings_catalog import blocking

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import Completed, Failed

#: a real mdrun log of a run that blew up at its first step
CRASHED = Path(__file__).parents[1] / "fixtures" / "gromacs" / "mdrun_settle_crash.log"

# --- the mandate ------------------------------------------------------------------------


@pytest.fixture
def approved(ws_ctx, solvated):
    """A box of acetone under an approved mandate of two NVT stages at the 300 K the
    researcher decided, the first prepared; the second stage's run crashes."""
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    ws_ctx.backend.outcomes = lambda spec: (
        Failed(CRASHED) if "nvt_again" in str(spec.cwd) else Completed())
    stage = {"kind": "dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 5000}
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", **stage}, {"name": "nvt_again", **stage, "starts_from": "nvt"}],
        # an empty decision ("no restraint define") is met by a file that sets none
        "decisions_yours": [{"said": "300 K", "target": "gromacs.dynamics",
                             "keys": {"ref_t": 300, "define": ""}}]})
    assert written.status == "ready", written.summary
    sign(ws_ctx)
    system = {"structure": solvated["structure"]}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", **system}).ok
    return system


def test_an_approval_given_on_the_persons_channel_is_recorded_against_the_digest_shown(
        ws_ctx, solvated, cli_env):
    """The dialog's yes travels the person's channel with the session's secret; the harness's
    own approve command records it, bound to the digest the view showed."""
    from typer.testing import CliRunner

    from myrmidon.cli import app
    from myrmidon.core import mandate as mandates
    from myrmidon.server.mcp_server import PersonChannel

    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    stage = {"kind": "dynamics", "ensemble": "NVT", "temperature_k": 300, "steps": 5000}
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", **stage}]})
    assert written.status == "ready", written.summary
    ws = ws_ctx.workspace

    def harness(argv):
        ran = CliRunner().invoke(app, [*argv[:1], "--study", str(ws.root), *argv[1:]]
                                 if "--study" not in argv else argv)
        return ran.exit_code, ran.output, ""

    channel = PersonChannel("secret", harness)
    shown = channel.handle({"secret": "secret", "act": "approval"})
    digest = json.loads(shown["stdout"])["digest"]
    done = channel.handle({"secret": "secret", "act": "approve", "study": str(ws.root),
                           "digest": digest, "challenge": shown["challenge"]})
    assert (done["ok"], [a.digest for a in mandates.approvals(ws)]) == (True, [digest])


def _preview(ctx, **params):
    return REGISTRY.call("stage_run", ctx, {"stage": "nvt_again", "preview": True, **params})


def test_a_stage_is_rendered_from_the_input_set_its_kind_names(ws_ctx, approved):
    rendered = [e for e in ws_ctx.workspace.ledger.events() if e.tool == "inputset_apply"][-1]
    assert any(r.startswith("inputset:gromacs.dynamics@v") for r in rendered.knowledge_refs)


def test_a_preview_of_a_stage_that_would_run_books_nothing(ws_ctx, approved):
    from myrmidon.execution.jobs import existing_jobstore

    looked = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True})
    assert looked.ok, looked.summary
    assert existing_jobstore(ws_ctx.workspace) is None


def test_a_preview_sees_the_tools_own_checks_and_books_nothing(ws_ctx, approved):
    from myrmidon.execution.jobs import existing_jobstore

    missing = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "preview": True,
                                                  "inputs": {"tpr": "02_run/none.tpr"}})
    assert any(f.id.startswith("INPUT_MISSING") for f in missing.findings), missing.summary
    assert existing_jobstore(ws_ctx.workspace) is None


def test_a_run_on_the_approved_system_descends_from_it_through_the_ledger(ws_ctx, approved):
    from myrmidon.core import mandate as mandates
    from myrmidon.core.lineage import lineage

    ws = ws_ctx.workspace
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    assert job.ok, job.summary
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert done.ok, done.summary
    confout = next(a for a in done.artifacts if a.role == "structure")
    held = {f.sha256 for f in mandates.holding(ws).system.files}
    verdict = lineage(ws).fits(confout.path, confout.sha256, "structure", held)
    assert (verdict.ok, verdict.reached) == (True, True)


def test_a_run_input_compiled_from_other_coordinates_is_refused_as_another_system(
        ws_ctx, approved):
    ws = ws_ctx.workspace
    other = ws.stage("other") / "conf.gro"
    other.write_text((ws.root / approved["structure"]).read_text().replace(
        "Acetone", "Another", 1) + "\n")
    # compiled from other coordinates, the run input is other bytes
    ws_ctx.process.answer("gromacs", "grompp", writes={
        "-o": "run input from other coordinates\n",
        "-po": GROMACS_FIXTURES / "mdout_2021.6_defaults.mdp",
        "-pp": GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top"})
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again",
                                                   "structure": ws.relpath(other)}).ok
    assert [w.id for w in blocking(_preview(ws_ctx))] == ["MANDATE_SYSTEM"]


def test_a_run_input_no_recorded_call_built_is_refused_as_another_system(ws_ctx, approved):
    ws = ws_ctx.workspace
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **approved})
    assert prepared.ok, prepared.summary
    foreign = ws.stage("elsewhere") / "foreign.tpr"
    foreign.write_text(ws.resolve(prepared.files["tpr"]).read_text() + "   from another study\n")
    # no compile of this study stated what it holds: gmx dump reads it
    ws_ctx.process.answer("gromacs", "dump", stdout=(
        GROMACS_FIXTURES / "dump_s_acetone.out").read_text())
    refused = _preview(ws_ctx, inputs={"tpr": ws.relpath(foreign)})
    assert [w.id for w in blocking(refused)] == ["MANDATE_SYSTEM"], refused.summary


def test_a_render_with_another_value_of_a_decided_key_is_refused(ws_ctx, approved):
    hotter = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **approved,
                                                     "overrides": {"ref_t": 310}})
    assert hotter.ok, hotter.summary
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"})
    assert [w.id for w in blocking(refused)] == ["MANDATE_DECISION"]


def test_a_rendered_file_edited_by_hand_is_held_to_the_decision_on_disk(ws_ctx, approved):
    import re

    ws = ws_ctx.workspace
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **approved})
    assert prepared.ok, prepared.summary
    path = prepared.files["mdp"]
    hand = re.sub(r"(?m)^(ref[-_]t\s*=.*)$", lambda m: m.group(1).replace("300", "310"),
                  ws.resolve(path).read_text())
    edited = REGISTRY.call("file_write", ws_ctx, {"path": path, "content": hand})
    assert edited.ok, edited.summary
    refused = _preview(ws_ctx)
    assert {w.id for w in blocking(refused)} == {"MANDATE_DECISION"}, refused.summary


@pytest.fixture
def traced(ws_ctx, approved):
    """The report of a study whose first stage ran, whose second crashed, and whose second,
    rendered again at another temperature, was refused and then only previewed."""
    import json

    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    REGISTRY.call("job_status", ws_ctx, {"job_id": job.job_id, "wait_seconds": 30})
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **approved}).ok
    crashed = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"})
    REGISTRY.call("job_status", ws_ctx, {"job_id": crashed.job_id, "wait_seconds": 30})
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt_again", **approved,
                                                   "overrides": {"ref_t": 310}}).ok
    assert not REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt_again"}).ok
    _preview(ws_ctx)
    report = REGISTRY.call("study_report", ws_ctx, {})
    assert report.ok, report.summary
    return json.loads((ws_ctx.workspace.root / "report.json").read_text())


def test_the_report_reads_a_failed_run_and_a_refusal_as_deviations(traced):
    """A crash and the gate's refusal are deviations; a preview only looks."""
    assert [(d["kind"], d["stage"], d.get("finding")) for d in traced["deviations"]] == [
        ("failed_job", "nvt_again", None), ("refused", "nvt_again", "MANDATE_DECISION")]


def test_the_report_states_how_far_each_stage_ran(traced):
    stages = {row["stage"]: row for row in traced["stages"]}
    assert (stages["nvt"]["reached"] == stages["nvt"]["target"],
            stages["nvt_again"]["reached"]) == (True, "failed")


def test_a_stage_is_submitted_at_the_step_the_researcher_settled_for_it(ws_ctx, solvated):
    """A step decided on the stage by name is held at the gate on the file written for that
    stage, and the run input compiled with it passes."""
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", "kind": "dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "duration_ps": 10}],
        "decisions_yours": [{"said": "1 fs steps", "target": "nvt", "keys": {"dt": 0.001}}]})
    assert written.status == "ready", written.summary
    sign(ws_ctx)
    prepared = REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt",
                                                       "structure": solvated["structure"]})
    assert prepared.ok, prepared.summary
    assert REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"}).ok


def test_a_key_decided_on_a_stage_that_none_of_its_files_sets_is_refused_at_the_gate(
        ws_ctx, solvated):
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    written = REGISTRY.call("mandate_write", ws_ctx, {
        "question": "Equilibrate the box at 300 K", "ceiling_core_h": 10.0,
        "system_files": [{"path": solvated["structure"], "kind": "structure"},
                         {"path": solvated["topology"], "kind": "topology"}],
        "stages": [{"name": "nvt", "kind": "dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "steps": 5000}],
        "decisions_yours": [{"said": "theirs", "target": "nvt",
                             "keys": {"nstcalcenergy": 50}}]})
    assert written.status == "ready", written.summary
    sign(ws_ctx)
    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "structure": solvated["structure"]})
    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    assert refused.error.code == "MANDATE_DECISION"

