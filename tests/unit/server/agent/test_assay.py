"""A study worked by a lead session between two independent reviews, with scripted models:
no network, no LLM, nothing booked."""

import json
import math
from pathlib import Path

import pytest
from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted

from myrmidon.server.agent.assay import (
    LEAD_EPISODE,
    POST_ANALYSIS_REFEREE_PROMPT,
    PRE_SPEND_CRITIC_PROMPT,
    AssayRunner,
    run_critic,
)
from myrmidon.server.agent.transcript import Transcript, model_calls

PROMPTS = {"pre_spend": PRE_SPEND_CRITIC_PROMPT, "post_analysis": POST_ANALYSIS_REFEREE_PROMPT}
QUESTION = "Does protonating the lysine tighten the near-attack geometry?"


def says(decision, *issues):
    """A critic's closing answer."""
    return FakeMessage(content=json.dumps({"decision": decision, "issues": list(issues)}))


def did(text="Done."):
    """The lead's closing answer of a phase."""
    return FakeMessage(content=text)


def _events(directory: Path, episode_id: str) -> list[dict]:
    return Transcript(directory, episode_id=episode_id).events()


# (the critic's closing answer; the decision read from it; how many issues the verdict
# carries). An answer with no verdict that can be read has not approved, and says so in one
VERDICTS = [
    ('{"decision": "approve", "issues": []}', "approve", 0),
    ('The QM region cuts the ring {see qm_region}.\n```json\n{"decision": "revise", '
     '"issues": ["C4 is outside the QM region", "no matched start"]}\n```', "revise", 2),
    ('{"decision": "needs_researcher", "issues": ["no pKa evidence for LYS"]}',
     "needs_researcher", 1),
    ("The setup looks sound to me.", "revise", 1),
    ('{"decision": "approve", "issues": [', "revise", 1),
    ('{"decision": "accept"}', "revise", 1),
    ('["approve"]', "revise", 1),
    (None, "revise", 1),
]


@pytest.mark.parametrize("answer,decision,issues", VERDICTS)
def test_a_critic_answer_is_read_as_its_verdict_or_as_a_request_to_revise(
        ws_ctx, tmp_path, answer, decision, issues):
    verdict = run_critic("fake", ws_ctx, checkpoint="pre_spend", prompt=QUESTION,
                         completion_fn=scripted(FakeMessage(content=answer)),
                         transcript_dir=tmp_path / "eps")
    assert (verdict.checkpoint, verdict.decision, len(verdict.issues)) \
        == ("pre_spend", decision, issues)


# (each review's decision in order; whether the researcher approves; how the assay ends;
# the lead's phases worked; the checkpoint of each review). One revision a checkpoint
BOUNDS = [
    (["approve", "approve"], True, "completed", 2, ["pre_spend", "post_analysis"]),
    (["revise", "approve", "approve"], True, "completed", 3,
     ["pre_spend", "pre_spend", "post_analysis"]),
    (["revise", "revise"], True, "needs_researcher", 2, ["pre_spend", "pre_spend"]),
    (["needs_researcher"], True, "needs_researcher", 1, ["pre_spend"]),
    (["approve"], False, "stopped", 1, ["pre_spend"]),
    (["approve", "revise", "approve"], True, "completed", 3,
     ["pre_spend", "post_analysis", "post_analysis"]),
    (["approve", "revise", "revise"], True, "needs_researcher", 3,
     ["pre_spend", "post_analysis", "post_analysis"]),
    (["approve", "needs_researcher"], True, "needs_researcher", 2,
     ["pre_spend", "post_analysis"]),
]


@pytest.mark.parametrize("decisions,approved,status,phases,checkpoints", BOUNDS)
def test_a_review_gets_one_revision_and_what_it_still_refuses_goes_to_the_researcher(
        ws_ctx, tmp_path, decisions, approved, status, phases, checkpoints):
    runner = AssayRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps",
        lead_completion_fn=scripted(*[did() for _ in range(phases)]),
        critic_completion_fn=scripted(*[says(d, "an issue") for d in decisions]),
        approve_fn=lambda ws: approved)
    result = runner.run(QUESTION)
    assert result.status == status and len(result.lead_episodes) == phases
    assert [(v.checkpoint, v.decision) for v in result.critic_verdicts] \
        == list(zip(checkpoints, decisions, strict=True))
    assert result.workspace == str(ws_ctx.workspace.root)


def test_a_critic_shares_no_history_with_the_lead_and_reaches_no_tool_that_changes_a_study(
        ws_ctx, tmp_path):
    eps = tmp_path / "eps"
    before = len(list(ws_ctx.workspace.ledger.events()))
    reach = FakeMessage(tool_calls=[
        FakeToolCall("protocol_write", {"stages": []}, "c1"),
        FakeToolCall("stage_run", {"stage": "nvt"}, "c2"),
        FakeToolCall("decision_record", {"category": "analysis"}, "c3")])
    runner = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(did("The proposal is ready."), did("The draft is ready.")),
        critic_completion_fn=scripted(reach, says("approve"), says("approve")))
    result = runner.run(QUESTION)
    assert result.status == "completed"
    first = _events(eps, result.critic_verdicts[0].episode_id)
    assert [(e["tool"], e.get("error")) for e in first if e["kind"] == "tool_call"] == [
        ("protocol_write", "unknown-tool"), ("stage_run", "unknown-tool"),
        ("decision_record", "unknown-tool")]
    assert len(list(ws_ctx.workspace.ledger.events())) == before
    lead = model_calls(_events(eps, LEAD_EPISODE))[-1]["messages"]
    for verdict in result.critic_verdicts:
        opened = model_calls(_events(eps, verdict.episode_id))[0]["messages"]
        assert [m["role"] for m in opened] == ["system", "user"]
        assert opened[0]["content"] == PROMPTS[verdict.checkpoint]
        assert not [m for m in opened if m in lead]
    assert ws_ctx.config.tool_profile == "study"


# --- a comparison replayed through the registry: scripted lead and critics, simulated runs,
# --- a script that runs for real; nothing booked --------------------------------------------

COMPARISON = "lys_state_nac"
ARMS = ("prot", "deprot")
FOLLOWUP = {"id": "independent_start", "kind": "independent_start", "max_core_h": 1.0,
            "trigger": "one start cannot tell the state's effect from the conformer's"}
BRANCH = {"category": "analysis", "subject": f"branch:{COMPARISON}", "by": "model",
          "choice": "independent_start: repeat both arms from conformer_b",
          "basis": {"says": "one paired start leaves the conformer's effect unsampled"}}

#: the lead's analysis: each stage's near-attack fraction recorded as the script's own
#: measurement of that run, and the sampled occupancy of a distance and a polar angle drawn
#: on bins uniform in the angle's cosine, with the measurement and run it shows as evidence
ANALYSIS = """\
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import myrmidon_study
from myrmidon_study.metrics import occupancy_2d

study = myrmidon_study.open()
for stage, fraction in {nac}.items():
    arm, start = stage.split("_")
    study.record_measurement(f"nac_{{arm}}_conformer_{{start}}",
                             {{"mean": fraction, "effective_samples": 20}}, stage=stage,
                             sources=[study.stage(stage)["trajectory"]])
u = (np.arange(240) + 0.5) / 240
sampled = occupancy_2d(3.0 + u, np.degrees(np.arccos(2 * u - 1)), bins=8,
                       y_is_polar_angle_deg=True)
figure, axes = plt.subplots()
axes.pcolormesh(sampled["x_edges"], sampled["cos_theta_edges"], sampled["fraction"].T)
shown = "prot_a"
study.save_figure(figure, "nac_occupancy.png", evidence={{
    "measurements": ["nac_prot_conformer_a"], "run": study.run_id(shown),
    "sources": [study.stage(shown)["trajectory"]]}})
"""


FILES = {"topology": "01_input/topol.top", "structure": "01_input/conf.gro"}
CRASHED = Path(__file__).parents[3] / "fixtures" / "gromacs" / "mdrun_settle_crash.log"


@pytest.fixture
def complex_ctx(ws_ctx):
    """A study holding the protein and ligand (``FILES``), its stages compiling, its booked
    runs simulated, and a script run as the program it is, unconfined."""
    from tests.conftest import GROMACS_FIXTURES, compiles, planted_complex

    from myrmidon.engines import process

    ws_ctx.config.sandbox.mode = "off"
    assert planted_complex(ws_ctx) == FILES
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    engines = ws_ctx.process
    ws_ctx.process = lambda engine, argv, cwd, stdin, env, timeout: (
        process.run(None, engine, argv, cwd, env=env, timeout=timeout) if engine == "script"
        else engines(engine, argv, cwd, stdin, env, timeout))
    return ws_ctx


def approves(ws) -> bool:
    """The researcher's yes to the mandate the study holds."""
    from myrmidon.core import mandate as mandates

    return bool(mandates.record_approval(ws, mandates.read_mandate(ws), approver="researcher",
                                         via="terminal"))


def calls(tool, **args):
    return FakeMessage(tool_calls=[FakeToolCall(tool, args)])


def states(starts, **design):
    """The lead's protocol: both arms run from each of ``starts``, and their comparison."""
    return calls("protocol_write", hamiltonian={"mm": "amber"}, system_files=[
        {"path": FILES["structure"], "kind": "structure"},
        {"path": FILES["topology"], "kind": "topology"}],
        stages=[{"name": f"{arm}_{s}", "kind": "molecular_dynamics", "ensemble": "NVT",
                 "temperature_k": 300, "steps": 500} for s in starts for arm in ARMS],
        comparisons={COMPARISON: {
            "hypothesis": "the protonated lysine holds the substrate in a near-attack "
            "geometry more of the time", "observable": "nac", "arms": list(ARMS),
            "competing_explanation": "the starting conformer, not the lysine's state, sets "
            "the geometry", "matched_starts": [
                {"id": f"conformer_{s}", "stages": {arm: f"{arm}_{s}" for arm in ARMS}}
                for s in starts], **design}})


PROPOSES = calls("mandate_write", question=QUESTION, ceiling_core_h=100.0)


def runs(starts):
    return calls("stage_run", stage=f"prot_{starts[0]}", through=f"deprot_{starts[-1]}")


def measures(**nac):
    return calls("script_run", code=ANALYSIS.format(nac=nac), walltime_min=2)


def reports(status, **claim):
    return calls("study_report", claims=[{
        "claim": "protonating the lysine tightens the near-attack geometry",
        "status": status, "comparison": COMPARISON, **claim}])


def outcomes(directory, tool) -> list[tuple]:
    """(the refusal's code, its reasons) of each call the lead made of ``tool``, in order;
    (None, []) for one that ran."""
    found = []
    for e in _events(directory, LEAD_EPISODE):
        if e["kind"] == "tool_result" and e["tool"] == tool:
            code = (e["obs"].get("error") or {}).get("code")
            found.append((code, [f["details"].get("reason") for f in e["obs"]["findings"]
                                 if f["id"] == code]))
    return found


def reported(ws) -> tuple[str, dict]:
    """(the status of the claim the report states, the comparison's evidence in it)."""
    record = json.loads((ws.root / "report.json").read_text())
    return record["claims"][0]["status"], record["claim_evidence"][COMPARISON]


A = {"prot_a": 0.62, "deprot_a": 0.31}
ALLOWED = {"allowed_followups": [FOLLOWUP]}
OVERSTATES = "CLAIM_OVERSTATES_EVIDENCE"

# (the stage whose run fails; the lead's calls and answers, phase by phase; the critics';
# each review's decision; how each study_report call ended; the status the report states;
# what its evidence for the comparison holds; the follow-up the study records as taken). A
# general claim is published as supported only on independent starts that are complete and
# agree
REPLAYS = [
    # three independent conformers, the protonated arm higher in each
    (None,
     [states("abc"), PROPOSES, did(),
      runs("abc"), measures(**A, prot_b=0.58, deprot_b=0.35, prot_c=0.66, deprot_c=0.30),
      reports("supported"), did()],
     [calls("study_open"), says("approve"),
      calls("file_read", path="report.json"), says("approve")],
     ["approve", "approve"], [(None, [])], "supported",
     {"completed_starts": 3, "independent_starts": 3, "consistent_direction": True,
      "interval_reason": "", "incomplete_starts": []}, ""),
    # one paired start: the referee sends it back, the one follow-up repeats both arms from
    # a second conformer, and there the contrast reverses
    (None,
     [states("a", **ALLOWED), PROPOSES, did(),
      runs("a"), measures(**A), reports("supported"), did(),
      calls("decision_record", **BRANCH), states("ab", **ALLOWED), runs("b"),
      measures(**A, prot_b=0.30, deprot_b=0.55), reports("supported"),
      reports("inconclusive", scope="two conformers, opposite in sign",
              next_test="both arms from further independent conformers"), did()],
     [says("approve"), calls("study_open"), says("revise", "the claim rests on one start"),
      says("approve")],
     ["approve", "revise", "approve"],
     [(OVERSTATES, ["single_paired_start"]), (OVERSTATES, ["start_dependent_direction"]),
      (None, [])], "inconclusive",
     {"completed_starts": 2, "independent_starts": 2, "consistent_direction": False,
      "incomplete_starts": []}, BRANCH["choice"]),
    # a run of one arm fails: its start stays in the count, and the claim is not general
    ("deprot_c",
     [states("abc"), PROPOSES, did(),
      runs("abc"), measures(**A, prot_b=0.58, deprot_b=0.35, prot_c=0.66),
      reports("supported"), reports("under_sampled"), did()],
     [says("approve"), says("approve")],
     ["approve", "approve"], [(OVERSTATES, ["incomplete_comparison"]), (None, [])],
     "under_sampled",
     {"attempted_starts": 3, "completed_starts": 2, "incomplete_starts": ["conformer_c"],
      "failed_runs": ["deprot_c"]}, ""),
]


@pytest.mark.parametrize("fails,lead,critics,decisions,reports_ended,status,held,branch",
                         REPLAYS)
def test_a_comparison_is_reported_as_far_as_its_matched_starts_carry_it(
        complex_ctx, tmp_path, fails, lead, critics, decisions, reports_ended, status, held,
        branch):
    from myrmidon.execution.simulated import Completed, Failed

    ctx, eps = complex_ctx, tmp_path / "eps"
    ctx.backend.outcomes = lambda spec: (
        Failed(CRASHED) if fails and Path(spec.cwd).name.endswith(fails) else Completed())
    result = AssayRunner("fake", ctx, transcript_dir=eps, approve_fn=approves,
                         lead_completion_fn=scripted(*lead),
                         critic_completion_fn=scripted(*critics)).run(QUESTION)
    stated, evidence = reported(ctx.workspace)
    assert (result.status, result.branch_selected,
            [v.decision for v in result.critic_verdicts]) == ("completed", branch, decisions)
    assert (outcomes(eps, "study_report"), stated) == (reports_ended, status)
    assert {code for code, _ in outcomes(eps, "script_run")} == {None}
    assert {k: evidence[k] for k in held} == held
    assert all(math.isfinite(v) for v in evidence["across_start_interval"] or [])
    assert (evidence["across_start_interval"] is None) == bool(evidence["interval_reason"])
    figures = [a["role"] for e in _events(eps, LEAD_EPISODE)
               if e["kind"] == "tool_result" and e["tool"] == "script_run"
               for a in e["obs"]["artifacts"] if a["role"].startswith("figure")]
    assert figures[-2:] == ["figure", "figure_evidence"]


#: a ring carbon bonded to two ring carbons and one hydrogen, as the C4 of an oxidized
#: nicotinamide is, and the substrate carbon a hydride would go to
OXIDIZED_TOP = """\
[ moleculetype ]
MOL 3
[ atoms ]
1 ca 1 MOL C4 1 0.1
2 ca 1 MOL C3 1 -0.1
3 ca 1 MOL C5 1 -0.1
4 ha 1 MOL H4 1 0.1
5 c 1 MOL CS 1 0.0
[ bonds ]
1 2 1
1 3 1
1 4 1
[ system ]
an oxidized ring and a substrate carbon
[ molecules ]
MOL 1
"""
OXIDIZED_GRO = """\
an oxidized ring and a substrate carbon
    5
    1MOL     C4    1   1.000   1.000   1.000
    1MOL     C3    2   1.120   1.070   1.000
    1MOL     C5    3   0.880   1.070   1.000
    1MOL     H4    4   1.000   0.891   1.000
    1MOL     CS    5   1.000   1.000   1.350
   5.00000   5.00000   5.00000
"""


def test_a_hydride_donor_that_holds_no_hydride_stops_the_assay_before_approval(
        ws_ctx, tmp_path):
    from tests.conftest import planted_system

    from myrmidon.core.mandate import approvals
    from myrmidon.core.manifest import Component, Correspondence, Manifest, TemplateAtom
    from myrmidon.execution.jobs import existing_jobstore

    assert planted_system(ws_ctx, Manifest(
        n_atoms=5, closure_verified=True,
        templates={"MOL": [TemplateAtom(name=n, resname="MOL", resnr=1, charge=q) for n, q in (
            ("C4", 0.1), ("C3", -0.1), ("C5", -0.1), ("H4", 0.1), ("CS", 0.0))]},
        components=[Component(id="MOL#1", molecule="MOL", kind="ligand", index=1, start=1,
                              atoms_per_copy=5, charge=0.0)],
        groups={"ligand": ["MOL#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="absent")}),
        OXIDIZED_TOP, OXIDIZED_GRO) == FILES
    eps, ws = tmp_path / "eps", ws_ctx.workspace
    result = AssayRunner(
        "fake", ws_ctx, transcript_dir=eps, approve_fn=approves,
        lead_completion_fn=scripted(
            states("a", roles={"kind": "hydride_transfer", "donor": 1, "acceptor": 5}),
            did("The donor carbon carries no hydride.")),
        critic_completion_fn=scripted(
            calls("study_open"),
            says("needs_researcher", "the cofactor is built in its oxidized form")),
    ).run(QUESTION)
    assert (result.status, [v.decision for v in result.critic_verdicts]) \
        == ("needs_researcher", ["needs_researcher"])
    assert outcomes(eps, "protocol_write") == [
        ("REACTION_ROLE_UNRESOLVED", ["oxidized_or_unsaturated_carbon_donor"])]
    store = existing_jobstore(ws)
    assert (approvals(ws), store.list() if store else []) == ([], [])


def test_a_resumed_assay_carries_on_the_branch_its_study_records_and_takes_no_second(
        complex_ctx, tmp_path):
    ctx, eps = complex_ctx, tmp_path / "eps"
    first = AssayRunner(
        "fake", ctx, transcript_dir=eps, approve_fn=approves,
        lead_completion_fn=scripted(
            states("a", **ALLOWED), PROPOSES, did(),
            runs("a"), measures(**A), calls("decision_record", **BRANCH),
            states("ab", **ALLOWED), did("The follow-up start is added and not yet run.")),
        critic_completion_fn=scripted(
            says("approve"), says("needs_researcher", "the follow-up start has not run")),
    ).run(QUESTION)
    asked = model_calls(_events(eps, LEAD_EPISODE))
    resumed = AssayRunner(
        "fake", ctx, transcript_dir=eps,
        lead_completion_fn=scripted(
            states("abc", **ALLOWED), runs("b"), measures(**A, prot_b=0.30, deprot_b=0.55),
            reports("inconclusive"), did()),
        critic_completion_fn=scripted(says("approve")),
    ).run(QUESTION, resume=True)
    assert (first.status, first.branch_selected) == ("needs_researcher", BRANCH["choice"])
    assert (resumed.status, resumed.branch_selected) == ("completed", BRANCH["choice"])
    assert [v.checkpoint for v in resumed.critic_verdicts] == ["post_analysis"]
    assert outcomes(eps, "protocol_write")[-2:] == [
        (None, []), ("COMPARISON_BRANCH_EXHAUSTED", ["second_followup"])]
    again = model_calls(_events(eps, LEAD_EPISODE))[len(asked)]["messages"]
    assert again[:len(asked[-1]["messages"])] == asked[-1]["messages"]
    assert [m["role"] for m in again[len(asked[-1]["messages"]):]] == ["assistant", "user"]
    stated, evidence = reported(ctx.workspace)
    assert (stated, evidence["completed_starts"], evidence["consistent_direction"]) \
        == ("inconclusive", 2, False)
