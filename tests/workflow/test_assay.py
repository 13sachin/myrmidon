"""A study worked by a lead session between two independent reviews, through the registry:
scripted lead and critics, simulated runs, a script that runs as the program it is. Nothing
is booked."""

import json

import pytest
from tests.unit.server.agent.test_loop import FakeMessage, FakeToolCall, scripted

from myrmidon.server.agent.assay import LEAD_EPISODE, AssayRunner
from myrmidon.server.agent.transcript import Transcript

QUESTION = "Does protonating the lysine tighten the near-attack geometry?"
COMPARISON = "lys_state_nac"
ARMS = ("prot", "deprot")
FILES = {"topology": "01_input/topol.top", "structure": "01_input/conf.gro"}
FOLLOWUP = {"id": "independent_start", "max_core_h": 1.0,
            "trigger": "one start cannot tell the state's effect from the conformer's"}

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


def calls(tool, **args):
    return FakeMessage(tool_calls=[FakeToolCall(tool, args)])


def states(starts, followup=""):
    """The lead's protocol: both arms run from each of ``starts`` (``followup``: the one
    added under the comparison's allowed follow-up), and their comparison."""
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
                {"id": f"conformer_{s}", "independence": "independent_conformer",
                 "stages": {arm: f"{arm}_{s}" for arm in ARMS},
                 **({"followup": FOLLOWUP["id"]} if s == followup else {})}
                for s in starts], "allowed_followups": [FOLLOWUP]}})


PROPOSES = calls("mandate_write", question=QUESTION, ceiling_core_h=100.0)


def runs(starts):
    return calls("stage_run", stage=f"prot_{starts[0]}", through=f"deprot_{starts[-1]}")


def measures(**nac):
    return calls("script_run", code=ANALYSIS.format(nac=nac), walltime_min=2)


def reports(status, **claim):
    return calls("study_report", claims=[{
        "claim": "protonating the lysine tightens the near-attack geometry",
        "status": status, "comparison": COMPARISON, **claim}])


def says(decision, *issues):
    """A critic's closing answer."""
    return FakeMessage(content=json.dumps({"decision": decision, "issues": list(issues)}))


def test_a_claim_on_one_start_is_sent_back_and_published_as_far_as_its_follow_up_carries_it(
        complex_ctx, tmp_path):
    """The proposal passes its review and the assay ends for the researcher's approval.
    Resumed: one paired start; the referee asks for a revision; the lead takes the
    comparison's one follow-up, both arms from a second conformer, where the contrast
    reverses; the report states the claim as inconclusive and the referee approves it. Of
    the lead's calls only the first report, which called the claim supported, is refused."""
    from tests.conftest import sign

    eps = tmp_path / "eps"
    a = {"prot_a": 0.62, "deprot_a": 0.31}
    done = FakeMessage(content="Done.")
    proposed = AssayRunner(
        "fake", complex_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(states("a"), PROPOSES, done),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    sign(complex_ctx)
    result = AssayRunner(
        "fake", complex_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(
            runs("a"), measures(**a), reports("supported"), done,
            states("ab", followup="b"), runs("b"),
            measures(**a, prot_b=0.30, deprot_b=0.55),
            reports("inconclusive", scope="two conformers, opposite in sign",
                    next_test="both arms from further independent conformers"), done),
        critic_completion_fn=scripted(
            calls("study_open"), says("revise", "the claim rests on one start"),
            says("approve")),
    ).run(QUESTION, resume=True)
    record = json.loads((complex_ctx.workspace.root / "report.json").read_text())
    refused = [e["tool"] for e in Transcript(eps, episode_id=LEAD_EPISODE).events()
               if e["kind"] == "tool_result" and not e["ok"]]
    verdicts = [(v.checkpoint, v.decision)
                for v in proposed.critic_verdicts + result.critic_verdicts]
    assert (proposed.status, proposed.awaits_approval, result.status, refused, verdicts,
            [c["status"] for c in record["claims"]]) == (
        "needs_researcher", True, "completed", ["study_report"],
        [("pre_spend", "approve"), ("post_analysis", "revise"), ("post_analysis", "approve")],
        ["inconclusive"])
