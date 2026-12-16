"""A study worked by a lead session between two independent reviews, through the registry:
scripted lead and critics, simulated runs, a script that runs as the program it is. Nothing
is booked."""

import json
from pathlib import Path

import pytest
from tests.unit.server.agent.test_loop import (
    FakeMessage,
    FakeResponse,
    FakeToolCall,
    paging,
    scripted,
)

from myrmidon.server.agent.transcript import Transcript
from myrmidon.server.agent.workflow import LEAD_EPISODE, WorkflowRunner

QUESTION = "Does protonating the lysine tighten the near-attack geometry?"
COMPARISON = "lys_state_nac"
ARMS = ("prot", "deprot")
FILES = {"topology": "01_input/topol.top", "structure": "01_input/conf.gro"}
#: the solute in water both arms of the comparison are run on
SOLVATED = {"topology": "01_input/acetone_equilibrated.top",
            "structure": "01_input/acetone_equilibrated.gro"}
FOLLOWUP = {"id": "independent_start",
            "trigger": "one start cannot tell the state's effect from the conformer's"}

#: the lead's analysis: each stage's near-attack fraction recorded as the script's own
#: measurement of that run under the deliverable the design binds, and the sampled occupancy
#: of a distance and a polar angle drawn on bins uniform in the angle's cosine, saved as the
#: design's three figures, each with the measurement and run it shows as evidence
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
shown = "prot_a"
for name in ("nac_occupancy.png", "nac_landscape.png", "nac_reporter.png"):
    figure, axes = plt.subplots()
    axes.pcolormesh(sampled["x_edges"], sampled["cos_theta_edges"], sampled["fraction"].T)
    study.save_figure(figure, name, evidence={{
        "measurements": ["nac_prot_conformer_a"], "run": study.run_id(shown),
        "sources": [study.stage(shown)["trajectory"]]}})
"""


@pytest.fixture
def complex_ctx(ws_ctx):
    """A study holding a solute in water (``SOLVATED``) with its QM region selected, its
    coupled stages compiling, its booked runs simulated, and a script run as the program
    it is, unconfined."""
    import shutil

    from tests.conftest import ACETONE, GROMACS_FIXTURES, compiles, prepqm_answers

    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines import process

    ws_ctx.config.sandbox.mode = "off"
    held = ws_ctx.workspace.stage("input")
    for name in ("acetone_equilibrated.top", "acetone.itp", "acetone_equilibrated.gro"):
        (held / name).write_text((ACETONE / name).read_text())
    shutil.copytree(ACETONE / "amber03.ff", held / "amber03.ff")
    prepqm_answers(ws_ctx.process, "act_table")
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    assert REGISTRY.call("qm_region", ws_ctx, {
        "topology": SOLVATED["topology"], "coords": SOLVATED["structure"],
        "selections": ["add resname is ACT"], "padding_nm": 0.4}).ok
    engines = ws_ctx.process
    ws_ctx.process = lambda engine, argv, cwd, stdin, env, timeout: (
        process.run(None, engine, argv, cwd, env=env, timeout=timeout) if engine == "script"
        else engines(engine, argv, cwd, stdin, env, timeout))
    return ws_ctx


def calls(tool, **args):
    return FakeMessage(tool_calls=[FakeToolCall(tool, args)])


def states(starts, followup=""):
    """The lead's protocol: both arms run coupled from each of ``starts`` (``followup``:
    the one added under the comparison's allowed follow-up), their comparison, and the
    design that binds each arm of each start to the near-attack fraction a script records
    over that arm's stage."""
    from tests.conftest import QM_HAMILTONIAN, REGION

    cells = [(arm, s) for s in starts for arm in ARMS]
    return calls("protocol_write", hamiltonian=QM_HAMILTONIAN, system_files=[
        {"path": SOLVATED["structure"], "kind": "structure"},
        {"path": SOLVATED["topology"], "kind": "topology"}],
        selections={"solute": {"of": "ligand"}},
        stages=[{"name": f"{arm}_{s}", "kind": "molecular_dynamics", "regime": "qmmm",
                 "ensemble": "NVE", "steps": 10, "qm_region": REGION} for arm, s in cells],
        observables={f"nac_{arm}_conformer_{s}": {"tool": "script_run", "over": f"{arm}_{s}"}
                     for arm, s in cells},
        workflow={"kind": "qmmm", "design": {
            "comparisons": {COMPARISON: {
                "hypothesis": "the protonated lysine holds the substrate in a near-attack "
                "geometry more of the time", "observable": "nac", "arms": list(ARMS),
                "competing_explanation": "the starting conformer, not the lysine's state, sets "
                "the geometry", "matched_starts": [
                    {"id": f"conformer_{s}", "independence": "independent_conformer",
                     "stages": {arm: f"{arm}_{s}" for arm in ARMS},
                     **({"followup": FOLLOWUP["id"]} if s == followup else {})}
                    for s in starts], "allowed_followups": [FOLLOWUP]}},
            "kind": "chemical_state_comparison", "comparison": COMPARISON,
            "bindings": {f"conformer_{s}": {
                arm: {"stage": f"{arm}_{s}", "quantity": "mean",
                      "deliverable": f"nac_{arm}_conformer_{s}"}
                for arm in ARMS} for s in starts}}})


PROPOSES = calls("mandate_write", question=QUESTION, ceiling_core_h=100.0)


def led(*steps):
    """A lead's completion_fn: each step its next message, or what gives that message from
    the history so far."""
    queue = list(steps)

    def fn(model, messages, tools, **kw):
        step = queue.pop(0)
        return FakeResponse(step(messages) if callable(step) else step)

    return fn


def followup_decision(ctx):
    from myrmidon.orchestration.report import execution_digest

    arms = execution_digest(ctx)["claim_evidence"][COMPARISON]["arms"]
    return calls("decision_record", category="protocol", subject=FOLLOWUP["id"],
                 choice=FOLLOWUP["trigger"], basis={
                     "says": "A single paired contrast does not resolve a conformer effect.",
                     "references": [{"kind": "event", "ref": e, "claim": "one paired start"}
                                    for e in sorted({a["event"] for a in arms if a["event"]})]})


#: the lead's answer at the NVE check of the annealing: heat from the annealed structure
PROCEEDS = calls("decision_record", category="protocol", subject="nve_check", by="model",
                 choice="heat from the annealed structure",
                 basis="The annealing's and the check's measurements show it ready to heat.")
#: the lead's claim once every deliverable of the baseline spec is measured
CLAIMS = calls("study_report", claims=[{
    "claim": "the coupled Hamiltonian holds the aspartate as the classical one does",
    "status": "inconclusive", "comparison": "hold", "scope": "one matched start",
    "next_test": "both arms from a further independent start",
    "evidence": {"kind": "contrast", "comparison": "hold"}}])


def measures(**nac):
    return calls("script_run", code=ANALYSIS.format(nac=nac), walltime_min=2)


def reports(status, **claim):
    return calls("study_report", claims=[{
        "claim": "protonating the lysine tightens the near-attack geometry",
        "status": status, "comparison": COMPARISON,
        "evidence": {"kind": "contrast", "comparison": COMPARISON}, **claim}])


def says(decision, *issues):
    """A critic's closing answer."""
    return FakeMessage(content=json.dumps({"decision": decision, "issues": list(issues)}))


def test_a_claim_on_one_start_is_sent_back_and_published_as_far_as_its_follow_up_carries_it(
        complex_ctx, tmp_path):
    """The proposal passes its review and the workflow ends for the researcher's approval.
    Resumed: one paired start; the referee asks for a revision; the lead takes the
    comparison's one follow-up, both arms from a second conformer, where the contrast
    reverses; the report states the claim as inconclusive and the referee approves it. None
    of the lead's calls is refused: the first report, which calls the claim on one start
    supported, is written, and the referee reads it against the starts."""
    from tests.conftest import sign

    eps = tmp_path / "eps"
    a = {"prot_a": 0.62, "deprot_a": 0.31}
    done = FakeMessage(content="Done.")
    proposed = WorkflowRunner(
        "fake", complex_ctx, transcript_dir=eps,
        lead_completion_fn=scripted(calls("skill_lookup", skill="qmmm-simulation"),
                                    states("a"), PROPOSES, done),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    sign(complex_ctx)
    result = WorkflowRunner(
        "fake", complex_ctx, transcript_dir=eps,
        lead_completion_fn=led(
            measures(**a), reports("supported"), done,
            lambda _: followup_decision(complex_ctx), states("ab", followup="b"), done,
            measures(**a, prot_b=0.30, deprot_b=0.55),
            reports("inconclusive", scope="two conformers, opposite in sign",
                    next_test="both arms from further independent conformers"), done),
        critic_completion_fn=scripted(
            calls("study_open"), says("revise", "the claim rests on one start"),
            says("approve")),
    ).run(QUESTION, resume=True)
    assert result.status == "completed", (result.blocker, result.lead_episodes[-1:] and
                                          result.lead_episodes[-1].error)
    record = json.loads((complex_ctx.workspace.root / "report.json").read_text())
    refused = [e["tool"] for e in Transcript(eps, episode_id=LEAD_EPISODE).events()
               if e["kind"] == "tool_result" and not e["ok"]]
    verdicts = [(v.checkpoint, v.decision)
                for v in proposed.critic_verdicts + result.critic_verdicts]
    assert (proposed.status, proposed.awaits_approval, result.status, refused, verdicts,
            [c["status"] for c in record["claims"]]) == (
        "needs_researcher", True, "completed", [],
        [("pre_spend", "approve"), ("post_analysis", "revise"), ("post_analysis", "approve")],
        ["inconclusive"])


def _signed_workflow(ctx, eps, *, fixes=0):
    from tests.conftest import sign

    result = WorkflowRunner(
        "lead", ctx, transcript_dir=eps,
        lead_completion_fn=scripted(calls("skill_lookup", skill="qmmm-simulation"), states("a"),
                                    calls("mandate_write", question=QUESTION, ceiling_core_h=100,
                                          model_fixes=fixes), FakeMessage(content="Proposed.")),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert result.awaits_approval
    sign(ctx)


@pytest.mark.parametrize("diagnose", [False, True], ids=["clean", "operator"])
def test_approved_workflow_executes_without_model_polling(
        complex_ctx, tmp_path, monkeypatch, diagnose):
    from tests.conftest import failing_first

    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.server.endpoints import Endpoint

    ctx, eps = complex_ctx, tmp_path / "sessions"
    _signed_workflow(ctx, eps, fixes=1)
    ctx.workspace = Workspace.open(ctx.workspace.root)
    seen = []
    if diagnose:
        from tests.unit.orchestration.test_pipeline import CRASHED
        ctx.backend.outcomes = failing_first(1, CRASHED)
    monkeypatch.setenv("WORKFLOW_OPERATOR_TEST_KEY", "scripted")
    endpoint = Endpoint(name="operator", api_base="https://operator.invalid/v1",
                        key_env="WORKFLOW_OPERATOR_TEST_KEY", api="openai-completions")

    def operator(model, messages, tools, **kw):
        seen.append((model, kw["api_base"]))
        return FakeResponse(calls("stage_run", stage="prot_a", walltime_min=2))

    def measured(messages):
        jobs = open_jobstore(ctx.workspace).list()
        assert len(jobs) == 2 + diagnose and all(j.meta.get("collected") for j in jobs)
        return measures(prot_a=0.6, deprot_a=0.3)

    result = WorkflowRunner(
        "lead", ctx, transcript_dir=eps, operator_model="diagnostic", operator_endpoint=endpoint,
        operator_completion_fn=operator, lead_completion_fn=led(
            measured, reports("inconclusive", scope="one matched start",
                              next_test="repeat on independent starts"),
            FakeMessage(content="Done")),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert result.status == "completed", (result.blocker, result.lead_episodes[-1:])
    assert seen == [("diagnostic", endpoint.api_base)] * diagnose
    events = Transcript(eps, episode_id=LEAD_EPISODE).events()
    executing = False
    for event in events:
        if event["kind"] == "phase":
            executing = event["phase"] == "execute"
        assert not (executing and event["kind"] == "model_call")
    record = json.loads((ctx.workspace.root / "report.json").read_text())
    assert record["claim_evidence"][COMPARISON]["completed_starts"] == 1
    assert record["claims"][0]["status"] == "inconclusive"


def test_resumed_workflow_preserves_followup_and_scientific_limits(complex_ctx, tmp_path):
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobstore import open_jobstore

    ctx, eps = complex_ctx, tmp_path / "sessions"
    _signed_workflow(ctx, eps)
    done = FakeMessage(content="Done")
    first = {"prot_a": 0.62, "deprot_a": 0.31}

    def interrupt(messages):
        raise KeyboardInterrupt

    stopped = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=led(
        measures(**first), lambda _: followup_decision(ctx), states("ab", followup="b"),
        done, interrupt), critic_completion_fn=scripted()).run(QUESTION, resume=True)
    assert stopped.status == "stopped", stopped.blocker
    initial = [j.job_id for j in open_jobstore(ctx.workspace).list()]
    assert len(initial) == 4
    ctx.workspace = Workspace.open(ctx.workspace.root)
    resumed = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=led(
        measures(**first, prot_b=0.30), reports("inconclusive", scope="one complete matched pair",
            next_test="measure the second conformer's other arm"), done),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION, resume=True)
    assert resumed.status == "completed", resumed.blocker
    record = json.loads((ctx.workspace.root / "report.json").read_text())
    evidence = record["claim_evidence"][COMPARISON]
    assert evidence["completed_starts"] == 1 and evidence["incomplete_starts"] == ["conformer_b"]
    missing = next(a for a in evidence["arms"] if a["stage"] == "deprot_b")
    assert missing["value"] is None and missing["reason"]
    assert record["claims"][0]["status"] == "inconclusive"
    assert [j.job_id for j in open_jobstore(ctx.workspace).list()] == initial


def test_unaffordable_followup_books_neither_arm(complex_ctx, tmp_path):
    from tests.conftest import sign

    from myrmidon.execution.accounting import estimate_core_h
    from myrmidon.execution.jobs import StageRunRequest
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import Completed

    ctx, eps = complex_ctx, tmp_path / "sessions"
    ceiling = 1.15
    ctx.backend.outcomes = lambda spec: Completed(elapsed_s=600)
    done = FakeMessage(content="Done")
    proposed = WorkflowRunner(
        "lead", ctx, transcript_dir=eps,
        lead_completion_fn=scripted(
            calls("skill_lookup", skill="qmmm-simulation"), states("a"),
            calls("mandate_write", question=QUESTION, ceiling_core_h=ceiling), done),
        critic_completion_fn=scripted(says("approve"))).run(QUESTION)
    assert proposed.awaits_approval
    sign(ctx)
    store = open_jobstore(ctx.workspace)
    original = []

    def measured(messages):
        original.extend(job.job_id for job in store.list())
        assert len(original) == 2
        return measures(prot_a=0.62, deprot_a=0.31)

    result = WorkflowRunner(
        "lead", ctx, transcript_dir=eps, lead_completion_fn=led(
            measured, lambda _: followup_decision(ctx), states("ab", followup="b"), done),
        critic_completion_fn=scripted()).run(QUESTION, resume=True)
    assert result.status == "needs_researcher" and result.blocker
    record = result.execution_digest
    assert record["claim_evidence"][COMPARISON]["completed_starts"] == 1
    remaining = ceiling - record["core_h_used"] - record["core_h_in_flight"]
    costs = []
    for arm in ARMS:
        sized = StageRunRequest(stage=f"{arm}_b").sized(ctx)
        assert sized.walltime_min is not None
        costs.append(estimate_core_h(sized.resources(), ctx.config.compute))
    assert 0 < max(costs) <= remaining < sum(costs)
    assert [job.job_id for job in store.list()] == original


#: a zinc site: three residues that each hold a donor atom at the ion, the ion, and one water
SITE_TOP = """\
[ defaults ]
1  2  yes  0.5  0.8333

[ atomtypes ]
CT  6   12.01  0.0  A  0.34  0.46
OS  8   16.00  0.0  A  0.30  0.71
NB  7   14.01  0.0  A  0.33  0.71
ZN  30  65.40  0.0  A  0.20  0.05

[ moleculetype ]
Site  3
[ atoms ]
1  CT  1  ASP  CG   1   0.5  12.01
2  OS  1  ASP  OD1  1  -0.5  16.00
3  CT  2  HIS  CE1  2   0.3  12.01
4  NB  2  HIS  NE2  2  -0.3  14.01
5  CT  3  GLU  CD   3   0.5  12.01
6  OS  3  GLU  OE1  3  -0.5  16.00

[ moleculetype ]
ZN  1
[ atoms ]
1  ZN  1  ZN  ZN  1  2.0  65.40

[ moleculetype ]
SOL  1
[ atoms ]
1  OS  1  SOL  OW  1  0.0  16.00

[ system ]
a zinc site
[ molecules ]
Site  1
ZN    1
SOL   1
"""
#: the site's atoms in order (Å): each residue's carbon behind its donor, the ion, the water
SITE_ATOMS = [("ASP", 1, "CG", (13.3, 10.0, 10.0)), ("ASP", 1, "OD1", (12.0, 10.0, 10.0)),
              ("HIS", 2, "CE1", (10.0, 13.4, 10.0)), ("HIS", 2, "NE2", (10.0, 12.1, 10.0)),
              ("GLU", 3, "CD", (6.5, 10.0, 10.0)), ("GLU", 3, "OE1", (7.8, 10.0, 10.0)),
              ("ZN", 4, "ZN", (10.0, 10.0, 10.0)), ("SOL", 5, "OW", (10.0, 10.0, 12.1))]
SITE_GRO = ("a zinc site\n    8\n" + "".join(
    f"{number:5d}{residue:<5s}{name:>5s}{n + 1:5d}" + "".join(f"{x / 10:8.3f}" for x in at)
    + "\n" for n, (residue, number, name, at) in enumerate(SITE_ATOMS))
    + "   2.00000   2.00000   2.00000\n")
#: how far the water's oxygen sits from the ion in each of the six frames sampled (Å): it
#: leaves the shell for the third and fourth; every other atom stays where it is
WATER_AT = [2.1, 2.2, 4.0, 4.1, 2.2, 2.1]
SHELL_CUTOFF = 2.6
#: the ions' time step of the coupled run (a.u.) and how many of its steps apart frames are
ION_STEP_AU, SAVED_EVERY = 10.0, 100
QM_SITE = {"mm": "amber", "qm": {"method": "blyp_mt"}, "coupling": {"scheme": "mimic"}}
DONORS = {"asp": "OD1", "his": "NE2", "glu": "OE1"}
#: the lead's protocol of the one state: classical conditioning, then the coupled stage its
#: evidence is sampled over; the shell's count and each donor's distance over the coupled
#: stage, and the temperature the conditioning held
ONE_STATE = {
    "hamiltonian": QM_SITE,
    "system_files": [{"path": FILES["structure"], "kind": "structure"},
                     {"path": FILES["topology"], "kind": "topology"}],
    "stages": [
        {"name": "settle", "kind": "molecular_dynamics", "ensemble": "NVT",
         "temperature_k": 300, "steps": 500},
        {"name": "bound", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
         "temperature_k": 300, "steps": 500, "starts_from": "settle",
         "qm_region": {"components": ["ion"], "charge": 2}}],
    "observables": {
        "shell": {"property": "coordination_number", "target": "ion", "reference": "pocket",
                  "cutoff_angstrom": SHELL_CUTOFF, "over": "bound"},
        "donors": {"property": "pair_distance", "over": "bound", "pairs": {
            **{donor: [{"of": "protein", "name": name}, {"of": "ion", "name": "ZN"}]
               for donor, name in DONORS.items()},
            "water": [{"of": "water", "name": "OW"}, {"of": "ion", "name": "ZN"}]}},
        "settling_temperature": {"property": "temperature", "over": "settle"}},
    "workflow": {"kind": "qmmm", "design": {
        "kind": "single_state", "state": "zinc_bound", "production": ["bound"],
        "primary": [{"stage": "bound", "deliverable": "shell"}]}}}

#: the lead's analysis of the one state: the measured deliverables it is handed, the shell
#: count's standard trace, the water's distance as measured, and how much of the run each
#: donor spends within the shell's cutoff, recorded as the script's own measurement
SHELL_ANALYSIS = """\
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import myrmidon_study

study = myrmidon_study.open()
held = study.deliverables()
study.plot_deliverable("shell", filename="shell.png")
study.plot_deliverable("donors", "water", filename="water.png")
within = {{donor: float(np.mean(study.deliverable_series("donors", donor).values < {cutoff}))
          for donor in sorted(held["donors"]["quantities"])}}
trajectory = study.stage("bound")["trajectory"]
study.record_measurement("donor_occupancy", within, stage="bound", sources=[trajectory])
figure, axes = plt.subplots()
axes.bar(list(within), list(within.values()))
study.save_figure(figure, "occupancy.png", evidence={{
    "measurements": ["donor_occupancy"], "run": study.run_id("bound"),
    "sources": [trajectory]}})
count = study.deliverable_series("shell")
study.record(measured=sorted(name for name, entry in held.items() if entry["available"]),
             count=count.values, unit=count.unit, within=within, held=held)
"""


@pytest.fixture
def site_ctx(ws_ctx):
    """A study holding the zinc site (``FILES``) with its manifest, and a script run as the
    program it is, unconfined; no engine is called."""
    return _site(ws_ctx)


@pytest.fixture
def deposited_site_ctx(ws_ctx):
    """The zinc site, each residue labelled as chain A of a deposit numbers it."""
    return _site(ws_ctx, deposited=True)


def _site(ws_ctx, deposited=False):
    from tests.conftest import planted_system

    from myrmidon.core.manifest import (
        Capability,
        Component,
        Correspondence,
        Manifest,
        ResidueLabel,
        TemplateAtom,
    )
    from myrmidon.engines import process

    def atoms(residue):
        return [TemplateAtom(name=name, resname=held, resnr=number)
                for held, number, name, _ in SITE_ATOMS if held == residue]

    ws_ctx.config.sandbox.mode = "off"
    assert planted_system(ws_ctx, Manifest(
        n_atoms=8, closure_verified=True,
        templates={"Site": atoms("ASP") + atoms("HIS") + atoms("GLU"), "ZN": atoms("ZN"),
                   "SOL": atoms("SOL")},
        components=[
            Component(id="Site#1", molecule="Site", kind="protein", index=1, start=1,
                      atoms_per_copy=6, charge=0.0, residues=[
                          ResidueLabel(offset=2 * n, resname=name, number=n + 1,
                                       label=f"A:{name}{n + 1}" if deposited else None)
                          for n, name in enumerate(("ASP", "HIS", "GLU"))]),
            Component(id="ZN#1", molecule="ZN", kind="ion", index=1, start=7,
                      atoms_per_copy=1, charge=2.0,
                      residues=[ResidueLabel(offset=0, resname="ZN", number=4,
                                             label="A:ZN4" if deposited else None)]),
            Component(id="SOL#1", molecule="SOL", kind="water", index=1, start=8,
                      atoms_per_copy=1, charge=0.0,
                      residues=[ResidueLabel(offset=0, resname="SOL", number=5,
                                             label="A:HOH5" if deposited else None)])],
        groups={"protein": ["Site#1"], "ion": ["ZN#1"], "water": ["SOL#1"],
                "pocket": ["Site#1", "SOL#1"]},
        correspondence={"structure": Correspondence(status="verified"),
                        "deposit": Correspondence(status="verified" if deposited
                                                  else "absent")},
        capabilities={"gromacs:forcefield": Capability(context={}, value="amber03")}),
        SITE_TOP, SITE_GRO) == FILES
    engines = ws_ctx.process
    ws_ctx.process = lambda engine, argv, cwd, stdin, env, timeout: (
        process.run(None, engine, argv, cwd, env=env, timeout=timeout) if engine == "script"
        else engines(engine, argv, cwd, stdin, env, timeout))
    return ws_ctx


def sampled(ctx) -> None:
    """The collected runs of the one state's stages as runs leave them. The conditioning
    wrote the energies a simulated run states. The coupled stage was prepared on the site's
    structure, its run input recording the topology it was compiled from, and wrote a
    trajectory of the site with the water ``WATER_AT`` from the ion along z, its frames
    ``SAVED_EVERY`` steps apart and timed by the log beside them."""
    import MDAnalysis as mda
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines import synthetic
    from myrmidon.engines.gromacs.run import write_sidecar

    ws = ctx.workspace
    planted_segments(ctx, "settle", [{"energy": ("settle/ener.edr", "energies of settle")}])
    synthetic.mark(ws.root / "settle/ener.edr", time_ps=[0.0, 1.0, 2.0],
                   terms={"Temperature": [296.0, 301.0, 300.0]})
    where = ws.root / "bound"
    where.mkdir()
    (where / "run.tpr").write_bytes(b"run input of the coupled stage")
    write_sidecar(where / "run.tpr", written_by="stage_prepare", preprocessed=FILES["topology"],
                  layout="verified", manifest=read_protocol(ws).system.manifest.digest)
    site = mda.Universe(str(ws.root / FILES["structure"]))
    with mda.Writer(str(where / "traj.trr"), n_atoms=len(site.atoms)) as written:
        for n, distance in enumerate(WATER_AT):
            site.atoms[-1].position = (10.0, 10.0, 10.0 + distance)
            site.trajectory.ts.data["step"] = n * SAVED_EVERY
            written.write(site.atoms)
    (where / "cpmd.out").write_text(f" TIME STEP FOR IONS: {ION_STEP_AU:12.6f}\n")
    structure = ArtifactRef.from_path(ws.root / FILES["structure"], "structure", root=ws.root)
    ws.ledger.append(ProvenanceEvent(tool="stage_prepare", params={"stage": "bound"},
                                     inputs=[structure], knowledge_refs=["stage:bound"]))
    submitted = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", params={"stage": "bound"}, knowledge_refs=["stage:bound"],
        inputs=[ArtifactRef.from_path(where / "run.tpr", "tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", knowledge_refs=[f"collects:{submitted}"],
        outputs=[ArtifactRef.from_path(where / "traj.trr", "trajectory", root=ws.root)]))


def held_back(obs) -> list[tuple]:
    """What holds a refused report: (the finding, its reason or the figure roles it lacks)."""
    return [(f.id, f.details.get("reason", f.details.get("missing")))
            for f in obs.findings if f.severity == "block"]


#: a researcher's spec of the zinc site, its labels as the deposit numbers its residues
SITE_SPEC = {
    "schema": 2, "aim": "How many protein donors hold the zinc?",
    "system": {"source": {"files": FILES}, "model": {"force_field": "amber03"},
               "states": {"A:ZN4": {"charge": 2}}, "conditions": {"temperature_k": 300}},
    "design": {"kind": "qmmm", "state": "zinc_bound", "primary": "shell",
               "site": {"metal": "A:ZN4", "residues": ["A:ASP1", "A:HIS2", "A:GLU3"]}},
    "method": {"preset": "blyp_mt", "region": {"hetero": ["A:ZN4"]}},
    "sampling": {"classical": {"equilibration_ps": 1, "timestep_fs": 1},
                 "coupled": {"production_ps": 0.0024}},
    "measure": {"shell": {"quantity": "coordination_number", "of": "A:ZN4",
                          "candidates": {"groups": ["pocket"]}, "over": "coupled_production",
                          "distance": {"cutoff_angstrom": SHELL_CUTOFF}}},
    "overrides": {"minimise": {"emtol": 500}},
    "budget": {"ceiling_core_h": 100},
    "locks": [{"field": "sampling.coupled.production_ps", "said": "this window, as I chose it"},
              {"field": "system.conditions.temperature_k", "said": "body temperature"}]}


def test_a_spec_whose_estimate_its_ceiling_cannot_fund_stops_for_the_researcher_unreviewed(
        deposited_site_ctx, tmp_path):
    """A spec whose mandate is estimated at more than its budget's ceiling is built to its
    mandate and stopped there for the researcher, both figures named, before any critic
    reads it; the approval surface holds it blocked for the same reason."""
    import yaml

    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.protocol import compiled

    ctx, path = deposited_site_ctx, tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({**SITE_SPEC, "budget": {"ceiling_core_h": 0.001}}))
    result = WorkflowRunner("lead", ctx, transcript_dir=tmp_path / "sessions",
                            lead_completion_fn=scripted(), critic_completion_fn=scripted(),
                            spec=path).run(SITE_SPEC["aim"])
    ws = ctx.workspace
    mandate = mandates.read_mandate(ws)
    shown = mandates.view(ws, mandate, compiled(ctx, read_protocol(ws), mandate.locks))
    figures = (f"{shown['estimate_core_h']:g} core-h", f"{shown['ceiling_core_h']:g} core-h")
    assert (result.status, result.critic_verdicts, shown["estimate_core_h"] > 0.001,
            "production" in shown["unmeasured"]) == ("needs_researcher", [], True, True)
    assert [all(f in why for f in figures) for why in (result.blocker, shown["blocked"])] == [
        True, True]


def _reviewed_spec(ctx, path, eps, verdict):
    """A study built from the zinc site's spec, its proposal reviewed by a critic giving
    ``verdict``; the approval view of its mandate."""
    import yaml

    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.protocol import compiled

    path.write_text(yaml.safe_dump(SITE_SPEC))
    WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                   critic_completion_fn=scripted(verdict), spec=path).run(SITE_SPEC["aim"])
    ws = ctx.workspace
    mandate = mandates.read_mandate(ws)
    return mandates.view(ws, mandate, compiled(ctx, read_protocol(ws), mandate.locks))


# (the critic's verdict on the proposal; the decision and findings the approval shows;
# whether it holds the approval back). A spec's study is approved on its proposal's review:
# one that asks for changes blocks it until the researcher answers it
@pytest.mark.parametrize("verdict,decision,findings,blocked", [
    (says("approve"), "approve", [], False),
    (says("revise", "the shell cutoff misses the second sphere"), "revise",
     ["the shell cutoff misses the second sphere"], True),
])
def test_the_approval_shows_the_proposal_s_review_and_holds_until_it_passes(
        deposited_site_ctx, tmp_path, verdict, decision, findings, blocked):
    shown = _reviewed_spec(deposited_site_ctx, tmp_path / "spec.yaml", tmp_path / "eps", verdict)
    assert (shown["review"]["decision"], shown["review"]["findings"],
            bool(shown["blocked"])) == (decision, findings, blocked)


def test_a_researcher_proceeds_past_a_review_s_findings_only_by_accepting_them(
        deposited_site_ctx, tmp_path, monkeypatch):
    """Approved over a review that asked for changes, the workflow run on stays stopped on
    the review, asking no model. Approved accepting its findings for a reason, it carries
    on to execute the study, and the report lists the findings as the researcher's."""
    from tests.conftest import sign
    from tests.unit.server.agent.test_workflow import did

    from myrmidon.cli.loop import _approve_mandate
    from myrmidon.core import mandate as mandates
    from myrmidon.orchestration import pipeline
    from myrmidon.orchestration.report import mandate_report

    ctx, eps = deposited_site_ctx, tmp_path / "eps"
    _reviewed_spec(ctx, tmp_path / "spec.yaml", eps, says("revise", "one start is too few"))
    sign(ctx)
    held = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                          critic_completion_fn=scripted()).run(SITE_SPEC["aim"], resume=True)
    _approve_mandate(ctx, digest="", show=False, as_json=True, yes=True, via="terminal",
                     approver="researcher", accept_review="one start is the pilot's design")
    monkeypatch.setattr(pipeline, "advance", lambda *a, **k: pipeline.Advance("complete"))
    sent, answer = [], scripted(did())

    def lead(model, messages, tools, **kwargs):
        sent.append(messages[-1]["content"])
        return answer(model, messages, tools, **kwargs)

    WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=lead,
                   critic_completion_fn=scripted(says("approve"))
                   ).run(SITE_SPEC["aim"], resume=True)
    ws = ctx.workspace
    mandate = mandates.read_mandate(ws)
    accepted = mandates.proposal_review(ws, mandate)["accepted"]
    # the lead's first request after the approval states the finding and the reason given
    assert "one start is too few" in sent[0] and accepted["reason"] in sent[0]
    phases = [e["phase"] for e in Transcript(eps, episode_id=LEAD_EPISODE).events()
              if e["kind"] == "phase"]
    decisions = mandate_report(ctx, mandate)[0]["decisions"]
    assert (held.status, held.lead_episodes, held.critic_verdicts) == (
        "needs_researcher", [], [])
    assert (accepted["reason"], "execute" in phases,
            any(accepted["event"] in line for line in decisions)) == (
        "one start is the pilot's design", True, True)


# (whether the study's protocol states a criteria set). A study compiled with none has the
# digest it had before the evidence could bind one, and a review of it digested with the
# criteria bound as null, as such a study was for a while, still counts as of it
@pytest.mark.parametrize("criteria", [False, True])
def test_a_study_without_criteria_keeps_its_digest_and_a_review_digested_with_none_stated(
        deposited_site_ctx, tmp_path, monkeypatch, criteria):
    import hashlib

    from myrmidon.core import mandate as mandates
    from myrmidon.orchestration import spec as specs
    from myrmidon.orchestration.report import review_digests, review_snapshot

    def digest(evidence):
        return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()

    if not criteria:
        monkeypatch.setattr(specs, "criteria_source", lambda spec, preferred=None: ("", ""))
    ctx = deposited_site_ctx
    _reviewed_spec(ctx, tmp_path / "spec.yaml", tmp_path / "eps",
                   says("revise", "one start is too few"))
    ws = ctx.workspace
    mandate = mandates.read_mandate(ws)
    snapshot = review_snapshot(ctx, "pre_spend")
    shape = {k: snapshot["evidence"][k]
             for k in ("checkpoint", "protocol_sha256", "mandate_digest", "design")}
    mandates.record_review(ws, decision="revise", issues=["one start is too few"],
                           digest=digest(snapshot["evidence"] | {"criteria": None}))
    mandates.accept_review(ws, mandates.proposal_review(ws, mandate),
                           reason="one start is the pilot's design", approver="researcher")
    assert (snapshot["digest"] == digest(shape), snapshot["criteria"] is not None,
            mandates.review_accepted(ws, mandate, *review_digests(snapshot))) == (
        not criteria, criteria, not criteria)


def test_a_spec_is_built_reviewed_and_stopped_for_the_approval_that_pins_it(
        deposited_site_ctx, tmp_path):
    """A hand-written spec carried to its approval with no model writing the mandate: the
    workflow builds the study the spec states, a fresh critic reviews it, and it stops for
    the researcher. The mandate asks the spec's aim; its locks are the spec's (the
    production length in the researcher's words, the step on each template of the
    classical dynamics, the override on its stage, which the stage's engine input takes);
    the spec revision is archived and pinned, so an edit to it lifts the approval. Changing
    the aim and a lock's words alone changes nothing that is built, run or measured, and the
    spec stating kind qmmm for site compiles alike, its system description aside. A
    coupled stage's length stated by its name compiles to its steps and is held by its lock,
    the stages not stated keep the protocol's, and a name the protocol lacks is refused. The
    protocol carries the criteria set the template names, resolved with its digest; a value
    the study states changes the digest and leaves what is simulated as it is; each criterion
    governs the claims and stages its set attaches it to."""
    import yaml
    from tests.conftest import sign

    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution.stage import compile_stage
    from myrmidon.knowledge.methods import MethodStore, TemplateStore, methods_for, templates_for
    from myrmidon.orchestration.spec import (
        compile_spec,
        pinned_spec,
        spec_problems,
    )
    from myrmidon.workflows.qmmm import SPEC
    from myrmidon.workflows.qmmm.compile import coupled_stages

    ctx, path = deposited_site_ctx, tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(SITE_SPEC))
    result = WorkflowRunner("lead", ctx, transcript_dir=tmp_path / "sessions",
                            lead_completion_fn=scripted(),
                            critic_completion_fn=scripted(says("approve")),
                            spec=path).run(SITE_SPEC["aim"])
    ws = ctx.workspace
    mandate, spec = mandates.read_mandate(ws), SPEC.model_validate(SITE_SPEC)
    archived, pinned = pinned_spec(ws)
    held = {(rule.target, json.dumps(rule.locks), json.dumps(rule.keys)): rule.said
            for rule in mandate.locks}
    protocol = read_protocol(ws)
    minimise = protocol.stage("minimise").model_dump(mode="json")
    (template,) = templates_for(minimise, TemplateStore.builtin(), "gromacs")
    compiled = compile_stage(protocol, "minimise", template, templates=TemplateStore.builtin(),
                             methods=methods_for(protocol, MethodStore.builtin()),
                             rules=mandate.locks)
    built = {k: v for k, v in yaml.safe_load(path.read_text()).items()}
    files = {f.kind: f.path for f in protocol.system.files}
    reworded = SPEC.model_validate({**built, "aim": "another question", "locks": [
        {**SITE_SPEC["locks"][0], "said": "other words"}, *SITE_SPEC["locks"][1:]]})

    def decided(spec):
        out = compile_spec(ctx, spec, {"": files}, archived)
        return out.protocol, [{k: v for k, v in lock.items() if k != "said"}
                              for lock in out.mandate["locks"]], out.mandate["ceiling_core_h"]

    sign(ctx)
    (ws.root / archived).write_text(path.read_text() + "\n# edited\n")
    assert (result.status, result.awaits_approval, result.lead_episodes,
            [v.decision for v in result.critic_verdicts]) == (
        "needs_researcher", True, [], ["approve"])
    assert (mandate.question, mandate.ceiling_core_h, pinned, archived in [
        p.path for p in mandate.system_pins]) == (SITE_SPEC["aim"], 100, spec, True)
    assert {("*", '{"production.duration_ps": 0.0024}', "{}"): "this window, as I chose it",
            ("gromacs.molecular_dynamics", "{}", '{"dt": 0.001}'):
                "sampling.classical.timestep_fs = 1",
            ("minimise", "{}", '{"emtol": 500}'): "overrides.minimise"}.items() <= held.items()
    assert (float(compiled.values["emtol"]), compiled.origin["emtol"]) == (
        500.0, "mandate:overrides.minimise")
    assert decided(reworded) == decided(spec)
    as_qmmm = SPEC.model_validate({**built, "design": {**built["design"], "kind": "qmmm"}})
    undescribed = [({k: v for k, v in protocol.items() if k != "system_description"}, *rest)
                   for protocol, *rest in (decided(as_qmmm), decided(spec))]
    assert undescribed[0] == undescribed[1]
    lengths = {**built, "locks": [*built["locks"], {"field": "sampling.coupled.stages.anneal",
                                                    "said": "thirty steps"}],
               "sampling": {**built["sampling"], "classical": {
                   **built["sampling"]["classical"], "restrained_nvt_ps": 7}, "coupled": {
                   **built["sampling"]["coupled"],
                   "stages": {"anneal": {"steps": 30, "annealing_factor": 0.99}}}}}
    stated, stated_locks, _ = decided(SPEC.model_validate(lengths))
    steps = {stage["name"]: stage.get("steps") for stage in stated["stages"]}
    held = {stage["name"]: [stage.get("duration_ps"), bool(stage.get("restraints"))]
            for stage in stated["stages"] if stage["name"].startswith("equilibrate")}
    factor = next(s["annealing_factor"] for s in stated["stages"] if s["name"] == "anneal")
    lengths["sampling"]["coupled"]["stages"]["annealing"] = {"steps": 30}
    assert held["equilibrate_nvt"] == [7, True] and held["equilibrate"][1] is False
    assert held["equilibrate_npt"] == [100, True]
    assert (steps["anneal"], factor, steps["nve_check"],
            {"locks": {"anneal.steps": 30, "anneal.annealing_factor": 0.99}} in stated_locks,
            [p.split(": ")[0] for p in spec_problems(SPEC.model_validate(lengths))]) == (
        30, 0.99, coupled_stages()["nve_check"].steps, True, ["sampling.coupled.stages.annealing"])
    assert {key for rule in mandate.locks for key in rule.locks
            if key.endswith(".temperature_k")} == {f"{s.name}.temperature_k"
                                                   for s in protocol.stages if s.temperature_k}
    valued = decided(SPEC.model_validate(
        {**built, "criteria": {"overrides": {"min_effective_samples": 20}}}))[0]["criteria"]
    assert (protocol.criteria.name, protocol.criteria.digest,
            valued["criteria"]["min_effective_samples"]["value"],
            valued["digest"] != protocol.criteria.digest,
            protocol.model_copy(update={"criteria": None}).simulation_digest()) == (
        "qmmm-reporting", protocol.criteria.computed_digest(), 20, True,
        protocol.simulation_digest())
    assert [sorted(protocol.criteria.governing(protocol.stage(name), claim)) for name, claim in (
        ("production", ""), ("heat", ""), ("nve_check", ""), ("equilibrate", ""),
        (None, "contrast"))] == [["qm_temperature"], [], [], [], [
            "min_effective_samples", "min_independent_starts", "start_sign_agreement",
            "window_match_fraction"]]
    assert mandates.pinned_changes(ws, mandate) == [archived]


#: the zinc site as a deposit gives it: its residues on chain A, the zinc and a crystal water
#: after them, and one benzamidine copy to split out
DEPOSIT = "01_input/deposit.pdb"
DEPOSIT_ATOMS = [*SITE_ATOMS[:6], ("ZN", 4, "ZN", (10.0, 10.0, 10.0)),
                 ("HOH", 5, "O", (10.0, 10.0, 12.1)), ("BEN", 6, "C1", (16.0, 10.0, 10.0)),
                 ("BEN", 6, "N1", (17.0, 10.7, 10.0)), ("BEN", 6, "N2", (17.0, 9.3, 10.0))]
DEPOSIT_PDB = "".join(
    ("ATOM  " if residue in ("ASP", "HIS", "GLU") else "HETATM")
    + f"{n:5d} {name:<4} {residue:>3} A{number:4d}    " + "".join(f"{x:8.3f}" for x in at)
    + f"  1.00  0.00          {name if name == 'ZN' else name[0]:>2}\n"
    for n, (residue, number, name, at) in enumerate(DEPOSIT_ATOMS, 1)) + "END\n"
#: the zinc site's spec built from the deposit: the histidine in its epsilon form, the
#: benzamidine kept as the molecule to parametrise
DEPOSIT_SPEC = {**SITE_SPEC, "system": {
    "source": {"structure": DEPOSIT},
    "keep": {"chains": ["A"], "hetero": ["A:ZN4"], "waters": ["A:HOH5"], "ligands": ["A:BEN6"]},
    "states": {"A:ZN4": {"charge": 2}, "A:HIS2": {"form": "HIE"},
               "A:BEN6": {"smiles": "NC(=[NH2+])c1ccccc1", "net_charge": 1,
                          "atom_types": "gaff2", "charge_method": "bcc"}},
    "model": {"force_field": "amber03", "water": "tip3p", "box": {"clearance_nm": 1.0}},
    "conditions": {"temperature_k": 300}}}
BUILD_STEPS = ("structure_select", "ligand_parametrize", "system_build")


# (whether the ligand's charges fit the session or were submitted as a job; per build of
# the spec, then again, then revised to leave the histidine as deposited: whether it is
# ready or the step it stopped at, the steps reused, the steps run, the fields it names)
LIGAND_STATE = {"system.states.A:BEN6"}


@pytest.mark.parametrize("submitted, builds", [
    (False, [("ready", [], list(BUILD_STEPS), set()), ("ready", list(BUILD_STEPS), [], set()),
             ("ready", ["ligand_parametrize"], ["structure_select", "system_build"], set())]),
    (True, [("ligand_parametrize", [], list(BUILD_STEPS[:2]), LIGAND_STATE),
            ("ligand_parametrize", ["structure_select"], ["ligand_parametrize"], LIGAND_STATE),
            ("ligand_parametrize", [], list(BUILD_STEPS[:2]), LIGAND_STATE)]),
], ids=["in_session", "submitted"])
def test_a_deposit_spec_is_built_through_its_recorded_steps_and_rebuilt_only_where_it_changed(
        deposited_site_ctx, monkeypatch, submitted, builds):
    """A spec of a deposit is selected, its ligand split out and parametrised, and built to
    the mandate. Built again, each recorded step whose values and files are unchanged is
    reused and none is run; a revision that empties the residue forms selects and builds
    again rather than taking the system built in the histidine's other form. A ligand whose
    charges were submitted as a job stops the build at its parameters, named by its state,
    each time it is built until they are stated: the job wrote nothing to reuse."""
    import copy

    import httpx
    import yaml

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.manifest import manifest_location, read_manifest, write_atomically
    from myrmidon.core.observation import Observation
    from myrmidon.engines.facts import data_dir_of
    from myrmidon.engines.gromacs.manifest import stamped
    from myrmidon.engines.structure.prepare import residue_map_file
    from myrmidon.execution import jobs
    from myrmidon.orchestration.spec import build_spec
    from myrmidon.workflows.qmmm import SPEC

    ctx = deposited_site_ctx
    ws = ctx.workspace
    (ws.root / DEPOSIT).write_text(DEPOSIT_PDB)

    def written(path, role, text=None):
        if text is not None:
            path.write_text(text)
        return ArtifactRef.from_path(path, role, root=ws.root)

    def parametrise(ctx, params):
        if submitted:
            return Observation(ok=True, summary="submitted", job_id="ligand-charges")
        where = ws.stage("ligand")
        return Observation(ok=True, summary="parametrised", artifacts=[
            written(where / f"BEN{suffix}", role, f"{role} of the ligand\n")
            for role, suffix in (("structure", ".gro"), ("itp", ".itp"),
                                 ("topology", ".top"), ("position_restraints", "_posre.itp"))])

    def build(ctx, params):
        """The site's system with an index, its manifest sealed over the files it is read
        from now (the selection's residue map among them) as the build's reading seals it."""
        files = {kind: ws.root / path for kind, path in FILES.items()}
        files["index"] = ws.stage("input") / "index.ndx"
        files["index"].write_text("[ System ]\n1 2 3 4 5 6 7 8\n")
        out = manifest_location(ws, files["topology"])
        held = residue_map_file(ws.root, files["topology"])
        write_atomically(out, stamped(ctx, read_manifest(out), files, data_dir_of(ctx.engines),
                                      residue_map=(held, None) if held else None))
        return Observation(ok=True, summary="built",
                           artifacts=[written(path, role) for role, path in files.items()])

    def offline(url, *args, **kwargs):
        raise httpx.ConnectError(f"no network: {url}")

    engine = type("Engine", (), {"parametrize_ligand": staticmethod(parametrise),
                                 "charge_walltime": staticmethod(lambda ctx, params: (5, "")),
                                 "build_system": staticmethod(build)})
    monkeypatch.setattr(jobs, "adapter_with", lambda capability: engine if capability in (
        "parametrize_ligand", "charge_walltime", "build_system") else None)
    monkeypatch.setattr(httpx, "get", offline)
    revised = copy.deepcopy(DEPOSIT_SPEC)
    del revised["system"]["states"]["A:HIS2"]

    def built(data):
        before = len(list(ws.ledger.events()))
        result = build_spec(ctx, SPEC.model_validate(data), yaml.safe_dump(data))
        ran = [e.tool for e in list(ws.ledger.events())[before:] if e.tool in BUILD_STEPS]
        return (result.step, result.reused, ran, {p.split(": ")[0] for p in result.problems})

    assert [built(DEPOSIT_SPEC), built(DEPOSIT_SPEC), built(revised)] == builds


#: the zinc site's donor held under the coupled and the classical Hamiltonian, the coupled
#: production writing the frames a reference calculation reads for a later calibration
BASELINE_SPEC = {
    **SITE_SPEC, "aim": "Does polarisation shorten the aspartate's hold on the zinc?",
    "design": {"kind": "qmmm", "mode": "classical_baseline", "arms": ["qmmm", "mm"],
               "primary": "hold", "hypothesis": "polarisation shortens the bond",
               "expected_sign": "negative",
               "competing_explanation": "one conformer's fluctuation spans the difference"},
    "sampling": {"classical": {"equilibration_ps": 1, "production_ps": 2},
                 "coupled": {"production_ps": 0.0024, "reference_frames": 3}},
    "measure": {"hold": {"quantity": "pair_distance", "over": "each_arm",
                         "pairs": {"od1": ["A:ASP1:OD1", "A:ZN4:ZN"]}},
                "donors": {"quantity": "donor_occupancy", "of": "A:ZN4:ZN", "over": "each_arm",
                           "candidates": {"element": "O", "groups": ["pocket"]},
                           "identity": "atom", "distance": {"cutoff_angstrom": SHELL_CUTOFF}}},
    "budget": {"ceiling_core_h": 100, "reruns": 2, "model_fixes": 1}}

#: the lead's figures: each arm's primary measurement and one donor's occupancy, drawn from
#: the measured data
def ran(ctx) -> None:
    """Every stage of the protocol run and collected as a run leaves it: a stage measured
    over wrote a trajectory of the site with the water ``WATER_AT`` from the ion along z
    (and, coupled, the CPMD output that times it), prepared on the site's structure; every
    other stage, its log."""
    import MDAnalysis as mda
    from tests.conftest import planted_segments

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol
    from myrmidon.engines.gromacs.run import write_sidecar

    ws = ctx.workspace
    protocol = read_protocol(ws)
    measured = {o.over for o in protocol.observables.values()}
    for stage in protocol.stages:
        if stage.name not in measured:
            planted_segments(ctx, stage.name, [{"log": (f"{stage.name}/md.log", "ran\n")}])
            continue
        where = ws.root / stage.name
        where.mkdir()
        (where / "run.tpr").write_bytes(f"run input of {stage.name}".encode())
        write_sidecar(where / "run.tpr", written_by="stage_prepare",
                      preprocessed=FILES["topology"], layout="verified",
                      manifest=protocol.system.manifest.digest)
        site = mda.Universe(str(ws.root / FILES["structure"]))
        with mda.Writer(str(where / "traj.trr"), n_atoms=len(site.atoms)) as written:
            for n, distance in enumerate(WATER_AT):
                site.atoms[-1].position = (10.0, 10.0, 10.0 + distance)
                site.trajectory.ts.data["step"] = n * SAVED_EVERY
                site.trajectory.ts.time = float(n)
                written.write(site.atoms)
        if stage.regime == "qmmm":
            (where / "cpmd.out").write_text(f" TIME STEP FOR IONS: {ION_STEP_AU:12.6f}\n")
        structure = ArtifactRef.from_path(ws.root / FILES["structure"], "structure",
                                          root=ws.root)
        ws.ledger.append(ProvenanceEvent(tool="stage_prepare", params={"stage": stage.name},
                                         inputs=[structure],
                                         knowledge_refs=[f"stage:{stage.name}"]))
        submitted = ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": stage.name},
            knowledge_refs=[f"stage:{stage.name}"],
            inputs=[ArtifactRef.from_path(where / "run.tpr", "tpr", root=ws.root)]))
        ws.ledger.append(ProvenanceEvent(tool="job_status", outputs=[ArtifactRef.from_path(
            where / "traj.trr", "trajectory", root=ws.root)],
            knowledge_refs=[f"collects:{submitted}"]))


def test_reversed_implicit_contrast_cannot_resume_the_old_comparison(ws_ctx, tmp_path):
    """A comparison whose contrast follows the order of its arms, approved, then resumed from
    a spec that lists them the other way round: the reversed spec is another study, so it is
    built again with the opposite subtraction and stops for the researcher's approval before
    anything runs."""
    import yaml
    from tests.conftest import sign

    from myrmidon.core.simulation import read_protocol

    ctx, path, eps = _site(ws_ctx, deposited=True), tmp_path / "spec.yaml", tmp_path / "eps"
    path.write_text(yaml.safe_dump(BASELINE_SPEC))
    aim = BASELINE_SPEC["aim"]
    WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                   critic_completion_fn=scripted(says("approve")), spec=path).run(aim)
    sign(ctx)
    before = read_protocol(ctx.workspace).workflow.design.comparisons["hold"].contrast_arms()
    path.write_text(yaml.safe_dump({**BASELINE_SPEC, "design": {
        **BASELINE_SPEC["design"], "arms": BASELINE_SPEC["design"]["arms"][::-1]}}))
    result = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                            critic_completion_fn=scripted(says("approve")), spec=path
                            ).run(aim, resume=True)
    ws = ctx.workspace
    after = read_protocol(ws).workflow.design.comparisons["hold"].contrast_arms()
    assert (before, after, result.status,
            result.awaits_approval, [e for e in ws.ledger.events() if e.tool == "stage_run"]
            ) == (("qmmm", "mm"), ("mm", "qmmm"), "needs_researcher", True, [])


def test_a_classical_baseline_spec_runs_from_its_approval_to_a_refereed_report(
        ws_ctx, tmp_path, monkeypatch):
    """A spec comparing the coupled and the classical Hamiltonian, carried from its file to
    a refereed report with no model writing the setup. The build compiles the published
    coupled sequence beside a classical production from the classical equilibration, the
    reference calculation over as many frames of the coupled production as the spec asks
    (the production writing exactly those), the two arms as one matched start of the
    comparison with a further start left to the agent, the design binding each arm's
    primary measurement, and the recovery the budget allows. Approved and resumed, the walk
    measures every arm's deliverables itself, the donor occupancy as the measurement
    defines it. With every deliverable measured, the harness drafts the report's facts and
    draws the design's figures from the measured series before the lead's first word; the
    lead writes only the claims, and the referee approves."""
    import yaml
    from tests.conftest import FIXTURES, sign

    from myrmidon.core import mandate as mandates
    from myrmidon.core.observation import Observation
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration import pipeline
    from myrmidon.orchestration.report import StudyReportRequest, review_snapshot
    from myrmidon.workflows.qmmm.comparison import start_lineage

    ws_ctx.process.answer("gromacs", "trjconv", returncode=1, stderr=(
        FIXTURES / "gromacs" / "trjconv_unreadable_tpr.err").read_text())
    ctx, path, eps = _site(ws_ctx, deposited=True), tmp_path / "spec.yaml", tmp_path / "eps"
    path.write_text(yaml.safe_dump(BASELINE_SPEC))
    aim = BASELINE_SPEC["aim"]
    proposed = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                              critic_completion_fn=scripted(says("approve")), spec=path
                              ).run(aim)
    sign(ctx)
    ran(ctx)
    monkeypatch.setattr(pipeline, "inspect_run",
                        lambda ctx, request: Observation(ok=True, summary="inspected"))
    refereed, approves = [], scripted(says("approve"))

    def referee(model, messages, tools, **kwargs):
        refereed.append(messages[1]["content"])
        return approves(model, messages, tools, **kwargs)

    result = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(
        PROCEEDS, FakeMessage(content="Heating."), CLAIMS, FakeMessage(content="Done.")),
        critic_completion_fn=referee
    ).run(aim, resume=True)

    ws = ctx.workspace
    protocol, mandate = read_protocol(ws), mandates.read_mandate(ws)
    stages = {s.name: s for s in protocol.stages}
    mm, reference = stages["mm_production"], stages["reference_forces"]
    comparison = protocol.workflow.design.comparisons["hold"]
    measured = sorted(e.params.get("deliverable") for e in ws.ledger.events()
                      if e.tool == "observable_measure" and e.ok)
    assert (mm.regime, mm.starts_from, mm.duration_ps) == ("mm", "equilibrate", 2)
    assert (reference.kind, reference.starts_from, reference.scan.values,
            stages["production"].sampling_ps) == (
        "single_point_calculation", "production", [1, 2, 3], 0.0008)
    assert (comparison.arms, [s.stages for s in comparison.matched_starts],
            len(comparison.allowed_followups)) == (
        ["qmmm", "mm"], [{"qmmm": "production", "mm": "mm_production"}], 1)
    assert {name: (len(c.allowed_followups), c.matched_starts[0].independence, c.expected_sign)
            for name, c in protocol.workflow.design.comparisons.items()} == {
        "hold": (1, "shared_start", "negative"), "donors": (0, "shared_start", "negative")}
    assert start_lineage(protocol, ["production", "mm_production"], ["qmmm", "mm"]) == {
        "branches_from": "equilibrate",
        "conditioning": {"qmmm": ["anneal", "nve_check", "heat", "equilibrate_qmmm"], "mm": []}}
    # the approval view states what each comparison plans: the shared start, the coupled
    # arm's window beside the classical one's, and that no smallest effect is declared
    from myrmidon.workflows.qmmm.spec import comparison_facts

    facts = mandates.view(ws, mandate)["design_facts"]
    assert facts == comparison_facts(protocol)
    assert [(f["starts"], f["shorter_over_longer"], f["meaningful_effect"])
            for f in facts if f["comparison"] == "hold"] == [
        ({"shared_start": ["start_1"]}, {"start_1": 0.0024 / 2}, None)]
    design = protocol.design_of("qmmm")
    assert (design.kind, {arm: b.deliverable
                          for arm, b in design.bindings["start_1"].items()}) == (
        "classical_baseline_comparison", {"qmmm": "hold_qmmm_start_1", "mm": "hold_mm_start_1"})
    assert ((protocol.observables["donors_mm_start_1"].element,
             protocol.observables["donors_mm_start_1"].identity),
            (mandate.recovery.reruns, mandate.recovery.model_fixes)) == (("O", "atom"), (2, 1))
    reports = [(e.tool, bool(e.params.get("claims"))) for e in ws.ledger.events()
               if e.ok and e.tool in ("script_run", "study_report")]
    assert (reports, sorted(f["role"] for f in review_snapshot(ctx, "post_analysis")["figures"]
                            if f["role"])) == (
        [("script_run", False), ("study_report", False), ("study_report", True)],
        ["motif", "primary", "process"])
    # the referee's request holds the claims it reviews, as the report call gave them
    written = next(e.params for e in reversed(list(ws.ledger.events()))
                   if e.ok and e.tool == "study_report")
    ((stated, *_),) = refereed
    request = stated["text"]
    given, _ = json.JSONDecoder().raw_decode(request[request.index('{"narrative"'):])
    assert StudyReportRequest(**given).claims == StudyReportRequest(**written).claims != []
    assert (proposed.awaits_approval, result.status, measured,
            [(v.checkpoint, v.decision)
             for v in proposed.critic_verdicts + result.critic_verdicts]) == (
        True, "completed", ["donors_mm_start_1", "donors_qmmm_start_1", "hold_mm_start_1",
                            "hold_qmmm_start_1"],
        [("pre_spend", "approve"), ("post_analysis", "approve")])


def _baseline_ran(ws_ctx, tmp_path, monkeypatch, critic=None):
    """The baseline spec approved, every stage run and collected, each inspection clean:
    (the context, the spec's aim, the transcript directory). ``critic``: the model that
    reviews the proposal, in place of one that approves it."""
    import yaml
    from tests.conftest import FIXTURES, sign

    from myrmidon.core.observation import Observation
    from myrmidon.orchestration import pipeline

    ws_ctx.process.answer("gromacs", "trjconv", returncode=1, stderr=(
        FIXTURES / "gromacs" / "trjconv_unreadable_tpr.err").read_text())
    ctx, path, eps = _site(ws_ctx, deposited=True), tmp_path / "spec.yaml", tmp_path / "eps"
    path.write_text(yaml.safe_dump(BASELINE_SPEC))
    WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                   critic_completion_fn=critic or scripted(says("approve")), spec=path
                   ).run(BASELINE_SPEC["aim"])
    sign(ctx)
    ran(ctx)
    monkeypatch.setattr(pipeline, "inspect_run",
                        lambda ctx, request: Observation(ok=True, summary="inspected"))
    return ctx, BASELINE_SPEC["aim"], eps


def _rerun(ctx, stage):
    """A run of ``stage`` again, submitted and collected as a run leaves it: its submission."""
    from tests.conftest import planted_segments

    runs = sum(1 for e in ctx.workspace.ledger.events() if e.tool == "stage_run")
    return planted_segments(ctx, stage, [{"log": (f"{stage}/{runs}/md.log", "ran\n")}])[0]


# (what is recorded after every stage is collected, where the walk then stands, the check's
# runs it submits): a decision on the check releases it; a check its annealing moved past
# is run again before the lead is asked, a decision on it notwithstanding
@pytest.mark.parametrize(("steps", "expected"), [
    ((), ("needs_lead", 0)),
    (("decide",), ("complete", 0)),
    (("anneal",), ("needs_lead", 1)),
    (("anneal", "decide"), ("needs_lead", 1)),
], ids=["undecided", "decided", "annealed-on", "decided-on-the-check-the-anneal-moved-past"])
def test_the_walk_waits_at_an_nve_check_of_an_annealing_for_a_decision_since_its_last_run(
        ws_ctx, tmp_path, monkeypatch, steps, expected):
    from myrmidon.core.evidence import DecisionRequest
    from myrmidon.core.observation import Observation
    from myrmidon.core.studies import record_decision
    from myrmidon.orchestration import pipeline

    ctx, _, _ = _baseline_ran(ws_ctx, tmp_path, monkeypatch)
    for step in steps:
        if step == "anneal":
            _rerun(ctx, "anneal")
        else:
            record_decision(ctx, DecisionRequest(category="protocol", subject="nve_check",
                                                 choice="heat", by="model", basis="ready"))
    monkeypatch.setattr(pipeline, "prepare_stage",
                        lambda ctx, request, rules=(): Observation(ok=True, summary="prepared"))
    monkeypatch.setattr(pipeline, "submit_stage", lambda ctx, request, rules=(): Observation(
        ok=True, summary="submitted", job_id="again", provenance_id=_rerun(ctx, request.stage)))
    monkeypatch.setattr(pipeline, "job_status_of",
                        lambda ctx, params, *, active=False: Observation(
                            ok=True, summary="collected", state="COMPLETED"))
    def checks():
        return sum(e.params.get("stage") == "nve_check" for e in ctx.workspace.ledger.events()
                   if e.tool == "stage_run")

    before = checks()
    walked = pipeline.advance(ctx, wait_seconds=60)
    assert (walked.status, checks() - before) == expected, walked.blocker
    # what a decision at the check rests on is the board's rows of the annealing and of
    # the check, in that order
    from myrmidon.core.studies import studies_dir
    from myrmidon.orchestration.lab import study_board

    rows = {row.name: row for row in study_board(ctx, studies_dir(ctx)).stages}
    assert (pipeline.check_rows(ctx, "nve_check"), pipeline.check_rows(ctx, "anneal")) == (
        [rows["anneal"], rows["nve_check"]], [])


# (the lead's answers, the requests at the check before this run, those at another check,
# whether the token ceiling is spent, the requests made in this run, whether the study
# completes); a turn that records a measurement is one of the requests; one that ends while
# a job of the study runs is not (one it looked at, or a script it started), nor one that
# ends on its token budget, which is asked again in a new session, the third in a row
# stopping for the researcher; a job whose state cannot be read stops for the researcher; a
# turn that neither decides, records a measurement, runs a stage nor writes the protocol
# (one that only inspects) leaves the check to the researcher at once, in the lead's words
@pytest.mark.parametrize(("answers", "before", "elsewhere", "spent", "asked", "completes"), [
    (["decides"], 0, 0, False, 1, True),
    (["reruns", "reruns", "decides"], 0, 0, False, 3, True),
    (["reruns"] * 3, 0, 0, False, 3, False),
    (["measures", "decides"], 0, 0, False, 2, True),
    (["waits"] * 4 + ["decides"], 0, 0, False, 5, True),
    (["starts", "decides"], 0, 0, False, 2, True),
    (["loses"], 0, 0, False, 1, False),
    (["inspects"], 0, 0, False, 1, False),
    (["spends", "reruns", "reruns", "decides"], 0, 0, False, 4, True),
    (["idles", "decides"], 0, 0, False, 2, True),
    (["idles"] * 3, 0, 0, False, 3, False),
    (["leaves"], 0, 0, False, 1, False),
    ([], 3, 0, False, 0, False),
    (["decides"], 0, 3, False, 1, True),
    ([], 0, 0, True, 0, False),
], ids=["first", "third", "fourth", "measured", "waited-on-a-job", "waited-on-its-script",
        "lost-a-job", "only-inspected", "spent-after-measuring",
        "spent-having-done-nothing", "spent-three-times-in-a-row", "left-to-the-researcher",
        "after-three-before-a-resume", "another-checks-requests", "token-ceiling"])
def test_the_lead_is_asked_at_one_check_three_times_and_a_fourth_waits_for_the_researcher(
        ws_ctx, tmp_path, monkeypatch, answers, before, elsewhere, spent, asked, completes):
    from myrmidon.core.observation import Observation
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.tool import REGISTRY
    from myrmidon.orchestration import pipeline
    from myrmidon.server.agent.workflow import tokens_used

    ctx, aim, eps = _baseline_ran(ws_ctx, tmp_path, monkeypatch)
    call = REGISTRY.call
    monkeypatch.setattr(REGISTRY, "call", lambda name, ctx, args: Observation(
        ok=True, summary="running", job_id=args["job_id"], state="RUNNING")
        if name == "job_status" else call(name, ctx, args))
    # a turn that spends its budget is given one token: its first call's usage passes it
    # and the call after it, which offers no tool, is its closing account
    budgets = iter([1 if answer in ("spends", "idles") else 0 for answer in answers])
    budget = WorkflowRunner._episode_budget
    monkeypatch.setattr(WorkflowRunner, "_episode_budget",
                        lambda self: next(budgets, 0) or budget(self))

    from tests.conftest import script_writer

    from myrmidon.execution import simulated

    monkeypatch.setattr(pipeline, "poll_seconds_of", lambda ctx: 0.0)
    ctx.backend = simulated.SimulatedBackend(writers=[  # a script writes what it declares
        lambda spec, outcome: script_writer(["ok.txt"])(spec, outcome)
        if spec.argv[-1].endswith("ok.py") else None, *simulated._writers()])
    (ctx.workspace.root / "analysis").mkdir(exist_ok=True)
    (ctx.workspace.root / "analysis" / "ok.py").write_text("open('ok.txt', 'w').write('1')\n")
    script = {"kind": "glue", "script": "analysis/ok.py", "outputs": ["ok.txt"],
              "walltime_min": 30}

    def measure():
        return ctx.workspace.ledger.append(ProvenanceEvent(
            tool="observable_measure", measured={"conserved_energy": {"drift": 0.1}}))

    def submitted() -> str:
        """A job of the study queued, as a script booked on the backend leaves it: its id."""
        from myrmidon.execution.scripts import ScriptRequest, run_script

        return run_script(ctx, ScriptRequest.model_validate(script)).job_id

    look = calls("ledger_query", what="decisions")
    for stage, n in (("nve_check", before), ("other_check", elsewhere)):
        for _ in range(n):
            Transcript(eps, episode_id=LEAD_EPISODE).emit("phase", phase="decision",
                                                          stage=stage, blocker="earlier")
    if spent:
        ctx.config.session.max_tokens = tokens_used(eps)
    left = "The region needs the researcher."
    steps = {"decides": [PROCEEDS, FakeMessage(content="Heating.")],
             "reruns": [lambda _: (_rerun(ctx, "nve_check"), FakeMessage(content="Again."))[1]],
             "measures": [lambda _: (measure(), FakeMessage(content="Measured."))[1]],
             "waits": [lambda _: calls("job_status", job_id=submitted())],
             "starts": [calls("script_run", **script), FakeMessage(content="Started.")],
             "loses": [calls("job_status", job_id="j")],
             "inspects": [lambda _: (ctx.workspace.ledger.append(ProvenanceEvent(
                 tool="stage_inspect", params={"stage": "nve_check"}, kind="observe")),
                 FakeMessage(content="Inspected."))[1]],
             "spends": [lambda _: (measure(), look)[1], FakeMessage(content="Measured.")],
             "idles": [look, FakeMessage(content="Looked.")],
             "leaves": [FakeMessage(content=left)]}
    result = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=led(
        *[step for answer in answers for step in steps[answer]], CLAIMS,
        FakeMessage(content="Done.")), critic_completion_fn=scripted(says("approve"))
    ).run(aim, resume=True)
    requests = [e for e in Transcript(eps, episode_id=LEAD_EPISODE).events()
                if e.get("phase") == "decision" and e.get("stage") == "nve_check"]
    assert (len(requests) - before, result.status) == (
        asked, "completed" if completes else "needs_researcher"), result.blocker
    assert "leaves" not in answers or left in result.blocker
    assert not pipeline.live_jobs(ctx.workspace) or "loses" in answers


def test_a_request_at_a_check_states_what_the_lead_said_and_called_at_the_one_before(
        ws_ctx, tmp_path, monkeypatch):
    """Each request at a check is a new session: the second states what the lead said
    closing the first, and each tool it called there with how the call ended, a call the
    phase does not offer among them; the first states no earlier request."""
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.orchestration import pipeline
    from myrmidon.server.agent.workflow import check_values

    ctx, aim, eps = _baseline_ran(ws_ctx, tmp_path, monkeypatch)
    monkeypatch.setattr(pipeline, "poll_seconds_of", lambda ctx: 0.0)
    asked, stated = [], []  # each request at the check, and the check's values as it was made

    def first(messages):
        asked.append(messages[-1]["content"])
        stated.append(check_values(ctx, "nve_check"))
        ctx.workspace.ledger.append(ProvenanceEvent(
            tool="observable_measure", measured={"conserved_energy": {"drift": 0.1}}))
        return calls("study_status")

    def second(messages):
        asked.append(messages[-1]["content"])
        stated.append(check_values(ctx, "nve_check"))
        return PROCEEDS

    result = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=led(
        first, calls("fetch_pdb", pdb_id="1abc"), FakeMessage(content="Measured the drift."),
        second, FakeMessage(content="Heating."), CLAIMS, FakeMessage(content="Done.")),
        critic_completion_fn=scripted(says("approve"))).run(aim, resume=True)
    assert result.status == "completed", result.blocker
    assert "Your previous request at this check" not in asked[0]
    # each request states what was recorded of the annealing and its check; a study with
    # one check of an annealing has no other check's decision to state
    assert pipeline.decided_checks(ctx, "nve_check") == []
    assert all(values and values in request
               for values, request in zip(stated, asked, strict=True))
    previous = asked[1].split("Your previous request at this check")[1].splitlines()
    assert previous[1:3] == ["- you said: Measured the drift.", "- tool calls: 2"]
    assert previous[3].startswith("- study_status: ok")
    assert previous[4].startswith("- fetch_pdb: refused: fetch_pdb is offered in the setup")


def test_a_lead_is_given_design_facts_before_approval_and_stage_end_values_at_each_wake(
        ws_ctx, tmp_path, monkeypatch):
    """The classical-baseline study (one shared start, unequal planned windows, no smallest
    effect declared) from its proposal to its report. The critic's opening message and the
    approval view state each comparison as planned; the review's finding heads the lead's
    first request of the run; the request at the check states the board's end values of the
    annealing and its check, and the session that follows starts from a record with the
    end values of the latest stage that ran and what each comparison declared; the
    referee's opening message stays within the bound of a review's."""
    from tests.unit.orchestration.test_lab import _inspected

    from myrmidon.core import mandate as mandates
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.studies import studies_dir
    from myrmidon.orchestration.lab import handoff, stage_end_text, study_board
    from myrmidon.server.agent.workflow import CRITIC_OPENING_CHARS, check_values, last_review
    from myrmidon.workflows.qmmm.spec import comparison_facts, design_words

    finding, opened, asked = "both arms share one start", [], []

    def critic(model, messages, tools, **kwargs):
        sent = messages[-1]["content"]  # its text, where figures are shown with it
        opened.append(sent if isinstance(sent, str) else sent[0]["text"])
        return FakeResponse(says("approve", *([finding] if len(opened) == 1 else [])))

    ctx, aim, eps = _baseline_ran(ws_ctx, tmp_path, monkeypatch, critic=critic)
    ws = ctx.workspace
    facts = comparison_facts(read_protocol(ws))
    assert mandates.view(ws, mandates.read_mandate(ws))["design_facts"] == facts
    assert facts and all(words in opened[0] for f in facts for words in design_words(f))
    assert {f["meaningful_effect"] for f in facts} == {None}
    _inspected(ws, "anneal", {"final_temperature_k": 12.5, "qm_atoms": 14})
    _inspected(ws, "nve_check", {"eclassic_drift_ha_per_ps": 2.5e-05, "half_span_ps": None})

    def at(step):
        """The lead's ``step``, the request it answers kept with the study's record, the
        check's values and the board's rows as they stood when it was made."""
        def reply(messages):
            reviewed = last_review(Transcript(eps, episode_id=LEAD_EPISODE).events())
            asked.append((messages[-1]["content"], handoff(ctx, reviewed),
                          check_values(ctx, "nve_check"),
                          {row.name: row for row in study_board(ctx, studies_dir(ctx)).stages}))
            return step
        return reply

    result = WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=led(
        at(PROCEEDS), FakeMessage(content="Heating."), at(CLAIMS),
        FakeMessage(content="Done.")), critic_completion_fn=critic).run(aim, resume=True)
    assert result.status == "completed", result.blocker
    (check, record, values, rows), (analysis, later, _, after) = asked
    assert check.startswith(record) and finding in record
    assert [row.values[0]["value"] for row in (rows["anneal"], rows["nve_check"])] == [
        12.5, 2.5e-05]
    assert values in check and all(
        stage_end_text(rows[name]) in values for name in ("anneal", "nve_check"))
    ran_last = [row for row in after.values() if row.reached != "not run"][-1]
    assert analysis.startswith(later) and stage_end_text(ran_last) in later
    assert all(design_words(f)[1] in later for f in facts)
    assert len(opened) == 2 and len(opened[1]) < CRITIC_OPENING_CHARS


def test_a_researcher_reply_to_a_post_analysis_stop_reaches_the_lead_and_the_referee_once(
        ws_ctx, tmp_path, monkeypatch):
    """A referee's review stops the study after its one revision. Resumed, the stop stands
    with no model call. Resumed with the researcher's reply, the ledger records the reply
    as the researcher's decision, the lead gets one revision request that states the
    review's issue and the reply, and the referee, told the reply, reviews once; its
    approval completes the study."""
    from myrmidon.core.evidence import study_decisions
    from myrmidon.server.agent.transcript import model_calls

    ctx, aim, eps = _baseline_ran(ws_ctx, tmp_path, monkeypatch)
    issue, reply = "the claim rests on one start", "One start is this study's stated limit."

    def run(lead, critic, **how):
        return WorkflowRunner("lead", ctx, transcript_dir=eps, lead_completion_fn=lead,
                              critic_completion_fn=critic).run(aim, resume=True, **how)

    def unexpected(*args, **kwargs):
        pytest.fail("a review's stop stands until the researcher replies to it")

    stopped = run(led(PROCEEDS, FakeMessage(content="Heating."), CLAIMS,
                      FakeMessage(content="Done."), FakeMessage(content="Unchanged.")),
                  scripted(says("revise", issue), says("revise", issue)))
    assert (stopped.status, len(stopped.critic_verdicts)) == ("needs_researcher", 2)
    waiting = run(unexpected, unexpected)
    assert (waiting.status, waiting.blocker) == ("needs_researcher", stopped.blocker)
    asked, reviewed = [], []

    def lead(model, messages, tools, **kwargs):
        asked.append(messages[-1]["content"])
        return FakeResponse(FakeMessage(content="Stated as the study's limit."))

    def referee(model, messages, tools, **kwargs):
        sent = messages[-1]["content"]  # its text, where figures are shown with it
        reviewed.append(sent if isinstance(sent, str) else sent[0]["text"])
        return FakeResponse(says("approve"))

    answered = run(lead, referee, reply=reply)
    assert (answered.status, len(asked), len(reviewed)) == ("completed", 1, 1), answered.blocker
    assert answered.reply_recorded
    assert issue in asked[0] and reply in asked[0] and reply in reviewed[0]
    decisions = [d for _, d in study_decisions(ctx.workspace.ledger.events())
                 if d.by == "researcher" and d.said == reply]
    assert [(d.category, d.subject) for d in decisions] == [("analysis", "review of the report")]
    calls_made = len(model_calls(Transcript(eps, episode_id=LEAD_EPISODE).events()))
    assert run(unexpected, unexpected).status == "completed"
    assert len(model_calls(Transcript(eps, episode_id=LEAD_EPISODE).events())) == calls_made


def test_one_states_shell_is_reported_from_the_coupled_frames_measured(site_ctx):
    """One state characterized, with no comparison and no classical production. The report
    is held while its primary deliverable is unmeasured, then while no figure is saved, and
    when its primary claim rests on the conditioning. One call measures every deliverable;
    the script is handed each of those measurements, reads the shell's count and each
    donor's distance frame by frame as hand-counted from ``WATER_AT``, and saves the three
    figures. The report then states the count over the coupled interval sampled, for that
    state alone."""
    from myrmidon.core.tool import REGISTRY
    from myrmidon.engines.mimic.trajectory import ATOMIC_TIME_PS
    from myrmidon.orchestration.protocol import ProtocolStatement, write_study_protocol

    ws = site_ctx.workspace
    scope = "one coupled run of the zinc-bound state"
    primary = {"claim": "the ion keeps its three protein donors and exchanges its water",
               "status": "supported", "scope": scope,
               "evidence": {"kind": "within_state", "state": "zinc_bound", "stage": "bound",
                            "deliverable": "shell"}}
    conditioning = {**primary, "evidence": {**primary["evidence"], "stage": "settle",
                                            "deliverable": "settling_temperature"}}

    def reported(claim):
        return REGISTRY.call("study_report", site_ctx, {"claims": [claim]})

    assert write_study_protocol(site_ctx, ProtocolStatement.model_validate(ONE_STATE)).ok
    sampled(site_ctx)
    unmeasured = reported(primary)
    measured = REGISTRY.call("observable_measure", site_ctx, {"deliverables": ["*"]})
    undrawn = reported(primary)
    script = REGISTRY.call("script_run", site_ctx, {
        "code": SHELL_ANALYSIS.format(cutoff=SHELL_CUTOFF), "walltime_min": 2})
    conditioned = reported(conditioning)
    written = reported(primary)

    left = json.loads((ws.root / script.artifacts[0].path).read_text())
    record = json.loads((ws.root / "report.json").read_text())
    (result,) = record["claim_results"]
    children = {m["deliverable"]: m for m in measured.measured}
    in_shell = [distance < SHELL_CUTOFF for distance in WATER_AT]
    assert (
        [held_back(obs) for obs in (unmeasured, undrawn, conditioned)],
        (measured.ok, written.ok, list(children)),
        {name: entry["event"] for name, entry in left["held"].items()},
        (left["measured"], left["count"], left["unit"], left["within"]),
        (result["state"], result["stage"], result["deliverable"], result["event"],
         result["run"], result["unit"], result["frames"], result["uncertainty"],
         result["reason"], round(result["estimate"], 6),
         round(result["window"]["end_ps"], 6)),
        (record["design"]["kind"], [b["stage"] for b in record["design"]["bindings"]],
         record.get("comparisons", []), record["claims"][0]["scope"]),
        [(f["path"].rpartition("/")[2], f["role"], f["event"]) for f in record["figures"]],
    ) == (
        [[("CLAIM_EVIDENCE_INCOMPLETE", "unmeasured"),
          ("WORKFLOW_FIGURES_MISSING", ["primary", "process", "motif"])],
         [("WORKFLOW_FIGURES_MISSING", ["primary", "process", "motif"])],
         [("CLAIM_UNKNOWN_DELIVERABLE", "not_production"),
          ("WORKFLOW_PRIMARY_CLAIM_MISSING", "primary_claim_unbound")]],
        (True, True, ["shell", "donors", "settling_temperature"]),
        {name: child["event"] for name, child in children.items()},
        (["donors", "shell"], [3.0 + inside for inside in in_shell], "",
         {**dict.fromkeys(DONORS, 1.0), "water": sum(in_shell) / len(in_shell)}),
        ("zinc_bound", "bound", "shell", children["shell"]["event"], children["shell"]["run"],
         "", len(WATER_AT), None, "", round(3.0 + sum(in_shell) / len(in_shell), 6),
         round((len(WATER_AT) - 1) * SAVED_EVERY * ION_STEP_AU * ATOMIC_TIME_PS, 6)),
        ("single_state", ["bound"], [], scope),
        [(name, role, script.provenance_id) for name, role in (
            ("shell.png", "primary"), ("water.png", "process"), ("occupancy.png", "motif"))])


FM = Path(__file__).parents[1] / "fixtures" / "force_matching"
#: where the study holds the recorded acetone reference (tests/fixtures/force_matching)
HELD = "inputs"
ACETONE = {"topology": f"{HELD}/acetone_equilibrated.top",
           "structure": f"{HELD}/acetone_equilibrated.gro"}
CALIBRATION_QUESTION = ("Do acetone's charges fitted to its QM/MM forces in water improve on "
                        "the parent charges without moving the water nearest its carbonyl?")
#: the windows of the recorded reference, one per source stage
WINDOWS = {"a": {"end_frame": 2}, "b": {"end_frame": 1}, "c": {"burn_in_frames": 2}}
#: the carbonyl-water distance (Å) each paired classical run holds, from reserved starts a
#: and b: the fitted arm moves it by a tenth and a twentieth
PAIRED = {"parent_a": 3.0, "fitted_a": 3.1, "parent_b": 3.2, "fitted_b": 3.25}
#: the lead's figures: the two calibration plots and the contact's trace
FIGURES = """\
import myrmidon_study

study = myrmidon_study.open()
study.plot_calibration("parameter_shifts", filename="shifts.png")
study.plot_calibration("final_force_residuals", filename="residuals.png")
study.plot_deliverable("contact", filename="retention.png")
"""


@pytest.fixture
def calibration_ctx(ws_ctx, engine):
    """A study holding the recorded acetone reference, a copy of it per reference group
    (each copy's bytes its own), its engines answering as they did on it, and a script run
    as the program it is, unconfined."""
    import shutil

    from tests.conftest import GROMACS_FIXTURES, compiles
    from tests.unit.execution.test_fitting import SUBMITTED

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.workspace import Workspace
    from myrmidon.engines import process

    ws = ws_ctx.workspace
    shutil.copytree(FM, ws.root / HELD)
    source = Workspace.create(ws.root.parent / "reference", "reference", origin=ws.origin)
    shutil.copytree(FM, source.root / HELD)
    inputs = [ArtifactRef.from_path(source.root / HELD / name, role, root=source.root)
              for role, name in {**SUBMITTED, "mdp": "reference.mdp"}.items()]
    for i, group in enumerate(WINDOWS):
        stage = f"sample_{group}"
        run = source.stage(stage)
        reference, trajectory = run / "FMTRAJECTORY.json", run / "reference.trr"
        reference.write_bytes((FM / reference.name).read_bytes() + b"\n" * i)
        shutil.copy(FM / trajectory.name, trajectory)
        submission = source.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": stage}, knowledge_refs=[f"stage:{stage}"],
            inputs=inputs))
        source.ledger.append(ProvenanceEvent(
            tool="job_status", knowledge_refs=[f"collects:{submission}"], outputs=[
                ArtifactRef.from_path(reference, "fm_reference", root=source.root),
                ArtifactRef.from_path(trajectory, "trajectory", root=source.root)]))
    engine.answer("mimicpy", "json2h5", writes={"-o": FM / "reference.h5"})
    ws_ctx.config.sandbox.mode = "off"
    ws_ctx.engines["mimicpy"].subcommands = ["json2h5", "fmcheck", "fm", "compare-top", "fitlj"]
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.out").read_text())
    compiles(engine, GROMACS_FIXTURES / "grompp_pp_acetone_equilibrated.top")
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "parent_rerun.trr"})
    # no structure with bonds is written for a run input: the structure prepared on is read
    engine.answer("gromacs", "trjconv", returncode=1)
    # the charge fit as fm wrote it, its includes one directory deeper in the study
    fitted = FM / "fit_charges"
    engine.answer("mimicpy", "fm", writes={
        "resp_acetone.itp": fitted / "resp_acetone.itp", "fm.log": fitted / "fm.log",
        "resp_acetone_equilibrated.top": (fitted / "resp_acetone_equilibrated.top").read_text()
        .replace('"../inputs/', f'"../../{HELD}/')})
    ws_ctx.process = lambda name, argv, cwd, stdin, env, timeout: (
        process.run(None, name, argv, cwd, env=env, timeout=timeout) if name == "script"
        else engine(name, argv, cwd, stdin, env, timeout))
    return ws_ctx


def paired_runs(ctx, monkeypatch) -> None:
    """Write three paired-arm frames before the simulated scheduler records completion."""
    import MDAnalysis as mda

    land = ctx.backend._land
    structure = ctx.workspace.root / ACETONE["structure"]

    def land_paired(spec, outcome):
        code = land(spec, outcome)
        if code or "-deffnm" not in spec.argv:
            return code
        stage = spec.argv[spec.argv.index("-deffnm") + 1]
        if stage not in PAIRED:
            return code
        distance = PAIRED[stage]
        box = mda.Universe(str(structure))
        oxygen = box.atoms[3].position.copy()
        for extension in ("xtc", "trr"):
            path = Path(spec.cwd) / f"{stage}.{extension}"
            with mda.Writer(str(path), n_atoms=len(box.atoms)) as written:
                for n, separation in enumerate((distance - 0.05, distance + 0.05, distance)):
                    box.atoms[10].position = oxygen + (0.0, 0.0, separation)
                    box.trajectory.ts.data["step"] = n * 5
                    box.trajectory.ts.time = n * 0.01
                    written.write(box.atoms)
        return code

    monkeypatch.setattr(ctx.backend, "_land", land_paired)


def test_a_calibration_is_frozen_scored_once_and_approved_on_its_paired_runs_and_figures(
        calibration_ctx, engine, tmp_path, monkeypatch):
    """A force-field calibration workflow. Setup books nothing: the design is stated, the
    grouped reference qualified and split, one charge revision fitted on the training group
    and compared on the selection group and frozen as a portable bundle, its sealed final
    group unopened, all in the session; the proposal pins the parent and the bundle, adds
    paired classical arms from two reserved starts on the bundle and the critic passes it.
    On resumption the walk measures the paired runs and scores the frozen bundle once on
    the sealed final group. The referee sees all three figures and approves the report.
    The heavy-atom force error falls by more than the design asks and the contact moves
    within its bound."""
    import yaml
    from tests.conftest import sign
    from tests.unit.server.agent.test_workflow import Referee
    from tests.unit.workflows.test_force_matching import calibration_spec

    from myrmidon.core.fitting import DatasetSummary, FrozenEvaluationSummary
    from myrmidon.core.mandate import read_mandate
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.orchestration.spec import pinned_spec
    from myrmidon.workflows.force_matching.evidence import FIGURE_ROLES, GUIDE

    eps = tmp_path / "eps"
    ws = calibration_ctx.workspace
    path = tmp_path / "spec.yaml"
    stated = calibration_spec()
    stated["aim"] = CALIBRATION_QUESTION
    stated["sampling"].update(reserve_steps=10, arm_steps=10)
    groups = stated["design"]["split"]["groups"]
    for source in stated["design"]["sources"]:
        group = source["group"]
        source.update(WINDOWS[group], group=groups[group]["role"])
    stated["design"]["split"]["groups"] = {g["role"]: g for g in groups.values()}
    path.write_text(yaml.safe_dump(stated))
    engine.then("gromacs", "mdrun", writes={"-o": FM / "fit_charges" / "verification.trr"})
    done = FakeMessage(content="Done.")
    proposed = WorkflowRunner(
        "fake", calibration_ctx, transcript_dir=eps, spec=path, lead_completion_fn=scripted(),
        critic_completion_fn=scripted(says("approve"))).run(CALIBRATION_QUESTION)
    assert proposed.awaits_approval, proposed.blocker
    assert ws.resolve(pinned_spec(ws)[0]).read_bytes() == path.read_bytes()
    (assembled,) = [ev.result for ev in ws.ledger.events() if isinstance(ev.result, DatasetSummary)]
    assert [(g.source, g.role) for g in assembled.groups] == [
        ("reference/sample_a", "training"), ("reference/sample_b", "selection"),
        ("reference/sample_c", "final")]
    (frozen,) = [ev.result for ev in ws.ledger.events()
                 if isinstance(ev.result, FrozenEvaluationSummary)]
    assert {ACETONE["topology"], frozen.topology} <= {
        pin.path for pin in read_mandate(ws).system_pins}
    # nothing opened the sealed final group before the review and the approval
    opened = [ev.event_id for ev in ws.ledger.events()
              if isinstance(ev.result, FrozenEvaluationSummary) and ev.result.final_sha256]
    assert not open_jobstore(ws).list()
    sign(calibration_ctx)
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "parent_rerun.trr"})
    engine.then("gromacs", "mdrun", writes={"-o": FM / "fit_charges" / "verification.trr"})
    paired_runs(calibration_ctx, monkeypatch)
    referee = Referee()
    result = WorkflowRunner(
        "fake", calibration_ctx, transcript_dir=eps, images=True,
        lead_completion_fn=led(calls("skill_lookup", skill="force-matching"),
                               calls("script_run", code=FIGURES, walltime_min=2),
                               calls("study_report", claims=[]), done),
        critic_completion_fn=referee.completion).run(CALIBRATION_QUESTION, resume=True)

    assert result.status == "completed", (result.blocker, result.lead_episodes[-1:] and
                                          result.lead_episodes[-1].error)
    record = json.loads((ws.root / "report.json").read_text())
    scored = record["force_matching"]
    (dataset,) = scored["datasets"]
    final, paired = scored["final_force_evaluation"], scored["ensemble_validation"]
    group = next(g for g in final["groups"] if g["group"] == "final")
    assert group["frames"] == 1
    assert group["reduction"] == pytest.approx((group["parent"] - group["candidate"])
                                               / group["parent"])
    assert scored["criteria"][2]["value"] == group["reduction"]
    assert scored["criteria"][2]["bound"] == 0.01
    stage_bookings = [job.label for job in open_jobstore(ws).list()
                      if (job.label or "").startswith("stage:")]
    assert sorted(stage_bookings) == sorted(
        f"stage:{stage}" for stage in ("reserve_a", "reserve_b", *PAIRED))
    events = list(ws.ledger.events())
    assert [ev.event_id for ev in events
            if isinstance(ev.result, FrozenEvaluationSummary) and ev.result.final] == [
        final["evaluation"]]
    scored_at = next(i for i, ev in enumerate(events) if ev.event_id == final["evaluation"])
    assert {ev.result.deliverable for ev in events[:scored_at]
            if ev.tool == "observable_measure" and ev.ok} == {
        "contact", "contact_fitted_a", "contact_parent_b", "contact_fitted_b"}
    refused = [e["tool"] for e in Transcript(eps, episode_id=LEAD_EPISODE).events()
               if e["kind"] == "tool_result" and not e["ok"]]
    assert (opened, proposed.status, proposed.awaits_approval, result.status, result.guide,
            refused,
            [(v.checkpoint, v.decision, v.visual_inspection)
             for v in proposed.critic_verdicts + result.critic_verdicts]) == (
        [], "needs_researcher", True, "completed", GUIDE, [],
        [("pre_spend", "approve", "unavailable"), ("post_analysis", "approve", "inspected")])
    # the referee was shown the three figures as the study holds them
    assert referee.images[-1] == [((ws.root / f["path"]).read_bytes(), "image/png")
                                  for f in record["figures"]]
    assert ((dataset["frames"], dataset["held_out_frames"], dataset["final_frames"]),
            (final["selected_fit"], final["final_frames"], final["revisions"],
             final["bundle_changed"]),
            [(row["n_starts"], row["unpaired"], row["uncertainty"]) for row in paired],
            [(row["criterion"], row["missing"]) for row in scored["criteria"]],
            scored["decision"],
            [f["role"] for f in record["figures"]]) == (
        (3, 1, 1), ("fit_001.r0", 1, ["fit_001.r0"], []),
        [(2, [], "between_starts")],
        [("endpoint_reduction", ""), ("endpoint_reduction", ""), ("endpoint_reduction", ""),
         ("paired_change", "")], None,
        list(FIGURE_ROLES))


#: the lead's analysis once the workflow has scored every release and opened the reserved
#: map: the three figures, each naming every candidate
PLACEMENT_ANALYSIS = """\
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import myrmidon_study

study = myrmidon_study.open()
placed = study.context["cryoem_pose"]
assert not placed["reserved_sealed"]
maps = {"work": study.root / placed["work_map"],
        "reserved": study.root / placed["reserved_map"]}
assert maps["reserved"].open("rb").read(1)
candidates = sorted(placed["candidates"])
releases = [r for c in candidates for r in placed["candidates"][c]["release"]]


def collected(release):
    try:
        return study.stage(release)["trajectory"]
    except myrmidon_study.StudyError:  # a failed release, named among the stages all the same
        return None


for plot, sources, more in (
        ("pose_map_support", [maps["reserved"]], {}),
        ("released_persistence", [t for t in map(collected, releases) if t],
         {"stages": releases}),
        ("pose_overlay", [maps["work"]], {})):
    figure, axes = plt.subplots()
    axes.bar(candidates, [1.0] * len(candidates))
    study.save_figure(figure, f"{plot}.png", evidence={
        "plot": plot, "candidates": candidates, "sources": sources, **more})
"""


@pytest.fixture
def placement_ctx(ws_ctx, engine):
    """A study with two independent half-maps, the complex's stages compiling, its booked
    runs simulated, and a script run as the program it is, unconfined."""
    import mrcfile
    import numpy as np
    from tests.conftest import GROMACS_FIXTURES, compiles

    from myrmidon.engines import process

    ws_ctx.config.sandbox.mode = "off"
    maps = ws_ctx.workspace.root / "maps"
    maps.mkdir()
    for n, seed in ((1, 0), (2, 1)):
        with mrcfile.new(maps / f"half_{n}.mrc") as mrc:
            mrc.set_data(np.random.default_rng(seed).normal(size=(24, 24, 24))
                         .astype(np.float32))
            mrc.voxel_size = 1.0

    def run(name, argv, cwd, stdin, env, timeout):
        if name == "script":
            return process.run(None, name, argv, cwd, env=env, timeout=timeout)
        if argv[1:2] == ["grompp"]:  # the complex as the stage's defines preprocess it
            mdp = (Path(cwd) / argv[argv.index("-f") + 1]).read_text()
            restrained = "-DPOSRES" in mdp
            compiles(engine, GROMACS_FIXTURES / ("grompp_pp_halide_complex_posres_posres_lig.top"
                                                 if restrained
                                                 else "grompp_pp_halide_complex_none.top"))
        return engine(name, argv, cwd, stdin, env, timeout)

    ws_ctx.process = run
    return ws_ctx


def _placements(ctx, case: str = "") -> dict:
    """The spec of two placements of the complex's halogenated ligand and each one's system
    as solvating it would leave it: the complex with the ligand where the candidate placed
    it, so no shift lies between the build and the maps. The second candidate is moved
    rigidly from the first by 0.1 Å, both half-maps noise; ``separated``: by 8 Å, both
    half-maps holding density where the first lies; ``unresolved``: not at all, in that
    density; ``missing_competitor``: no retry of a failed stage allowed."""
    import shutil

    import yaml
    from tests.conftest import (
        ACETONE,
        HALIDE_COMPLEX_GRO,
        HALIDE_COMPLEX_TOP,
        HALIDE_LIGAND,
        complex_manifest,
        planted_system,
    )
    from tests.unit.analysis.test_poses import write_map

    from myrmidon.workflows import ligand_placement

    ws = ctx.workspace
    data = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                           / "ligand_placement.yaml").read_text())
    systems, inputs = {}, ws.root / "inputs"
    inputs.mkdir()
    moved = {"separated": 0.8, "unresolved": 0.0}.get(case, 0.01)  # nm, along z
    for n, name in enumerate(("a", "b")):
        rows = [line[:20] + "".join(
            f"{float(line[20 + 8 * k:28 + 8 * k]) + moved * n * (k == 2):8.3f}"
            for k in range(3)) if line[5:10].strip() == "LIG" else line
            for line in HALIDE_COMPLEX_GRO.splitlines()]
        stage = f"build_{name}"
        shutil.copytree(ACETONE / "amber03.ff", ws.stage(stage) / "amber03.ff")
        systems[f"placement_{name}"] = planted_system(
            ctx, complex_manifest("LIG", HALIDE_LIGAND), HALIDE_COMPLEX_TOP,
            "\n".join(rows) + "\n", stage=stage)
        (ws.stage(stage) / "index.ndx").write_text("[ System ]\n1 2 3 4 5 6\n")
        systems[f"placement_{name}"]["index"] = ws.relpath(ws.stage(stage) / "index.ndx")
        ligand = [line for line in rows[2:-1] if line[5:10].strip() == "LIG"]
        xyz = [[10 * float(line[20 + 8 * j:28 + 8 * j]) for j in range(3)] for line in ligand]
        (inputs / f"placement_{name}.pdb").write_text("".join(
            f"HETATM{k:5d} {line[10:15].strip():<4} LIG A   1    "
            + "".join(f"{v:8.3f}" for v in at) + "  1.00  0.00          "
            + f"{line[10:15].strip().rstrip('0123456789').capitalize():>2}\n"
            for k, (line, at) in enumerate(zip(ligand, xyz, strict=True), 1)) + "END\n")
        if case in ("separated", "unresolved") and n == 0:
            for half in (1, 2):
                write_map(ws.root / "maps" / f"half_{half}.mrc", xyz, shape=(24, 24, 24),
                          spacing=1.0, noise=0.05 * half)
    # the receptor as deposited: the protein's residue, every heavy atom of it, by chain,
    # without the ligand; the built system keeps its CA and CB alone
    (inputs / "receptor.pdb").write_text("".join(
        f"ATOM  {k:5d}  {name:<3} ALA A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
        f"           {name[0]}\n" for k, (name, x, y, z) in enumerate((
            ("N", 9.5, 11.3, 10.0), ("CA", 10.0, 10.0, 10.0), ("C", 9.4, 8.9, 10.8),
            ("O", 9.9, 7.8, 10.9), ("CB", 11.0, 10.0, 10.0)), 1)) + "END\n")
    data["system"]["source"] = {"structure": "inputs/receptor.pdb"}
    data["system"]["states"] = {"LIG": {"smiles": "OC(=O)Cl", "net_charge": 0,
                                        "atom_types": "gaff2", "charge_method": "bcc"}}
    data["design"]["regime"] = "R2"
    data["refinement"]["force_constant"] = 1000.0
    data["figures"]["contour"] = "1.5 sigma"
    data["evaluation"]["criterion"] = "gap_exceeds_both_ranges"
    # the work map spelled with a leading ./, as the mandate pins it without one
    data["maps"] = {"work": "./maps/half_1.mrc", "reserved": "maps/half_2.mrc",
                    "experimental_resolution_a": 3.0}
    data["site"]["local_resolution_a"] = 4.0
    data["budget"]["ceiling_core_h"] = 5000.0
    if case == "missing_competitor":
        data["evaluation"]["retry_allowance"] = 0
        data["budget"]["model_fixes"] = 0
    return {"spec": data, "systems": systems}


class _Interrupted(BaseException):
    """The process running the walk stopped, as a killed session stops it."""


def _placement_ran(placement_ctx, tmp_path, monkeypatch, interrupt: str = "",
                   case: str = "", before_scores=None, completes: bool = True):
    """The placement spec of ``_placements`` (its ``case``) carried through the workflow's
    own build, to its mandate, approved and resumed to a refereed report: the receptor
    selected, the candidates assessed and rigidly placed on the work map (ChimeraX
    answering as a program that saves each placement where it was given), each
    candidate's atoms bound and pinned. Parametrising the ligand and solvating each
    candidate need their programs: those two steps answer with the files they would write.
    ``interrupt``: stop once after the first score on this map role;
    ``before_scores``: called on the study once, before the first release is scored;
    ``completes``: whether the resumed run must reach its report;
    ``missing_competitor``: the second candidate's second release crashes on every
    attempt. (the study, the build's systems, the proposal, the result, the referee)."""
    import yaml
    from tests.conftest import GROMACS_FIXTURES, sign
    from tests.unit.server.agent.test_workflow import Referee
    from tests.unit.workflows.test_ligand_placement import _fitted_as_given

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observation import Observation
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.execution import jobs
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.execution.simulated import Completed, Failed

    ctx, eps, path = placement_ctx, tmp_path / "eps", tmp_path / "spec.yaml"
    ws = ctx.workspace
    held = _placements(ctx, case)
    if case == "gpu":
        from myrmidon.config import ComputeDefaults

        ctx.config.compute = ComputeDefaults(gpu_partition="accelerated", partitions={
            "accelerated": {"cores_per_node": 16, "gpus_per_node": 4, "node_exclusive": False,
                            "cpu_weight": 1, "gpu_weight": 8, "billing_rule": "sum",
                            "gpu": {"ranks_per_gpu": 1, "threads_per_rank": 2,
                                    "offload": {"nb": "gpu"}}}})
        held["spec"]["refinement"]["gpus"] = 1
        held["spec"]["releases"]["gpus"] = 2
        ctx.backend.outcomes = lambda spec: Completed(elapsed_s=360 if spec.resources.gpus else 0)
    path.write_text(yaml.safe_dump(held["spec"]))
    engine, fitted = ctx.process, _fitted_as_given([])
    ctx.process = (lambda name, argv, *rest: fitted(name, argv, *rest) if name == "chimerax"
                   else engine(name, argv, *rest))
    built = iter(held["systems"].values())

    def wrote(step: str, artifacts: list) -> Observation:
        """The step's files, recorded as the step records what it writes."""
        ws.ledger.append(ProvenanceEvent(tool=step, outputs=artifacts))
        return Observation(ok=True, summary=f"{step} wrote its files", artifacts=artifacts)

    def parametrised(ctx, request):
        itp = ws.stage("ligand_parametrize") / "LIG.itp"
        itp.write_text("; the ligand's parameters\n")
        return wrote(jobs.parametrize_ligand.step.name,
                     [ArtifactRef.from_path(itp, "itp", root=ws.root)])

    def solvated(ctx, request):
        return wrote(real_build.step.name, [
            ArtifactRef.from_path(ws.resolve(p), role, root=ws.root)
            for role, p in next(built).items() if role in ("structure", "topology", "index")])

    real_build = jobs.build_system

    for name, stand_in in (("parametrize_ligand", parametrised), ("build_system", solvated)):
        stand_in.step = getattr(jobs, name).step
    monkeypatch.setattr(jobs, "parametrize_ligand", parametrised)
    monkeypatch.setattr(jobs, "build_system", solvated)
    if case == "missing_competitor":
        ctx.backend.outcomes = lambda spec: (
            Failed(GROMACS_FIXTURES / "mdrun_settle_crash.log")
            if spec.argv[spec.argv.index("-deffnm") + 1] == "placement_b_release_2"
            else Completed(elapsed_s=0.0))
    aim, done = held["spec"]["aim"], FakeMessage(content="Done.")
    proposed = WorkflowRunner("fake", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                              critic_completion_fn=scripted(says("approve")), spec=path
                              ).run(aim)
    assert proposed.awaits_approval, (proposed.status, proposed.blocker)
    assert not open_jobstore(ws).list()
    sign(ctx)
    from myrmidon.workflows.ligand_placement import scoring

    real = scoring.score_release

    def first(ctx, params):
        if interrupt and params.role != interrupt:
            return real(ctx, params)
        monkeypatch.setattr(scoring, "score_release", real)
        if before_scores is not None:
            before_scores(ws)
        observed = real(ctx, params)
        if interrupt and observed.ok:  # the walk stopped during evaluation
            raise _Interrupted
        return observed

    monkeypatch.setattr(scoring, "score_release", first)
    if interrupt:
        with pytest.raises(_Interrupted):
            WorkflowRunner("fake", ctx, transcript_dir=eps, lead_completion_fn=scripted(),
                           critic_completion_fn=scripted(says("approve"))).run(aim, resume=True)
    if interrupt == "reserved":
        from myrmidon.core.simulation import read_protocol
        from myrmidon.execution.files import FileReadRequest, read_file
        from myrmidon.workflows.ligand_placement.evidence import evidence

        score = next(e.outputs[0] for e in ws.ledger.events() if e.tool == scoring.STEP
                     and e.params["role"] == "reserved" and e.ok)
        partial = read_file(ctx, FileReadRequest(path=score.path))

        design = read_protocol(ws).design_of("ligand_placement")
        held_scores = evidence(ws, design, ws.ledger.events())["releases"]
        assert not any(row["reserved"] for row in held_scores.values())
        assert not partial.ok and partial.error.code == "FILE_SEALED"
    referee = Referee()
    result = WorkflowRunner(
        "fake", ctx, transcript_dir=eps, images=True,
        lead_completion_fn=led(
            # woken on the crashed release, the lead leaves it as it ended
            *([done] if case == "missing_competitor" else []),
            calls("script_run", walltime_min=2, code=PLACEMENT_ANALYSIS),
            calls("study_report", claims=[]), done),
        critic_completion_fn=referee.completion).run(aim, resume=True)

    if interrupt == "reserved":
        assert read_file(ctx, FileReadRequest(path=score.path)).ok
    assert result.status == "completed" or not completes, (
        result.blocker, result.lead_episodes[-1:] and result.lead_episodes[-1].error)
    return ws, held, proposed, result, referee


@pytest.mark.parametrize("case", ["", "gpu"], ids=["cpu", "gpu"])
def test_a_ligand_placement_spec_runs_end_to_end_to_its_report(placement_ctx, tmp_path,
                                                                monkeypatch, case):
    """A ligand placement spec carried from its file to a refereed report with no model
    writing the setup. The workflow selects the receptor, assesses the candidates on the work
    map, builds each candidate (``_placement_ran``), compiles the same stages for both, each
    on its own system, and the mandate the critic passes; approved and resumed, every
    candidate is prepared, refined on the work map and released twice with the density off,
    each release verified from its run input. The walk then has the workflow score every
    release's scored window on the work map and, the reserved map opened only then, on it;
    the lead's script saves the three figures; the report states the three findings as
    measurements from the workflow's scores, choosing no candidate, and a referee shown the
    figures and the same record approves."""
    import os
    import shutil

    from tests.unit.orchestration.test_report import _ran

    from myrmidon.core.access import sealed_files
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol
    from myrmidon.execution import sandbox
    from myrmidon.execution.files import FileReadRequest, read_file
    from myrmidon.execution.jobs import Spend, spent_under_mandates
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.workflows import ligand_placement
    from myrmidon.workflows.ligand_placement.evidence import FIGURES

    if sandbox.abi() >= sandbox.NEEDED_ABI:
        placement_ctx.config.sandbox.mode = "enforce"
    request = FileReadRequest(path="maps/half_2.mrc")
    ws, held, proposed, result, referee = _placement_ran(
        placement_ctx, tmp_path, monkeypatch, case=case)
    assert read_file(placement_ctx, request).ok
    ctx = placement_ctx
    record = json.loads((ws.root / "report.json").read_text())
    placed, protocol = record["ligand_placement"], read_protocol(ws)
    stages = [s for c in ("placement_a", "placement_b")
              for s in (*(f"{c}_{p}" for p in ("em", "nvt", "npt", "refine")),
                        f"{c}_release_1", f"{c}_release_2")]
    assert (proposed.awaits_approval, result.guide,
            sorted(job.label for job in open_jobstore(ws).list()),
            [v.checkpoint for v in proposed.critic_verdicts + result.critic_verdicts]) == (
        True, ligand_placement.WORKFLOW.guide, sorted(f"stage:{s}" for s in stages),
        ["pre_spend", "post_analysis"])
    jobs = {job.label.removeprefix("stage:"): job for job in open_jobstore(ws).list()}
    for name in stages:
        count = 0
        if case == "gpu":
            count = 2 if "_release_" in name else int(name.endswith("_refine"))
        job = jobs[name]
        assert (job.spec.resources.gpus, job.meta["collected"]) == (count, True)
        if count:
            assert (job.spec.resources.partition, job.meta["core_h_billed"]) == (
                "accelerated", count)
    assert spent_under_mandates(ws, {jobs[stages[0]].meta["mandate"]}, ctx.backend,
                                ctx.config.compute) == Spend(used=10 if case == "gpu" else 0)
    assert sorted(protocol.design_of("ligand_placement").stages()) == sorted(stages)
    orientation = placed["orientation_discrimination"]
    scored = sorted((e.params["release"], e.params["role"]) for e in ws.ledger.events()
                    if e.tool == "ligand_placement_scores" and e.ok)
    releases = [s for s in stages if "_release_" in s]
    # the workflow scored every release once on each map, the reserved one after the freeze
    assert (scored, placed["score_kind"], orientation["incomplete"],
            {c: [r["status"] for r in rows] for c, rows in placed["release_persistence"].items()},
            placed["site_support"]["maps"]["reserved"]["path"]) == (
        sorted((r, role) for r in releases for role in ("work", "reserved")), "held_out", [],
        {c: ["released", "released"] for c in ("placement_a", "placement_b")},
        "maps/half_2.mrc")
    # measurements alone: both releases of each candidate on each map, every pair once, no
    # candidate chosen; the referee's snapshot binds the same record
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.report import review_snapshot

    by_map = orientation["by_map"]
    for candidate, row in by_map["work"]["candidates"].items():
        assert [(r["parent"], r["seed"]) for r in row["releases"]] == [
            (f"{candidate}_refine", n) for n in (1, 2)]
    assert (orientation["status"], sorted(by_map),
            {role: {c: [r["run_id"] for r in row["releases"]]
                    for c, row in held_map["candidates"].items()}
             for role, held_map in by_map.items()},
            [(p["left"], p["right"]) for p in by_map["reserved"]["pairs"]]) == (
        "complete", ["reserved", "work"],
        dict.fromkeys(("reserved", "work"), {c: [StageRun.all(ws, f"{c}_release_{n}")[-1].run_id
                                                for n in (1, 2)]
                                            for c in ("placement_a", "placement_b")}),
        [("placement_a", "placement_b")])
    assert not {"preferred", "set", "outcome"} & set(orientation)
    assert review_snapshot(ctx, "post_analysis")["workflow_findings"][
        "orientation_discrimination"] == orientation
    reserved = ws.resolve(request.path)
    original = reserved.read_bytes()
    settled = reserved.stat().st_mtime - 10
    os.utime(reserved, (settled, settled))
    assert reserved not in sealed_files(ws.root)
    replacement = reserved.with_suffix(".new")
    replacement.write_bytes(ws.resolve("maps/half_1.mrc").read_bytes())
    shutil.copystat(reserved, replacement)
    replacement.replace(reserved)
    denied = read_file(ctx, request)
    assert not denied.ok and denied.error.code == "FILE_SEALED"
    reserved.write_bytes(original)
    assert read_file(ctx, request).ok
    _ran(ws, releases[-1])
    assert read_file(ctx, request).error.code == "FILE_SEALED"
    # a later assessment of another work map (a draft's) is not the approved one: no release
    # is scored by it
    from myrmidon.workflows.ligand_placement.evidence import agreed
    from myrmidon.workflows.ligand_placement.scoring import ScoreRequest, score_release

    where = ws.resolve(next(a.path for e in ws.ledger.events()
                            if e.tool == "ligand_placement_assessment" for a in e.outputs
                            if a.path.endswith("assessment.json")))
    draft = json.loads(where.read_text())
    draft["maps"]["work"]["sha256"] = "d" * 64
    where.write_text(json.dumps(draft))
    ws.ledger.append(ProvenanceEvent(tool="ligand_placement_assessment", outputs=[
        ArtifactRef.from_path(where, "measurement_data", root=ws.root)]))
    refused = score_release(ctx, ScoreRequest(release=releases[0], role="work"))
    assert (agreed(ws, ligand_placement.SPEC.model_validate(held["spec"])),
            refused.error.code) == (None, "ASSESSMENT_UNRECORDED")
    assert [f["role"] for f in record["figures"]] == list(FIGURES)
    assert referee.images[-1] == [((ws.root / f["path"]).read_bytes(), "image/png")
                                  for f in record["figures"]]


def test_placement_approval_and_referee_show_the_same_evidence(placement_ctx, tmp_path,
                                                                monkeypatch):
    """The approval, the report and the referee's snapshot state one record: on a work map
    of 1 Å voxels, the model-density blur of 2 Å by its rule, the researcher's experimental
    3 Å and local 4 Å resolutions each apart; every release's measurements beside its scores,
    a geometry the spec gave no alignment for unavailable with its reason beside a complete
    map comparison; and the same record read again from the reopened study."""
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.workspace import Workspace
    from myrmidon.orchestration.report import review_snapshot, workflow_rows
    from myrmidon.orchestration.spec import pinned_spec, spec_rows

    ws = _placement_ran(placement_ctx, tmp_path, monkeypatch)[0]
    placed = json.loads((ws.root / "report.json").read_text())["ligand_placement"]
    rows = {r["field"]: r for r in spec_rows(placement_ctx, pinned_spec(ws)[1])}
    approved = placed["approved"]
    assert ({k: v["value"] for k, v in approved["resolutions"].items()},
            [rows[f]["value"] for f in ("evaluation.resolution_a",
                                        "maps.experimental_resolution_a",
                                        "site.local_resolution_a")]) == (
        {"model_density_blur_a": 2.0, "experimental_resolution_a": 3.0,
         "local_resolution_a": 4.0}, ["nyquist", 3.0, 4.0])
    assert len({rows[f]["basis"] for f in ("evaluation.resolution_a",
                                           "maps.experimental_resolution_a",
                                           "site.local_resolution_a")}) == 3
    from myrmidon.core.study_spec import workflow

    owner = workflow("ligand_placement")
    audit = owner.recompute(ws, tie_tolerance=0.0)
    motion = owner.motion(ws)
    indexed = owner.observations(audit, motion)
    assert indexed["endpoints/placement_a/placement_b"]["value"] == pytest.approx(
        placed["release_measurements"]["refined"]["pairs"][0]["rmsd_a"])
    assert not motion["missing"]
    for role, scores in audit["maps"].items():
        reported = placed["orientation_discrimination"]["by_map"][role]
        for name, row in reported["candidates"].items():
            assert scores["summary"][name]["means"] == pytest.approx(row["release_means"])
            for release in row["releases"]:
                frames = scores["releases"][release["release"]]["frames"]
                assert [f["frame"] for f in frames] == release["frames"]
    measured = placed["release_measurements"]
    assert (placed["orientation_discrimination"]["status"],
            {r["unavailable"][0] for r in measured["releases"].values()},
            sorted(measured["refined"]["drift_a"])) == (
        "complete", {"alignment_atoms_unspecified"}, ["placement_a", "placement_b"])
    # the referee's snapshot, and the study opened again, read the same record
    snapshot = review_snapshot(placement_ctx, "post_analysis")["workflow_findings"]
    again = Workspace.open(ws.root)
    reread = workflow_rows(again, read_protocol(again), list(again.ledger.events()))[1]
    assert [json.loads(json.dumps({k: held[k] for k in ("approved", "release_measurements")},
                                  default=str)) for held in (snapshot, reread)] == [
        {"approved": approved, "release_measurements": measured}] * 2


# (the case of ``_placements``, interrupted map, comparison status, gaps, whether the second
# candidate's mean differs from the first's on the reserved map, the stated criterion): the
# first candidate in the maps' density and the second 3 Å from it, both in one place, the
# second's second release crashed on every attempt
COMPARISONS = [
    ("separated", "reserved", "complete", [], True, [True]),
    ("unresolved", "work", "complete", [], False, [False]),
    ("missing_competitor", "reserved", "incomplete",
     [{"release": "placement_b_release_2", "reason": "failed"}], None, [None]),
]


@pytest.mark.parametrize("case,role,status,gaps,differs,criterion", COMPARISONS)
def test_placement_preserves_the_comparison_through_resume(
        placement_ctx, tmp_path, monkeypatch, case, role, status, gaps, differs, criterion):
    """A placement whose walk is interrupted during scoring and resumed on
    the same ledger: each candidate's first stage compiled on its own built system, every
    release run that completed is scored once on each map and
    measured once, the report's comparison reads each release's latest run, the rigid
    placements of the real assessment are scored on the reserved map once every candidate
    settled, and the referee's snapshot states the same comparison."""
    from myrmidon.core.stage_run import StageRun
    from myrmidon.orchestration.report import review_snapshot
    from myrmidon.workflows.ligand_placement import scoring

    ws, held = _placement_ran(placement_ctx, tmp_path, monkeypatch, interrupt=role,
                              case=case)[:2]
    events = list(ws.ledger.events())
    releases = [r for c in held["systems"] for r in (f"{c}_release_1", f"{c}_release_2")
                if StageRun.all(ws, r)]
    scored = sorted((e.params["release"], e.params["role"]) for e in events
                    if e.tool == scoring.STEP and e.ok)
    measured = [a.path for e in events if e.tool == scoring.STEP and e.ok
                for a in e.outputs if "_geometry_" in a.path]
    placed = json.loads((ws.root / "report.json").read_text())["ligand_placement"]
    orientation = placed["orientation_discrimination"]
    pair = orientation["by_map"]["reserved"]["pairs"][0]
    rigid = placed["approved"]["assessment"]["placements"]
    # each candidate's first stage compiled on its own built system, where its build placed it
    assert {e.params["stage"]: [a.path for a in e.inputs if a.path.endswith(".gro")]
            for e in events if e.tool == "stage_prepare" and e.params["stage"].endswith("_em")
            } == {f"{c}_em": [files["structure"]] for c, files in held["systems"].items()}
    assert (scored, len(measured)) == (
        sorted((r, role) for r in releases for role in ("work", "reserved")), len(releases))
    assert (orientation["status"], orientation["incomplete"],
            None if pair["difference"] is None else abs(pair["difference"]) > 1e-6,
            [p["gap_exceeds_both_ranges"] for p in orientation["requested_calculation"]["pairs"]]
            ) == (status, gaps, differs, criterion)
    assert (sum(e.tool == scoring.RIGID_STEP and e.ok for e in events),
            all(r["reserved"] is not None for r in rigid.values()),
            {r["kind"] for r in rigid.values()}) == (1, True, {"candidate", "decoy"})
    snapshot = review_snapshot(placement_ctx, "post_analysis")["workflow_findings"]
    assert json.loads(json.dumps(snapshot["orientation_discrimination"], default=str)) == \
        orientation


def _first_score(ws, release: str, role: str) -> Path:
    from myrmidon.workflows.ligand_placement.scoring import STEP

    return next(ws.resolve(a.path) for e in ws.ledger.events() if e.tool == STEP and e.ok
                and e.params == {"release": release, "role": role} for a in e.outputs
                if f"_{role}_" in a.path)


def _parent_shrunk(ws):
    """The first candidate's refined structure left with one atom, before any release is
    scored: no reference for its releases' geometry."""
    from myrmidon.core.stage_run import StageRun

    path = ws.resolve(StageRun.all(ws, "placement_a_refine")[-1].file("structure").path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], "    1", lines[2], lines[-1]]) + "\n")


def _stale(ws):
    """A score record of the first release on the reserved map, of a run other than its
    latest, with other values, recorded beside the genuine one."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.workflows.ligand_placement.scoring import STEP

    genuine = _first_score(ws, "placement_a_release_1", "reserved")
    record = json.loads(genuine.read_text())
    stale = genuine.with_name("placement_a_release_1_reserved_stale.json")
    stale.write_text(json.dumps({**record, "run_id": "placement_a_release_1@stale",
                                 "correlation": [0.99] * len(record["correlation"])}))
    ws.ledger.append(ProvenanceEvent(tool=STEP, params={"release": "placement_a_release_1",
                                                        "role": "reserved"},
                                     outputs=[ArtifactRef.from_path(stale, "measurement_data",
                                                                    root=ws.root)]))


def _lost(ws):
    _first_score(ws, "placement_a_release_1", "reserved").unlink()


def _reassessed(ws):
    path = ws.resolve(next(a.path for e in ws.ledger.events()
                           if e.tool == "ligand_placement_assessment" for a in e.outputs
                           if a.path.endswith("assessment.json")))
    path.write_text(path.read_text() + " ")


def _repinned(ws):
    """The first candidate's pinned binding rewritten with another receptor atom."""
    from myrmidon.workflows.ligand_placement.measures import BINDINGS

    path = ws.stage(BINDINGS) / "placement_a.json"
    held = json.loads(path.read_text())
    path.write_text(json.dumps({**held, "receptor": held["receptor"][:-1]}))


def _replaced_work_map(ws):
    ws.resolve("maps/half_1.mrc").write_bytes(ws.resolve("maps/half_2.mrc").read_bytes())


def _replaced_map(ws):
    """The reserved map replaced with another valid map after approval."""
    ws.resolve("maps/half_2.mrc").write_bytes(ws.resolve("maps/half_1.mrc").read_bytes())


@pytest.mark.parametrize("change,code", [
    (_repinned, "RELEASE_UNBOUND"),
    (_replaced_map, "PLACEMENT_UNSCORABLE"),
    (_replaced_work_map, "PLACEMENT_UNSCORABLE"),
])
def test_a_release_is_scored_only_on_the_approved_inputs(
        placement_ctx, tmp_path, monkeypatch, change, code):
    from myrmidon.core.access import sealed_files
    from myrmidon.workflows.ligand_placement import scoring

    ws = _placement_ran(placement_ctx, tmp_path, monkeypatch, before_scores=change,
                        completes=False)[0]
    assert sealed_files(ws.root) == {ws.resolve("maps/half_2.mrc")}
    scores = [e for e in ws.ledger.events() if e.tool == scoring.STEP]
    refused = [e for e in scores if not e.ok]
    assert ([(e.params["release"], e.error.code, e.inputs) for e in refused][:1],
            {e.params["role"] for e in scores if e.ok} <= {"work"},
            any(e.tool == scoring.RIGID_STEP and e.ok for e in ws.ledger.events())) == (
        [("placement_a_release_1", code, [])], True, False)


# (what happens to the study, before its releases are scored or after its report; the
# comparison's status and gaps; the first release's geometry unavailable): a parent
# refinement unusable as a reference for the geometry, its map scores kept; a stale record
# beside the genuine one; a scored record lost, never scored again; the assessment changed
# after approval, so no score is computed by what the approval pinned
EVIDENCE = [
    ("before", _parent_shrunk, "complete", [], ["parent_refinement_atom_count_differs"]),
    ("after", _stale, "complete", [], ["alignment_atoms_unspecified"]),
    ("after", _lost, "incomplete", [{"release": "placement_a_release_1", "role": "reserved",
                                     "reason": "record_lost"}],
     ["alignment_atoms_unspecified"]),
    ("after", _reassessed, "incomplete", None, ["alignment_atoms_unspecified"]),
]


@pytest.mark.parametrize("when,change,status,gaps,geometry", EVIDENCE)
def test_placement_evidence_stays_with_the_record_that_holds_it(
        placement_ctx, tmp_path, monkeypatch, when, change, status, gaps, geometry):
    """What a placement's comparison rests on is each release's latest run and the record
    the ledger wrote of it, computed by what the approval pinned: a record of another run,
    a lost record or a changed assessment supports no comparison, and a lost record is not
    scored again on the opened reserved map; a geometry with no reference is recorded
    unavailable beside the release's scores, the reserved map scored all the same."""
    from myrmidon.core.simulation import read_protocol
    from myrmidon.orchestration.report import workflow_rows
    from myrmidon.workflows.ligand_placement import scoring

    ws = _placement_ran(placement_ctx, tmp_path, monkeypatch,
                        before_scores=change if when == "before" else None)[0]
    if when == "after":
        change(ws)
        assert scoring.evaluate(placement_ctx) is None  # nothing is scored again
    found = workflow_rows(ws, read_protocol(ws), list(ws.ledger.events()))[1]
    orientation = found["orientation_discrimination"]
    reserved = sorted(e.params["release"] for e in ws.ledger.events()
                      if e.tool == scoring.STEP and e.ok and e.params["role"] == "reserved")
    assert (orientation["status"],
            orientation["incomplete"] if gaps is not None else None,
            found["release_measurements"]["releases"]["placement_a_release_1"]["unavailable"],
            len(set(reserved))) == (status, gaps, geometry, 4)
    if change is _stale:
        assert 0.99 not in [r["mean"] for row in orientation["by_map"]["reserved"][
            "candidates"].values() for r in row["releases"]]


@pytest.mark.parametrize("regime", ["R3", "R4"])
def test_site_only_placement_stops_before_system_build(ws_ctx, tmp_path, monkeypatch, regime):
    """A placement spec with its regime undecided is carried to its assessment on the work
    map and a mandate that waits on the regime. With a site-only regime chosen and the
    refinement and releases left out, the same assessment is reused, no candidate placed
    again; the mandate pins it, approved at no engine cost and resumed to a report of the
    site evidence alone. No ligand is parametrised, no system solvated, no job submitted and
    the reserved map never read."""
    import yaml
    from scipy.spatial.transform import Rotation
    from tests.conftest import FIXTURES, sign
    from tests.unit.analysis.test_poses import write_map
    from tests.unit.workflows.test_ligand_placement import ASYMMETRIC, _fitted_by

    from myrmidon.core.mandate import read_mandate
    from myrmidon.execution import jobs
    from myrmidon.execution.jobstore import open_jobstore
    from myrmidon.workflows import ligand_placement
    from myrmidon.workflows.ligand_placement import assessment
    from myrmidon_study import poses

    ws, path = ws_ctx.workspace, tmp_path / "spec.yaml"
    ws_ctx.process = _fitted_by(Rotation.identity(), 0.0, {})
    inputs = ws.root / "inputs"
    inputs.mkdir()
    (inputs / "receptor.pdb").write_text((FIXTURES / "1l2y_model1.pdb").read_text())
    at = [xyz for _, xyz in ASYMMETRIC]
    for name, move in (("placement_a", 0.0), ("placement_b", 1.0)):
        assessment._write_pdb(inputs / f"{name}.pdb", [e for e, _ in ASYMMETRIC],
                              [(x, y, z + move) for x, y, z in at])
    write_map(inputs / "half_map_1.mrc", at, noise=0.02)
    (inputs / "half_map_2.mrc").write_bytes(b"never read")

    def never(*args, **kwargs):
        raise AssertionError("a site-only study parametrises, solvates and reads nothing more")

    for name in ("parametrize_ligand", "build_system"):
        monkeypatch.setattr(jobs, name, never)
    read = poses.read_map
    monkeypatch.setattr(poses, "read_map", lambda where, *a, **k: never() if str(
        where).endswith("half_map_2.mrc") else read(where, *a, **k))
    data = yaml.safe_load((Path(ligand_placement.__file__).parent / "specs"
                           / "ligand_placement.yaml").read_text())
    data["system"]["states"]["LIG"]["smiles"] = "ONCSC"

    def proposed(spec: dict):
        path.write_text(yaml.safe_dump(spec))
        return WorkflowRunner("fake", ws_ctx, transcript_dir=tmp_path / "eps",
                              lead_completion_fn=scripted(),
                              critic_completion_fn=scripted(says("approve")), spec=path
                              ).run(spec["aim"])

    def placed() -> int:
        return sum(e.tool == "ligand_placement_assessment" for e in ws.ledger.events())

    pending = proposed(data)
    assert (pending.awaits_approval, read_mandate(ws).questions, placed()) == (
        True, [ligand_placement.spec.BLOCKS["design.regime"][1]], 1)
    data["design"]["regime"] = regime
    del data["refinement"], data["releases"]
    chosen = proposed(data)
    mandate = read_mandate(ws)
    record = next(e.outputs[0] for e in ws.ledger.events()
                  if e.tool == "ligand_placement_assessment")
    assert (chosen.awaits_approval, mandate.questions, placed()) == (True, [], 1)
    assert (record.path, record.sha256) in {(p.path, p.sha256) for p in mandate.system_pins}
    sign(ws_ctx)
    result = WorkflowRunner(
        "fake", ws_ctx, transcript_dir=tmp_path / "eps",
        lead_completion_fn=led(calls("study_report", claims=[]), FakeMessage(content="Done.")),
        critic_completion_fn=scripted(says("approve"))).run(data["aim"], resume=True)
    assert result.status == "completed", result.blocker
    report = json.loads((ws.root / "report.json").read_text())["ligand_placement"]
    held = json.loads((ws.root / record.path).read_text())["scores"]
    assert ({c: r["mean"] for c, r in report["site_support"]["candidates"].items()},
            open_jobstore(ws).list()) == (
        {c: held[c]["correlation"] for c in ("placement_a", "placement_b")}, [])


def test_a_fresh_lead_and_referee_reconstruct_the_same_comparison(ws_ctx, tmp_path):
    """Two chemical states from two starts, the contrast stated against the arms' order and
    T(QM) asked over the closing half of each arm's constant-temperature conditioning. One
    start's pair is measured; the other's second arm ran and is unmeasured. The lead's
    report, delivered abbreviated, is read whole after its history is shortened and the
    session resumed, and from a fresh opening of the study: each start's signed difference
    in the stated direction, the missing arm with its reason, and each arm's control, the
    run its production read and the inspection that measured 250 K over the requested
    window, every event in the ledger. Revising the report from the same evidence changes
    what a review reads; nothing in the recovery or the revision books a run."""
    from dataclasses import replace

    from tests.conftest import _qmmm, coupled_study
    from tests.unit.workflows.test_qmmm import EIGHT, SITE, _coupled_log

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.observable import Observable, ScriptMeasurements
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import WorkflowSection, read_protocol, write_protocol
    from myrmidon.core.study_spec import spec_model
    from myrmidon.core.tool import REGISTRY
    from myrmidon.core.workspace import Workspace
    from myrmidon.execution.jobs import existing_jobstore
    from myrmidon.orchestration.position import LedgerView
    from myrmidon.orchestration.report import review_snapshot
    from myrmidon.orchestration.spec import resolved_criteria
    from myrmidon.server.agent.loop import RESULT_BUDGET, AgentLoop

    starts, arms = ("a", "b"), ("deprot", "prot")
    held = coupled_study(ws_ctx, [
        {"name": "minimise", "kind": "energy_minimization", "steps": 10},
        *(_qmmm(f"{step}_{arm}_{s}", **(
            {"ensemble": "NVT", "temperature_k": 300, "starts_from": "minimise"}
            if step == "settle" else {"starts_from": f"settle_{arm}_{s}"}))
          for s in starts for arm in arms for step in ("settle", "sample"))])
    data = {**SITE, "criteria": {"set": "qmmm-reporting@1", "overrides": {
        "qm_temperature": {"tolerance_sd": 3, "tail_fraction": 0.5}}}}
    criteria = resolved_criteria(spec_model(data).model_validate(data))[0]
    ws = ws_ctx.workspace
    write_protocol(ws, read_protocol(ws).model_copy(update={
        "criteria": criteria,
        "observables": {f"nac_{arm}_{s}": Observable(tool="script_run", over=f"sample_{arm}_{s}")
                        for s in starts for arm in arms},
        "workflow": WorkflowSection(kind="qmmm", design={
            "kind": "comparison", "comparisons": {COMPARISON: {
                "hypothesis": "the protonated lysine holds the near-attack geometry longer",
                "competing_explanation": "the starting conformer sets the geometry",
                "observable": "nac", "arms": list(arms), "contrast": "prot_minus_deprot",
                "matched_starts": [{"id": s, "independence": "independent_conformer",
                                    "stages": {arm: f"sample_{arm}_{s}" for arm in arms}}
                                   for s in starts]}}})}))

    def ran(stage: str, log: str = "", reads: str = "") -> tuple[str, str]:
        """A run of ``stage`` submitted on ``reads`` and collected with its coupled log:
        (its run id, the log's path)."""
        submitted = ws.ledger.append(ProvenanceEvent(
            tool="stage_run", params={"stage": stage}, knowledge_refs=[f"stage:{stage}"],
            inputs=[ArtifactRef.from_path(ws.root / reads, "restart", ws.root)] if reads else []))
        path = ws.stage(stage) / "cpmd.out"
        path.write_text(log or _coupled_log([(1, 300.0)]))
        ws.ledger.append(ProvenanceEvent(
            tool="job_status", knowledge_refs=[f"collects:{submitted}"],
            outputs=[ArtifactRef.from_path(path, "qm_log", ws.root)]))
        return f"{stage}@{submitted}", ws.relpath(path)

    inspected, measured = {}, {"a": {"prot": 0.62, "deprot": 0.31}, "b": {"prot": 0.40}}
    for s in starts:
        for arm in arms:
            control, log = ran(f"settle_{arm}_{s}", _coupled_log(list(enumerate(EIGHT, 1))))
            look = REGISTRY.call("stage_inspect", ws_ctx, {"stage": f"settle_{arm}_{s}"})
            inspected[f"{s}/{arm}"] = (control, look.provenance_id)
            run, _ = ran(f"sample_{arm}_{s}", reads=log)
            if arm in measured[s]:  # a script's record of it, as the harness keeps one
                kept = ScriptMeasurements(measurements=[{
                    "name": f"nac_{arm}_{s}", "stage": f"sample_{arm}_{s}", "unit": "",
                    "statistics": {"mean": measured[s][arm], "effective_samples": 20.0},
                    "context": {"run_id": run, "coverage": {"observed_start_ps": 0.0,
                                                            "observed_end_ps": 2.0}}}])
                ws.ledger.append(ProvenanceEvent(tool="script_run", mandate=held.digest,
                                                 measured=kept.measured(), result=kept))
    claim = {"claim": "protonating the lysine lengthens the near-attack geometry",
             "comparison": COMPARISON, "evidence": {"kind": "contrast", "comparison": COMPARISON}}
    store = existing_jobstore(ws)
    booked = (sum(e.tool == "stage_run" for e in ws.ledger.events()),
              len(store.list()) if store else 0)
    written = REGISTRY.call("study_report", ws_ctx, {"claims": [{
        **claim, "status": "inconclusive"}]})
    assert written.ok, written.summary
    first = review_snapshot(ws_ctx, "post_analysis")["digest"]

    # the lead reads its report back a page at a time; the pages joined are the record
    pages = []
    AgentLoop("fake", ws_ctx, transcript_dir=tmp_path / "eps", max_turns=40,
              completion_fn=paging("report.json", pages)).run("What does the report state?")
    assert all(len(json.dumps(sent)) <= RESULT_BUDGET.limit for sent, _ in pages)
    record = json.loads("".join(page for _, page in pages))
    assert record == json.loads((ws.root / "report.json").read_text())
    assert not record["deviations"]
    fresh = replace(ws_ctx, workspace=Workspace.open(ws.root))

    (result,) = record["claim_results"]
    evidence = record["claim_evidence"][COMPARISON]
    view = LedgerView.read(fresh.workspace)
    per_start = {p["start"]: p for p in evidence["per_start"]}
    # the stated contrast, prot minus deprot, against the arms' own order
    assert (sorted(per_start), per_start["a"]["contrast"], evidence["positive_starts"],
            evidence["negative_starts"], evidence["zero_starts"], evidence["incomplete_starts"]
            ) == (["a"], pytest.approx(0.31), 1, 0, 0, ["b"])
    assert {k: [u["arm"] for u in v] for k, v in evidence["unavailable"].items()} == {
        "b": ["deprot"]}
    assert all(u["reason"] for u in evidence["unavailable"]["b"])
    for row in evidence["arms"]:
        control, (run, inspection) = row["controls"]["control"], inspected[
            f"{row['start']}/{row['arm']}"]
        (window,) = control["measured"]
        assert (control["run"], control["traced_by"], control["inspection"], window["mean"],
                window["values_used"], window["tail_fraction"]) == (
            run, "input_hashes", inspection, pytest.approx(250.0), 4, 0.5)
        assert view.by_id[control["inspection"]].tool == "stage_inspect"
    assert all(view.by_id[a["event"]] for a in evidence["arms"] if a["event"])
    # the claim states the controls of each arm it contrasts as the comparison does
    assert result["controls"] == {f"{a['start']}/{a['arm']}": a["controls"]
                                  for a in evidence["arms"]}

    # the referee asks for the claim's scope; the lead revises from the same evidence
    assert REGISTRY.call("study_report", fresh, {"claims": [{
        **claim, "status": "inconclusive", "scope": "one complete start; the second lacks "
        "its deprotonated arm"}]}).ok
    store = existing_jobstore(ws)
    assert review_snapshot(fresh, "post_analysis")["digest"] != first
    assert (sum(e.tool == "stage_run" for e in ws.ledger.events()),
            len(store.list()) if store else 0) == booked
