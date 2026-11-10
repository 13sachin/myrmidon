"""GROMACS runs through the stage tools, on the mock engines: what a run that failed, a
rerun over frames, and a continuation leave."""

import time

import pytest

from myrmidon.core.tool import REGISTRY

GOOD_MDP = (
    "integrator = md\ndt = 0.002\nconstraints = h-bonds\nnsteps = 5000\n"
    "tcoupl = v-rescale\nref_t = 300\ntau_t = 0.1\ntc_grps = System\n"
    "coulombtype = PME\nrcoulomb = 1.0\nrvdw = 1.0\n"
)
def _write_pdb(ws):
    stage = ws.stage("fetch")
    pdb = stage / "input.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00\n"
        "END\n"
    )
    return ws.relpath(pdb)


def _wait_for_job(ctx, job_id, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        obs = REGISTRY.call("job_status", ctx, {"job_id": job_id})
        if obs.state in ("COMPLETED", "FAILED", "CANCELLED"):
            return obs
        time.sleep(0.1)
    raise AssertionError("job never finished")


EM_MDP = (
    "integrator = steep\nemtol = 100.0\nemstep = 0.01\nnsteps = 50000\n"
    "cutoff-scheme = Verlet\nnstlist = 1\ncoulombtype = PME\nrcoulomb = 1.0\n"
    "rvdw = 1.0\npbc = xyz\n"
)


# (the mock's fault, what the scheduler's or engine's word on the end says, the engine's
# own line in the log tail): a crash is not classified, its words come back for the reader.
# A job the scheduler kills is told by the one fact that decides the next step: how far it
# got, and that it can continue.
CRASHES = [
    ("lincs", [], "LINCS WARNING"),
    ("walltime", ["killed at its walltime", "10995 of 50000", "continue_run"], None),
]


@pytest.mark.parametrize("mode,says,words", CRASHES)
def test_a_failed_run_returns_its_log_for_the_reader(ws_ctx, monkeypatch, mode, says, words):
    from tests.conftest import NVT_STAGE, approved_study

    ws = ws_ctx.workspace
    prep = REGISTRY.call("gmx_pdb2gmx", ws_ctx, {"structure": _write_pdb(ws),
                                                 "forcefield": "amber99sb-ildn",
                                                 "water": "tip3p"})
    approved_study(ws_ctx, next(a.path for a in prep.artifacts if a.role == "structure"),
                   next(a.path for a in prep.artifacts if a.role == "topology"), [NVT_STAGE])
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt"}).ok
    monkeypatch.setenv("MOCK_GMX_FAIL", mode)
    submitted = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"})
    results = _wait_for_job(ws_ctx, submitted.job_id)
    assert results.state == "FAILED" and not results.ok
    assert (results.diagnosis is None) is not bool(says)
    for phrase in says:
        assert phrase in results.diagnosis
    if words:
        assert words in results.log_tail


FOUR_ATOMS_GRO = """\
four atoms
    4
    1MOL      C    1   1.000   1.000   1.000
    1MOL      O    2   1.150   1.000   1.000
    1MOL      H    3   1.000   1.120   1.000
    1MOL      N    4   1.000   1.000   1.090
   5.00000   5.00000   5.00000
"""
FOUR_ATOMS_TOP = """\
[ moleculetype ]
MOL 3
[ atoms ]
1 c 1 MOL C 1 0.5
2 o 1 MOL O 1 -0.5
3 h 1 MOL H 1 0.1
4 n 1 MOL N 1 -0.1
[ system ]
four atoms
[ molecules ]
MOL 1
"""


def _four_atoms(ws):
    mda = pytest.importorskip("MDAnalysis")
    stage = ws.stage("input")
    (stage / "mol.gro").write_text(FOUR_ATOMS_GRO)
    (stage / "mol.top").write_text(FOUR_ATOMS_TOP)
    (stage / "em.mdp").write_text(EM_MDP)
    (stage / "rerun.mdp").write_text(GOOD_MDP + "nstfout = 1\n")
    u = mda.Universe(str(stage / "mol.gro"))
    with mda.Writer(str(stage / "ref.trr"), n_atoms=4) as w:
        for i in range(4):
            u.atoms.positions = u.atoms.positions + 0.1
            u.trajectory.ts.time = float(i)
            w.write(u.atoms)
    return stage


def test_frames_are_minimised_and_reevaluated_under_one_topology(ws_ctx):
    """The two runs a force-field comparison is built from: frames of a reference minimised
    under a topology, measured against the reference; and the same frames re-evaluated for
    the topology's forces. Each is a stage, whichever job it comes to."""
    from tests.conftest import approved_study

    ws = ws_ctx.workspace
    _four_atoms(ws)
    approved_study(ws_ctx, "01_input/mol.gro", "01_input/mol.top", [
        {"name": "frames", "kind": "minimize", "steps": 10,
         "scan": {"parameter": "frames", "values": [0, 2, 3]}},
        {"name": "again", "kind": "single_point", "starts_from": "frames"}])
    frames = {"trajectory": "01_input/ref.trr"}
    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "frames",
                                                   "structure": "01_input/mol.gro"}).ok
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "frames", "inputs": frames,
                                              "walltime_min": 5})
    assert job.ok, job.summary
    done = _wait_for_job(ws_ctx, job.job_id)
    assert done.ok, done.summary
    assert (done.n_requested, done.n_minimised, done.n_converged) == (3, 3, 3)
    minimised = next(a.path for a in done.artifacts if a.role == "trajectory")
    geometry = REGISTRY.call("observable_measure", ws_ctx, {
        "structure": "01_input/mol.gro", "trajectory": minimised, "metric": "pair_distance",
        "pairs": {"C-O": [1, 2]}, "reference": "01_input/ref.trr"})
    assert geometry.ok, geometry.summary
    assert geometry.n_frames == 3 and geometry.mae is not None

    assert REGISTRY.call("stage_prepare", ws_ctx, {"stage": "again",
                                                   "structure": "01_input/mol.gro"}).ok
    rerun = REGISTRY.call("stage_run", ws_ctx, {"stage": "again", "inputs": frames,
                                                "walltime_min": 5})
    assert rerun.ok, rerun.summary
    collected = _wait_for_job(ws_ctx, rerun.job_id)
    assert collected.ok, collected.summary
    assert {"trajectory", "energy", "log"} <= {a.role for a in collected.artifacts}


def test_a_continuation_extends_the_run_input_that_wrote_the_checkpoint(ws_ctx):
    """Each extension goes further than the last; preparing the stage afresh starts a new line,
    and what continues then is that one, never an older extension in the same directory."""
    import re

    from tests.conftest import NVT_STAGE, approved_study, prepare_and_run, wait_for

    ws = ws_ctx.workspace
    stage = ws.stage("input")
    (stage / "conf.gro").write_text(
        "mock\n 3\n" + "    1ALA     CA    1   0.1   0.2   0.3\n" * 3 + "   2.5 2.5 2.5\n")
    (stage / "topol.top").write_text("[ system ]\nMock\n[ molecules ]\nProtein 1\n")
    approved_study(ws_ctx, "01_input/conf.gro", "01_input/topol.top", [NVT_STAGE])

    def steps_of(submitted):
        dump = ws.resolve(submitted.command[submitted.command.index("-s") + 1]).read_text()
        return int(re.search(r"nsteps\s*=\s*(\S+)", dump).group(1))

    refused = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert not refused.ok
    _, first = prepare_and_run(ws_ctx, "nvt", {"structure": "01_input/conf.gro"})
    assert wait_for(ws_ctx, first.job_id).ok
    miswritten = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "extend_ps": 1.0})
    assert miswritten.error.code == "STAGE_EXTEND_WITHOUT_CONTINUE"
    reach = []
    for _ in range(2):
        extended = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True,
                                                       "extend_ps": 1.0})
        assert extended.ok, extended.summary
        assert wait_for(ws_ctx, extended.job_id).ok
        reach.append(steps_of(extended))
    assert reach[1] > reach[0] > NVT_STAGE["steps"]
    _, again = prepare_and_run(ws_ctx, "nvt", {"structure": "01_input/conf.gro"})
    assert wait_for(ws_ctx, again.job_id).ok
    goes_on = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt", "continue_run": True})
    assert goes_on.ok, goes_on.summary
    assert steps_of(goes_on) == NVT_STAGE["steps"]
