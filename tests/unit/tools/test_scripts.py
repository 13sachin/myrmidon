"""script_run: research scripts as provenance-bearing jobs (local backend)."""

import subprocess
from pathlib import Path

import pytest
from tests.conftest import script_writer
from tests.unit.findings_catalog import blocking, unapproved

from myrmidon.core.tool import REGISTRY
from myrmidon.execution.simulated import SimulatedBackend

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t", "HOME": "/nonexistent-home",
}


def _write(ws, rel, text, mode=None):
    path = ws.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if mode is not None:
        path.chmod(mode)
    return rel


# (the call's kind and resources, where the run is placed, what it books): the same script
# is a job above the session envelope (1 core × 30 min) and runs in the session within it,
# and an analysis's results file is read back as its numbers.
PLACEMENTS = [
    ({"kind": "glue", "walltime_min": 30}, "job", 0.5),
    ({"kind": "glue", "walltime_min": 2}, "session", 0.0),
    ({"kind": "analysis", "walltime_min": 2, "results": "sum.json"}, "session", 0.0),
]


def _sum(ws_ctx, extra):
    """The summing script run on its input; a job of it lands with its declared output."""
    ws = ws_ctx.workspace
    _write(ws, "01_data/in.txt", "3 4\n")
    script = _write(
        ws, "analysis/sum.py",
        "import sys, pathlib, json\n"
        "a, b = pathlib.Path(sys.argv[1]).read_text().split()\n"
        "pathlib.Path('sum.txt').write_text(str(int(a) + int(b)) + '\\n')\n"
        "pathlib.Path('sum.json').write_text(json.dumps({'sum': int(a) + int(b)}))\n",
    )
    ws_ctx.backend = SimulatedBackend(writers=[script_writer(["sum.txt"])])
    return REGISTRY.call(
        "script_run", ws_ctx,
        {"script": script, "args": [str(ws.root / "01_data/in.txt")],
         "inputs": ["01_data/in.txt"], "outputs": ["sum.txt"], "wait_seconds": 20, **extra})


@pytest.mark.parametrize("extra,placement,core_h", PLACEMENTS)
def test_a_script_is_placed_by_what_it_asks_and_books_accordingly(ws_ctx, extra, placement,
                                                                  core_h):
    obs = _sum(ws_ctx, extra)
    assert (obs.ok, obs.state, obs.placement, obs.core_h_estimate, bool(obs.job_id),
            obs.script_kind) == (True, "COMPLETED", placement, core_h, placement == "job",
                                 extra["kind"])


@pytest.mark.parametrize("extra,placement,core_h", PLACEMENTS)
def test_a_script_run_records_what_it_read_and_wrote(ws_ctx, extra, placement, core_h):
    obs = _sum(ws_ctx, extra)
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert (event.kind, {a.role for a in event.inputs}, event.outputs[0].role) == (
        "call", {"script", "input"}, "output")


def test_a_script_run_in_the_session_writes_what_it_computed(ws_ctx):
    obs = _sum(ws_ctx, PLACEMENTS[1][0])
    assert (ws_ctx.workspace.root / obs.artifacts[0].path).read_text() == "7\n"


def test_an_analysis_results_file_is_read_back_as_its_numbers(ws_ctx):
    obs = _sum(ws_ctx, PLACEMENTS[2][0])
    assert ([a.role for a in obs.artifacts], obs.results) == (["output", "data"], {"sum": 7})

def test_missing_declared_output_fails_even_on_exit_zero(ws_ctx):
    ws = ws_ctx.workspace
    script = _write(ws, "analysis/noop.py", "print('done')\n")
    obs = REGISTRY.call(
        "script_run", ws_ctx,
        {"script": script, "kind": "glue", "outputs": ["result.csv"], "wait_seconds": 20},
    )
    assert not obs.ok
    assert obs.state == "COMPLETED" and obs.exit_code == 0
    assert obs.outputs_missing == ["result.csv"]
    assert "looked for in" in obs.summary and "the study root" in obs.summary


def test_inputs_and_outputs_resolve_against_cwd_and_the_study_root_alike(ws_ctx):
    """A script run inside a stage directory edits a file there: the input named relative
    to cwd and the output named relative to the study root are the same file, found either
    way, and both are hashed under their study-relative path."""
    ws = ws_ctx.workspace
    stage = ws.stage("select")
    (stage / "protein.pdb").write_text("ATOM      1  N   ALA A   1\n")
    script = _write(ws, "analysis/fix_chain.py",
                    "import pathlib\n"
                    "p = pathlib.Path('protein.pdb')\n"
                    "p.write_text(p.read_text().replace(' A ', ' B '))\n")
    rel = ws.relpath(stage)
    obs = REGISTRY.call("script_run", ws_ctx, {
        "script": script, "kind": "glue", "cwd": rel, "inputs": ["protein.pdb"],
        "outputs": [f"{rel}/protein.pdb"], "walltime_min": 2, "wait_seconds": 20})
    assert obs.ok, obs.summary
    assert [a.path for a in obs.artifacts] == [f"{rel}/protein.pdb"]
    assert any(a.path == f"{rel}/protein.pdb" and a.role == "input" for a in obs.inputs)
    assert (stage / "protein.pdb").read_text() == "ATOM      1  N   ALA B   1\n"
    refused = REGISTRY.call("script_run", ws_ctx, {
        "script": script, "kind": "glue", "cwd": rel, "inputs": ["absent.pdb"],
        "outputs": ["protein.pdb"], "walltime_min": 2})
    assert not refused.ok
    [finding] = [w for w in blocking(refused) if w.id.startswith("INPUT_MISSING")]
    assert rel in finding.message and "the study root" in finding.message
    assert str(ws.root) not in finding.message  # the study's names, not the machine's


def test_python_exception_is_diagnosed(ws_ctx):
    ws = ws_ctx.workspace
    script = _write(ws, "analysis/boom.py", "raise ValueError('bad input 42')\n")
    obs = REGISTRY.call("script_run", ws_ctx, {"script": script, "kind": "glue",
                                               "outputs": ["never.txt"], "wait_seconds": 20})
    assert not obs.ok
    assert obs.state == "FAILED"
    assert "ValueError: bad input 42" in obs.diagnosis
    assert obs.log_tail and "Traceback" in obs.log_tail


# (the call, the blocking findings it must carry). A whole program passed as the path is
# refused by the gate, not raised out of it as "File name too long"; a kind without what
# it needs (glue's outputs, an analysis's results) is refused before anything runs.
GATE_BLOCKS = [
    ({"script": "nope.py", "kind": "glue", "outputs": ["x"], "inputs": ["absent.dat"]},
     {"SCRIPT_MISSING", "INPUT_MISSING_0"}),
    ({"script": 'python3 -c "\n# write a gro\n' + "x = 1\n" * 60 + '"', "kind": "glue",
      "outputs": ["x"]}, {"SCRIPT_NOT_A_PATH"}),
    ({"script": "a" * 300 + ".py", "kind": "glue", "outputs": ["x"]}, {"SCRIPT_NOT_A_PATH"}),
    ({"script": "nope.py", "kind": "glue"}, {"SCRIPT_GLUE_NO_OUTPUT"}),
    ({"script": "nope.py", "kind": "analysis"}, {"SCRIPT_ANALYSIS_NO_RESULTS"}),
]


@pytest.mark.parametrize("call,ids", GATE_BLOCKS)
def test_gate_blocks_what_it_cannot_run(ws_ctx, call, ids):
    refused = REGISTRY.call("script_run", ws_ctx, call)
    assert not refused.ok
    assert ids <= {w.id for w in blocking(refused)}
    assert ws_ctx.workspace.ledger.get(refused.provenance_id).kind == "gate_refused"


def test_compute_budget_gate(ws_ctx):
    ws = ws_ctx.workspace
    script = _write(ws, "analysis/ok.py", "open('ok.txt', 'w').write('1')\n")
    ws_ctx.backend = SimulatedBackend(writers=[script_writer(["ok.txt"])])
    glue = {"script": script, "kind": "glue", "outputs": ["ok.txt"], "walltime_min": 30}
    ws_ctx.person = None
    refused = REGISTRY.call("script_run", ws_ctx, glue)
    assert not refused.ok
    assert [w.id for w in unapproved(refused)] == ["MANDATE_ABSENT"]
    assert "0.5 core-h" in unapproved(refused)[0].message

    from tests.workflow.test_approvals import _mandate, _sign

    _mandate(ws_ctx)
    _sign(ws_ctx)
    ok = REGISTRY.call("script_run", ws_ctx, {**glue, "wait_seconds": 20})
    assert ok.ok, ok.summary
    assert ws.ledger.get(ok.provenance_id).mandate

    ws_ctx.config.compute.node_exclusive = True
    ws_ctx.config.compute.cores_per_node = 48
    ws_ctx.config.compute.block_core_h = 20.0
    blocked = REGISTRY.call("script_run", ws_ctx, {**glue, "walltime_min": 60})
    assert not blocked.ok
    assert [w.id for w in blocking(blocked)] == ["COMPUTE_BUDGET_EXCEEDED"]
    assert "48.0 core-h" in blocking(blocked)[0].message  # 1 task rounds up to a node

    # within the envelope nothing is booked, so no budget finding: a physics script's one
    # finding says its numbers are its author's, and the report carries it
    physics = REGISTRY.call("script_run", ws_ctx, {**glue, "kind": "physics", "walltime_min": 2})
    assert physics.ok, physics.summary
    assert "SCRIPT_IS_PHYSICS" in {w.id for w in physics.findings}


def test_git_commit_and_dirty_flag_recorded(ws_ctx, tmp_path):
    repo = tmp_path / "research"
    repo.mkdir()
    script = repo / "analyze.py"
    script.write_text("open('out.txt', 'w').write('x')\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "v1"], check=True, env=_GIT_ENV)
    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()

    call = {"script": str(script), "kind": "glue", "outputs": ["out.txt"], "wait_seconds": 20}
    obs = REGISTRY.call("script_run", ws_ctx, call)
    assert obs.ok, obs.summary
    assert obs.git_commit == head and obs.git_dirty is False
    assert obs.inputs[0].role == "script" and obs.inputs[0].path == str(script)

    script.write_text("open('out.txt', 'w').write('y')\n")
    dirty = REGISTRY.call("script_run", ws_ctx, call)
    assert dirty.git_commit == head and dirty.git_dirty is True


class _StillRunning(SimulatedBackend):
    """A job that, once started, is still running at every poll."""

    def poll(self, handle, spec):
        from myrmidon.core.observation import JobState
        from myrmidon.execution.backend import JobStatus

        return JobStatus(state=JobState.RUNNING)


def test_unchanged_polls_are_not_ledger_events(ws_ctx):
    ws = ws_ctx.workspace
    script = _write(ws, "analysis/slow.py", "open('slow.txt', 'w').write('x')\n")
    ws_ctx.backend = _StillRunning()
    obs = REGISTRY.call("script_run", ws_ctx, {"script": script, "kind": "glue",
                                               "outputs": ["slow.txt"], "walltime_min": 30})
    before = sum(1 for ev in ws.ledger.events() if ev.tool == "job_status")
    for _ in range(10):
        REGISTRY.call("job_status", ws_ctx, {"job_id": obs.job_id})
    during = sum(1 for ev in ws.ledger.events() if ev.tool == "job_status")
    assert during - before <= 1  # only the QUEUED→RUNNING transition, not every poll



def _waiting_on_another(ws_ctx, rewrites: bool):
    """A job reading 01_scripts/data.txt submitted to run after another, which has run to its
    end and, when ``rewrites``, wrote that file as its declared output: (the study, the job).
    The node hashes the job's inputs as it starts and writes its execution record."""
    ws = ws_ctx.workspace
    _write(ws, "01_scripts/data.txt", "first\n")  # where the scripts run
    first = _write(ws, "analysis/first.py", "open('slow.txt', 'w').write('1')\n")
    second = _write(ws, "analysis/second.py",
                    "open('out.txt', 'w').write(open('data.txt').read())\n")
    wrote = {"first.py": ["slow.txt", *(["data.txt"] if rewrites else [])],
             "second.py": ["out.txt"]}
    ws_ctx.backend = SimulatedBackend(writers=[
        lambda spec, outcome: script_writer(wrote[Path(spec.argv[-1]).name])(spec, outcome)])
    ws_ctx.person = "researcher"
    queue = REGISTRY.call("script_run", ws_ctx, {
        "script": first, "kind": "glue", "walltime_min": 30, "outputs": wrote["first.py"]})
    job = REGISTRY.call("script_run", ws_ctx, {"script": second, "kind": "glue",
                                               "walltime_min": 30,
                                               "inputs": ["01_scripts/data.txt"],
                                               "outputs": ["out.txt"],
                                               "after": [queue.job_id]})
    assert queue.ok and job.ok, job.summary
    REGISTRY.call("job_status", ws_ctx, {"job_id": queue.job_id, "wait_seconds": 30})
    return ws, job.job_id


def _collected(ws_ctx, job_id):
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job_id, "wait_seconds": 30})
    return done.ok, "RECEIPT_INPUT_CHANGED" in {f.id for f in done.findings}


def test_a_job_whose_inputs_held_until_it_ran_is_accepted(ws_ctx):
    _, job = _waiting_on_another(ws_ctx, rewrites=False)
    assert _collected(ws_ctx, job) == (True, False)


def test_a_job_whose_input_a_hand_changed_while_it_waited_is_not_accepted(ws_ctx):
    ws, job = _waiting_on_another(ws_ctx, rewrites=False)
    (ws.root / "01_scripts" / "data.txt").write_text("edited\n")
    assert _collected(ws_ctx, job) == (False, True)


def test_a_job_whose_input_the_job_it_waited_on_wrote_is_accepted(ws_ctx):
    _, job = _waiting_on_another(ws_ctx, rewrites=True)
    assert _collected(ws_ctx, job) == (True, False)


def test_a_jobs_execution_record_says_it_started_and_how_it_ended(ws_ctx):
    _, job = _waiting_on_another(ws_ctx, rewrites=False)
    done = REGISTRY.call("job_status", ws_ctx, {"job_id": job, "wait_seconds": 30})
    assert (done.execution["exit_code"], bool(done.execution["started"])) == (0, True)