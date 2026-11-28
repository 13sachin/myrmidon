"""The workspace tools: a study's files read, written and checked, and a research script run.

script_run: research scripts as provenance-bearing runs, in the session or as jobs; a
script's run answered as the script would, its job simulated."""

import errno
from pathlib import Path

import pytest
from tests.conftest import script_writer, sign, structure_mandate
from tests.unit.findings_catalog import blocking, unapproved

from myrmidon.core.tool import REGISTRY
from myrmidon.execution import sandbox
from myrmidon.execution.simulated import SimulatedBackend

FIXTURES = Path(__file__).parents[2] / "fixtures"

TIGHT_CELL_INPUT = """\
&MIMIC
PATHS
1
/tmp/x
BOX
 30 30 30
&END
&CPMD
MIMIC
MAXSTEP
 5
&END
&SYSTEM
CELL
 5.3 1.5 0.8 0.0 0.0 0.0
CHARGE
 0
&END
&ATOMS
*C_MT_BLYP KLEINMAN-BYLANDER
 LMAX=P
 2
 20.98 19.77 21.52
 26.32 27.53 25.79
&END
"""


COUPLED = ("&MIMIC\nPATHS\n1\n/tmp/x\nBOX\n 30 30 30\n&END\n"
           "&CPMD\nMIMIC\nMAXSTEP\n 5\n&END\n&SYSTEM\nCHARGE\n 0\n&END\n")

# (a CPMD input as written, the check that ran, the finding it raises, the group it lands
# in). What CPMD's own reader refuses (MULTIPLICITY without LSD) is CPMD's to say.
CPMD_GATES = [
    # QM atoms with no vacuum around them segfault in the short-range coupling, silently
    (TIGHT_CELL_INPUT, "qm_cell", "QM_CELL_NO_VACUUM", "blocking"),
    # a keyword CPMD does not read is run without; one no owner decides is outside the checks
    (COUPLED.replace("MAXSTEP", "MAXSTPE"), "keywords", "CPMD_KEYWORD_UNKNOWN", "advisory"),
    (COUPLED.replace("&SYSTEM\n", "&SYSTEM\nSTRESS TENSOR\n 1\n"), "keywords",
     "CPMD_KEYWORD_OUT_OF_SCOPE", "advisory"),
    # sulfur under a library of light elements: CPMD would stop with ECPFILE NOT FOUND
    (COUPLED + "&ATOMS\n*S_MT_BLYP.psp KLEINMAN-BYLANDER\n LMAX=P\n 1\n 0.0 0.0 0.0\n&END\n",
     "pseudopotentials", "QM_ELEMENT_NOT_COVERED", "blocking"),
]


@pytest.mark.parametrize("text,check,finding,group", CPMD_GATES)
def test_a_cpmd_input_cpmd_would_reject_is_said_before_it_runs(ws_ctx, monkeypatch, text,
                                                              check, finding, group):
    monkeypatch.setenv("PP_LIBRARY_PATH", str(FIXTURES / "cpmd" / "pp_library"))
    stage = ws_ctx.workspace.stage("qmmm")
    (stage / "run.inp").write_text(text)
    (stage / "run.inp.myrmidon.json").write_text('{"multiplicity": 1}')
    report = REGISTRY.call("file_check", ws_ctx, {"path": "01_qmmm/run.inp"})
    assert (report.file_kind, finding in {w.id for w in report.findings},
            report.ok) == ("cpmd", True, group != "blocking")


def test_a_look_at_a_file_is_checked_and_is_not_a_step(ws_ctx):
    REGISTRY.call(
        "file_write",
        ws_ctx,
        {"path": "01_run/bad.mdp", "content": "integrator = md\nnsteps = 10\ngen_vel = yes\n"},
    )
    report = REGISTRY.call("file_check", ws_ctx, {"path": "01_run/bad.mdp"})
    assert report.ok and not blocking(report)  # what it sees informs, never refuses
    assert any(w.id == "MDP_RANDOM_SEED" for w in report.findings)
    assert report.file_kind == "mdp" and "MDP check" in report.summary
    looks = [ev for ev in ws_ctx.workspace.ledger.events() if ev.tool == "file_check"]
    assert looks and {ev.kind for ev in looks} == {"observe"}


@pytest.fixture
def project(ws_ctx, tmp_path, monkeypatch):
    """A study made from a project directory that holds the researcher's own files, the
    way bare `myrmidon` in that directory makes it — plus the project's hidden files (a
    study made from $HOME has ~/.config/myrmidon/secrets.env inside its project) and a
    file in neither."""
    project = tmp_path / "project"
    (project / "box").mkdir(parents=True)
    (project / "box" / "topol.top").write_text("[ system ]\nbox\n")
    (project / ".config" / "myrmidon").mkdir(parents=True)
    (project / ".config" / "myrmidon" / "secrets.env").write_text("export KEY=hunter2\n")
    (tmp_path / "elsewhere.txt").write_text("not yours")
    monkeypatch.chdir(project)
    assert REGISTRY.call("study_create", ws_ctx, {"name": "nvt", "description": "x"}).ok
    (ws_ctx.workspace.root / "mine.txt").write_text("the study's")
    # an earlier study of this project, and one of another project, beside it
    from myrmidon.core.workspace import Workspace

    for name, origin in (("equil", project), ("theirs", tmp_path / "other")):
        made = Workspace.create(ws_ctx.workspace.root.parent / name, name, origin=origin)
        (made.root / "report.md").write_text("what it found")
        (made.state_dir / "session.txt").write_text("its state")
    return project


# (tool, path with {project}/{tmp} filled in, allowed). What file_read returns goes to the
# model's server: the study and the project, never beyond, never the project's hidden
# files. file_write writes only inside the study, never one of its records.
CONFINEMENT = [
    ("file_read", "mine.txt", True),
    ("file_read", "", True),  # the study's own root lists
    ("file_read", "box/topol.top", True),  # the researcher's path, relative to the project
    ("file_read", "{project}/box/topol.top", True),
    ("file_read", ".config/myrmidon/secrets.env", False),
    ("file_read", "{project}/.config", False),
    ("file_read", "{tmp}/elsewhere.txt", False),
    ("file_read", "../elsewhere.txt", False),
    ("file_read", "/etc/passwd", False),
    ("file_read", "equil/report.md", True),  # an earlier study of the project
    ("file_read", "theirs/report.md", False),  # another project's
    ("file_read", "equil/.myrmidon/session.txt", False),  # its state, not its files
    ("file_read", "/proc/self/environ", False),  # the server's own process, its environment
    ("file_write", "notes.txt", True),
    ("file_write", "../outside.txt", False),
    ("file_write", "a/../../outside.txt", False),
    ("file_write", "/etc/passwd", False),
    ("file_write", "{project}/box/new.txt", False),
    ("file_write", "myrmidon.ledger.jsonl", False),  # the study's records: the harness's
    ("file_write", "myrmidon.workspace.json", False),
    ("file_write", ".myrmidon/jobs/job-1.json", False),
    ("file_write", "workspace/analysis.py", True),
]


@pytest.mark.parametrize("tool,path,allowed", CONFINEMENT)
def test_reads_stay_in_the_study_and_project_and_writes_in_the_study(
        ws_ctx, project, tmp_path, tool, path, allowed):
    path = path.format(project=project, tmp=tmp_path)
    params = {"path": path, "content": "x"} if tool == "file_write" else {"path": path}
    obs = REGISTRY.call(tool, ws_ctx, params)
    assert obs.ok is allowed, (path, obs.summary)
    if not allowed:
        assert "hunter2" not in obs.summary and "not yours" not in obs.summary


def test_a_missing_input_is_refused_with_the_study_file_of_that_name(ws_ctx):
    """A path one directory off is refused with where the study holds that name, so the
    next call needs no search."""
    import pytest

    from myrmidon.engines.inputs import resolve_in_ws
    from myrmidon.errors import MyrmidonError

    nested = ws_ctx.workspace.root / "03_ligand" / "01_LIG" / "LIG.acpype"
    nested.mkdir(parents=True)
    (nested / "LIG_GMX.gro").write_text("x\n")
    with pytest.raises(MyrmidonError, match="03_ligand/01_LIG/LIG.acpype/LIG_GMX.gro"):
        resolve_in_ws(ws_ctx, "03_ligand/01_LIG/LIG_GMX.gro")
    with pytest.raises(MyrmidonError) as nothing:
        resolve_in_ws(ws_ctx, "absent.gro")
    assert "holds a file" not in str(nothing.value)


# a view of the study the harness derives: the status page, a result's detail file
VIEWS = ["STATUS.md", "observations/observation-1.json"]


@pytest.mark.parametrize("view", VIEWS)
def test_a_view_of_the_study_is_never_a_consumed_input(ws_ctx, view):
    from myrmidon.core.artifacts import consumed_inputs

    root = ws_ctx.workspace.root
    (root / view).parent.mkdir(exist_ok=True)
    (root / view).write_text("derived\n")
    assert consumed_inputs({"path": view}, root) == []


# (a text file of a study a researcher would cat, as the study holds it): the report and its
# data as study_report writes them, a stage's stderr, a coupled run's CPMD log, the status page
STUDY_TEXT = ["report.md", "report.json", "01_run/md.stderr", "02_qmmm/cpmd.out", "STATUS.md"]


@pytest.mark.parametrize("path", STUDY_TEXT)
def test_every_text_file_of_a_study_a_researcher_can_read_is_read(ws_ctx, path):
    from tests.conftest import GROMACS_FIXTURES, approved_study, compiles, planted_complex

    files = planted_complex(ws_ctx)
    compiles(ws_ctx.process, GROMACS_FIXTURES / "grompp_pp_complex_none.top")
    approved_study(ws_ctx, files["structure"], files["topology"], [])
    ws = ws_ctx.workspace
    for planted, fixture in (("01_run/md.stderr", GROMACS_FIXTURES / "mdrun_settle_crash.err"),
                             ("02_qmmm/cpmd.out", FIXTURES / "cpmd" / "mimic_nve_finished.out")):
        (ws.root / planted).parent.mkdir(parents=True, exist_ok=True)
        (ws.root / planted).write_text(fixture.read_text())
    report = REGISTRY.call("study_report", ws_ctx, {})
    read = REGISTRY.call("file_read", ws_ctx, {"path": path, "max_chars": 100_000})
    assert (read.ok, read.read_window["total_chars"] > 0, read.read_window["complete"],
            [c["file_read"]["path"] for c in report.next_call]) == (
        True, True, True, ["report.md", "report.json"])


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
    """The summing script run on its input: in the session it writes its sum (the test
    answers the run as the script would), and a job of it lands with its declared output."""
    ws = ws_ctx.workspace
    _write(ws, "01_data/in.txt", "3 4\n")
    script = _write(ws, "analysis/sum.py", "the summing script\n")
    ws_ctx.process.answer("script", writes={"sum.txt": "7\n", "sum.json": '{"sum": 7}'})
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
    assert (event.kind, {"script", "input"} <= {a.role for a in event.inputs},
            event.outputs[0].role) == ("call", True, "output")


def test_a_session_runs_output_is_collected_from_where_it_ran(ws_ctx):
    obs = _sum(ws_ctx, PLACEMENTS[1][0])
    assert (ws_ctx.workspace.root / obs.artifacts[0].path).read_text() == "7\n"


def test_an_analysis_results_file_is_read_back_as_its_numbers(ws_ctx):
    obs = _sum(ws_ctx, PLACEMENTS[2][0])
    assert ([a.role for a in obs.artifacts if a.role in ("output", "data")], obs.results) == (
        ["output", "data"], {"sum": 7})


def test_missing_declared_output_fails_even_on_exit_zero(ws_ctx, engine):
    script = _write(ws_ctx.workspace, "analysis/noop.py", "print('done')\n")
    engine.answer("script", stdout="done\n")
    obs = REGISTRY.call(
        "script_run", ws_ctx,
        {"script": script, "kind": "glue", "outputs": ["result.csv"], "wait_seconds": 20},
    )
    assert (obs.ok, obs.state, obs.exit_code, obs.outputs_missing) == (
        False, "COMPLETED", 0, ["result.csv"])


def test_an_input_resolves_against_cwd_and_the_study_root_alike(ws_ctx, engine):
    """A script run inside a stage directory edits a file there: the input named relative
    to the study root and the output named relative to cwd are the same file, and both are
    hashed under their study-relative path. Unconfined: a confined script writes its own
    stage alone."""
    ws_ctx.config.sandbox.mode = "off"
    ws = ws_ctx.workspace
    stage = ws.stage("select")
    (stage / "protein.pdb").write_text("ATOM      1  N   ALA A   1\n")
    script = _write(ws, "analysis/fix_chain.py", "the chain renamed\n")
    engine.answer("script", writes={"protein.pdb": "ATOM      1  N   ALA B   1\n"})
    rel = ws.relpath(stage)
    obs = REGISTRY.call("script_run", ws_ctx, {
        "script": script, "kind": "glue", "cwd": rel, "inputs": [f"{rel}/protein.pdb"],
        "outputs": ["protein.pdb"], "walltime_min": 2, "wait_seconds": 20})
    assert (obs.ok, [a.path for a in obs.artifacts if a.role == "output"],
            any(a.path == f"{rel}/protein.pdb" and a.role == "input" for a in obs.inputs)) == (
        True, [f"{rel}/protein.pdb"], True)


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
    ws_ctx.process.answer("script", writes={"ok.txt": "1"})
    glue = {"script": script, "kind": "glue", "outputs": ["ok.txt"], "walltime_min": 30}
    ws_ctx.person = None
    refused = REGISTRY.call("script_run", ws_ctx, glue)
    assert not refused.ok
    assert [w.id for w in unapproved(refused)] == ["MANDATE_ABSENT"]
    assert "0.5 core-h" in unapproved(refused)[0].message

    structure_mandate(ws_ctx)
    sign(ws_ctx)
    ok = REGISTRY.call("script_run", ws_ctx, {**glue, "wait_seconds": 20})
    assert ok.ok, ok.summary
    assert ws.ledger.get(ok.provenance_id).mandate

    ws_ctx.config.compute.node_exclusive = True
    ws_ctx.config.compute.cores_per_node = 48
    ws_ctx.config.compute.block_core_h = 20.0
    blocked = REGISTRY.call("script_run", ws_ctx, {**glue, "walltime_min": 60})
    assert not blocked.ok
    assert [w.id for w in blocking(blocked)] == ["COMPUTE_BUDGET_EXCEEDED"]

    # within the envelope nothing is booked, so no budget finding: a physics script's one
    # finding says its numbers are its author's, and the report carries it
    physics = REGISTRY.call("script_run", ws_ctx, {**glue, "kind": "physics", "walltime_min": 2})
    assert physics.ok, physics.summary
    assert "SCRIPT_IS_PHYSICS" in {w.id for w in physics.findings}


@pytest.fixture
def in_project(ws_ctx, tmp_path):
    """A study made from a project directory of its own."""
    from dataclasses import replace

    from myrmidon.core.workspace import Workspace

    project = tmp_path / "project"
    project.mkdir()
    ws = Workspace.create(tmp_path / "studies" / "s", "s", origin=project)
    return replace(ws_ctx, workspace=ws), project


def _in_a_repository(where, engine, status: str):
    """A script in a git repository under ``where``; git answering its short commit, then its
    status."""
    repo = where / "research"
    (repo / ".git").mkdir(parents=True)
    script = repo / "analyze.py"
    script.write_text("open('out.txt', 'w').write('x')\n")
    engine.answer("git", stdout="1a2b3c4\n")
    engine.then("git", stdout=status)
    engine.answer("script", writes={"out.txt": "x"})
    return {"script": str(script), "kind": "glue", "outputs": ["out.txt"], "wait_seconds": 20}


# (what git status --porcelain answered, the script dirty)
@pytest.mark.parametrize("status,dirty", [("", False), (" M analyze.py\n", True)])
def test_the_scripts_commit_and_whether_it_was_edited_are_recorded(in_project, engine,
                                                                   status, dirty):
    ctx, project = in_project
    obs = REGISTRY.call("script_run", ctx, _in_a_repository(project, engine, status))
    assert (obs.git_commit, obs.git_dirty) == ("1a2b3c4", dirty)


def test_a_script_outside_the_session_is_refused_by_code(ws_ctx, engine, tmp_path):
    obs = REGISTRY.call("script_run", ws_ctx, _in_a_repository(tmp_path / "elsewhere", engine,
                                                                ""))
    assert obs.error.code == "ACCESS_OUTSIDE_SESSION"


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


def _script_call(ws_ctx, person: bool):
    """A script job submitted, by the researcher's own call or unattended."""
    ws = ws_ctx.workspace
    (ws.root / "analysis").mkdir()
    (ws.root / "analysis" / "ok.py").write_text("open('ok.txt', 'w').write('1')\n")
    ws_ctx.person = "researcher" if person else None
    return REGISTRY.call("script_run", ws_ctx, {"script": "analysis/ok.py", "kind": "glue",
                                                "outputs": ["ok.txt"], "walltime_min": 30})


def _deciding(ws_ctx, obs) -> set[str]:
    """What the gate said of a call, and what a person's call accepted."""
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    return {w.id for w in [*obs.findings, *unapproved(obs)]} | set(event.warnings_acknowledged)


# (a person makes the call) -> whether the job is submitted. Outside an approved mandate only
# a person's own call books.
@pytest.mark.parametrize("person,submitted", [(False, False), (True, True)])
def test_outside_an_approved_mandate_only_a_persons_call_books(ws_ctx, person, submitted):
    structure_mandate(ws_ctx, ceiling_core_h=10.0)
    obs = _script_call(ws_ctx, person)
    assert (obs.ok, "MANDATE_ABSENT" in _deciding(ws_ctx, obs)) == (submitted, True)


# (the mandate's ceiling) -> the finding that decides, whether the job is submitted. Under an
# approved mandate a job fits what the ceiling has left or waits on the researcher.
@pytest.mark.parametrize("ceiling,finding,submitted", [(10.0, "MANDATE_WITHIN", True),
                                                       (0.3, "MANDATE_CEILING", False)])
def test_a_job_books_under_an_approved_mandate_within_its_ceiling(ws_ctx, ceiling, finding,
                                                                  submitted):
    structure_mandate(ws_ctx, ceiling_core_h=ceiling)
    sign(ws_ctx)
    obs = _script_call(ws_ctx, person=False)
    assert (obs.ok, finding in _deciding(ws_ctx, obs)) == (submitted, True)


def test_a_job_booked_under_a_mandate_records_its_digest(ws_ctx):
    from myrmidon.execution.jobs import open_jobstore

    written, _ = structure_mandate(ws_ctx, ceiling_core_h=10.0)
    sign(ws_ctx)
    obs = _script_call(ws_ctx, person=False)
    ws = ws_ctx.workspace
    assert (ws.ledger.get(obs.provenance_id).mandate,
            open_jobstore(ws).get(obs.job_id).meta["mandate"]) == (written.digest,
                                                                   written.digest)


def test_a_script_killed_at_the_session_limit_keeps_what_it_wrote(ws_ctx):
    """The run stopped at the envelope's minutes: what it printed is its log."""
    from dataclasses import replace
    from subprocess import TimeoutExpired

    def killed(engine, argv, cwd, stdin, env, timeout):
        raise TimeoutExpired(argv, timeout, output=b"started frame 1\n", stderr=b"slowing\n")

    script = _write(ws_ctx.workspace, "analysis/long.py", "the long script\n")
    obs = REGISTRY.call("script_run", replace(ws_ctx, process=killed), {
        "script": script, "kind": "glue", "outputs": ["never.txt"], "walltime_min": 2})
    assert (obs.state, "started frame 1" in (obs.log_tail or ""),
            "slowing" in (obs.log_tail or "")) == ("FAILED", True, True)


@pytest.fixture
def confined_ctx(ctx, tmp_path, monkeypatch):
    """A study made from a project directory of its own, as a researcher's is (a test's own
    working directory is the checkout), whose scripts really run, confined."""
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    assert REGISTRY.call("study_create", ctx, {"name": "confined", "description": "test"}).ok
    ctx.process = None
    return ctx


# (the call's working directory, the output it declares and writes, the refusal, what is
# collected): a name is relative to cwd, granted and collected there alike
WRITES = [
    ({}, "out.txt", None, ["written"]),
    ({}, "sub/out.txt", None, ["written"]),
    ({"cwd": "workspace"}, "out.txt", None, ["written"]),
    ({}, "../../out.txt", "ACCESS_OUTSIDE_SESSION", []),
]


@pytest.mark.skipif(sandbox.abi() < sandbox.NEEDED_ABI,
                    reason="LANDLOCK IS ABSENT ON THIS KERNEL: the script's confinement did "
                    "not run")
@pytest.mark.parametrize("cwd,name,code,collected", WRITES)
def test_a_declared_output_is_writable_where_it_is_collected(confined_ctx, cwd, name, code,
                                                             collected):
    ws = confined_ctx.workspace
    script = _write(ws, "workspace/write.py", (
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('written')\n"))
    obs = REGISTRY.call("script_run", confined_ctx, {
        "script": script, "kind": "glue", "args": [name], "outputs": [name],
        "walltime_min": 2, **cwd})
    assert (obs.error.code if obs.error else None,
            [(ws.root / a.path).read_text() for a in obs.artifacts if a.role == "output"],
            (ws.root / "out.txt").exists()) == (code, collected, False)


def test_a_script_job_is_refused_where_the_node_cannot_confine_it(ws_ctx):
    ws_ctx.config.sandbox.script_jobs = "refused"
    script = _write(ws_ctx.workspace, "workspace/long.py", "the long script\n")
    refused = REGISTRY.call("script_run", ws_ctx, {"script": script, "kind": "glue",
                                                   "outputs": ["out.txt"], "walltime_min": 30})
    assert [w.id for w in blocking(refused)] == ["SCRIPT_JOB_UNCONFINED"]


# (what a session script tries, the errno it meets inside the sandbox): a TCP connection, a
# datagram, and a read of the harness's own source
REACHES = [
    ("socket.create_connection(('127.0.0.1', 9), timeout=5)", errno.EACCES),
    ("socket.socket(socket.AF_INET, socket.SOCK_DGRAM)", errno.EPERM),
    (f"open({str(Path(sandbox.__file__))!r}).read()", errno.EACCES),
]


@pytest.mark.skipif(sandbox.abi() < sandbox.NEEDED_ABI,
                    reason="LANDLOCK IS ABSENT ON THIS KERNEL: the script's confinement did "
                    "not run")
@pytest.mark.parametrize("act,refused", REACHES)
def test_a_session_script_reaches_no_network_and_no_harness_source(confined_ctx, act, refused):
    ws_ctx = confined_ctx
    script = _write(ws_ctx.workspace, "workspace/reach.py", (
        "import json, socket\n"
        "try:\n"
        f"    {act}\n"
        "    code = 0\n"
        "except OSError as exc:\n"
        "    code = exc.errno\n"
        "json.dump({'code': code}, open('tried.json', 'w'))\n"))
    obs = REGISTRY.call("script_run", ws_ctx, {"script": script, "kind": "analysis",
                                               "results": "tried.json", "walltime_min": 2})
    assert obs.results == {"code": refused}


@pytest.mark.skipif(sandbox.abi() < sandbox.NEEDED_ABI,
                    reason="LANDLOCK IS ABSENT ON THIS KERNEL: the script's confinement did "
                    "not run")
def test_a_script_named_into_an_engine_stage_cannot_rewrite_its_input(confined_ctx):
    ws = confined_ctx.workspace
    mdp = ws.stage("nvt") / "nvt.mdp"
    mdp.write_text("nsteps = 5000\n")
    script = _write(ws, "workspace/rewrite.py", (
        "import json\n"
        "try:\n"
        f"    open({str(mdp)!r}, 'w').write('nsteps = 1\\n')\n"
        "    code = 0\n"
        "except OSError as exc:\n"
        "    code = exc.errno\n"
        "json.dump({'code': code}, open('tried.json', 'w'))\n"))
    obs = REGISTRY.call("script_run", confined_ctx, {"script": script, "kind": "analysis",
                                                     "stage": "nvt", "results": "tried.json",
                                                     "walltime_min": 2})
    assert (obs.results, mdp.read_text()) == ({"code": errno.EACCES}, "nsteps = 5000\n")


@pytest.fixture
def nvt_ran(ws_ctx, nvt_system):
    """A simulated NVT stage, prepared, run and collected."""
    from tests.conftest import wait_for

    REGISTRY.call("stage_prepare", ws_ctx, {"stage": "nvt", "structure": nvt_system["structure"]})
    job = REGISTRY.call("stage_run", ws_ctx, {"stage": "nvt"}).job_id
    wait_for(ws_ctx, job)
    REGISTRY.call("job_status", ws_ctx, {"job_id": job})
    return ws_ctx


def _inline(ctx, opened: list[str]):
    """Inline code run in the session; its run answered as a script that opened ``opened``
    through the study view and recorded one value."""
    import json

    ctx.process.answer("script", writes={"_myrmidon_reads.json": json.dumps(opened),
                                         "_myrmidon_results.json": '{"n": 1}'})
    return REGISTRY.call("script_run", ctx, {"code": "import myrmidon_study\n",
                                             "walltime_min": 2})


def test_inline_code_hashes_the_handed_out_files_before_the_run(nvt_ran):
    obs = _inline(nvt_ran, [])
    event = nvt_ran.workspace.ledger.get(obs.provenance_id)
    assert {"script", "study_sdk", "study_context", "trajectory"} <= {
        a.role for a in event.inputs}


def test_inline_code_returns_the_values_it_recorded(nvt_ran):
    assert _inline(nvt_ran, []).results == {"n": 1}


def test_giving_both_script_and_code_is_refused(ws_ctx):
    obs = REGISTRY.call("script_run", ws_ctx, {"script": "a.py", "code": "print(1)"})
    assert (obs.ok, blocking(obs)[0].id) == (False, "SCRIPT_SOURCE_CONFLICT")


def test_a_script_that_does_not_import_the_sdk_is_handed_nothing(nvt_ran):
    nvt_ran.process.answer("script")
    obs = REGISTRY.call("script_run", nvt_ran, {"code": "print(1)\n", "walltime_min": 2})
    event = nvt_ran.workspace.ledger.get(obs.provenance_id)
    assert {a.role for a in event.inputs} == {"script"}


def test_cross_study_script_inputs_hash_authorized_siblings_only(ws_ctx):
    """A study of the project beside this one is handed by name, its run's files hashed as
    the call's inputs; a name that is no such study refuses the call."""
    from types import SimpleNamespace

    from tests.conftest import planted_segments

    from myrmidon.core.workspace import Workspace

    ws = ws_ctx.workspace
    neighbour = Workspace.create(ws.root.parent / "neighbour", "neighbour", origin=ws.origin)
    planted_segments(SimpleNamespace(workspace=neighbour), "md",
                     [{"trajectory": ("md/md.xtc", "frames")}])
    ws_ctx.process.answer("script", writes={})
    ran = REGISTRY.call("script_run", ws_ctx, {"code": "import myrmidon_study\n",
                                               "studies": ["neighbour"], "walltime_min": 2})
    refused = REGISTRY.call("script_run", ws_ctx, {"code": "print(1)\n",
                                                   "studies": ["elsewhere"], "walltime_min": 2})
    inputs = ws.ledger.get(ran.provenance_id).inputs
    assert ([a.path for a in inputs if a.role == "study:neighbour"], refused.error.code) == (
        [str(neighbour.root / "md/md.xtc")], "SCRIPT_STUDY_UNKNOWN")


def test_a_measurement_a_script_records_is_on_the_calls_ledger_event(nvt_ran):
    import json

    from myrmidon.core.stage_run import StageRun

    run = StageRun.of(nvt_ran.workspace, "nvt")
    trajectory = run.artifact("trajectory").path
    nvt_ran.process.answer("script", writes={"_myrmidon_measurements.json": json.dumps([{
        "name": "rg", "statistics": {"mean": 1.0}, "unit": "nm", "stage": "nvt",
        "run": run.run_id, "reference": None, "transforms": [], "sources": [trajectory]}])})
    obs = REGISTRY.call("script_run", nvt_ran, {"code": "import myrmidon_study\n",
                                                "walltime_min": 2})
    held = nvt_ran.workspace.ledger.get(obs.provenance_id).measured["measurements"]
    assert [(m["name"], m["context"]["provenance"], m["context"]["run_id"]) for m in held] == [
        ("rg", "script_declared", run.run_id)]


# (the call's working directory, the files of the study, the input it declares, the refusal,
# what the script read by that name): a name the study root holds, opened from the script's
# own run directory; a name under cwd, read where it is; a name that is a file in both places
DECLARED = [
    ({}, {"01_data/in.txt": "at the root"}, "01_data/in.txt", None,
     {"read": "at the root"}),
    ({"cwd": "workspace"}, {"workspace/in.txt": "under cwd"}, "in.txt", None,
     {"read": "under cwd"}),
    ({"cwd": "workspace"}, {"01_data/in.txt": "at the root",
                            "workspace/01_data/in.txt": "under cwd"}, "01_data/in.txt",
     "SCRIPT_INPUT_NAME_TAKEN_0", {}),
]


@pytest.mark.skipif(sandbox.abi() < sandbox.NEEDED_ABI,
                    reason="LANDLOCK IS ABSENT ON THIS KERNEL: the script's confinement did "
                    "not run")
@pytest.mark.parametrize("cwd,files,name,code,read", DECLARED)
def test_a_script_opens_a_declared_input_by_the_name_it_declared(confined_ctx, cwd, files,
                                                                 name, code, read):
    ws = confined_ctx.workspace
    for path, text in files.items():
        _write(ws, path, text)
    script = _write(ws, "workspace/read.py", (
        "import json, sys\n"
        "json.dump({'read': open(sys.argv[1]).read()}, open('read.json', 'w'))\n"))
    obs = REGISTRY.call("script_run", confined_ctx, {
        "script": script, "kind": "analysis", "args": [name], "inputs": [name],
        "results": "read.json", "walltime_min": 2, **cwd})
    assert (obs.error.code if obs.error else None, obs.results or {},
            [p for p in ws.root.rglob("*") if p.is_symlink()],
            [a.path for a in obs.artifacts if (ws.root / a.path).is_symlink()]) == (
        code, read, [], [])
