from pathlib import Path

import pytest

from myrmidon.core.tool import Refused
from myrmidon.execution import sandbox as confinement
from myrmidon.execution.backend import JobState
from myrmidon.execution.scripts import ScriptRequest, script_gate, script_observation

REFUSED = ([], False, ["SCRIPT_EVIDENCE_NOT_OF_THIS_STUDY"] * 2)

# (the run and the sources a script cites; the measurements kept, by provenance, whether its
# figure's evidence is kept, the refusals): only the run and the unchanged files it was
# handed are its evidence
CITED = [
    ("md@ev-1", ["md/md.xtc"], (["script_declared"], True, [])),
    ("md@ev-9", ["md/md.xtc"], REFUSED),
    ("md@ev-1", ["md/changed.xtc"], REFUSED),
    ("md@ev-1", ["md/other.xtc"], REFUSED),
]


@pytest.mark.parametrize(("run", "sources", "kept"), CITED)
def test_script_declared_measurements_and_figure_sidecars_validate_sources(tmp_path, run,
                                                                           sources, kept):
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.scripts import collect_outputs

    root, cwd = tmp_path / "study", tmp_path / "study" / "scripts"
    (root / "md").mkdir(parents=True)
    cwd.mkdir()
    for name in ("md.xtc", "changed.xtc", "other.xtc"):
        (root / "md" / name).write_text(name)
    handed = {f"md/{n}": sha256_file(root / "md" / n) for n in ("md.xtc", "changed.xtc")}
    (root / "md" / "changed.xtc").write_text("rewritten after it was handed")
    context = cwd / "_myrmidon_study.json"
    context.write_text(json.dumps({"stages": {"md": {"run_id": "md@ev-1"}}, "handed": handed}))
    (cwd / "_myrmidon_measurements.json").write_text(json.dumps([{
        "name": "rmsd", "statistics": {"mean": 1.2}, "unit": "Å", "stage": "md", "run": run,
        "reference": None, "transforms": ["superposition"], "sources": sources}]))
    (cwd / "rmsd.png").write_bytes(b"png")
    (cwd / "_myrmidon_figures.json").write_text(json.dumps([str(cwd / "rmsd.png")]))
    (cwd / "rmsd.png.myrmidon.json").write_text(json.dumps(
        {"evidence": {"measurements": ["rmsd"], "run": run, "sources": sources}}))
    out = collect_outputs(cwd, [], "o", "e", 0, root, study=True, context=context)
    assert ([m["context"]["provenance"] for m in out.measurements],
            "figure_evidence" in {a.role for a in out.artifacts},
            [f.id for f in out.findings]) == kept


def test_evidence_is_refused_where_the_script_rewrote_its_context(tmp_path):
    import json

    from myrmidon.core.artifacts import sha256_file
    from myrmidon.execution.scripts import collect_outputs

    root, cwd = tmp_path / "study", tmp_path / "study" / "scripts"
    cwd.mkdir(parents=True)
    (root / "md.xtc").write_text("frames")
    context = cwd / "_myrmidon_study.json"
    context.write_text(json.dumps({"stages": {"md": {"run_id": "md@ev-1"}}, "handed": {}}))
    handed = sha256_file(context)
    context.write_text(json.dumps({"stages": {"md": {"run_id": "md@ev-1"}},
                                   "handed": {"md.xtc": sha256_file(root / "md.xtc")}}))
    (cwd / "_myrmidon_measurements.json").write_text(json.dumps([{
        "name": "rmsd", "statistics": {}, "run": "md@ev-1", "sources": ["md.xtc"]}]))
    out = collect_outputs(cwd, [], "o", "e", 0, root, study=True, context=context,
                          context_sha=handed)
    assert ([f.id for f in out.findings], out.measurements) == (
        ["SCRIPT_EVIDENCE_NOT_OF_THIS_STUDY"], [])


SCRIPTS = Path(__file__).parents[2] / "fixtures" / "scripts"
# (a failed script's stderr, the lines of it kept, the exception its failure states): the
# launcher's line after the exception, an exception alone, a traceback cut before its
# exception line (tests/fixtures/scripts/README.md)
EXCEPTIONS = [
    ("srun_attribute_error.err", None,
     "AttributeError: module 'MDAnalysis' has no attribute 'transform'"),
    ("runtime_error.err", None, "RuntimeError: the input it reads is not there yet"),
    ("runtime_error.err", -1, "Traceback (most recent call last):"),
]


@pytest.mark.parametrize("stderr, kept, raised", EXCEPTIONS)
def test_a_failed_script_states_its_exception_not_the_launchers_line(tmp_path, stderr, kept,
                                                                     raised):
    from myrmidon.execution.scripts import collect_outputs

    lines = (SCRIPTS / stderr).read_text().splitlines()[:kept]
    (tmp_path / "s.err").write_text("\n".join(lines) + "\n")
    (tmp_path / "s.out").write_text("")
    collected = collect_outputs(tmp_path, [], "s.out", "s.err", 1, tmp_path)
    failed = script_observation("script:s", JobState.FAILED, 1, collected, "")
    assert (failed.error.message, collected.log_tail.splitlines()[-1]) == (
        f"script:s failed (exit 1) — {raised}", lines[-1])


GLUE = {"script": "workspace/run.py", "kind": "glue", "outputs": ["out.txt"]}
# (the [sandbox] settings, a script_run call, the findings its gate holds before anything
# runs): a missing script or input; a whole program passed as the path; a kind without what
# it needs (glue's outputs, an analysis's results); a physics script, whose numbers are its
# author's, not an engine's; a script or a declared output outside the session; work of
# several tasks, or a job where nodes cannot confine it, never runs unconfined (a call with
# no walltime_min is a job); a working directory outside the study, in a directory the
# researcher listed to read, where the sandbox is off
GATE = [
    ({}, {**GLUE, "script": "nope.py", "inputs": ["absent.dat"]},
     {"SCRIPT_MISSING", "INPUT_MISSING_0"}),
    ({}, {**GLUE, "script": 'python3 -c "\n# write a gro\n' + "x = 1\n" * 60 + '"'},
     {"SCRIPT_NOT_A_PATH"}),
    ({}, {**GLUE, "script": "a" * 300 + ".py"}, {"SCRIPT_NOT_A_PATH"}),
    ({}, {**GLUE, "outputs": []}, {"SCRIPT_GLUE_NO_OUTPUT"}),
    ({}, {**GLUE, "kind": "analysis"}, {"SCRIPT_ANALYSIS_NO_RESULTS"}),
    ({}, {**GLUE, "kind": "physics"}, {"SCRIPT_IS_PHYSICS"}),
    ({}, {**GLUE, "script": "/etc/hostname"}, {"ACCESS_OUTSIDE_SESSION"}),
    ({}, {**GLUE, "outputs": ["../../out.txt"]}, {"ACCESS_OUTSIDE_SESSION"}),
    ({}, {**GLUE, "ntasks": 2}, {"SCRIPT_TASKS_UNCONFINED"}),
    ({"script_jobs": "refused"}, GLUE, {"SCRIPT_JOB_UNCONFINED"}),
    ({"mode": "off"}, {**GLUE, "cwd": "../other"}, {"CWD_OUTSIDE_WORKSPACE"}),
]


@pytest.mark.parametrize("sandbox,call,ids", GATE)
def test_the_gate_holds_what_a_script_may_not_run(ws_ctx, sandbox, call, ids):
    root = ws_ctx.workspace.root
    (root / "workspace").mkdir(exist_ok=True)
    (root / "workspace" / "run.py").write_text("open('out.txt', 'w').write('1')\n")
    (root.parent / "other").mkdir()
    ws_ctx.config.sandbox.read = [str(root.parent / "other")]
    for key, value in sandbox.items():
        setattr(ws_ctx.config.sandbox, key, value)
    try:
        findings, _ = script_gate(ws_ctx, ScriptRequest.model_validate(call))
    except Refused as refused:
        findings = refused.findings
    assert {f.id for f in findings} == ids


def _write(ws, rel, text):
    path = ws.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return rel


def _run(ctx, **call):
    from myrmidon.execution.scripts import run_script

    return run_script(ctx, ScriptRequest.model_validate(call))


# (the call's kind and resources; where the run is placed, what it books, the numbers read
# back): the same script is a job above the session envelope (1 core × 30 min) and runs in
# the session within it, and an analysis's results file is read back as its numbers
PLACEMENTS = [
    ({"kind": "glue", "walltime_min": 30}, "job", 0.5, {}),
    ({"kind": "glue", "walltime_min": 2}, "session", 0.0, {}),
    ({"kind": "analysis", "walltime_min": 2, "results": "sum.json"}, "session", 0.0,
     {"sum": 7}),
]


@pytest.mark.parametrize("extra,placement,core_h,results", PLACEMENTS)
def test_a_script_is_placed_by_what_it_asks_and_records_what_it_read_and_wrote(
        ws_ctx, extra, placement, core_h, results):
    """The summing script run on its input: in the session it writes its sum (the test
    answers the run as the script would), and a job of it lands with its declared output."""
    from tests.conftest import script_writer

    from myrmidon.execution.simulated import SimulatedBackend

    ws = ws_ctx.workspace
    _write(ws, "01_data/in.txt", "3 4\n")
    script = _write(ws, "analysis/sum.py", "the summing script\n")
    ws_ctx.process.answer("script", writes={"sum.txt": "7\n", "sum.json": '{"sum": 7}'})
    ws_ctx.backend = SimulatedBackend(writers=[script_writer(["sum.txt"])])
    obs = _run(ws_ctx, script=script, args=[str(ws.root / "01_data/in.txt")],
               inputs=["01_data/in.txt"], outputs=["sum.txt"], wait_seconds=20, **extra)
    event = ws.ledger.get(obs.provenance_id)
    output = next(a for a in obs.artifacts if a.role == "output")
    assert (obs.ok, obs.state, obs.placement, obs.core_h_estimate, bool(obs.job_id),
            obs.script_kind, obs.results or {}, event.kind,
            {"script", "input"} <= {a.role for a in event.inputs},
            output.path in {a.path for a in event.outputs},
            (ws.root / output.path).is_file()) == (
        True, "COMPLETED", placement, core_h, placement == "job", extra["kind"], results,
        "call", True, True, True)


def test_a_declared_output_missing_fails_the_script_even_on_exit_zero(tmp_path):
    from myrmidon.execution.scripts import collect_outputs

    (tmp_path / "s.out").write_text("done\n")
    (tmp_path / "s.err").write_text("")
    collected = collect_outputs(tmp_path, ["result.csv"], "s.out", "s.err", 0, tmp_path)
    obs = script_observation("script:s", JobState.COMPLETED, 0, collected, "")
    assert (obs.ok, obs.error.code, obs.outputs_missing) == (
        False, "SCRIPT_OUTPUTS_MISSING", ["result.csv"])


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
    obs = _run(ws_ctx, script=script, kind="glue", cwd=rel, inputs=[f"{rel}/protein.pdb"],
               outputs=["protein.pdb"], walltime_min=2, wait_seconds=20)
    assert (obs.ok, [a.path for a in obs.artifacts if a.role == "output"],
            any(a.path == f"{rel}/protein.pdb" and a.role == "input" for a in obs.inputs)) == (
        True, [f"{rel}/protein.pdb"], True)


# (what git status --porcelain answered, the script dirty): the commit a script ran at, and
# whether it was edited since
@pytest.mark.parametrize("status,dirty", [("", False), (" M analyze.py\n", True)])
def test_the_scripts_commit_and_whether_it_was_edited_are_read_from_git(ws_ctx, engine,
                                                                       tmp_path, status,
                                                                       dirty):
    from myrmidon.execution.scripts import git_state

    repo = tmp_path / "research"
    (repo / ".git").mkdir(parents=True)
    (repo / "analyze.py").write_text("open('out.txt', 'w').write('x')\n")
    engine.answer("git", stdout="1a2b3c4\n")
    engine.then("git", stdout=status)
    assert git_state(ws_ctx, repo / "analyze.py") == ("1a2b3c4", dirty)


def _inline(ctx, code, writes):
    """Inline code run in the session; its run answered as a script that wrote ``writes``."""
    ctx.process.answer("script", writes=writes)
    obs = _run(ctx, code=code, walltime_min=2)
    return obs, ctx.workspace.ledger.get(obs.provenance_id)


# (the inline code, what its run wrote, inputs its call hashed at least, whether it was
# handed anything beside its program, the values read back): a program that imports the
# study's SDK is handed the study's files, hashed before the run, and returns what it
# recorded; any other is handed nothing
INLINE = [
    ("import myrmidon_study\n", {"_myrmidon_reads.json": "[]",
                                 "_myrmidon_results.json": '{"n": 1}'},
     {"script", "study_sdk", "study_context", "trajectory"}, True, {"n": 1}),
    ("print(1)\n", {}, {"script"}, False, {}),
]


@pytest.mark.parametrize("code,writes,roles,handed,results", INLINE)
def test_inline_code_is_handed_the_study_only_when_it_imports_the_sdk(
        ws_ctx, nvt_ran_once, code, writes, roles, handed, results):
    obs, event = _inline(ws_ctx, code, writes)
    hashed = {a.role for a in event.inputs}
    assert (roles <= hashed, bool(hashed - {"script"}), obs.results or {}) == (
        True, handed, results)


def test_a_sibling_study_is_handed_by_name_with_its_runs_files_hashed(ws_ctx):
    from types import SimpleNamespace

    from tests.conftest import planted_segments

    from myrmidon.core.workspace import Workspace

    ws = ws_ctx.workspace
    neighbour = Workspace.create(ws.root.parent / "neighbour", "neighbour", origin=ws.origin)
    planted_segments(SimpleNamespace(workspace=neighbour), "md",
                     [{"trajectory": ("md/md.xtc", "frames")}])
    ws_ctx.process.answer("script", writes={})
    ran = _run(ws_ctx, code="import myrmidon_study\n", studies=["neighbour"], walltime_min=2)
    inputs = ws.ledger.get(ran.provenance_id).inputs
    assert [a.path for a in inputs if a.role == "study:neighbour"] == [
        str(neighbour.root / "md/md.xtc")]


def test_a_measurement_a_script_records_is_on_the_calls_ledger_event(ws_ctx, nvt_ran_once):
    import json

    from myrmidon.core.stage_run import StageRun

    run = StageRun.of(ws_ctx.workspace, "nvt")
    trajectory = run.artifact("trajectory").path
    _, event = _inline(ws_ctx, "import myrmidon_study\n", {
        "_myrmidon_measurements.json": json.dumps([{
            "name": "rg", "statistics": {"mean": 1.0}, "unit": "nm", "stage": "nvt",
            "run": run.run_id, "reference": None, "transforms": [],
            "sources": [trajectory]}])})
    assert [(m["name"], m["context"]["provenance"], m["context"]["run_id"])
            for m in event.measured["measurements"]] == [("rg", "script_declared", run.run_id)]


@pytest.fixture
def confined_ctx(ws_ctx, tmp_path):
    """A study made from a project directory of its own, as a researcher's is (a test's own
    working directory is the checkout), whose scripts really run, confined."""
    from dataclasses import replace

    from myrmidon.core.workspace import Workspace

    project = tmp_path / "project"
    project.mkdir()
    ws = Workspace.create(tmp_path / "studies" / "confined", "confined", origin=project)
    return replace(ws_ctx, workspace=ws, process=None)


CONFINED = pytest.mark.skipif(
    confinement.abi() < confinement.NEEDED_ABI,
    reason="LANDLOCK IS ABSENT ON THIS KERNEL: the script's confinement did not run")
# (the call's working directory, the output it declares and writes): a name is relative to
# cwd, granted and collected there alike
WRITES = [({}, "out.txt"), ({}, "sub/out.txt"), ({"cwd": "workspace"}, "out.txt")]


@CONFINED
@pytest.mark.parametrize("cwd,name", WRITES)
def test_a_declared_output_is_writable_where_it_is_collected(confined_ctx, cwd, name):
    ws = confined_ctx.workspace
    script = _write(ws, "workspace/write.py", (
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "out.write_text('written')\n"))
    obs = _run(confined_ctx, script=script, kind="glue", args=[name], outputs=[name],
               walltime_min=2, **cwd)
    assert (obs.ok, [(ws.root / a.path).read_text() for a in obs.artifacts
                     if a.role == "output"], (ws.root / "out.txt").exists()) == (
        True, ["written"], False)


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


@CONFINED
@pytest.mark.parametrize("cwd,files,name,code,read", DECLARED)
def test_a_script_opens_a_declared_input_by_the_name_it_declared(confined_ctx, cwd, files,
                                                                 name, code, read):
    ws = confined_ctx.workspace
    for path, text in files.items():
        _write(ws, path, text)
    script = _write(ws, "workspace/read.py", (
        "import json, sys\n"
        "json.dump({'read': open(sys.argv[1]).read()}, open('read.json', 'w'))\n"))
    obs = _run(confined_ctx, script=script, kind="analysis", args=[name], inputs=[name],
               results="read.json", walltime_min=2, **cwd)
    assert (obs.error.code if obs.error else None, obs.results or {},
            [p for p in ws.root.rglob("*") if p.is_symlink()],
            [a.path for a in obs.artifacts if (ws.root / a.path).is_symlink()]) == (
        code, read, [], [])
