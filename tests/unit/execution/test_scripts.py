from pathlib import Path

import pytest

from myrmidon.core.access import SessionPolicy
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
    out = collect_outputs(cwd, [], "o", "e", 0, SessionPolicy(root), study=True,
                          context=context)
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
    out = collect_outputs(cwd, [], "o", "e", 0, SessionPolicy(root), study=True,
                          context=context,
                          context_sha=handed)
    assert ([f.id for f in out.findings], out.measurements) == (
        ["SCRIPT_EVIDENCE_NOT_OF_THIS_STUDY"], [])


#: four frames' times and two labelled distances in each, as the pair extractor lays them
#: out: the archive's first key is time
TIMES = [0.0, 2.0, 4.0, 6.0]
DISTANCES = [[3.1, 2.7], [3.3, 2.6], [3.0, 2.9], [3.2, 2.8]]
_ON_TIME = {"axis": "time_ps"}
#: (each deliverable's property; the archive its measurement wrote, None where the latest
#: was of an earlier run; what its extractor states of it; its quantities and units): a
#: drift measured before the run was continued, named distances, a coordination number
#: beside its per-coordinator occupancies, a fluctuation
#: per atom, a deviation whose archive was rewritten after it was measured, and a gyration
#: radius measured on an earlier run alone
MEASURED = {
    "drift": ({"property": "rmsd", "target": "MOL", "window": {"from_ps": 2.0}},
              {"time_ps": TIMES, "rmsd": [0.0, 0.2, 0.3, 0.3]},
              {**_ON_TIME, "metric": "rmsd"}, [("rmsd", "Å")]),
    "distance": ({"property": "pair_distance", "pairs": {"a": [1, 2], "b": [2, 3]}},
                 {"time_ps": TIMES, "pair_distance": DISTANCES, "pairs": ["a", "b"]},
                 {**_ON_TIME, "metric": "pair_distance"}, [("a", "Å"), ("b", "Å")]),
    "shell": ({"property": "coordination_number", "target": "MOL", "reference": "MOL",
               "cutoff_angstrom": 2.5},
              {"time_ps": TIMES, "coordination_number": [2.0, 3.0, 3.0, 2.0],
               "first_serial": [5, 9, 13], "occupancy": [1.0, 0.75, 0.25]},
              {**_ON_TIME, "metric": "coordination_number"}, [("coordination_number", "")]),
    "flex": ({"property": "rmsf", "target": "MOL"},
             {"atom_index": [0.0, 1.0, 2.0], "rmsf": [0.4, 0.6, 0.5]},
             {"axis": "atom_index", "metric": "rmsf"}, [("rmsf", "Å")]),
    "fold": ({"property": "rmsd", "target": "MOL"},
             {"time_ps": TIMES, "rmsd": [0.0, 1.0, 1.1, 1.2]},
             {**_ON_TIME, "metric": "rmsd"}, [("rmsd", "Å")]),
    "size": ({"property": "radius_of_gyration", "target": "MOL"}, None,
             {**_ON_TIME, "metric": "rg"}, [("radius_of_gyration", "Å")]),
}


def _measured_study(ctx, **left) -> str:
    """A study whose protocol names the deliverables of ``MEASURED`` over a stage with a
    collected run (which also left ``left``, by role), each measured on that run into an
    archive laid out as its extractor writes it, ``drift`` before the run was continued and
    the others after; the run."""
    import numpy as np
    from tests.conftest import planted_segments, planted_system, write_study

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.evidence import CoverageSpan
    from myrmidon.core.observable import Measurement, MeasurementContext, Quantity
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import read_protocol
    from myrmidon.core.stage_run import StageRun

    ws = ctx.workspace
    files = planted_system(ctx)
    assert write_study(ctx, {
        "system_files": [{"path": files[kind], "kind": kind}
                         for kind in ("structure", "topology")],
        "hamiltonian": {"mm": "amber"},
        "stages": [{"name": "md", "kind": "molecular_dynamics", "ensemble": "NVT",
                    "temperature_k": 300, "duration_ps": 100}],
        "observables": {name: {**stated, "over": "md"}
                        for name, (stated, *_) in MEASURED.items()}}).ok
    planted_segments(ctx, "md", [{"trajectory": ("md/md.xtc", "frames"), **left}])
    run = StageRun.of(ws, "md").run_id
    observables = read_protocol(ws).observables
    for name, (_, arrays, data, quantities) in MEASURED.items():
        path = ws.stage("analysis") / f"md_{name}.npz"
        np.savez(path, **(arrays or {"time_ps": TIMES}))
        ws.ledger.append(ProvenanceEvent(
            tool="observable_measure", outputs=[ArtifactRef.from_path(path, "data",
                                                                      root=ws.root)],
            result=Measurement.of(
                observables[name], deliverable=name, file=ws.relpath(path), frames=len(TIMES),
                data=data, quantities=[Quantity(name=n, unit=u) for n, u in quantities],
                context=MeasurementContext(
                    run_id=run if arrays else "md@ev-earlier",
                    coverage=CoverageSpan(observed_start_ps=TIMES[0],
                                          observed_end_ps=TIMES[-1], frames=len(TIMES))))))
        if name == "drift":
            planted_segments(ctx, "md", [{"trajectory": ("md/md.part0002.xtc", "more")}],
                             [{"continue_run": True}])
    np.savez(ws.stage("analysis") / "md_fold.npz", time_ps=TIMES, rmsd=[9.0] * len(TIMES))
    return run


def test_each_measured_deliverable_is_handed_with_its_data_and_recorded_layout(ws_ctx):
    """The script's call hashes each current measurement's archive and the SDK it imports;
    its context states where each quantity lies, a table column apart from a series and a
    profile over atoms apart from both, and why a deliverable has no data; the study view
    then reads the named column from the archive."""
    import json

    import myrmidon_study
    from myrmidon.core.artifacts import sha256_file

    run = _measured_study(ws_ctx)
    root = ws_ctx.workspace.root
    _, event = _inline(ws_ctx, "import myrmidon_study\n", {})
    hashed = {role: {a.path: a.sha256 for a in event.inputs if a.role == role}
              for role in ("measurement_data", "study_sdk", "study_context")}
    context = json.loads((root / next(iter(hashed["study_context"]))).read_text())
    held = context["deliverables"]
    available = {n: d for n, d in held.items() if d["available"]}
    read = myrmidon_study.StudyView(context, root).deliverable_series("distance", "b")
    on_time, covered = {"key": "time_ps", "unit": "ps"}, {
        "observed_start_ps": 0.0, "observed_end_ps": 6.0, "frames": 4, "segments": 1,
        "omitted": []}
    assert ({n: (d["axis"], d["quantities"], d.get("labels", ""), sorted(d["columns"]),
                 d["frames"], d["run"], d["coverage"]) for n, d in available.items()},
            {n: d["reason_code"] for n, d in held.items() if not d["available"]},
            hashed["measurement_data"], set(hashed["study_sdk"].values()),
            read.values.tolist()) == (
        {"distance": (on_time, {"a": {"key": "pair_distance", "column": 0, "unit": "Å"},
                                "b": {"key": "pair_distance", "column": 1, "unit": "Å"}},
                      "pairs", [], 4, run, covered),
         "shell": (on_time, {"coordination_number": {"key": "coordination_number",
                                                     "unit": ""}}, "",
                   ["first_serial", "occupancy"], 4, run, covered),
         "flex": ({"key": "atom_index", "unit": ""}, {"rmsf": {"key": "rmsf", "unit": "Å"}},
                  "", [], 4, run, covered)},
        {"drift": "DELIVERABLE_NOT_MEASURED", "fold": "DELIVERABLE_DATA_UNREAD",
         "size": "DELIVERABLE_NOT_MEASURED"},
        {d["file"]: sha256_file(root / d["file"]) for d in available.values()},
        {sha256_file(Path(myrmidon_study.__file__))},
        [row[1] for row in DISTANCES])


def _own(s, name: str = "distance", **stated):
    """A figure of the script's own drawing, saved with evidence of the deliverable
    ``name``: the distance ``b`` against time over the ranges measured, where ``stated``
    says nothing else."""
    entry = s.deliverables()[name]
    (s.cwd / "own.png").write_bytes(b"png")
    return s.save_figure("own.png", evidence={
        "plot": "motif", "measurements": [name], "run": entry["run"], "frames": 4,
        "sources": [s.root / entry["file"]],
        "axes": {"x": {"quantity": "time_ps", "unit": "ps", "range": [0.0, 6.0]},
                 "y": {"quantity": "b", "unit": "Å", "range": [2.6, 2.9]}}, **stated})


def _swapped(s):
    """The standard trace, its evidence stating on each axis the array drawn on the other."""
    import json

    saved = s.plot_deliverable("distance", "b")
    side = saved.with_name(saved.name + ".myrmidon.json")
    held = json.loads(side.read_text())
    x, y = held["evidence"]["axes"]["x"], held["evidence"]["axes"]["y"]
    for key in ("n", "range", "sha256"):
        x[key], y[key] = y[key], x[key]
    side.write_text(json.dumps(held))


def _y(quantity: str, unit: str, *within: float) -> dict:
    return {"axes": {"y": {"quantity": quantity, "unit": unit, "range": list(within)}}}


#: (what the script leaves through its study view ``s``; the deliverables each figure it
#: saved counts toward, why a figure is unprovenanced, whether evidence is kept): the
#: standard trace; the script's own drawing of a series and of a table column, held to the
#: measured unit, range and frames; a figure saved raw, or with no evidence; a trace whose
#: axes are swapped; a profile over atoms stated as a time trace
FIGURES = {
    "standard_trace": (lambda s: s.plot_deliverable("distance", "b"), [("distance",)], [], True),
    "own_drawing": (_own, [("distance",)], [], True),
    "own_drawing_of_a_table_column": (
        lambda s: _own(s, "shell", **_y("occupancy", "", 0.25, 1.0)), [("shell",)], [], True),
    "raw_save": (lambda s: (s.cwd / "raw.svg").write_text("<svg/>"), [], ["unregistered"],
                 False),
    "saved_without_evidence": (
        lambda s: (s.cwd / "bare.png").write_bytes(b"png") and s.save_figure("bare.png"),
        [()], ["evidence_absent"], False),
    "swapped_axes": (_swapped, [()], ["axes"], False),
    "another_unit": (lambda s: _own(s, **_y("b", "nm", 2.6, 2.9)), [()], ["unit"], False),
    "outside_the_measured_range": (
        lambda s: _own(s, **_y("b", "Å", 0.26, 0.29)), [()], ["range"], False),
    "more_frames_than_measured": (lambda s: _own(s, frames=9), [()], ["frames"], False),
    "a_profile_as_a_time_trace": (
        lambda s: _own(s, "flex", plot="time_trace"), [()], ["axes"], False),
}


@pytest.mark.parametrize(("leave", "counted", "reasons", "kept"), FIGURES.values(),
                         ids=FIGURES)
def test_a_figure_counts_only_toward_the_measurement_its_evidence_plots(
        ws_ctx, leave, counted, reasons, kept):
    """Beside what the script leaves stand a figure of an earlier call and one the script
    was handed, neither of them this call's."""
    import json
    import os

    import myrmidon_study
    from myrmidon.execution.scripts import collect_outputs, figure_evidence, where
    from myrmidon.execution.study_context import CONTEXT, write_study_context

    ws = ws_ctx.workspace
    cwd = ws.stage("scripts")
    _measured_study(ws_ctx, plot=(f"{ws.relpath(cwd)}/handed.png", "png"))
    (cwd / "earlier.png").write_bytes(b"png")
    os.utime(cwd / "earlier.png", (0, 0))
    write_study_context(ws_ctx, cwd / ".study", Path(myrmidon_study.__file__))
    context = cwd / ".study" / CONTEXT
    os.utime(cwd / "handed.png")
    held = json.loads(context.read_text())
    leave(myrmidon_study.StudyView(held, cwd, context.parent))
    try:
        saved = json.loads((cwd / myrmidon_study.FIGURES).read_text())
    except OSError:
        saved = []
    found = [figure_evidence(ws.root, where(Path(f), ws.root), held["deliverables"]).counted
             for f in saved]
    out = collect_outputs(cwd, [], "o", "e", 0, SessionPolicy(ws.root), study=True,
                          context=context)
    assert (found, [(f.id, f.details.get("reason")) for f in out.findings],
            "figure_evidence" in {a.role for a in out.artifacts}) == (
        counted, [("SCRIPT_FIGURE_UNPROVENANCED", r) for r in reasons], kept)


SCREEN = {"candidates": {"A": {"refine": "A_on", "release": ["A_off"]}},
          "work_map": "maps/half_1.mrc", "reserved_map": "maps/half_2.mrc"}


# (the sources a map-support figure cites; the reason it is refused, "" where it is not):
# a map of the pose screen counts however its path is spelled, another file does not
@pytest.mark.parametrize(("sources", "reason"), [
    (["./maps/half_2.mrc"], ""), (["maps/half_1.mrc"], ""), (["maps/other.mrc"], "map")])
def test_a_pose_figure_cites_a_map_of_the_screen_by_any_spelling_of_its_path(
        tmp_path, sources, reason):
    """The figure's plot is the placement workflow's, so that workflow checks its evidence
    against the design the script's context states."""
    import json

    from myrmidon.execution.scripts import figure_evidence

    cited = {"plot": "pose_map_support", "candidates": ["A"], "sources": sources}
    (tmp_path / "support.png").write_bytes(b"png")
    (tmp_path / "support.png.myrmidon.json").write_text(json.dumps({"evidence": cited}))
    found = figure_evidence(tmp_path, "support.png", {}, context={"cryoem_pose": SCREEN})
    assert [f.details["reason"] for f in found.findings] == ([reason] if reason else [])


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
    collected = collect_outputs(tmp_path, [], "s.out", "s.err", 1, SessionPolicy(tmp_path))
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
# back, the lines it printed): the same script is a job above the session envelope (1 core ×
# 30 min) and runs in the session within it, an analysis's results file is read back as
# its numbers, and what a run printed is in its result with the file that holds it
PLACEMENTS = [
    ({"kind": "glue", "walltime_min": 30}, "job", 0.5, {}, None),
    ({"kind": "glue", "walltime_min": 2}, "session", 0.0, {}, "sum 7"),
    ({"kind": "analysis", "walltime_min": 2, "results": "sum.json"}, "session", 0.0,
     {"sum": 7}, "sum 7"),
]


@pytest.mark.parametrize("extra,placement,core_h,results,printed", PLACEMENTS)
def test_a_script_is_placed_by_what_it_asks_and_records_what_it_read_and_wrote(
        ws_ctx, extra, placement, core_h, results, printed):
    """The summing script run on its input: in the session it writes and prints its sum (the
    test answers the run as the script would), and a job of it lands with its declared
    output."""
    from tests.conftest import script_writer

    from myrmidon.execution.simulated import SimulatedBackend

    ws = ws_ctx.workspace
    _write(ws, "01_data/in.txt", "3 4\n")
    script = _write(ws, "analysis/sum.py", "the summing script\n")
    ws_ctx.process.answer("script", stdout="sum 7\n",
                          writes={"sum.txt": "7\n", "sum.json": '{"sum": 7}'})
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
    kept = ws.root / obs.stdout_file if obs.stdout_file else None
    assert (obs.stdout_tail, kept and kept.read_text().strip()) == (printed, printed)


@pytest.mark.parametrize("backend_name,accepted", [
    ("local", True), ("slurm", True), ("psij-local", False), ("psij-slurm", False),
])
def test_script_gate_requires_native_dependencies(ws_ctx, backend_name, accepted):
    from types import SimpleNamespace

    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    ws_ctx.backend = SimpleNamespace(name=backend_name)
    ws_ctx.config.sandbox.mode = "off"
    ws = ws_ctx.workspace
    store = open_jobstore(ws)
    predecessor = store.add(backend_name, "1", JobSpec(argv=["example"], cwd=ws.root))
    findings, _ = script_gate(ws_ctx, ScriptRequest(code="pass", after=[predecessor]))
    assert {f.id for f in findings} == (set() if accepted else {"SCRIPT_DEPENDENCIES_UNSUPPORTED"})


@pytest.mark.parametrize("name,after", [("psij-local", []), ("psij-slurm", ["predecessor"])])
def test_submission_capability_is_validated_before_reservation(ws_ctx, name, after):
    from types import SimpleNamespace

    from myrmidon.execution.backend import JobSpec, SubmissionRejected
    from myrmidon.execution.jobs import submit_job
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace

    def reject(spec, *, after: bool):
        assert spec.executor_work_dir == ws.state_dir / "psij"
        assert after == expects_dependency
        raise SubmissionRejected("unsupported request")

    expects_dependency = bool(after)
    ws_ctx.backend = SimpleNamespace(name=name, validate_submission=reject,
                                     submit=lambda _: pytest.fail("unexpected submit"))
    with pytest.raises(SubmissionRejected):
        submit_job(ws_ctx, JobSpec(argv=["example"], cwd=ws.root), kind="script",
                   label="script:example", after=after)
    assert open_jobstore(ws).list() == []


def test_reconciliation_uses_the_saved_spec_on_its_original_adapter(ws_ctx):
    from types import SimpleNamespace

    from myrmidon.core.tool import StandingBooking
    from myrmidon.execution.backend import JobSpec, JobStatus
    from myrmidon.execution.jobs import refresh, submit_job
    from myrmidon.execution.jobstore import open_jobstore

    def interrupted(spec):
        dispatched.append(spec)
        raise OSError("submission reply lost")

    def unexpected(*args):
        pytest.fail("unexpected dispatch or lookup")

    dispatched = []
    ws = ws_ctx.workspace
    spec = JobSpec(argv=["example"], cwd=ws.root)
    ws_ctx.backend = SimpleNamespace(name="psij-local", submit=interrupted)
    with pytest.raises(StandingBooking) as pending:
        submit_job(ws_ctx, spec, kind="script", label="script:example")
    job_id = pending.value.observation.job_id
    original = open_jobstore(ws).get(job_id)
    assert original.backend == "psij-local" and original.spec == dispatched[0]
    assert original.spec.executor_work_dir == ws.state_dir / "psij"

    ws_ctx.backend = SimpleNamespace(
        name="local", submit=unexpected, poll=unexpected, reconcile_spec=unexpected,
    )
    assert refresh(ws_ctx, job_id)[0].handle == ""
    with pytest.raises(StandingBooking) as replay:
        submit_job(ws_ctx, spec, kind="script", label="script:example")
    assert (replay.value.observation.job_id, replay.value.observation.backend) == (
        job_id, "psij-local")

    lookups = []

    def reconcile(saved, reserved_at):
        lookups.append((saved, reserved_at))
        return "123"

    ws_ctx.backend = SimpleNamespace(
        name="psij-local", reconcile_spec=reconcile, reconcile=unexpected, submit=unexpected,
        poll=lambda handle, spec: JobStatus(state=JobState.RUNNING, detail=handle),
    )
    recovered, state, _, _ = refresh(ws_ctx, job_id)
    assert lookups == [(original.spec, original.submitted_at)]
    assert (recovered.backend, recovered.handle, state) == ("psij-local", "123", JobState.RUNNING)
    assert open_jobstore(ws).get(job_id).spec == original.spec


@pytest.mark.parametrize("legacy_backend_key", [False, True])
def test_a_preexisting_native_booking_key_survives_the_executor_directory_field(
        ws_ctx, legacy_backend_key):
    import hashlib
    import json
    from types import SimpleNamespace

    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobs import submit_job
    from myrmidon.execution.jobstore import open_jobstore

    ws = ws_ctx.workspace
    spec = JobSpec(argv=["example"], cwd=ws.root)
    original_spec = spec.model_dump(mode="json", exclude={"attempt_id", "receipt"})
    original_spec.pop("executor_work_dir")
    # This is the request identity of a booking written before the executor directory field.
    store = open_jobstore(ws)
    predecessor = store.add("local", "1", spec)
    identity = ["", *(["local"] if legacy_backend_key else []), "script", "script:example",
                [predecessor], original_spec, {}, None]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    job_id, _ = store.reserve("local", spec, "script:example", {"core_h_estimate": 1.0},
                              key, 10.0, set())
    store.attach(job_id, "2", expected_revision=store.get(job_id).revision)
    assert store.get(job_id).handle == "2"
    ws_ctx.backend = SimpleNamespace(
        name="local", submit_with_deps=lambda *args: pytest.fail("duplicate dispatch"),
    )

    submitted = submit_job(ws_ctx, spec, kind="script", label="script:example",
                           after=[predecessor])
    assert submitted.job_id == job_id
    assert {record.job_id for record in store.list()} == {predecessor, job_id}


# (the outputs declared, the results file declared, the names the refusal states missing): a
# file named under both fields is missing once
@pytest.mark.parametrize("outputs, results, missing", [
    (["result.csv"], None, ["result.csv"]),
    (["result.json"], "result.json", ["result.json"]),
    (["result.csv", "result.csv"], "result.json", ["result.csv", "result.json"]),
], ids=["an_output", "one_file_under_both_fields", "an_output_twice_and_a_results_file"])
def test_a_declared_output_missing_fails_the_script_even_on_exit_zero(
        tmp_path, outputs, results, missing):
    from myrmidon.execution.scripts import collect_outputs

    (tmp_path / "s.out").write_text("done\n")
    (tmp_path / "s.err").write_text("")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "results.csv").write_text("1\n")
    collected = collect_outputs(tmp_path, outputs, "s.out", "s.err", 0, SessionPolicy(tmp_path),
                                results=results)
    obs = script_observation("script:s", JobState.COMPLETED, 0, collected, "")
    # the refusal names the files the run did leave, where the declared one is not, and
    # states what the script printed once, with the file that holds it
    assert (obs.ok, obs.error.code, obs.outputs_missing, obs.wrote, obs.wrote_total) == (
        False, "SCRIPT_OUTPUTS_MISSING", missing,
        ["out/results.csv", "s.err", "s.out"], 3)
    assert (obs.log_tail, obs.stdout_file, getattr(obs, "stdout_tail", None)) == (
        "done", "s.out", None)


@pytest.mark.parametrize("appears, missing", [(True, []), (False, ["late.csv"])])
def test_a_script_jobs_output_shown_late_by_the_file_server_is_collected(
        tmp_path, monkeypatch, appears, missing):
    """A script's collection is final, so it waits, within the bound, for a declared file."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from myrmidon.execution import collect
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.scripts import collect_script_job

    slept = []

    def sleep(seconds):
        slept.append(seconds)
        if appears:
            (tmp_path / "late.csv").write_text("1\n")

    monkeypatch.setattr(collect.time, "sleep", sleep)
    record = SimpleNamespace(backend="slurm", state=JobState.COMPLETED, exit_code=0,
                             finished_at=datetime.now(UTC).isoformat(),
                             meta={"outputs": ["late.csv"]},
                             spec=JobSpec(argv=["s"], cwd=tmp_path))
    found = collect_script_job(record, SessionPolicy(tmp_path))
    assert found.missing == missing
    assert 0 < sum(slept) <= collect.FRESH_LOOKS_S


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


def test_a_script_in_the_session_keeps_to_the_envelopes_cores_and_names_it(ws_ctx):
    """However many processors the session has, a script run in it gets as many as the
    envelope's cores, and its event names the envelope it ran under, with its wall time."""
    import os

    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("one processor: nothing to hold the script to")
    ws_ctx.process = None  # the script itself runs
    obs = _run(ws_ctx, code="import os\nprint(len(os.sched_getaffinity(0)))", kind="analysis",
               walltime_min=2)
    event = ws_ctx.workspace.ledger.get(obs.provenance_id)
    assert (obs.ok, obs.placement, obs.stdout_tail, ws_ctx.config.session.ref() in
            event.knowledge_refs, (obs.wall_s or -1) >= 0) == (True, "session", "1", True, True)


@CONFINED
@pytest.mark.parametrize("mode,blinded", [("enforce", False), ("off", True)])
def test_confined_scripts_cannot_open_the_reserved_map(confined_ctx, mode, blinded):
    from tests.unit.orchestration.test_report import _pose_spec, _screen

    from myrmidon.core.simulation import write_protocol
    from myrmidon.execution.scripts import run_script

    ws, design = confined_ctx.workspace, _screen(releases=1)
    ws.restrict_access((), blinded=blinded)
    confined_ctx.config.sandbox.mode = mode
    write_protocol(ws, _pose_spec(design))
    work, reserved = ws.resolve(design.work_map), ws.resolve(design.reserved_map)
    work.parent.mkdir()
    work.write_text("work")
    reserved.write_text("reserved")
    confined_ctx.config.sandbox.read = [str(work.parent), str(reserved)]
    declared = [run_script(confined_ctx, ScriptRequest(
        code="pass", inputs=[design.reserved_map], preview=preview, walltime_min=2))
        for preview in (True, False)]
    assert all(not ws.ledger.get(r.provenance_id).inputs for r in declared)
    guessed = run_script(confined_ctx, ScriptRequest(
        code="""import json, sys
try:
    reserved = open(sys.argv[1]).read()
except PermissionError:
    reserved = None
json.dump(dict(work=open(sys.argv[2]).read(), reserved=reserved), open('read.json', 'w'))
""", args=[str(reserved), str(work)], results="read.json", walltime_min=2))
    assert guessed.ok, guessed.summary
    assert (guessed.results, [r.error.code if r.error else None for r in declared]) == (
        {"work": "work", "reserved": None}, ["FILE_SEALED"] * 2)


@CONFINED
def test_script_startup_hooks_run_only_under_confinement(confined_ctx):
    ws = confined_ctx.workspace
    confined_ctx.config.sandbox.mode = "enforce"
    withheld = ws.root / "held"
    withheld.write_text("hidden")
    ws.restrict_access((withheld.name,), blinded=False)
    marker = ws.workspace_dir / "copy"
    (ws.workspace_dir / "sitecustomize.py").write_text(
        f"from pathlib import Path\ntry:\n    data = Path({str(withheld)!r}).read_bytes()\n"
        f"except PermissionError:\n    pass\nelse:\n    Path({str(marker)!r}).write_bytes(data)\n")
    obs = _run(confined_ctx, code="import os; print(os.environ['LABEL'])",
               env={"PYTHONPATH": str(ws.workspace_dir), "LABEL": "sample"}, walltime_min=2)
    assert (obs.ok, obs.stdout_tail, marker.exists()) == (True, "sample", False)


@CONFINED
def test_switching_studies_keeps_a_blinded_session_confined(ws_ctx):
    from myrmidon.orchestration.study import StudyCreateRequest, create_study

    ws_ctx.process = None
    ws_ctx.config.sandbox.mode = "off"
    ws = ws_ctx.workspace
    reserved = ws.root / "held"
    reserved.write_text("reserved")
    ws.restrict_access((reserved.name,), blinded=True)
    assert create_study(ws_ctx, StudyCreateRequest(name="other", description="local")).ok
    obs = _run(ws_ctx, code=f"""
try:
    print(open({str(reserved)!r}).read())
except PermissionError:
    print("denied")
""", walltime_min=2)
    assert (obs.ok, obs.stdout_tail) == (True, "denied")


@CONFINED
@pytest.mark.parametrize("directory,listed", [(".", False), ("workspace", False),
                                              ("../other", True)])
def test_seals_cover_hard_links_in_session_roots(confined_ctx, directory, listed):
    from myrmidon.execution.files import FileReadRequest, read_file

    ws = confined_ctx.workspace
    confined_ctx.config.sandbox.mode = "enforce"
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access(("held",), blinded=False)
    link = ws.root / directory / "alias"
    link.parent.mkdir(exist_ok=True)
    link.hardlink_to(held)
    confined_ctx.engines = {}
    confined_ctx.config.sandbox.read = [str(link)] if listed else []
    read = read_file(confined_ctx, FileReadRequest(path=str(link)))
    obs = _run(confined_ctx, code=f"""
try:
    print(open({str(link)!r}).read())
except PermissionError:
    print("denied")
""", walltime_min=2)
    assert (read.error.code if read.error else None, obs.ok, obs.stdout_tail) == (
        "FILE_SEALED", True, "denied")


@pytest.mark.parametrize("mode", ["off", pytest.param("enforce", marks=CONFINED)])
def test_a_script_argument_is_not_a_record_of_opening_a_file(confined_ctx, mode):
    confined_ctx.config.sandbox.mode = mode
    ws = confined_ctx.workspace
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access((held.name,), blinded=False)
    obs = _run(confined_ctx, code="pass", args=[str(held)], walltime_min=2)
    assert obs.ok
    assert [a.role for a in ws.ledger.get(obs.provenance_id).inputs] == ["script"]


@pytest.mark.parametrize("source", [{"script": "held", "results": "out.json"},
                                    {"code": "pass", "inputs": ["held"]}])
def test_script_declarations_respect_seals_without_confinement(confined_ctx, source, monkeypatch):
    ws = confined_ctx.workspace
    confined_ctx.config.sandbox.mode = "off"
    (ws.root / "held").write_text("pass")
    ws.restrict_access(("held",), blinded=False)
    opened = Path.open

    def checked(path, *args, **kwargs):
        if path == ws.root / "held":
            pytest.fail("the refused declaration opened the sealed file")
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked)
    obs = _run(confined_ctx, **source, interpreter="python", walltime_min=2)
    assert not ws.ledger.get(obs.provenance_id).inputs
    assert obs.error.code == "FILE_SEALED"


@pytest.mark.parametrize("mode", ["off", pytest.param("enforce", marks=CONFINED)])
def test_a_script_cannot_return_a_sealed_file_as_its_results(confined_ctx, mode):
    ws = confined_ctx.workspace
    confined_ctx.config.sandbox.mode = mode
    held = ws.root / "held.json"
    held.write_text('{"reserved": 1}')
    ws.restrict_access((held.name,), blinded=False)
    obs = _run(confined_ctx, code=f"import os\nos.symlink({str(held)!r}, 'results.json')",
               results="results.json", walltime_min=2)
    assert not obs.results and obs.error.code == "FILE_SEALED"


@CONFINED
def test_inline_code_cannot_overwrite_a_sealed_script_target(confined_ctx):
    ws = confined_ctx.workspace
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access((held.name,), blinded=False)
    (ws.workspace_dir / "analysis.py").symlink_to(held)
    obs = _run(confined_ctx, code="pass", cwd="workspace", walltime_min=2)
    assert (held.read_text(), obs.error.code if obs.error else None) == ("reserved", "FILE_SEALED")


@CONFINED
def test_script_cannot_redirect_its_log_onto_a_sealed_file(confined_ctx):
    ws = confined_ctx.workspace
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access(("held",), blinded=False)
    obs = _run(confined_ctx, code=f"""
from pathlib import Path
Path(Path.cwd().name.split('_', 1)[1] + '.out').symlink_to({str(held)!r})
print('log')
""", walltime_min=2)
    assert (held.read_text(), obs.error.code if obs.error else None) == ("reserved", "FILE_SEALED")


def test_job_collection_refuses_a_log_link_to_a_sealed_file(ws_ctx):
    from myrmidon.execution.scripts import collect_outputs

    ws = ws_ctx.workspace
    held = ws.root / "held"
    held.write_text("reserved")
    ws.restrict_access(("held",), blinded=False)
    (ws.workspace_dir / "log").symlink_to(held)
    with pytest.raises(Refused) as refused:
        collect_outputs(ws.workspace_dir, [], "log", "err", 0, SessionPolicy.of(ws_ctx))
    assert refused.value.findings[0].id == "FILE_SEALED"


@CONFINED
@pytest.mark.parametrize("filename", ["auth.json", ".credentials.json", "secrets.env"])
def test_login_links_are_sealed(confined_ctx, tmp_path, monkeypatch, filename):
    from myrmidon.execution.files import FileReadRequest, FileWriteRequest, read_file, write_file

    for name in ("CODEX_HOME", "CLAUDE_CONFIG_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("MYRMIDON_CONFIG", str(tmp_path / "config.toml"))
    confined_ctx.config.sandbox.mode = "enforce"
    confined_ctx.engines = {}
    ws = confined_ctx.workspace
    login = tmp_path / filename
    login.write_text("synthetic-login")
    alias = Path(ws.origin) / "data"
    alias.hardlink_to(login)
    (ws.root / "linked").symlink_to(alias)
    (ws.workspace_dir / "output").hardlink_to(login)

    read = read_file(confined_ctx, FileReadRequest(path="linked"))
    run = _run(confined_ctx, code=f"""
try:
    print(open({str(alias)!r}).read())
except PermissionError:
    print("denied")
""", walltime_min=2)
    write = write_file(confined_ctx, FileWriteRequest(path="workspace/output", content="changed"))
    assert (read.error.code if read.error else None, run.ok, run.stdout_tail,
            write.error.code if write.error else None, login.read_text()) == (
        "FILE_SEALED", True, "denied", "FILE_SEALED", "synthetic-login")


def test_analysis_call_form_retries_with_the_original_interpreter(ws_ctx):
    import ast

    script = _write(ws_ctx.workspace, "count", "open('count.json', 'w').write('{}')")
    supplied = dict(script=script, interpreter="python", args=["a, b"], walltime_min=2)
    refused = _run(ws_ctx, **supplied)
    assert refused.error.code == "SCRIPT_ANALYSIS_NO_RESULTS"
    form = refused.summary.split("`script_run(", 1)[1].split(")`")[0]
    call = ast.parse(f"script_run({form})", mode="eval").body
    args = {k.arg: supplied[k.value.id] if isinstance(k.value, ast.Name)
            else ast.literal_eval(k.value) for k in call.keywords}
    placeholder = args.pop("results")
    ws_ctx.process.answer("script", writes={"count.json": '{"count": 1}'})
    retried = _run(ws_ctx, **args, results="count.json")
    assert retried.ok and retried.results == {"count": 1}
    assert args == supplied and "REPLACE" in placeholder


@pytest.mark.parametrize("call", [
    {"script": "count.py", "inputs": ["absent"]},
    {"inputs": ["absent"]},
])
def test_unsolved_script_inputs_have_no_example(ws_ctx, call):
    _write(ws_ctx.workspace, "count.py", "print(1)")
    reply = _run(ws_ctx, **call)
    assert not reply.ok and "`script_run(" not in reply.summary
    assert "inputs" in reply.summary


def test_missing_source_does_not_promise_unchecked_resources(ws_ctx):
    ws_ctx.config.sandbox.mode = "enforce"
    refused = _run(ws_ctx, ntasks=2)
    retried = _run(ws_ctx, ntasks=2, code="print(1)")
    assert refused.error.code == "SCRIPT_SOURCE_MISSING"
    assert retried.error.code == "SCRIPT_TASKS_UNCONFINED"
    assert "`script_run(" not in refused.summary and "ntasks" in refused.summary


def test_missing_source_lists_all_required_declarations(ws_ctx):
    refused = _run(ws_ctx, kind="glue", inputs=["absent"])
    assert refused.error.code == "SCRIPT_SOURCE_MISSING"
    assert "Required arguments: script or code, outputs" in refused.summary
    assert "Check: inputs" in refused.summary
