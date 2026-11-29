import pytest
from tests.conftest import planted_segments

import myrmidon.engines.registry  # noqa: F401 — the engines declare a run's roles
from myrmidon.core.stage_run import Segment, StageRun, StageRunError


@pytest.mark.parametrize("stage,run,segment,expected", [
    ("md", "", "", 2), ("", "md@{0}", "{0}", 0),
    ("md", "{0}", "{1}", 1), ("other", "md@{0}", "", None),
    ("md", "{0}", "{2}", None),
    ("md", "{2}", "{3}", 3), ("md", "", "{3}", 3),
])
def test_a_snapshot_source_selects_one_recorded_segment(ws_ctx, stage, run, segment, expected):
    from contextlib import nullcontext

    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ids = planted_segments(ws_ctx, "md", [_segment(0), _segment(1)])
    ids += planted_segments(ws_ctx, "md", [_segment(2)])
    failed = ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="stage_run",
        params={"stage": "md", "continue_run": True}, knowledge_refs=["stage:md"]))
    ws_ctx.workspace.ledger.append(ProvenanceEvent(tool="job_status", ok=False,
        knowledge_refs=[f"collects:{failed}"], outputs=[ArtifactRef.from_path(
            ws_ctx.workspace.root / "md/2/md.log", "log", root=ws_ctx.workspace.root)]))
    ids.append(failed)
    with pytest.raises(StageRunError) if expected is None else nullcontext():
        selected = StageRun.select_segment(ws_ctx.workspace, stage=stage,
                                          run=run.format(*ids), segment=segment.format(*ids))
        assert selected.segments[0].submission == ids[expected]
        event = next(e for e in ws_ctx.workspace.ledger.events()
                     if e.event_id == selected.segments[0].collection)
        assert f"collects:{ids[expected]}" in event.knowledge_refs


def _segment(n: int) -> dict:
    return {"trajectory": (f"md/{n}/md.xtc", f"frames {n}"), "log": (f"md/{n}/md.log", f"log {n}")}


def test_a_stage_never_collected_has_no_run(ws_ctx):
    with pytest.raises(StageRunError):
        StageRun.of(ws_ctx.workspace, "md")


# (how many segments the run was submitted in)
@pytest.mark.parametrize("count", [1, 3])
def test_a_run_holds_each_segment_in_the_order_submitted(ws_ctx, count):
    submitted = planted_segments(ws_ctx, "md", [_segment(n) for n in range(count)])
    run = StageRun.of(ws_ctx.workspace, "md")
    assert [s.submission for s in run.segments] == submitted


# (whether each segment's collection succeeded, the segments the stage's run is): a segment
# that failed after the last that succeeded is no part of it, and a run none of whose
# segments succeeded has none
@pytest.mark.parametrize("ended,held", [([True, True], [0, 1]), ([True, False], [0]),
                                        ([False], [])])
def test_a_stages_segments_end_at_the_latest_that_succeeded(ws_ctx, ended, held):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.lineage import stage_segments
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    submitted = planted_segments(ws_ctx, "md", [_segment(n) for n in range(len(ended))])
    for n, (sub, ok) in enumerate(zip(submitted, ended, strict=True)):
        if not ok:  # its latest collection says it failed, by the log it left
            ws.ledger.append(ProvenanceEvent(tool="job_status", ok=False, knowledge_refs=[
                f"collects:{sub}"], outputs=[ArtifactRef.from_path(
                    ws.root / f"md/{n}/md.log", "log", root=ws.root)]))
    assert [sub.event_id for sub, *_ in stage_segments(ws, "md")] == [
        submitted[n] for n in held]


def test_a_runs_file_of_a_role_is_its_last_segments(ws_ctx):
    planted_segments(ws_ctx, "md", [_segment(n) for n in range(3)])
    assert StageRun.of(ws_ctx.workspace, "md").artifact("trajectory").path == "md/2/md.xtc"


def test_each_segments_file_of_a_role_is_listed_oldest_first(ws_ctx):
    planted_segments(ws_ctx, "md", [_segment(n) for n in range(3)])
    files = StageRun.of(ws_ctx.workspace, "md").files("trajectory")
    assert [a.path for a in files] == [f"md/{n}/md.xtc" for n in range(3)]


def test_a_file_several_segments_share_is_listed_once(ws_ctx):
    shared = {"energy": ("md/md.edr", "one energy file")}
    planted_segments(ws_ctx, "md", [shared, shared])
    assert len(StageRun.of(ws_ctx.workspace, "md").files("energy")) == 1


def test_a_file_changed_since_its_run_was_collected_is_refused(ws_ctx):
    planted_segments(ws_ctx, "md", [_segment(0)])
    (ws_ctx.workspace.root / "md/0/md.xtc").write_text("other frames")
    with pytest.raises(StageRunError):
        StageRun.of(ws_ctx.workspace, "md").artifact("trajectory")


def test_a_role_the_run_left_no_file_of_is_refused(ws_ctx):
    planted_segments(ws_ctx, "md", [_segment(0)])
    with pytest.raises(StageRunError):
        StageRun.of(ws_ctx.workspace, "md").artifact("energy")


def test_a_run_that_failed_is_read_by_what_it_left(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    (ws.root / "md.log").write_text("a run that died")
    submission = ws.ledger.append(ProvenanceEvent(tool="stage_run", knowledge_refs=["stage:md"]))
    ws.ledger.append(ProvenanceEvent(
        tool="job_status", ok=False, knowledge_refs=[f"collects:{submission}"],
        outputs=[ArtifactRef.from_path(ws.root / "md.log", "log", root=ws.root)]))
    assert StageRun.left(ws, "md").file("log").path == "md.log"


class _File:
    def __init__(self, role, path):
        self.role, self.path = role, path


WROTE = (_File("trajectory", "md.trr"), _File("trajectory", "md.xtc"), _File("qm_log", "cpmd.out"),
         _File("log", "md.log"))
READ = (_File("inputs.tpr", "md.tpr"),)


# (a role of a run, the file of a segment that is it): the compressed trajectory to measure
# on, the one that carries forces, the main program's log, the run input it was submitted on
@pytest.mark.parametrize("role,path", [("trajectory", "md.xtc"), ("forces", "md.trr"),
                                       ("log", "cpmd.out"), ("run_input", "md.tpr")])
def test_a_segments_file_of_a_role_is_the_one_that_role_reads(role, path):
    assert Segment("s", WROTE, READ).file(role).path == path


@pytest.fixture
def source_run(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    root = ws.stage("production")
    topology, coordinates = root / "fitted.top", root / "final.gro"
    topology.write_text("the parameters of this run\n")
    include = root / "fitted.itp"
    include.write_text("included parameters\n")
    coordinates.write_text("the coordinates this run produced\n")
    sub = ws.ledger.append(ProvenanceEvent(
        tool="stage_run", knowledge_refs=["stage:production"],
        inputs=[ArtifactRef.from_path(topology, "extra_files.topology", root=ws.root),
                ArtifactRef.from_path(include, "extra_files.topology.include", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    return ws, coordinates, topology


def test_source_coordinates_resolve_the_topology_their_run_read(source_run):
    ws, coordinates, topology = source_run
    assert StageRun.input_for(ws, coordinates, "topology").path == ws.relpath(topology)


def test_a_changed_run_input_cannot_be_inferred_from_its_output(source_run):
    ws, coordinates, topology = source_run
    topology.write_text("different parameters\n")
    with pytest.raises(StageRunError):
        StageRun.input_for(ws, coordinates, "topology")


def test_unrecorded_coordinates_cannot_infer_a_runs_topology(source_run):
    ws, coordinates, _ = source_run
    coordinates.write_text("coordinates from somewhere else\n")
    with pytest.raises(StageRunError):
        StageRun.input_for(ws, coordinates, "topology")


def test_identical_outputs_from_different_parameter_sets_are_ambiguous(source_run):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws, coordinates, topology = source_run
    other = topology.with_name("other.top")
    other.write_text("another parameter set\n")
    sub = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=[
        ArtifactRef.from_path(other, "extra_files.topology", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    with pytest.raises(StageRunError):
        StageRun.input_for(ws, coordinates, "topology")


def test_changed_included_parameters_prevent_inference(source_run):
    ws, coordinates, topology = source_run
    topology.with_suffix(".itp").write_text("changed included parameters\n")
    with pytest.raises(StageRunError):
        StageRun.input_for(ws, coordinates, "topology")


def test_same_topology_with_different_includes_is_ambiguous(source_run):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws, coordinates, topology = source_run
    other = topology.with_name("other.itp")
    other.write_text("another included parameter set\n")
    sub = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=[
        ArtifactRef.from_path(topology, "extra_files.topology", root=ws.root),
        ArtifactRef.from_path(other, "extra_files.topology.include", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    with pytest.raises(StageRunError):
        StageRun.input_for(ws, coordinates, "topology")


def test_submission_and_preparation_with_the_same_parameters_agree(source_run):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws, coordinates, topology = source_run
    compiled = topology.with_suffix(".tpr")
    compiled.write_text("compiled parameters\n")
    include = topology.with_suffix(".itp")
    ws.ledger.append(ProvenanceEvent(tool="stage_prepare", inputs=[
        ArtifactRef.from_path(topology, "topology", root=ws.root),
        ArtifactRef.from_path(include, "topology.include", root=ws.root)], outputs=[
            ArtifactRef.from_path(compiled, "tpr", root=ws.root)]))
    sub = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=[
        ArtifactRef.from_path(topology, "inputs.topology", root=ws.root),
        ArtifactRef.from_path(include, "inputs.topology.include", root=ws.root),
        ArtifactRef.from_path(compiled, "inputs.tpr", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    assert StageRun.input_for(ws, coordinates, "topology").path == ws.relpath(topology)


# (how the run is named, {0} and {1} the first and the second run's first submission; which
# run that is): a run is named by the submission it started with, alone or after its stage,
# and holds that run's segments only; the stage alone is its latest run
RESOLVED = [
    ({"stage": "md"}, 1),
    ({"run": "md@{0}"}, 0),
    ({"run": "{0}"}, 0),
    ({"stage": "md", "run": "{0}"}, 0),
    ({"run": "md@{1}"}, 1),
]


@pytest.mark.parametrize(("named", "which"), RESOLVED)
def test_stage_run_resolve_selects_immutable_run_chain_or_latest_shorthand(ws_ctx, named,
                                                                          which):
    runs = [planted_segments(ws_ctx, "md", [_segment(0), _segment(1)]),
            planted_segments(ws_ctx, "md", [_segment(2)])]
    roots = [submitted[0] for submitted in runs]
    run = StageRun.resolve(ws_ctx.workspace, **{k: v.format(*roots) for k, v in named.items()})
    assert ([s.submission for s in run.segments], run.run_id, run.status) == (
        runs[which], f"md@{roots[which]}", "collected")


def test_a_run_no_submission_started_is_refused(ws_ctx):
    planted_segments(ws_ctx, "md", [_segment(0)])
    with pytest.raises(StageRunError):
        StageRun.resolve(ws_ctx.workspace, run="md@ev-none")
