from pathlib import Path

import pytest
from tests.conftest import planted_segments

import myrmidon.engines.registry  # noqa: F401 — the engines declare a run's roles
from myrmidon.core.stage_run import Frames, Segment, StageRun, StageRunError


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


# (a run's length in ps, the interval between two frames, the frames it writes): one at the
# start and one each whole interval
OVER = [(10.0, 0.1, Frames(101, 0.1)), (10.0, 3.0, Frames(4, 3.0)), (10.0, 10.0, Frames(2, 10.0)),
        (None, 2.0, None), (10.0, None, None)]


@pytest.mark.parametrize("length,spacing,frames", OVER)
def test_a_run_writes_a_frame_at_its_start_and_one_each_whole_interval(length, spacing, frames):
    assert Frames.over(length, spacing) == frames


# (the stage's length in ps, its sampling interval, each segment's extension, the frames)
FRAMES = [
    (10.0, 2.0, [None], Frames(6, 2.0)),
    (10.0, 2.0, [None, 4.0], Frames(8, 2.0)),
    (10.0, 3.0, [None], Frames(4, 3.0)),
    (10.0, None, [None], None),
    (None, 2.0, [None], None),
]


@pytest.mark.parametrize("length,sampling,extended,frames", FRAMES)
def test_a_runs_frames_follow_the_length_and_sampling_the_mandate_states(
        length, sampling, extended, frames):
    segments = tuple(Segment("s", params={"extend_ps": e}) for e in extended)
    run = StageRun("md", Path("."), segments, length_ps=length, sampling_ps=sampling)
    assert run.frames == frames
