import json
from concurrent.futures import ThreadPoolExecutor
from subprocess import CompletedProcess
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
from tests.conftest import planted_segments

from myrmidon.analysis.energy import read_series_table
from myrmidon.analysis.segments import joined, merged_series
from myrmidon.core.stage_run import StageRun


def _run(ctx, segments, stage="md"):
    planted_segments(ctx, stage, segments)
    return StageRun.of(ctx.workspace, stage)


def _trajectories(count):
    return [{"trajectory": (f"md/{n}/md.xtc", f"frames {n}")} for n in range(count)]


def test_two_segments_that_overlap_in_time_keep_the_later_ones_rows():
    first = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
    later = np.array([[1.0, 2.0], [2.0, 2.0], [3.0, 2.0]])
    assert merged_series([first, later]).tolist() == [[0.0, 1.0], [1.0, 2.0], [2.0, 2.0],
                                                      [3.0, 2.0]]


@pytest.fixture
def three_joined(ws_ctx, engine):
    run = _run(ws_ctx, _trajectories(3))
    engine.answer("gromacs", "trjcat", writes={"-o": "every frame"})
    return joined(ws_ctx, run, "trajectory")


def test_the_engine_joins_the_segments_in_the_order_they_ran(ws_ctx, engine, three_joined):
    argv = engine.argv("gromacs", "trjcat")[0]
    given = argv[argv.index("-f") + 1:argv.index("-settime")]
    assert given == [str(ws_ctx.workspace.root / f"md/{n}/md.xtc") for n in range(3)]


def test_a_join_names_the_segments_files_it_came_from(three_joined):
    assert [a.path for a in three_joined.parts] == [f"md/{n}/md.xtc" for n in range(3)]


# (how many segments the stage's run has, what the join says of them): one segment holds its
# frames as written; joined, a segment stopped at its walltime may hold frames twice
@pytest.mark.parametrize("count,said", [(1, []), (2, ["TRAJECTORY_SEGMENTS_JOINED"])])
def test_a_joined_trajectory_says_its_segments_were_joined(ws_ctx, engine, count, said):
    from myrmidon.analysis.segments import TrajectoryJoinRequest, join_trajectory

    _run(ws_ctx, _trajectories(count))
    engine.answer("gromacs", "trjcat", writes={"-o": "every frame"})
    obs = join_trajectory(ws_ctx, TrajectoryJoinRequest(stage="md").sized(ws_ctx))
    assert (obs.ok, [f.id for f in obs.findings]) == (True, said)


def test_a_segment_changed_since_its_run_is_not_joined(ws_ctx):
    run = _run(ws_ctx, _trajectories(2))
    (ws_ctx.workspace.root / "md/0/md.xtc").write_text("other frames")
    assert joined(ws_ctx, run, "trajectory").error


@pytest.mark.parametrize("later_exit,errors", [(0, [False, False]), (1, [False, True])])
def test_concurrent_trajectory_publication(ws_ctx, monkeypatch, later_exit, errors):
    from myrmidon.analysis import segments

    run = _run(ws_ctx, _trajectories(2))
    writing, published, lock = Barrier(2), Event(), Lock()
    paths, existed = [], []

    def join(_ctx, _parts, path, *, continuous):
        with lock:
            number = len(paths)
            paths.append(path)
            existed.append(path.exists())
            assert path.suffix == ".xtc"
            path.write_bytes(b"complete trajectory")
        writing.wait(timeout=10)
        if number:
            assert published.wait(timeout=10)
        return CompletedProcess(["join"], [0, later_exit][number], stderr="")

    monkeypatch.setattr(segments, "engine_reading",
                        lambda *_: (SimpleNamespace(join_trajectories=join), ""))

    def measure():
        try:
            return joined(ws_ctx, run, "trajectory")
        finally:
            published.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(measure) for _ in range(2)]
        results = [future.result(timeout=20) for future in futures]
    assert sorted(bool(result.error) for result in results) == errors
    assert existed == [False, False]
    assert len(set(paths)) == 2
    assert all(not path.exists() for path in paths)
    successful = [result for result in results if not result.error]
    assert len({result.path for result in successful}) == 1
    assert (ws_ctx.workspace.root / successful[0].path).read_bytes() == b"complete trajectory"


def test_trajectory_writer_exception_cleans_its_partial_output(ws_ctx, monkeypatch):
    from myrmidon.analysis import segments

    run = _run(ws_ctx, _trajectories(2))
    paths = []

    def join(_ctx, _parts, path, *, continuous):
        paths.append(path)
        path.write_bytes(b"partial trajectory")
        raise OSError("writer stopped")

    monkeypatch.setattr(segments, "engine_reading",
                        lambda *_: (SimpleNamespace(join_trajectories=join), ""))
    with pytest.raises(OSError):
        joined(ws_ctx, run, "trajectory")
    assert len(paths) == 1
    assert not paths[0].exists()


def _energy(ctx, rel, times, value, text="energy file"):
    """A simulated run's energy file: its series stand in its sidecar."""
    from myrmidon.engines.synthetic import SYNTHETIC

    path = ctx.workspace.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_name(path.name + ".myrmidon.json").write_text(json.dumps(
        {**SYNTHETIC, "time_ps": times, "terms": {"Temperature": [value] * len(times)}}))
    return {"energy": (rel, text)}


# (where the second segment's energy file stands): the file the first appended to, or a file
# of the same bytes under another name
@pytest.mark.parametrize("second", ["md/md.edr", "md/1/md.edr"])
def test_an_energy_file_two_segments_share_is_read_once(ws_ctx, second):
    segments = [_energy(ws_ctx, rel, [0.0, 1.0], 300.0) for rel in ("md/md.edr", second)]
    found = joined(ws_ctx, _run(ws_ctx, segments), "energy", ("Temperature",))
    assert found.joined is False


def test_two_segments_energy_files_are_joined_as_one_series(ws_ctx):
    run = _run(ws_ctx, [_energy(ws_ctx, "md/0/md.edr", [0.0, 1.0, 2.0], 300.0, "first"),
                        _energy(ws_ctx, "md/1/md.edr", [1.0, 2.0, 3.0], 310.0, "second")])
    found = joined(ws_ctx, run, "energy", ("Temperature",))
    series, _ = read_series_table(ws_ctx.workspace.root / found.path)
    assert {n: list(zip(s.time_ps, s.values, strict=True)) for n, s in series.items()} == {
        "Temperature": [(0.0, 300.0), (1.0, 310.0), (2.0, 310.0), (3.0, 310.0)]}


@pytest.fixture
def two_logs(ws_ctx):
    """A coupled run's two segments: each its QM log and the dipole file beside it."""
    for n in range(2):
        where = ws_ctx.workspace.root / f"md/{n}"
        where.mkdir(parents=True)
        (where / "DIPOLE").write_text(f"dipole rows {n}\n")
    run = _run(ws_ctx, [{"qm_log": (f"md/{n}/cpmd.out", f"log {n}\n")} for n in range(2)])
    return ws_ctx.workspace.root / joined(ws_ctx, run, "log").path


def test_two_segments_logs_are_joined_one_after_the_other(two_logs):
    assert two_logs.read_text() == "log 0\nlog 1\n"


def test_the_files_an_engine_reads_beside_its_log_are_joined_beside_it(two_logs):
    assert (two_logs.parent / "DIPOLE").read_text() == "dipole rows 0\ndipole rows 1\n"


def _rows(*times):
    return np.array([[t, 10.0 * t] for t in times])


#: (each segment's times, the state, the overlaps displaced, the gaps, the rows joined):
#: a continuation that starts inside the one before replaces its rows from there; one that
#: starts past the next step leaves a gap; one that starts no later than the one before
#: carries no time of the run's, and is kept apart
CONTINUATIONS = [
    ([(0, 1, 2), (3, 4)], "available", (), (), 5),
    ([(0, 1, 2, 3), (2, 3, 4)], "available", ((2.0, 3.0),), (), 5),
    ([(0, 1, 2), (6, 7)], "partial", (), ((2.0, 6.0),), 5),
    ([(0, 1, 2), (0, 1)], "partial", (), (), 0),
]


@pytest.mark.parametrize(("times", "state", "overlaps", "gaps", "rows"), CONTINUATIONS)
def test_continuation_merge_handles_overlap_gaps_and_unknown_offsets(times, state, overlaps,
                                                                     gaps, rows):
    from myrmidon.analysis.segments import continued
    from myrmidon.core.artifacts import ArtifactRef

    source = ArtifactRef(path="md/md.edr", role="energy", sha256="0" * 64, size_bytes=1)
    merged = continued([_rows(*t) for t in times], [source])
    assert (merged.availability.state, merged.overlaps_ps, merged.gaps_ps,
            0 if merged.series is None else len(merged.series), len(merged.parts)) == (
        state, overlaps, gaps, rows, len(times))


def test_energy_segments_whose_times_restart_are_not_joined_as_one_series(ws_ctx):
    from myrmidon.engines.synthetic import mark

    rels = ["md/0/md.edr", "md/1/md.edr"]
    run = _run(ws_ctx, [{"energy": (rel, f"energy {rel}")} for rel in rels])
    for rel in rels:  # each segment counts its time from zero
        mark(ws_ctx.workspace.root / rel, time_ps=[0.0, 1.0], terms={"Density": [1.0, 1.0]})
    out = joined(ws_ctx, run, "energy", ("Density",))
    assert (out.joined, out.error.split(":")[0]) == (False, "SEGMENT_TIME_OFFSET_UNKNOWN")
