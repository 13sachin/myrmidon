"""dataset_collect on what mimicpy h5info and fmcheck answered for real datasets
(tests/fixtures/fm/README.md)."""

from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY

FM = Path(__file__).parents[2] / "fixtures" / "fm"


@pytest.fixture
def collecting(ws_ctx, engine):
    """A run's dataset, trajectory, topology, coordinates and selection in the study."""
    stage = ws_ctx.workspace.stage("prep")
    for name in ("ref.h5", "traj.trr", "topol.top", "conf.gro", "sele.dat"):
        (stage / name).write_text(f"{name}\n")
    return replace(ws_ctx, process=engine)


def _collect(ctx, **params):
    return REGISTRY.call("dataset_collect", ctx, {
        "fmdata": "01_prep/ref.h5", "trajectory": "01_prep/traj.trr",
        "topology": "01_prep/topol.top", "coords": "01_prep/conf.gro",
        "selection": "01_prep/sele.dat", **params})


def test_a_dataset_index_aligned_with_its_trajectory_is_collected_as_it_is(collecting, engine):
    engine.answer("mimicpy", "h5info", stdout=(FM / "h5info_three_frames.txt").read_text())
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.txt").read_text())
    obs = _collect(collecting)
    assert (obs.ok, obs.frames, obs.qm_atoms, obs.index_aligned) == (True, 3, 10, True)


@pytest.fixture
def desynced(collecting, engine):
    """A dataset of 2000 frames whose trajectory pairs with it only by coordinates."""
    engine.answer("mimicpy", "h5info", stdout=(FM / "h5info_report.txt").read_text())
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_report.txt").read_text(),
                  writes={"aligned.h5": "aligned dataset\n", "aligned.trr": "aligned frames\n"})
    return collecting


def test_a_dataset_not_index_aligned_with_its_trajectory_is_said(desynced):
    obs = _collect(desynced, align_if_desynced=False)
    assert (obs.ok, obs.index_aligned, "FM_TRR_H5_DESYNC" in {f.id for f in obs.findings},
            "FM_ALIGNED_PAIR_WRITTEN" in {f.id for f in obs.findings}) == (True, False, True,
                                                                          False)


def test_a_desynced_dataset_is_registered_as_the_aligned_pair_fmcheck_writes(desynced):
    obs = _collect(desynced)
    paths = {a.role: a.path for a in obs.artifacts}
    assert ("FM_ALIGNED_PAIR_WRITTEN" in {f.id for f in obs.findings},
            paths["reference_dataset"].endswith("aligned.h5"),
            paths["trajectory"].endswith("aligned.trr")) == (True, True, True)


def test_a_dataset_is_checked_across_its_length_and_at_its_tail(collecting, engine):
    """2000 configurations checked as 4 frames: every 500th, then the last three."""
    engine.answer("mimicpy", "h5info", stdout=(FM / "h5info_report.txt").read_text())
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.txt").read_text())
    _collect(collecting, check_frames=4)
    ranges = [a[a.index("-b"):a.index("-b") + (6 if "-s" in a else 4)]
              for a in engine.argv("mimicpy", "fmcheck")]
    assert ranges == [["-b", "0", "-e", "2000", "-s", "500"], ["-b", "1997", "-e", "2000"]]
