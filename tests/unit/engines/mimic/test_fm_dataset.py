from dataclasses import replace
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[3] / "fixtures"


def test_a_dataset_reports_its_frames(ws_ctx):
    from myrmidon.engines.mimic.fm_dataset import DatasetRequest, frame_report

    h5py = pytest.importorskip("h5py")
    import numpy as np

    stage = ws_ctx.workspace.stage("fm")
    dtype = np.dtype([
        ("id", "i4"), ("region", "i4"), ("coordinate", "f8", (3,)),
        ("electric_potential", "f8"), ("electric_field", "f8", (3,)),
        ("hirshfeld_charge", "f8"), ("force", "f8", (3,)),
    ])
    bohr = 1.0 / 0.529177210903
    with h5py.File(stage / "ref.h5", "w") as fh:
        for i in range(4):
            atoms = np.zeros(3, dtype=dtype)
            atoms["id"] = [10, 11, 500]
            atoms["region"] = [1, 1, 2]
            # atom 11 sits (2.0 + 0.1*i) Å from atom 10; frames 2,3 identical (duplicate)
            x = 2.0 + 0.1 * min(i, 2)
            atoms["coordinate"] = [[0, 0, 0], [x * bohr, 0, 0], [10 * bohr, 0, 0]]
            atoms["force"] = [[0.01 * (i + 1), 0, 0], [0, 0.02, 0], [0, 0, 0.5]]
            fh.create_group(f"config_{i}").create_dataset("atoms", data=atoms)

    log = stage / "seg.out"
    log.write_text(
        (FIXTURES / "cpmd" / "nose_steps.out").read_text()
    )
    # gro ids 900/901 map to dataset ids 10/11 via the OVERLAPS section
    (stage / "run.inp").write_text(
        "&MIMIC\nPATHS\n1\n/x\nOVERLAPS\n2\n2 900 1 10\n2 901 1 11\n&END\n"
    )
    obs = frame_report(ws_ctx, DatasetRequest(
        reference_files=[], trajectory=[], topology="", coords="", selection="",
        monitor_pairs={"pair": [900, 901], "gone": [10, 999]},
        run_logs=[ws_ctx.workspace.relpath(log)],
        overlaps_input=ws_ctx.workspace.relpath(stage / "run.inp"),
    ), ws_ctx.workspace.relpath(stage / "ref.h5"))
    assert obs.ok, obs.summary
    assert obs.n_frames == 4
    assert obs.monitor_stats["pair"]["min"] == pytest.approx(2.0, abs=1e-3)
    assert obs.monitor_stats["pair"]["max"] == pytest.approx(2.2, abs=1e-3)
    assert obs.monitor_missing == {"gone": 4}
    assert obs.n_near_duplicates == 1  # frames 2->3 identical QM coords
    assert obs.md_steps_from_logs and obs.temp_mean_k > 100
    assert obs.segments and obs.segments[0]["scf_max"] >= 15
    csv = (ws_ctx.workspace.root / obs.artifacts[0].path).read_text().splitlines()
    assert csv[0] == "frame,qm_fmax_au,qm_frms_au,qm_rmsd_prev_a,pair,gone"
    assert len(csv) == 5


def test_a_dataset_merges_its_h5_sources(ws_ctx):
    from myrmidon.engines.mimic.fm_dataset import DatasetRequest, merge_sources

    h5py = pytest.importorskip("h5py")
    import numpy as np

    stage = ws_ctx.workspace.stage("prep")
    dtype = np.dtype([("id", "i4"), ("region", "i4"), ("coordinate", "f8", (3,)),
                      ("force", "f8", (3,))])
    for name, n in (("a.h5", 3), ("b.h5", 2)):
        with h5py.File(stage / name, "w") as fh:
            for i in range(n):
                atoms = np.zeros(2, dtype=dtype)
                atoms["id"] = [1, 2]
                fh.create_group(f"config_{i}").create_dataset("atoms", data=atoms)
        (stage / name.replace(".h5", ".trr")).write_text(f"TRR{name}\n")
    obs = merge_sources(ws_ctx, DatasetRequest(
        reference_files=[ws_ctx.workspace.relpath(stage / "a.h5"),
                         ws_ctx.workspace.relpath(stage / "b.h5")],
        trajectory=[], topology="", coords="", selection=""))
    assert obs.ok, obs.summary
    assert obs.frames == 5
    merged = {a.role: a.path for a in obs.artifacts}
    with h5py.File(ws_ctx.workspace.root / merged["reference_dataset"], "r") as fh:
        assert sorted(fh.keys(), key=lambda k: int(k.split("_")[1]))[-1] == "config_4"


def test_the_runs_trajectories_are_joined_in_the_order_given(ws_ctx, engine):
    from myrmidon.engines.mimic.fm_dataset import DatasetRequest, joined_trajectory

    stage = ws_ctx.workspace.stage("prep")
    for name in ("a.trr", "b.trr"):
        (stage / name).write_text(f"{name}\n")
    engine.answer("gromacs", "trjcat", writes={"-o": "joined frames\n"})
    joined_trajectory(replace(ws_ctx, process=engine), DatasetRequest(
        reference_files=[], trajectory=["01_prep/a.trr", "01_prep/b.trr"], topology="",
        coords="", selection=""))
    (trjcat,) = engine.argv("gromacs", "trjcat")
    assert [Path(a).name for a in trjcat if a.endswith(".trr")][:2] == ["a.trr", "b.trr"]
