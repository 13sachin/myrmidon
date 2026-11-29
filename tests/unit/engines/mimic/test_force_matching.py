"""Force matching against MiMiC reference forces (engines/mimic/dataset.py,
force_matching.py), on the recorded acetone dataset (tests/fixtures/force_matching)."""

import shutil
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parents[3] / "fixtures"
FM = FIXTURES / "force_matching"
SUBCOMMANDS = ["json2h5", "fmcheck", "fm", "compare-top", "fitlj"]


@pytest.fixture
def fm_ctx(ws_ctx, engine):
    """A study holding the recorded dataset, its engines answering as they did on it."""
    root = ws_ctx.workspace.root / "inputs"
    shutil.copytree(FM, root)
    for name in ("converged", "unconverged"):
        shutil.copy(FIXTURES / "cpmd_singlepoint" / f"{name}.out", root / f"{name}.out")
    ws_ctx.engines["mimicpy"].subcommands = SUBCOMMANDS
    engine.answer("mimicpy", "json2h5", stdout=(FM / "json2h5.out").read_text(),
                  writes={"-o": FM / "reference.h5"})
    engine.answer("mimicpy", "fmcheck", stdout=(FM / "fmcheck_aligned.out").read_text())
    engine.answer("gromacs", "grompp", writes={"-o": "run input\n"})
    engine.answer("gromacs", "mdrun", writes={"-o": FM / "parent_rerun.trr"})
    return ws_ctx


def _negated(root: Path) -> str:
    """The recorded reference with its forces' sign flipped: what a reference storing the
    energy gradient holds."""
    import h5py

    shutil.copy(root / "reference.h5", root / "gradient.h5")
    with h5py.File(root / "gradient.h5", "r+") as f:
        for key in f:
            rows = f[key]["atoms"][:]
            rows["force"] *= -1
            f[key]["atoms"][...] = rows
    return "inputs/gradient.h5"


def _request(root: Path, **source):
    from myrmidon.engines.fitting import DatasetRequest

    piece = {"references": ["inputs/FMTRAJECTORY.json"], "trajectories": ["inputs/reference.trr"],
             "logs": ["inputs/converged.out"], "cpmd_input": "inputs/reference.inp"}
    return DatasetRequest(name="reference", topology="inputs/acetone_equilibrated.top",
                          coords="inputs/acetone_equilibrated.gro", selection="inputs/sele.dat",
                          index="inputs/index.ndx", parameters="inputs/reference.mdp",
                          held_out_fraction=0.3, sources=[{**piece, **source}])


# (what a source states, how fmcheck answers, what the cell becomes) -> the refusal's code
@pytest.mark.parametrize("source,fmcheck,cell,code", [
    ({}, "fmcheck_shifted.out", None, "FM_FRAME_ALIGNMENT_MISMATCH"),
    ({"burn_in_frames": 3}, "fmcheck_aligned.out", None, "FM_NO_TRAINING_FRAMES"),
    ({"logs": ["inputs/unconverged.out"]}, "fmcheck_aligned.out", None, "FM_SCF_UNCONVERGED"),
    ({}, "fmcheck_aligned.out", "12.0", "FM_QM_CELL_WRAPPED"),
    ({"references": ["gradient"]}, "fmcheck_aligned.out", None, "FM_FORCE_SIGN_INVERTED"),
])
def test_a_dataset_that_would_mislead_a_fit_is_refused(fm_ctx, engine, source, fmcheck, cell,
                                                       code):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.mimic.dataset import assemble

    root = fm_ctx.workspace.root / "inputs"
    engine.answer("mimicpy", "fmcheck", stdout=(FM / fmcheck).read_text())
    if cell:
        deck = root / "reference.inp"
        deck.write_text(deck.read_text().replace("21.1 1.0 1.0", f"{cell} 1.0 1.0"))
    if source.get("references") == ["gradient"]:
        source = {"references": [_negated(root)]}
    with pytest.raises(Refused) as refused:
        assemble(fm_ctx, _request(root, **source), fm_ctx.workspace.root / "dataset")
    assert [f.id for f in refused.value.findings] == [code]


def test_a_dataset_is_split_into_blocks_and_measured_on_the_parent_force_field(fm_ctx):
    from myrmidon.engines.mimic.dataset import assemble

    obs = assemble(fm_ctx, _request(fm_ctx.workspace.root / "inputs"),
                   fm_ctx.workspace.root / "dataset")
    found = obs.result
    roles = {role: len(atoms) for role, atoms in found.roles.items()}
    groups = {g.group for g in found.training.groups}

    assert (found.training_frames, found.held_out_frames, roles, found.hirshfeld_available) == (
        [0, 1], [2], {"target_heavy": 4, "target_hydrogen": 6}, False)
    assert {"FM_HIRSHFELD_ZERO", "FM_SCF_CRITERION_LOOSE"} <= {f.id for f in obs.findings}
    assert {"target_heavy", "target_hydrogen", "component:ACT", "atomtype:hc"} <= groups
    assert 0 < found.training.relative_force_rmse < 1 and 0 < found.esp_relative_error < 1
    assert found.equivalence_candidates == [
        ["ACT1:C2", "ACT1:C3"], [f"ACT1:H{i}" for i in range(1, 7)]]
