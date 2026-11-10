"""measure_trajectory on a run input its reader cannot take: measured with the atoms and bonds
its engine writes, as gmx trjconv -conect answered (tests/fixtures/gromacs/README.md)."""

import shutil
from pathlib import Path

import pytest

from myrmidon.tools.analysis.trajectory import TrajParams, measure_trajectory

FIXTURES = Path(__file__).parents[3] / "fixtures"


@pytest.fixture
def unreadable_run_input(ws_ctx, engine):
    """Lone acetone's structure, and a run input MDAnalysis cannot read beside it; trjconv
    answering with the molecule and its bonds."""
    stage = ws_ctx.workspace.stage("run")
    shutil.copy(FIXTURES / "acetone" / "acetone_alone.gro", stage / "conf.gro")
    (stage / "run.tpr").write_text("a run input newer than the reader knows\n")
    engine.answer("gromacs", "trjconv",
                  writes={"-o": FIXTURES / "gromacs" / "trjconv_conect_acetone_alone.pdb"})
    return ws_ctx


def _measured(ctx):
    return measure_trajectory(ctx, TrajParams(structure="01_run/run.tpr",
                                              trajectory="01_run/conf.gro", metric="rg",
                                              selection="resname ACT", unwrap=True))


def test_a_run_input_the_reader_cannot_take_is_measured_with_the_bonds_its_engine_writes(
        unreadable_run_input):
    obs = _measured(unreadable_run_input)
    assert (obs.ok, "TRAJECTORY_STRUCTURE_WRITTEN" in {f.id for f in obs.findings}) == (
        True, True)


def test_the_bonds_are_asked_of_the_run_input_on_the_trajectorys_atoms(unreadable_run_input,
                                                                      engine):
    _measured(unreadable_run_input)
    argv = engine.argv("gromacs", "trjconv")[0]
    assert [Path(argv[argv.index(flag) + 1]).name for flag in ("-s", "-f")] + ["-conect" in argv] \
        == ["run.tpr", "conf.gro", True]
