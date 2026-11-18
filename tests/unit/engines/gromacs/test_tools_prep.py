"""gmx_genion, its engine calls answered as GROMACS answered them for one acetone built in
water (tests/fixtures/gromacs/README.md, ``build_*``)."""

import json
import shutil
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY

GMX = Path(__file__).parents[3] / "fixtures" / "gromacs"


@pytest.fixture
def solvated(ws_ctx, engine):
    """The solvated acetone and its topology in the study; grompp writing genion's run input,
    genion replacing two waters by one NA and one CL."""
    stage = ws_ctx.workspace.stage("prep")
    shutil.copy(GMX / "build_solvate.gro", stage / "solvated.gro")
    shutil.copy(GMX / "build_solvate.top", stage / "topol.top")
    engine.answer("gromacs", "grompp", writes={"-o": "genion run input\n"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text(),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    return ws_ctx


def _genion(ctx, **given):
    return REGISTRY.call("gmx_genion", ctx, {"topology": "01_prep/topol.top", **given})


def test_the_ions_genion_added_are_read_from_its_output(solvated):
    obs = _genion(solvated, structure="01_prep/solvated.gro")
    assert (obs.ok, obs.n_ions_positive, obs.n_ions_negative) == (True, 1, 1)


def test_given_a_structure_genions_run_input_is_rendered_from_its_input_set(solvated):
    obs = _genion(solvated, structure="01_prep/solvated.gro")
    mdp = next(a.path for a in obs.artifacts if a.role == "mdp")
    sidecar = json.loads((solvated.workspace.root / (mdp + ".myrmidon.json")).read_text())
    assert sidecar["inputset"] == "gromacs.genion"


def test_genion_given_neither_a_structure_nor_a_run_input_is_refused(solvated):
    neither = _genion(solvated)
    assert (neither.ok, neither.failure) == (False, "invalid_params")


def test_unread_density_is_not_reported_as_a_completed_solvation_check(ws_ctx):
    from myrmidon.engines.gromacs.tools_prep import SolvateParams, solvate_gate

    path = ws_ctx.workspace.stage("input") / "box.gro"
    path.write_text("empty\n0\ninvalid\n")
    findings, checked = solvate_gate(ws_ctx, SolvateParams(
        structure=ws_ctx.workspace.relpath(path), topology="unused.top"))
    assert (checked, [(f.id, f.details.get("section")) for f in findings]) == (
        ["input_files"], [("READER_DATA_UNREAD", "box")])
