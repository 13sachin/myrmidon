"""Integration test against real MiMiCPy and GROMACS: a force-matching dataset assembled from
recorded reference forces, then a charge fit and a bonded fit from it, every fit and every
classical rerun run in the session on this machine's CPU.

The recorded acetone dataset (tests/fixtures/force_matching): three coupled single points,
their references written by CPMD through MiMiC. Nothing here books a job: the backend is
local and every call's reruns fit the session, so the gate places them there.
"""

import shutil
import uuid
from pathlib import Path

import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.engines.discovery import discover
from myrmidon.server.mcp_server import build_backend

CONFIG = MyrmidonConfig.load()
ENGINES = discover(CONFIG)
FIXTURES = Path(__file__).parent.parent / "fixtures" / "force_matching"
NEEDS = ("json2h5", "fmcheck", "fm")

pytestmark = [
    pytest.mark.gromacs, pytest.mark.mimic, pytest.mark.timeout(1800),
    pytest.mark.skipif(not (ENGINES["gromacs"].available and ENGINES["mimicpy"].available
                            and set(NEEDS) <= set(ENGINES["mimicpy"].subcommands)),
                       reason="real GROMACS and a mimicpy with force matching not available"),
]


@pytest.fixture
def ctx():
    import myrmidon.tools as basic

    basic.register_all()
    root = Path(CONFIG.studies_root) / "_scratch" / "integration" / uuid.uuid4().hex[:8]
    config = CONFIG.model_copy(update={"studies_root": root, "backend": "local"})
    ctx = ToolContext(config=config, backend=build_backend(config), engines=ENGINES)
    assert REGISTRY.call("study_create", ctx, {"name": "fm-real",
                                               "description": "real force matching"}).ok
    shutil.copytree(FIXTURES, ctx.workspace.root / "inputs")
    return ctx


def call(ctx, tool, **params):
    obs = REGISTRY.call(tool, ctx, params)
    assert obs.ok, f"{tool}: {obs.summary}\n{obs.log_tail or ''}"
    return obs


def test_a_dataset_and_its_charge_and_bonded_revisions_on_real_engines(ctx):
    dataset = call(ctx, "force_matching_dataset", name="reference", held_out_fraction=0.3,
                   topology="inputs/acetone_equilibrated.top",
                   coords="inputs/acetone_equilibrated.gro", selection="inputs/sele.dat",
                   index="inputs/index.ndx", parameters="inputs/reference.mdp",
                   sources=[{"references": ["inputs/FMTRAJECTORY.json"],
                             "trajectories": ["inputs/reference.trr"],
                             "cpmd_input": "inputs/reference.inp"}]).result
    assert (dataset.training_frames, dataset.held_out_frames) == ([0, 1], [2])
    assert 0 < dataset.training.relative_force_rmse < 1

    charges = call(ctx, "force_matching_fit", dataset="reference", stage="charges")
    assert "RUNS_IN_SESSION" in {f.id for f in charges.findings}
    assert charges.result.esp_relative_error < dataset.esp_relative_error

    bonded = call(ctx, "force_matching_fit", dataset="reference", stage="bonded",
                  parent_fit=charges.result.fit).result
    # the topology GROMACS reran reproduces the fitted model, and fits the training frames
    assert (bonded.fit, bonded.parent_fit) == ("fit_001.r1", "fit_001.r0")
    assert bonded.force_closure_error is not None and bonded.force_closure_error < 0.05
    assert bonded.training.relative_force_rmse < dataset.training.relative_force_rmse
    assert (ctx.workspace.root / bonded.vectors).is_file()
