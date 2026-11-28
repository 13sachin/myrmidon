"""The QM/MM tool: a QM region selected.

qm_region: prepqm on the selection commands, answered with what real prepqm answered for
each (tests/fixtures/mimicpy/README.md), and what the region it wrote holds."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.conftest import prepqm_answers

from myrmidon.core.tool import REGISTRY

FIXTURES = Path(__file__).parents[2] / "fixtures"
ACETONE = FIXTURES / "acetone"


@pytest.fixture
def selecting(ws_ctx, engine):
    """Acetone in water in the study, its quick engine calls answered by ``engine``."""
    stage = ws_ctx.workspace.stage("prep")
    (stage / "topol.top").write_text((ACETONE / "acetone_stageA_entry.top").read_text())
    (stage / "acetone.itp").write_text((ACETONE / "acetone.itp").read_text())
    (stage / "conf.gro").write_text((ACETONE / "acetone_stageA_entry.gro").read_text())
    return replace(ws_ctx, process=engine)


def _select(ctx, selections):
    return REGISTRY.call("qm_region", ctx, {
        "topology": "01_prep/topol.top", "coords": "01_prep/conf.gro",
        "selections": selections, "padding_nm": 0.4})


# (the case recorded, its commands, the charge prepqm wrote, the MM charge sum it rounded): a
# whole neutral solute sums to an integer, however its atoms are named; with one atom deleted
# it does not
ROUNDED = [
    ("act", ["add resname is ACT"], 0, None),
    ("act_less_o1", ["add resname is ACT", "delete name is O1"], 1, 0.5864),
    ("ids", ["add id >= 1 and id <= 10"], 0, None),
    ("ids_less_4", ["add id >= 1 and id <= 3", "add id is 4", "add (id > 4 and id < 11)",
                    "delete id is 4"], 1, 0.5864),
]


@pytest.mark.parametrize("case,selections,charge,rounded_from", ROUNDED)
def test_the_charge_prepqm_rounded_is_reported_with_its_sum(selecting, engine, case, selections,
                                                            charge, rounded_from):
    prepqm_answers(engine, case)
    obs = _select(selecting, selections)
    assert (obs.declared_charge, obs.rounded_from,
            "QM_CHARGE_ROUNDED" in {w.id for w in obs.findings}) == (
        charge, rounded_from, rounded_from is not None)


@pytest.fixture
def acetone(selecting, engine):
    """The acetone molecule selected."""
    prepqm_answers(engine, "act")
    return selecting, _select(selecting, ["add resname is ACT"])


def test_the_regions_sidecar_holds_its_chemistry(acetone):
    ctx, obs = acetone
    sidecar = next(a.path for a in obs.artifacts if a.role == "provenance")
    written = json.loads((ctx.workspace.root / sidecar).read_text())
    assert (written["charge"], written["multiplicity"], written["electrons"],
            written["guessed_elements"]) == (0, 1, 24, obs.guessed_elements)


@pytest.fixture
def unresolved(ws_ctx):
    """A public selection resolves to no atoms in an existing system manifest."""
    from tests.conftest import planted_complex

    from myrmidon.tools.qmmm import QMRegionParams, qm_region

    files = planted_complex(ws_ctx)
    params = QMRegionParams(topology=files["topology"], coords=files["structure"],
                            components=["missing-component"], padding_nm=0.4)
    return qm_region(ws_ctx, params)


def test_a_component_that_resolves_to_no_atoms_fails_as_unresolved(unresolved):
    assert unresolved.error.code == "QM_COMPONENT_UNRESOLVED"
