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


#: a bond cut between a core atom and the atom capping it
CUT = {"core": {"of": "protein", "name": "CB"}, "cap": {"of": "protein", "name": "CA"}}

# (what a model's call names the region's atoms by, whether it is a region): selections,
# components or both; a cut bond is placed on components, never on raw commands
NAMED_BY = [
    ({"selections": ["add resname is ACT"]}, True),
    ({"components": ["ligand"]}, True),
    ({"components": ["ligand"], "selections": ["add resid is 2"]}, True),
    ({}, False),
    ({"selections": [], "components": []}, False),
    ({"components": ["protein"], "boundaries": [CUT]}, True),
    ({"selections": ["add resname is ACT"], "boundaries": [CUT]}, False),
]


@pytest.mark.parametrize("named,valid", NAMED_BY)
def test_a_region_names_its_atoms_by_selections_components_or_both(named, valid):
    from contextlib import nullcontext

    from pydantic import ValidationError

    from myrmidon.tools.qmmm import QMRegionParams

    call = {"topology": "topol.top", "coords": "conf.gro", "padding_nm": 0.4, **named}
    with nullcontext() if valid else pytest.raises(ValidationError):
        QMRegionParams.model_validate(call)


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
