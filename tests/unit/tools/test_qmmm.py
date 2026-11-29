"""The QM/MM tool: a QM region's atoms as a model's call names them."""

import pytest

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
