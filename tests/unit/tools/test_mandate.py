"""protocol_write's params as a model writes them: a stage's restraints and its QM region's
components as one name, a line of names or a JSON list as text."""

import pytest

from myrmidon.tools.mandate import ProtocolWriteParams

MD = {"name": "nvt", "kind": "molecular_dynamics", "ensemble": "NVT", "temperature_k": 300,
      "duration_ps": 100}
QM = {"name": "hot", "kind": "molecular_dynamics", "regime": "qmmm", "ensemble": "NVT",
      "temperature_k": 300, "steps": 100}

# (what the stage states, its restraints as (target, atoms), its QM region's components): a
# restraint named by its target alone is that target; null is none; ``subsystems`` names the
# components
COERCED = [
    ({**MD, "restraints": "protein"}, [("protein", None)], None),
    ({**MD, "restraints": "protein, ligand"}, [("protein", None), ("ligand", None)], None),
    ({**MD, "restraints": '["protein", {"target": "ligand", "atoms": "all"}]'},
     [("protein", None), ("ligand", "all")], None),
    ({**MD, "restraints": ["protein", {"target": "ligand", "atoms": "backbone"}]},
     [("protein", None), ("ligand", "backbone")], None),
    ({**MD, "restraints": None}, [], None),
    ({**QM, "qm_region": {"components": "ligand", "charge": 0}}, [], ["ligand"]),
    ({**QM, "qm_region": {"subsystems": "ligand water", "charge": 0}}, [],
     ["ligand", "water"]),
    ({**QM, "qm_region": {"components": '["ligand"]', "charge": 0}}, [], ["ligand"]),
]


@pytest.mark.parametrize("stated,restraints,components", COERCED)
def test_restraints_and_qm_components_are_read_as_a_model_writes_them(stated, restraints,
                                                                      components):
    stage = ProtocolWriteParams.model_validate({"stages": [stated]}).stages[0].stage()
    assert ([(r.target, r.atoms) for r in stage.restraints],
            stage.qm_region.components if stage.qm_region else None) == (
        restraints, components)
