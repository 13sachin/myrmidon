"""A stage compiled on the researcher's own deck: the seed between the template and the
stage."""

import pytest

from myrmidon.execution.seed import seeded
from myrmidon.knowledge.catalog import load
from myrmidon.knowledge.inputsets import Resolution

SEED = "seed:run.mdp@0123456789ab"


# (a compiled key, its value and origin; the seed's value for it; the value written, its
# origin, whether the seed is said to be superseded). What ships gives way to the seed; the
# stage's terms, the system's facts and the caller's overrides hold over it.
@pytest.mark.parametrize("key, value, origin, deck, written, by, said", [
    ("nstcalcenergy", 100, "template:gromacs.dynamics@v3", 10, 10, SEED, False),
    ("rcoulomb", 1.0, "method:amber@v1", 1.2, 1.2, SEED, False),
    ("ref-t", 300, "stage:nvt.temperature_k", 310, 300, "stage:nvt.temperature_k", True),
    ("tc-grps", "Protein SOL", "system:coupling_groups", "System", "Protein SOL",
     "system:coupling_groups", True),
    ("nsteps", 500, "user", 1000, 500, "user", True),
    ("nsteps", 500, "user", 500, 500, "user", False),
], ids=["template", "method", "stage_term", "system_fact", "override", "override_agrees"])
def test_a_seed_sits_between_the_template_and_the_stage(key, value, origin, deck, written,
                                                        by, said):
    resolution = Resolution(inputset="gromacs.dynamics", version=3,
                            values={key: value}, origin={key: origin})
    found = seeded(resolution, {key.replace("-", "_"): deck, "integrator": "nm"}, SEED,
                   load("gromacs"))
    held = next(k for k in resolution.values if k.replace("-", "_") == key.replace("-", "_"))
    assert (resolution.values[held], resolution.origin[held], resolution.values["integrator"],
            [f.id for f in found]) == (written, by, "nm",
                                       ["SEED_VALUE_SUPERSEDED"] if said else [])
