"""A calibration holds its endpoint, fitted stages and bounds in one protocol design."""

import pytest
from pydantic import ValidationError

from myrmidon.workflows.force_matching.spec import ForceMatchingDesign

CALIBRATION = {"targets": ["LIG"], "net_charge": -1,
               "applicability": "the ligand in its one bonding and coordination topology",
               "endpoint": {"atoms": "all_qm", "metric": "relative_force_rmse",
                            "required_improvement": 0.2},
               "stages": ["charges", "lj"],
               "split": {"groups": {"a": {"role": "training", "conformer": "c1"},
                                    "b": {"role": "selection", "conformer": "c2"},
                                    "c": {"role": "final", "conformer": "c3"}}}}
_BOUND = {"observable": "contact", "max_change": 0.1, "direction": "loss"}


# (the calibration design stated, whether it holds): each fit stage and each bounded
# observable is named once
@pytest.mark.parametrize("stated,valid", [
    ({}, True),
    ({"non_regression": [_BOUND]}, True),
    ({"stages": ["charges", "charges"]}, False),
    ({"non_regression": [_BOUND, {**_BOUND, "max_change": 0.2}]}, False),
])
def test_a_calibration_design_names_each_stage_and_bounded_observable_once(stated, valid):
    from contextlib import nullcontext

    with nullcontext() if valid else pytest.raises(ValidationError):
        ForceMatchingDesign.model_validate({**CALIBRATION, **stated})
