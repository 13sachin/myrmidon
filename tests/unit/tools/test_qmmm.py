"""The QM/MM tool: a QM region selected.

qm_region: prepqm on the selection commands, answered with what real prepqm answered for
each (tests/fixtures/mimicpy/README.md), and what the region it wrote holds."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.conftest import prepqm_answers
from tests.unit.findings_catalog import blocking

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


# commands prepqm does not have: it reads an unknown verb, says it is invalid and carries on,
# so the call refuses them before prepqm runs
@pytest.mark.parametrize("selections", [["add resname is ACT", "rm name is H1"],
                                        ["add resname is ACT", "view"],
                                        ["clear resname is ACT"], ["add"]])
def test_a_command_prepqm_does_not_have_is_refused_before_it_runs(selecting, engine,
                                                                  selections):
    obs = _select(selecting, selections)
    assert ("QM_SELECTION_COMMAND_UNKNOWN" in {w.id for w in [*obs.findings, *blocking(obs)]},
            engine.calls) == (True, [])


# (the case recorded, its commands): a command prepqm skips, or a region it does not write
@pytest.mark.parametrize("case,selections", [
    ("act_and_lig", ["add resname is ACT", "add resname is LIG"]),
    ("no_is", ["add resname ACT"]),
    ("foo_then_act", ["add foo is 3", "add resname is ACT"]),
    ("within", ["add within 0.3 of resname ACT"]),
    ("lig", ["add resname is LIG"]),
    ("bad_comparison", ["add id => 3"]),
    ("open_bracket", ["add (id >= 1 and id <= 10"]),
])
def test_a_selection_prepqm_skipped_a_command_of_is_not_a_qm_region(selecting, engine, case,
                                                                    selections):
    prepqm_answers(engine, case)
    obs = _select(selecting, selections)
    assert (obs.ok, "QM_SELECTION_REJECTED" in {w.id for w in [*obs.findings, *blocking(obs)]}
            ) == (False, True)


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


def test_a_skewed_periodic_box_is_refused_before_partition(selecting):
    path = selecting.workspace.resolve("01_prep/conf.gro")
    lines = path.read_text().splitlines()
    path.write_text("\n".join([*lines[:-1], "3 3 3 0 0 0 0 1 1"]) + "\n")
    assert _select(selecting, ["add id is 1"]).error.code == "QMMM_BOX_NOT_RECTANGULAR"

