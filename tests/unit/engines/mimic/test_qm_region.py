from pathlib import Path

import pytest

from myrmidon.engines.mimic.cpmd_input import parse_cpmd
from myrmidon.engines.mimic.qm_region import guessed_elements, region_chemistry, rejected_commands

PREPQM = Path(__file__).parents[3] / "fixtures" / "mimicpy"


def test_the_commands_prepqm_skipped_are_read_from_its_output():
    """prepqm prints an error for a command it cannot apply, skips it and exits 0."""
    commands = (PREPQM / "prepqm_rejected_commands.in").read_text().splitlines()[:-1]
    real = rejected_commands((PREPQM / "prepqm_rejected_commands.out").read_text(), commands)
    assert [cmd for cmd, _ in real] == [
        "rm name is H1", "add resname is LIG", "add resname ACT", "add foo is 3"]


def test_a_command_that_selected_nothing_is_read_as_skipped():
    out = (PREPQM / "prepqm_empty_region.out").read_text()
    assert rejected_commands(out, ["add resname is LIG"])[0][0] == "add resname is LIG"


def test_the_elements_prepqm_guessed_are_read_type_by_type():
    assert guessed_elements((PREPQM / "prepqm_acetone.err").read_text()) == {
        "c": "C", "c3": "C", "o": "O", "hc": "H", "OW_spc": "O", "HW_spc": "H"}


# (selections, charge, multiplicity, valence electrons): a charge the topology sums to, an
# odd count left open, boundary atoms whose pseudopotentials decide it
CHEMISTRY = [
    (["add resname is ACT"], 0, 1, 24),
    (["add resname is ACT"], 1, None, 23),
    (["add-bound resname is ACT"], 0, None, None),
]


@pytest.mark.parametrize("selections,charge,multiplicity,electrons", CHEMISTRY)
def test_a_selection_derives_spin_only_when_its_electrons_decide_it(selections, charge,
                                                                    multiplicity, electrons):
    sections = parse_cpmd((PREPQM / "prepqm_acetone.inp").read_text())
    chemistry, _ = region_chemistry(sections, charge, selections, {})
    assert (chemistry["multiplicity"], chemistry["electrons"]) == (multiplicity, electrons)


def test_a_heavy_atom_left_at_lmax_s_is_said():
    sections = parse_cpmd((PREPQM / "prepqm_acetone.inp").read_text())
    _, findings = region_chemistry(sections, 0, ["add resname is ACT"], {})
    assert "PP_LMAX_ALL_S_ON_HEAVY_ATOMS" in {f.id for f in findings}


@pytest.mark.parametrize("boundary", [False, True])
def test_a_sidecars_electrons_are_the_valence_count_with_all_electrons_beside(
        tmp_path, boundary):
    import json
    from types import SimpleNamespace

    from myrmidon.engines.mimic.adapter import ADAPTER
    from myrmidon.engines.registry import StageRender

    inp = tmp_path / "input.inp"
    inp.write_text((PREPQM / "prepqm_acetone.inp").read_text())
    inp.with_name(inp.name + ".myrmidon.json").write_text(json.dumps({"boundary_atoms": boundary}))
    stage = SimpleNamespace(qm_region=SimpleNamespace(charge=0, multiplicity=None))
    rendered = ADAPTER.stage_text(StageRender(stage, {}, {}, [], {"cpmd_input": inp}))
    assert rendered.sidecar["electrons"] == (None if boundary else 24)
    assert rendered.sidecar["electrons_all"] == (None if boundary else 32)
    assert rendered.sidecar["multiplicity"] == 1
