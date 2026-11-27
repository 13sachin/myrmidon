"""A CPMD input read and written keyword block by keyword block, nothing a block holds lost."""

import pytest

from myrmidon.engines.mimic.cpmd_deck import (
    atoms_species,
    deck_values,
    keyword_identity,
    keyword_value,
    qm_atom_order,
    sections_from_values,
)
from myrmidon.engines.mimic.cpmd_input import apply_method, parse_cpmd, render_cpmd, set_spin

VDW = "VDW PARAMETERS\nALL DFT-D2"
NOSE = "2\n300. 3000. 1 10\n300. 3000. 11 20"
CONSTRAINTS = "FIX ATOMS\n2\n1 5"
#: a system input as prepqm writes it: two species, the cell, the coupling
SYSTEM = """&CPMD
 MIMIC
&END
&SYSTEM
 CELL
  20. 1. 1. 0. 0. 0.
 CHARGE
  0
&END
&MIMIC
 PATHS
  1
  /run
 BOX
  40. 40. 40.
&END
&ATOMS
*C_MT_BLYP.psp KLEINMAN-BYLANDER
 LMAX=P
 1
 0.0 0.0 0.0
*H_MT_BLYP.psp
 LMAX=S
 2
 1.0 0.0 0.0
 0.0 1.0 0.0
&END
"""


# (an override as a caller states it; its value read back from the rendered input). A value
# of several lines, a block's body and an &ATOMS sub-block come back exactly as stated.
@pytest.mark.parametrize("key, value, read", [
    ("&VDW/EMPIRICAL CORRECTION", VDW, VDW),
    ("&CPMD/NOSE IONS LOCAL", NOSE, NOSE),
    ("&ATOMS/CONSTRAINTS", CONSTRAINTS, CONSTRAINTS),
    ("&SYSTEM/CUTOFF", "90.", "90."),
    ("&DFT/FUNCTIONAL BLYP", True, "True"),
    ("&SYSTEM/SYMMETRY", "ORTHORHOMBIC", "ORTHORHOMBIC"),
    ("&ATOMS/DUMMY ATOMS", "1\nTYPE1 0. 0. 0.", "1\nTYPE1 0. 0. 0."),
], ids=["vdw_block", "multi_line", "atoms_sub_block", "one_line", "alone", "word_value",
        "word_led_rows"])
def test_a_value_of_any_shape_is_written_and_read_back_as_stated(key, value, read):
    text = render_cpmd(sections_from_values({key: value}))
    sections = parse_cpmd(text)
    assert (keyword_value(sections, key), deck_values(sections)) == (read, {key: read})


def test_a_block_is_closed_by_its_own_end_line_once():
    stated = sections_from_values({"&VDW/EMPIRICAL CORRECTION": VDW,
                                   "&ATOMS/CONSTRAINTS": CONSTRAINTS + "\nEND CONSTRAINTS"})
    assert ([line.strip() for line in stated["VDW"]][-1],
            sum(line.strip() == "END CONSTRAINTS" for line in stated["ATOMS"])) == (
        "END EMPIRICAL CORRECTION", 1)


# (keyword lines of one section; their identity). A required choice in braces is part of the
# keyword; any other option, or another spelling, is the same keyword.
@pytest.mark.parametrize("section, line, identity", [
    ("CPMD", "NOSE IONS LOCAL", "CPMD/NOSE IONS"), ("CPMD", "NOSE IONS", "CPMD/NOSE IONS"),
    ("CPMD", "NOSE ELECTRONS", "CPMD/NOSE ELECTRONS"), ("CPMD", "LSD", "CPMD/LSD"),
    ("EXTE", "ANY KEYWORD", "EXTE/ANY KEYWORD"),
])
def test_a_keyword_has_one_identity_however_it_is_spelled(section, line, identity):
    assert keyword_identity(section, line) == identity


def test_a_stage_keeps_prepqms_atoms_beside_its_own_atoms_sub_blocks():
    method = sections_from_values({"&CPMD/MOLECULAR DYNAMICS BO": True,
                                   "&ATOMS/CONSTRAINTS": CONSTRAINTS})
    composed = apply_method(parse_cpmd(SYSTEM), method)
    system_atoms = parse_cpmd(SYSTEM)["ATOMS"]
    assert (atoms_species(composed), composed["ATOMS"][:len(system_atoms)],
            keyword_value(composed, "&ATOMS/CONSTRAINTS")) == (
        system_atoms, system_atoms, CONSTRAINTS)


# (the caller's overrides; the CELL the stage writes): prepqm's unless the caller set it
@pytest.mark.parametrize("user, cell", [
    (frozenset(), "20. 1. 1. 0. 0. 0."),
    (frozenset({"SYSTEM/CELL"}), "30. 1. 1. 0. 0. 0."),
], ids=["prepqms", "the_callers"])
def test_a_key_the_caller_set_wins_over_what_prepqm_wrote(user, cell):
    method = sections_from_values({"&SYSTEM/CELL": "30. 1. 1. 0. 0. 0."})
    assert keyword_value(apply_method(parse_cpmd(SYSTEM), method, user=user),
                         "&SYSTEM/CELL") == cell


# (the region's multiplicity, whether the caller set LSD; the LSD and MULTIPLICITY written)
@pytest.mark.parametrize("multiplicity, lsd, written", [
    (1, False, (None, None)),
    (1, True, ("True", "1")),
    (3, False, ("True", "3")),
], ids=["closed_shell_singlet", "broken_symmetry_singlet", "triplet"])
def test_an_explicit_lsd_survives_a_singlet(multiplicity, lsd, written):
    sections = set_spin(parse_cpmd(SYSTEM), 0, multiplicity, lsd=lsd)
    assert (keyword_value(sections, "&CPMD/LSD"),
            keyword_value(sections, "&SYSTEM/MULTIPLICITY")) == written


@pytest.mark.parametrize("rows,unread", [
    (["2 9 1 2", "2 4 1 1"], False),
    (["2 9 1 1", "2 4 1 1"], True),
    (["2 9 1 2", "2 9 1 1"], True),
    (["2 11 1 2", "2 4 1 1"], True),
    (["3 9 1 2", "2 4 1 1"], True),
    (["2 9 1 2"], True),
    (["2 9 1 2", "2 4 1 1", "2 5 1 3"], True),
])
def test_overlaps_target_ids_are_a_complete_bijection(rows, unread):
    result = qm_atom_order({"MIMIC": ["PATHS", "1", "run", "OVERLAPS", "2", *rows]}, 2, 10)
    assert bool(result.unread) is unread
    assert result.value == ([] if unread else [4, 9])
