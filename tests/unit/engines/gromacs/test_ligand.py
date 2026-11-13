import json
from pathlib import Path

import pytest

from myrmidon.engines.gromacs.ligand import dictionary_electrons, parametrize_ligand
from myrmidon.knowledge.structures import formula_counts
from myrmidon.tools.ligand import LigandParams

LIGAND = Path(__file__).parents[3] / "fixtures" / "ligand"
#: what acpype 2023.10.27 wrote for the recorded ligand with Open Babel's hydrogens
#: (ligand/README.md)
ACPYPE_WROTE = {"LIG.acpype/LIG_GMX.itp": LIGAND / "jz4_gaff2_bcc.itp",
                "LIG.acpype/LIG_GMX.gro": LIGAND / "jz4_GMX.gro",
                "LIG.acpype/LIG_GMX.top": LIGAND / "jz4_GMX.top",
                "LIG.acpype/posre_LIG.itp": LIGAND / "posre_jz4.itp",
                "LIG.acpype/sqm.out": LIGAND / "jz4_sqm.out"}


@pytest.fixture
def ligand(ws_ctx, engine):
    """A selected ligand with its dictionary entry beside it, as structure_select writes it,
    and the quick engine calls answered with what Open Babel and acpype answered for it:
    nine carbons, an oxygen and, with Open Babel's hydrogens, twelve hydrogens."""
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_obabel_h.pdb"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_acpype.out").read_text(), writes=ACPYPE_WROTE)
    source = ws_ctx.workspace.stage("select") / "ligand.pdb"
    source.write_text((LIGAND / "jz4_obabel_h.pdb").read_text())
    return ws_ctx, source


def _dictionary(source: Path, formula: str) -> None:
    source.with_name(source.name + ".myrmidon.json").write_text(
        json.dumps({"ccd": {"formula": formula, "reference_charge": 0}}))


def _params(ctx, source, **over) -> LigandParams:
    return LigandParams(**{"structure": ctx.workspace.relpath(source), "net_charge": 0,
                           "hydrogens": "add_by_valence", "atom_types": "gaff2",
                           "charge_method": "bcc", "name": "LIG", **over})


def test_a_formula_that_differs_from_the_dictionary_is_a_finding_on_a_completed_call(ligand):
    """A molecule whose hydrogens differ from its dictionary entry's at the stated charge is
    parametrised, the difference stated as a finding."""
    ctx, source = ligand
    _dictionary(source, "C9 H11 O")
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert (made.ok, [f.id for f in made.findings]) == (
        True, ["LIGAND_FORMULA_DIFFERS_FROM_CCD"])


def test_an_odd_electron_count_is_refused_for_a_closed_shell_method(ligand):
    """Hydrogens and a net charge that leave an odd number of electrons are refused for
    AM1-BCC, whose AM1 calculation is closed-shell, whatever the dictionary says."""
    ctx, source = ligand
    _dictionary(source, "C9 H12 O")
    refused = parametrize_ligand(ctx, _params(ctx, source, net_charge=1))
    assert (refused.ok, refused.findings[0].id) == (False, "LIGAND_ODD_ELECTRONS")


def test_an_odd_electron_count_is_refused_before_acpype_runs(ligand, engine):
    ctx, source = ligand
    parametrize_ligand(ctx, _params(ctx, source, net_charge=1))
    assert [e for e, _, _ in engine.calls] == ["obabel"]


def test_a_structure_missing_atoms_of_the_dictionarys_molecule_is_a_finding(ligand):
    """A deposit that resolves fewer heavy atoms than the dictionary's molecule holds is
    parametrised, the difference stated."""
    ctx, source = ligand
    _dictionary(source, "C10 H14 O")
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert (made.ok, [f.id for f in made.findings]) == (
        True, ["LIGAND_FORMULA_DIFFERS_FROM_CCD"])


# (a dictionary formula, its reference charge, the electrons they count): an entry may count
# an odd number, which states no closed-shell form; an element outside GAFF counts none
ENTRIES = [("C9 H12 O", 0, 74), ("C9 H11 O", 0, 73), ("C7 H9 N2", 1, 64), ("C2 H6 Zn", 0, None)]


@pytest.mark.parametrize("formula,reference,electrons", ENTRIES)
def test_a_dictionary_entry_counts_its_electrons_at_its_reference_charge(formula, reference,
                                                                         electrons):
    assert dictionary_electrons(formula_counts(formula), reference) == electrons
