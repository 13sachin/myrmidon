import json
from pathlib import Path

import pytest

from myrmidon.engines.gromacs.ligand import parametrize_ligand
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
