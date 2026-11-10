from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.structure import pdb_atom_line

FIXTURES = Path(__file__).parents[2] / "fixtures"
LIGAND = FIXTURES / "ligand"
#: what acpype 2023.10.27 wrote for JZ4 with Open Babel's hydrogens (ligand/README.md)
ACPYPE_WROTE = {"JZ4.acpype/JZ4_GMX.itp": LIGAND / "jz4_gaff2_bcc.itp",
                "JZ4.acpype/JZ4_GMX.gro": LIGAND / "jz4_GMX.gro",
                "JZ4.acpype/JZ4_GMX.top": LIGAND / "jz4_GMX.top",
                "JZ4.acpype/posre_JZ4.itp": LIGAND / "posre_jz4.itp",
                "JZ4.acpype/sqm.out": LIGAND / "jz4_sqm.out"}
#: the dictionary's entries a selection looks up: JZ4 as the CCD states it
CCD = {"JZ4": ("2-propylphenol", "C9 H12 O")}


def _dictionary(monkeypatch, entries):
    import httpx

    class Answer:
        status_code = 200

        def __init__(self, code):
            name, formula = entries[code]
            self.data = {"chem_comp": {"id": code, "name": name, "formula": formula,
                                       "pdbx_formal_charge": 0},
                         "rcsb_chem_comp_descriptor": {"SMILES": "C"}}

        def raise_for_status(self):
            return None

        def json(self):
            return self.data

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer(url.rsplit("/", 1)[-1]))


def _jz4(ctx) -> str:
    """JZ4 of the 3HTB excerpt, as structure_select writes it: heavy atoms only."""
    pdb = ctx.workspace.stage("fetch") / "3htb.pdb"
    pdb.write_text((LIGAND / "3htb_excerpt.pdb").read_text())
    sel = REGISTRY.call("structure_select", ctx, {"structure": ctx.workspace.relpath(pdb),
                                                  "chains": ["A"], "ligand": "JZ4"})
    return sel.artifacts[1].path


@pytest.fixture
def parametrising(ws_ctx, engine):
    """A study holding JZ4, its quick engine calls answered with what Open Babel and acpype
    answered for it."""
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_obabel_h.pdb"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_acpype.out").read_text(), writes=ACPYPE_WROTE)
    return replace(ws_ctx, process=engine)


def _parametrise(ctx, structure, **params):
    return REGISTRY.call("ligand_parametrize", ctx, {
        "structure": structure, "net_charge": 0, "hydrogens": "add_by_valence",
        "atom_types": "gaff2", "charge_method": "bcc", **params})


def test_a_structure_said_to_carry_hydrogens_it_lacks_is_refused_before_anything_runs(
        parametrising, engine):
    refused = _parametrise(parametrising, _jz4(parametrising), hydrogens="present")
    assert ([f.id for f in refused.findings], engine.calls) == (["LIGAND_HYDROGENS_ABSENT"], [])


def test_an_element_gaff_has_no_type_for_is_refused_before_anything_runs(parametrising, engine):
    zinc = parametrising.workspace.stage("input") / "zinc.pdb"
    zinc.write_text(pdb_atom_line(1, "ZN", "ZNC", "A", 1, "", (15.0, 15.0, 15.0), "ZN")
                    .replace("ATOM  ", "HETATM") + "\nEND\n")
    refused = _parametrise(parametrising, parametrising.workspace.relpath(zinc))
    assert ([f.id for f in refused.findings], engine.calls) == (["LIGAND_OUTSIDE_GAFF"], [])


@pytest.mark.parametrize("hydrogens,flags", [({"hydrogens": "add_by_valence"}, ["-h"]),
                                             ({"hydrogens": "add_at_ph", "ph": 7.4},
                                              ["-p", "7.4"])])
def test_hydrogens_are_added_by_open_babel_by_valence_or_at_a_ph(parametrising, engine,
                                                                 hydrogens, flags):
    _parametrise(parametrising, _jz4(parametrising), **hydrogens)
    (babel,) = [argv for e, argv, _ in engine.calls if e == "obabel"]
    assert babel[-len(flags):] == flags


def test_acpype_is_asked_for_the_types_charges_and_net_charge_stated(parametrising, engine):
    _parametrise(parametrising, _jz4(parametrising))
    (acpype,) = [argv for e, argv, _ in engine.calls if e == "acpype"]
    assert acpype[1:] == ["-i", "JZ4_h.pdb", "-b", "JZ4", "-c", "bcc", "-a", "gaff2", "-n", "0",
                          "-o", "gmx"]


def test_a_parametrised_ligand_states_its_atoms_charges_and_restraints(parametrising):
    made = _parametrise(parametrising, _jz4(parametrising))
    assert (made.ok, made.molecule, made.net_charge, made.charge_method, made.n_atoms,
            made.hydrogens_added, made.restrained_atoms, made.restraints_define) == (
        True, "JZ4", 0.0, "AM1-BCC (sqm)", 22, 12, 10, "POSRES_JZ4")


def test_a_parametrised_ligand_hands_on_its_coordinates_molecule_topology_and_restraints(
        parametrising):
    made = _parametrise(parametrising, _jz4(parametrising))
    assert {a.role for a in made.artifacts} == {"structure", "itp", "topology",
                                                "position_restraints"}


def test_hydrogens_that_leave_an_odd_number_of_electrons_are_refused_before_acpype(
        parametrising, engine):
    refused = _parametrise(parametrising, _jz4(parametrising), net_charge=1)
    assert ([f.id for f in refused.findings], [e for e, _, _ in engine.calls]) == (
        ["LIGAND_ODD_ELECTRONS"], ["obabel"])


# (the dictionary's JZ4, the net charge stated): a phenolate is a hydrogen fewer than Open
# Babel's neutral valences; a molecule the deposit resolves in part has atoms fewer
DIFFERS = [(CCD["JZ4"], -1), (("2-butylphenol", "C10 H14 O"), 0)]


@pytest.mark.parametrize("entry,net_charge", DIFFERS)
def test_a_ligand_that_is_not_the_dictionarys_molecule_is_refused_before_acpype(
        parametrising, engine, monkeypatch, entry, net_charge):
    _dictionary(monkeypatch, {"JZ4": entry})
    refused = _parametrise(parametrising, _jz4(parametrising), net_charge=net_charge)
    assert ([f.id for f in refused.findings], [e for e, _, _ in engine.calls]) == (
        ["LIGAND_FORMULA_DIFFERS_FROM_CCD"], ["obabel"])


def test_a_ligand_that_is_the_dictionarys_molecule_is_parametrised(parametrising, monkeypatch):
    _dictionary(monkeypatch, CCD)
    assert _parametrise(parametrising, _jz4(parametrising)).ok
