import json
from pathlib import Path

import pytest

from myrmidon.engines.gromacs.ligand import dictionary_electrons, parametrize_ligand
from myrmidon.execution.tools_ligand import LigandParams
from myrmidon.knowledge.databases import formula_counts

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


def test_multiplicity_and_keywords_reach_the_charge_command(ligand, engine):
    ctx, source = ligand
    keywords = "qm_theory='AM1', maxcyc=500, scfconv=1.d-10"
    made = parametrize_ligand(ctx, _params(
        ctx, source, multiplicity=3, charge_keywords=keywords,
        walltime_min=1))
    assert made.ok
    argv = next(argv for engine_name, argv, _ in engine.calls if engine_name == 'acpype')
    assert argv[argv.index('-m') + 1] == '3'
    assert argv[argv.index('-k') + 1] == keywords


def test_booked_charges_retain_spin_and_keywords_without_running_in_session(ligand, engine):
    from myrmidon.engines.registry import StageJob

    ctx, source = ligand
    keywords = "qm_theory='AM1', maxcyc=500, scfconv=1.d-10"
    made = parametrize_ligand(ctx, _params(
        ctx, source, multiplicity=3, charge_keywords=keywords,
        walltime_min=ctx.config.session.max_minutes + 1))
    assert isinstance(made, StageJob)
    argv = made.spec.argv
    assert argv[argv.index('-m') + 1] == '3'
    assert argv[argv.index('-k') + 1] == keywords
    assert made.meta['multiplicity'] == 3
    assert made.meta['charge_keywords'] == keywords
    assert not any(name == 'acpype' for name, _, _ in engine.calls)


def test_an_incomplete_charge_calculation_names_the_moves_that_change_it(ligand, engine):
    ctx, source = ligand
    engine.answer('acpype', writes={**ACPYPE_WROTE, 'LIG.acpype/sqm.out': 'SCF failed\n'})
    made = parametrize_ligand(ctx, _params(ctx, source))
    finding = next(f for f in made.findings if f.id == 'LIGAND_SQM_INCOMPLETE')
    assert 'charge_keywords' in finding.suggestion
    assert 'multiplicity' in finding.suggestion


def test_a_failed_charge_program_without_products_names_its_controls(ligand, engine):
    ctx, source = ligand
    engine.answer('acpype', returncode=1, stderr='SCF failed to converge')
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert not made.ok
    assert 'charge_keywords' in made.error.hint
    assert 'multiplicity' in made.error.hint


def test_custom_keywords_do_not_certify_the_default_charge_method(ligand):
    ctx, source = ligand
    keywords = "qm_theory='PM3', maxcyc=500"
    made = parametrize_ligand(ctx, _params(ctx, source, charge_keywords=keywords))
    assert made.ok
    assert made.charge_method == 'BCC (sqm; custom method unverified)'
    finding = next(f for f in made.findings if f.id == 'LIGAND_CHARGE_METHOD_UNVERIFIED')
    assert finding.details == {'charge_method': 'bcc', 'charge_keywords': keywords}


def test_a_booked_custom_charge_method_is_not_called_am1(ligand):
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source, charge_keywords="qm_theory='PM3'",
                                          walltime_min=ctx.config.session.max_minutes + 1))
    assert 'BCC (sqm; custom method unverified)' in made.summary
    assert 'AM1-BCC' not in made.summary


def test_an_input_the_checks_cannot_read_says_which_did_not_run(ligand):
    from myrmidon.engines.gromacs.ligand import ligand_findings

    ctx, source = ligand
    other = source.with_suffix('.mol2')
    other.write_text('@<TRIPOS>MOLECULE\nLIG\n')
    findings = ligand_findings(ctx, _params(ctx, other, hydrogens='present'))
    finding = next(f for f in findings if f.id == 'LIGAND_CHECKS_NOT_RUN')
    assert finding.details['checks'] == ['hydrogens_present', 'elements_supported',
                                         'electron_parity']


def test_an_odd_electron_count_can_be_requested_as_a_doublet(ligand, engine):
    ctx, source = ligand
    parametrize_ligand(ctx, _params(ctx, source, net_charge=1, multiplicity=2))
    assert any(name == 'acpype' for name, _, _ in engine.calls)


@pytest.mark.parametrize('multiplicity', [2, 77])
def test_an_incompatible_spin_is_refused_before_charging(ligand, engine, multiplicity):
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source, multiplicity=multiplicity))
    assert not any(name == 'acpype' for name, _, _ in engine.calls)
    assert not made.ok
    assert made.findings[0].id == 'LIGAND_SPIN_ELECTRONS'
    assert made.findings[0].needs == ['net_charge', 'hydrogens', 'multiplicity']


def test_a_formula_that_differs_from_the_dictionary_is_a_finding_on_a_completed_call(ligand):
    """A molecule whose hydrogens differ from its dictionary entry's at the stated charge is
    parametrised, the difference stated as a finding."""
    ctx, source = ligand
    _dictionary(source, "C9 H11 O")
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert (made.ok, [f.id for f in made.findings if f.id != "LIGAND_GRAPH_NOT_CHECKED"]) == (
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
    assert (made.ok, [f.id for f in made.findings if f.id != "LIGAND_GRAPH_NOT_CHECKED"]) == (
        True, ["LIGAND_FORMULA_DIFFERS_FROM_CCD"])


# (a dictionary formula, its reference charge, the electrons they count): an entry may count
# an odd number, which states no closed-shell form; an element outside GAFF counts none
ENTRIES = [("C9 H12 O", 0, 74), ("C9 H11 O", 0, 73), ("C7 H9 N2", 1, 64), ("C2 H6 Zn", 0, None)]


@pytest.mark.parametrize("formula,reference,electrons", ENTRIES)
def test_a_dictionary_entry_counts_its_electrons_at_its_reference_charge(formula, reference,
                                                                         electrons):
    assert dictionary_electrons(formula_counts(formula), reference) == electrons


CCD = Path(__file__).parents[3] / "fixtures" / "ccd"


@pytest.fixture
def entry():
    """The dictionary's ibuprofen: its formula, reference charge, atoms and bonds."""
    from myrmidon.knowledge.databases import ccd_table

    return {"formula": "C13 H18 O2", "reference_charge": 0,
            **ccd_table((CCD / "IBP.cif").read_text())}


@pytest.fixture
def deposited_with_entry(ws_ctx, engine, entry):
    """A deposited copy of the molecule in the study, its dictionary entry beside it as a
    selection writes it, and Open Babel answering with what it made of it."""
    engine.answer("obabel", writes={"-O": CCD / "ibp_obabel_h.pdb"})
    source = ws_ctx.workspace.stage("select") / "IBP_A2001.pdb"
    source.write_text((CCD / "ibp_2bxg_A2001.pdb").read_text())
    source.with_name(source.name + ".myrmidon.json").write_text(json.dumps({"ccd": entry}))
    return ws_ctx, source


def _placed(entry):
    from myrmidon.engines.gromacs.ligand import with_dictionary_hydrogens
    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    text = with_dictionary_hydrogens((CCD / "ibp_2bxg_A2001.pdb").read_text(), entry)
    return parse_pdb_atoms(text).value[0]


def test_the_dictionary_form_carries_the_dictionarys_hydrogens(entry):
    assert sum(a.element == "H" for a in _placed(entry)) == 18


def test_the_dictionary_forms_heavy_atoms_keep_their_deposited_coordinates(entry):
    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    deposited = parse_pdb_atoms((CCD / "ibp_2bxg_A2001.pdb").read_text()).value[0]
    assert [a.xyz for a in _placed(entry) if a.element != "H"] == [a.xyz for a in deposited]


def test_each_dictionary_hydrogen_sits_a_bond_length_from_its_parent(entry):
    """A hydrogen placed on its parent's neighbourhood is 0.9 to 1.2 Å from that parent."""
    import numpy as np

    atoms = {a.name.strip(): np.array(a.xyz) for a in _placed(entry)}
    lengths = [float(np.linalg.norm(atoms[h] - atoms[p])) for h, p in (
        (y, x) if y.startswith("H") else (x, y) for x, y, _ in entry["bonds"]
        if (x.startswith("H") or y.startswith("H")))]
    assert all(0.9 < d < 1.2 for d in lengths), lengths


def test_a_bonded_sdf_states_the_dictionarys_bond_orders(entry):
    from myrmidon.engines.structure.protonation import bonded_sdf

    lines = bonded_sdf((CCD / "ibp_2bxg_A2001.pdb").read_text(), entry).splitlines()
    n_atoms, n_bonds = int(lines[3][:3]), int(lines[3][3:6])
    stated = sorted(int(ln[6:9]) for ln in lines[4 + n_atoms:4 + n_atoms + n_bonds])
    heavy = {a[0] for a in entry["atoms"] if a[1] != "H"}
    assert stated == sorted(o for x, y, o in entry["bonds"] if x in heavy and y in heavy)


def test_valence_hydrogens_are_asked_of_open_babel_with_the_dictionarys_bond_orders(
        deposited_with_entry, engine):
    ctx, source = deposited_with_entry
    engine.answer("acpype", returncode=1)
    parametrize_ligand(ctx, _params(ctx, source, name="IBP"))
    (babel,) = [argv for e, argv, _ in engine.calls if e == "obabel"]
    assert babel[1].endswith(".sdf")


def test_an_atom_the_dictionary_does_not_name_is_refused_in_dictionary_mode(
        deposited_with_entry):
    from myrmidon.engines.gromacs.ligand import dictionary_findings

    ctx, source = deposited_with_entry
    source.write_text(source.read_text().replace(" C13 ", " CX9 "))
    found = dictionary_findings(source, _params(ctx, source, hydrogens="from_dictionary"))
    assert [f.id for f in found] == ["LIGAND_ATOMS_DIFFER_FROM_CCD"]


def test_a_charge_other_than_the_reference_is_refused_in_dictionary_mode(deposited_with_entry):
    from myrmidon.engines.gromacs.ligand import dictionary_findings

    ctx, source = deposited_with_entry
    found = dictionary_findings(source, _params(ctx, source, hydrogens="from_dictionary",
                                                net_charge=-1))
    assert [f.id for f in found] == ["LIGAND_CHARGE_NOT_THE_DICTIONARYS"]


def test_a_bonded_sdf_states_the_formal_charges_of_the_dictionarys_atoms():
    """A nitro group's N+ and O- reach Open Babel, so it adds no hydrogen to either."""
    from myrmidon.engines.structure.prepare import pdb_atom_line
    from myrmidon.engines.structure.protonation import bonded_sdf

    atoms = [("C1", "C", 0), ("N1", "N", 1), ("O1", "O", 0), ("O2", "O", -1)]
    deposited = "\n".join(pdb_atom_line(i, n, "NMX", "A", 1, "", (float(i), 0.0, 0.0), e,
                                        record="HETATM")
                          for i, (n, e, _) in enumerate(atoms, start=1)) + "\nEND\n"
    entry = {"atoms": [[n, e, q, 0.0, 0.0, 0.0] for n, e, q in atoms],
             "bonds": [["C1", "N1", 1], ["N1", "O1", 2], ["N1", "O2", 1]]}
    charges = [ln for ln in bonded_sdf(deposited, entry).splitlines() if ln.startswith("M  CHG")]
    assert charges == ["M  CHG  2   2   1   4  -1"]


def _collected(ws_ctx, **meta):
    """A charge job the scheduler says completed, with no exit code, collected from what
    acpype wrote for JZ4; ``meta`` adds to what its submission recorded."""
    import shutil
    from types import SimpleNamespace as NS

    from myrmidon.core.observation import JobState
    from myrmidon.engines.gromacs.ligand import collect_charges

    run = ws_ctx.workspace.stage("ligand") / "JZ4"
    for written, recorded in {"JZ4.acpype/JZ4_GMX.itp": "jz4_gaff2_bcc.itp",
                              "JZ4.acpype/JZ4_GMX.gro": "jz4_GMX.gro",
                              "JZ4.acpype/JZ4_GMX.top": "jz4_GMX.top",
                              "JZ4.acpype/posre_JZ4.itp": "posre_jz4.itp",
                              "JZ4.acpype/sqm.out": "jz4_sqm.out"}.items():
        (run / written).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(LIGAND / recorded, run / written)
    record = NS(meta={"molecule": "JZ4", "run": ws_ctx.workspace.relpath(run),
                      "net_charge": 0, "charge_method": "bcc", "atom_types": "gaff2",
                      "restraint_fc": 1000.0, "hydrogens": "add_by_valence", "ph": None,
                      "hydrogens_added": 12, "differs": [], **meta},
                handle="h", spec=NS(argv=["acpype"], cwd=run))
    return collect_charges(ws_ctx, record, JobState.COMPLETED, None)


def test_a_completed_charge_job_that_reports_no_exit_code_is_read_by_its_state(ws_ctx):
    """A job the scheduler says completed, with no exit code, is read for what it wrote."""
    assert _collected(ws_ctx).ok


def _entry(charges: dict, bonds: list, reference: int) -> dict:
    """An entry of the atoms its bonds name, each atom's element the first letter of its
    name, the charges given, every hydrogen bonded."""
    names = sorted({n for b in bonds for n in b[:2]})
    return {"atoms": [[n, n[0], charges.get(n, 0), 0.0, 0.0, 0.0] for n in names],
            "bonds": bonds, "reference_charge": reference}


# (the entry's formal charges by atom, its bonds, its reference charge, whether its bond orders
# hold whatever the protonation): none charged; a nitro group's paired N+ and O-; an N+
# carrying a hydrogen; an N+ with none (quaternary, permanent); a nitro group beside a
# protonated N+; a carboxylate's O-; a sulfonate's O- beside an uncharged S; an amidinium
# charged on its substituted N, its proton on the other N, in Kekule and in aromatic bonds;
# an N-alkylated iminium whose double-bonded carbon's neighbour carries a hydrogen but is no
# heteroatom (permanent)
ENTRY_CHARGES = [
    ({}, [["C1", "N1", 1], ["C1", "H1", 1]], 0, True),
    ({"N1": 1, "O2": -1}, [["C1", "N1", 1], ["N1", "O1", 2], ["N1", "O2", 1], ["C1", "H1", 1]],
     0, True),
    ({"N1": 1}, [["C1", "N1", 1], ["N1", "H1", 1]], 1, False),
    ({"N1": 1}, [["C1", "N1", 1], ["C2", "N1", 1], ["C3", "N1", 1], ["C4", "N1", 1],
                 ["C1", "H1", 1]], 1, True),
    ({"N1": 1, "O2": -1, "N2": 1},
     [["C1", "N1", 1], ["N1", "O1", 2], ["N1", "O2", 1], ["C1", "N2", 1], ["N2", "H1", 1]],
     1, False),
    ({"O2": -1}, [["C1", "O1", 2], ["C1", "O2", 1], ["C1", "H1", 1]], -1, False),
    ({"O3": -1}, [["S1", "O1", 2], ["S1", "O2", 2], ["S1", "O3", 1], ["S1", "C1", 1],
                  ["C1", "H1", 1]], -1, False),
    ({"N1": 1}, [["C1", "N1", 2], ["C2", "N1", 1], ["C3", "N1", 1], ["C1", "N2", 1],
                 ["N2", "H1", 1]], 1, False),
    ({"N1": 1}, [["C1", "N1", 4], ["C2", "N1", 4], ["C3", "N1", 1], ["C1", "N2", 4],
                 ["N2", "H1", 1]], 1, False),
    ({"N1": 1}, [["C1", "N1", 2], ["C2", "N1", 1], ["C3", "N1", 1], ["C1", "C4", 1],
                 ["C4", "H1", 1]], 1, True),
]


@pytest.mark.parametrize("charges,bonds,reference,holds", ENTRY_CHARGES)
def test_dictionary_bond_orders_are_taken_only_when_no_charge_sets_the_protonation(
        charges, bonds, reference, holds):
    from myrmidon.engines.structure.protonation import bonds_without_protonation

    assert bonds_without_protonation(_entry(charges, bonds, reference)) is holds


def test_dictionary_bond_orders_are_not_taken_when_its_charges_are_not_its_own():
    """Atom charges that do not add up to the entry's reference charge state another form."""
    from myrmidon.engines.structure.protonation import bonds_without_protonation

    assert not bonds_without_protonation(_entry({}, [["C1", "N1", 1], ["C1", "H1", 1]], 1))


def test_dictionary_bond_orders_are_not_taken_from_a_charged_entry_listing_no_hydrogens():
    """Without its hydrogens an entry cannot say which of its cations is protonated."""
    from myrmidon.engines.structure.protonation import bonds_without_protonation

    assert not bonds_without_protonation(_entry({"N1": 1}, [["C1", "N1", 1]], 1))


def test_dictionary_bond_orders_are_taken_from_an_uncharged_entry_listing_no_hydrogens():
    """With no charged atom there is no cation whose protonation the hydrogens would say."""
    from myrmidon.engines.structure.protonation import bonds_without_protonation

    assert bonds_without_protonation(_entry({}, [["C1", "O1", 2], ["C1", "C2", 1]], 0))


def test_no_hydrogen_count_is_derived_from_a_charge_that_is_not_a_proton():
    """A quaternary ammonium's +1 is its bonding: no form of it at charge 0 is the reference
    form less a proton."""
    from myrmidon.engines.gromacs.ligand import shifted_hydrogens

    entry = _entry({"N1": 1}, [["C1", "N1", 1], ["C2", "N1", 1], ["C3", "N1", 1],
                               ["C4", "N1", 1], ["C1", "H1", 1]], 1)
    assert shifted_hydrogens({**entry, "formula": "C4 H12 N"}, 0) is None


#: a basis as a model gives it: why the form, and a source outside the study
BASIS = {"says": "neutral: the reported pKa puts the protonated form below 1 % at pH 7",
         "references": [{"kind": "source", "ref": "a paper, 2001", "claim": "a pKa of 2"}]}


def test_a_result_states_the_prepared_form_and_its_basis(ligand):
    from myrmidon.core.evidence import Basis

    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source, basis=Basis(**BASIS)))
    assert made.result.shown() == {
        "prepared_form": {"molecule": "LIG", "hydrogens": 12, "net_charge": 0,
                          "mode": "add_by_valence"}, "basis": BASIS}


def test_collected_charges_state_the_basis_they_were_submitted_with(ws_ctx):
    """The basis recorded with a booked charge calculation is the collected result's."""
    assert _collected(ws_ctx, basis=BASIS).result.basis.model_dump() == BASIS


@pytest.mark.parametrize("row", ["1 c 1 LIG C 1 0 invalid", "bad c 1 LIG C 1 0 12"])
def test_heavy_atom_reader_reports_unread_mass_or_number(row):
    from myrmidon.engines.gromacs.ligand import heavy_atoms

    result = heavy_atoms("[ atoms ]\n" + row + "\n")
    assert (result.value, [(u.section, u.count, u.first_row) for u in result.unread]) == (
        [], [("atoms", 1, row)])


def test_heavy_atom_reader_uses_type_when_mass_is_absent():
    from myrmidon.engines.gromacs.ligand import heavy_atoms

    result = heavy_atoms("[ atoms ]\n1 c 1 LIG C 1 0\n2 h 1 LIG H 2 0\n")
    assert (result.value, result.unread) == ([1], [])


def test_restraint_atom_reader_retains_invalid_atom_numbers():
    from myrmidon.engines.gromacs.ligand import restrained_atoms

    result = restrained_atoms("[ position_restraints ]\ninvalid 1 1000 1000 1000\n")
    assert (result.value, result.unread[0].first_row) == (
        [], "invalid 1 1000 1000 1000")


def test_valence_form_reports_unavailable_engine(ws_ctx, tmp_path):
    from dataclasses import replace

    from myrmidon.engines.structure.protonation import valence_form

    result = valence_form(replace(ws_ctx, engines={}), tmp_path / "ligand.pdb", {})
    assert (result.value, result.unread[0].reason) == (None, "acpype environment unavailable")


def test_valence_form_retains_conversion_failure(ligand, monkeypatch):
    from myrmidon.engines.structure import protonation as reader

    ctx, path = ligand

    def cannot_read(*args):
        raise OSError("conversion unavailable")

    monkeypatch.setattr(reader, "open_babel_hydrogens", cannot_read)
    result = reader.valence_form(ctx, path, {})
    assert (result.value, result.unread[0].section) == (None, "valence_form")


@pytest.mark.parametrize("text", ["invalid json", "[]", '{"ccd":[]}'])
def test_dictionary_reader_retains_unread_selection_metadata(tmp_path, text):
    from myrmidon.engines.gromacs.ligand import dictionary_entry

    source = tmp_path / "ligand.pdb"
    source.with_name(source.name + ".myrmidon.json").write_text(text)
    result = dictionary_entry(source)
    assert (result.value, result.unread[0].section) == ({}, "ccd")


def test_ligand_precheck_surfaces_unread_optional_dictionary(ligand):
    from myrmidon.engines.gromacs.ligand import ligand_findings

    ctx, source = ligand
    source.with_name(source.name + ".myrmidon.json").write_text("invalid json")
    params = LigandParams(structure=ctx.workspace.relpath(source), net_charge=0,
                          hydrogens="present", charge_method="gas", atom_types="gaff2")
    findings = ligand_findings(ctx, params)
    assert [(f.id, f.details["section"]) for f in findings
            if f.id == "READER_DATA_UNREAD"] == [("READER_DATA_UNREAD", "ccd")]


def test_formula_comparison_retains_unread_dictionary(ligand):
    from myrmidon.engines.gromacs.ligand import formula_finding

    ctx, source = ligand
    source.with_name(source.name + ".myrmidon.json").write_text("invalid json")
    finding = formula_finding(ctx, source, source, 0)
    assert (finding.id, finding.details["section"]) == ("READER_DATA_UNREAD", "ccd")


def test_ligand_precheck_refuses_unread_atom_records(ws_ctx):
    from myrmidon.engines.gromacs.ligand import ligand_findings

    source = ws_ctx.workspace.stage("input") / "ligand.pdb"
    bad = "HETATM  bad  C1  LIG A   1       1.000   2.000   3.000"
    source.write_text(bad)
    params = LigandParams(structure="01_input/ligand.pdb", net_charge=0, hydrogens="present",
                          atom_types="gaff2", charge_method="bcc")
    findings = ligand_findings(ws_ctx, params)
    assert findings[0].id == "LIGAND_STRUCTURE_UNREAD"
    assert findings[1].details["first_row"] == bad
    assert findings[1].details["file"] == str(source)


def test_ligand_count_refuses_partial_molecule_with_source(tmp_path):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.structure.protonation import hydrogen_count

    source = tmp_path / "partial.pdb"
    source.write_text("HETATM  bad  C1  LIG A   1       1.000   2.000   3.000")
    with pytest.raises(Refused) as stopped:
        hydrogen_count(source)
    assert stopped.value.findings[0].details["file"] == str(source)


def test_a_ph_form_whose_electron_count_differs_from_the_valence_form_is_unread(ligand,
                                                                                 engine):
    """The pH form's charge is the filled form's plus the protons added; a pH form whose
    heavy atoms changed (an oxygen written as a nitrogen) counts other electrons at it."""
    from myrmidon.engines.structure.protonation import valence_form

    ctx, path = ligand
    filled = (LIGAND / "jz4_obabel_h.pdb").read_text()
    other = "\n".join(ln[:76] + " N" + ln[78:] if " OAB " in ln else ln
                      for ln in filled.splitlines()) + "\n"
    engine.answer("obabel", writes={"-O": filled})
    engine.then("obabel", writes={"-O": other})
    result = valence_form(ctx, path, {}, ph=7.4)
    assert (result.value["at_ph"], result.unread[0].section) == (None, "ph_form")


#: the recorded filled form, and a pH form of it: the oxygen written with a formal charge of
#: +1 (columns 79-80, as Open Babel writes one), with and without a hydrogen added
FILLED = (LIGAND / "jz4_obabel_h.pdb").read_text()
CHARGED = "\n".join(ln[:78] + "1+" if " OAB " in ln else ln for ln in FILLED.splitlines())
ONE_MORE = CHARGED.replace("CONECT", "HETATM   23  H   JZ4 A 167      25.000 -23.000  -4.000"
                           "  1.00  0.00           H  \nCONECT", 1)


def test_a_ph_form_takes_the_filled_charge_plus_the_protons_added(ligand, engine):
    from myrmidon.engines.structure.protonation import valence_form

    ctx, path = ligand
    engine.answer("obabel", writes={"-O": FILLED})
    engine.then("obabel", writes={"-O": ONE_MORE})
    at_ph = valence_form(ctx, path, {}, ph=7.4).value["at_ph"]
    assert (at_ph["hydrogens"], at_ph["charge"]) == (13, 1)


def test_a_ph_form_whose_written_charges_are_not_the_protons_added_is_unread(ligand, engine):
    """A formal charge written with no proton added: more than protons moved."""
    from myrmidon.engines.structure.protonation import valence_form

    ctx, path = ligand
    engine.answer("obabel", writes={"-O": FILLED})
    engine.then("obabel", writes={"-O": CHARGED})
    result = valence_form(ctx, path, {}, ph=7.4)
    assert (result.value["at_ph"], result.unread[0].section) == (None, "ph_form")


NEUTRAL = {"formula": "C9 H12 O", "hydrogens": 12, "reference_charge": 0}
#: the recorded ligand's ten heavy atoms, by a name each
HEAVY = {**{f"C{i}": "C" for i in range(1, 10)}, "O1": "O"}
#: a pH form one proton more than the filled valences, at charge +1
PROTONATED = {"ph": 7.4, "hydrogens": 13, "charge": 1}


def _states_stated(ctx, source: Path, at_ph: dict = PROTONATED) -> None:
    """The statement a selection records about the ligand file: its states among the
    dictionary's reference form and every valence filled (twelve hydrogens at charge 0)
    and the pH form given."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import ModelingChoice
    from myrmidon.knowledge.databases import candidate_states

    ws = ctx.workspace
    found = candidate_states(HEAVY, NEUTRAL, {"hydrogens": 12, "charge": 0}, at_ph)
    ws.ledger.append(ProvenanceEvent(
        tool="structure_select",
        outputs=[ArtifactRef.from_path(source, "structure", root=ws.root)],
        choices_stated=[ModelingChoice(
            id="ligand_state:LIG", kind="ligand_state", subject="LIG",
            about=ws.relpath(source), candidates=found["candidates"])]))


def test_odd_electrons_names_the_states_computed_for_the_file(ligand, engine):
    """The pH model's state, one hydrogen more, parametrised at the filled form's charge."""
    ctx, source = ligand
    _states_stated(ctx, source)
    filled = (LIGAND / "jz4_obabel_h.pdb").read_text()
    extra = ("HETATM   23  H   JZ4 A 167      25.000 -23.000  -4.000  1.00  0.00"
             "           H  \n")
    engine.answer("obabel", writes={"-O": filled.replace("CONECT", extra + "CONECT", 1)})
    made = parametrize_ligand(ctx, _params(ctx, source, hydrogens="add_at_ph", ph=7.4))
    (odd,) = [f for f in made.findings if f.id == "LIGAND_ODD_ELECTRONS"]
    assert odd.details["states"] == ["C9H12O charge 0", "C9H13O charge +1"]


def test_the_state_taken_is_named_beside_the_states_not_taken(ligand):
    from myrmidon.engines.gromacs.ligand import form_taken_finding

    ctx, source = ligand
    _states_stated(ctx, source)
    params = _params(ctx, source).model_copy(update={"state": "C9H12O charge 0"})
    found = form_taken_finding(ctx, source, params)
    assert (found.details["taken"], found.details["not_taken"]) == (
        "C9H12O charge 0", ["C9H13O charge +1"])


def test_a_state_that_is_none_of_those_computed_is_named_as_such(ligand):
    from myrmidon.engines.gromacs.ligand import form_taken_finding

    ctx, source = ligand
    _states_stated(ctx, source)
    found = form_taken_finding(ctx, source, _params(ctx, source, net_charge=1))
    assert (found.details["taken"], found.details["not_taken"]) == (
        None, ["C9H12O charge 0", "C9H13O charge +1"])


def test_open_babels_forms_state_the_hydrogens_on_each_heavy_atom(deposited_with_entry,
                                                                  engine, entry):
    """The recorded pH form of the deposited molecule: one oxygen without its hydrogen."""
    from myrmidon.engines.structure.protonation import valence_form

    ctx, source = deposited_with_entry
    engine.then("obabel", writes={"-O": CCD / "ibp_obabel_p7.4.pdb"})
    forms = valence_form(ctx, source, entry, ph=7.4).value
    filled, at_ph = forms["by_valence"]["attached"], forms["at_ph"]["attached"]
    assert {a: (filled[a], n) for a, n in at_ph.items() if n != filled[a]} == {"O1": (1, 0)}


def test_a_filled_form_with_an_odd_electron_count_states_no_charge(ligand, engine):
    """A hydrogen more than the valences hold, no formal charge written for it."""
    from myrmidon.engines.structure.protonation import valence_form

    ctx, path = ligand
    extra = FILLED.replace("CONECT", "HETATM   23  H   JZ4 A 167      25.000 -23.000  -4.000"
                           "  1.00  0.00           H  \nCONECT", 1)
    engine.answer("obabel", writes={"-O": extra})
    filled = valence_form(ctx, path, {}).value["by_valence"]
    assert (filled["hydrogens"], filled["charge"]) == (13, None)


CCD = Path(__file__).parents[3] / "fixtures" / "ccd"
# (a recorded or built PDB text, the formal charges it states): Open Babel's pH model at
# 7.4 writing a carboxylate (ccd/README.md); its filled form, none written; a charge
# column that is not a charge
WRITTEN = [
    ((CCD / "ibp_obabel_p7.4.pdb").read_text(), -1),
    ((CCD / "ibp_obabel_h.pdb").read_text(), 0),
    ("HETATM    1  O1  LIG A   1       0.000   0.000   0.000  1.00  0.00           O+1\n",
     None),
]


@pytest.mark.parametrize("text,charge", WRITTEN)
def test_the_formal_charges_open_babel_writes_are_read(text, charge):
    from myrmidon.engines.structure.protonation import written_charge

    assert written_charge(text) == charge


def test_a_ph_form_whose_heavy_atoms_differ_from_the_valence_form_is_unread(ligand, engine):
    """The oxygen written as a carbon: the electron count keeps its parity, the heavy atoms
    are not the filled form's."""
    from myrmidon.engines.structure.protonation import valence_form

    ctx, path = ligand
    other = "\n".join(ln[:76] + " C" + ln[78:] if " OAB " in ln else ln
                      for ln in FILLED.splitlines()) + "\n"
    engine.answer("obabel", writes={"-O": FILLED})
    engine.then("obabel", writes={"-O": other})
    result = valence_form(ctx, path, {}, ph=7.4)
    assert (result.value["at_ph"], result.unread[0].section) == (None, "ph_form")


def test_hydrogens_a_file_bonds_to_no_heavy_atom_are_placed_nowhere():
    """The recorded filled form with its bond records left out."""
    from myrmidon.engines.structure.protonation import attached_hydrogens

    unbonded = "\n".join(ln for ln in FILLED.splitlines() if not ln.startswith("CONECT"))
    assert attached_hydrogens(unbonded) is None


@pytest.fixture
def jq1_oracle():
    """The dictionary's JQ1 as a topology is held to it, with the hydrogens on each heavy
    atom of the neutral molecule: the dictionary's, less the one its cation draws on NAP."""
    from myrmidon.engines.gromacs.ligand import dictionary_graph

    entry = json.loads((LIGAND / "jq1_ccd.json").read_text())["ccd"]
    element = {a[0]: a[1] for a in entry["atoms"]}
    hydrogens = {n.upper(): 0 for n, el in element.items() if el != "H"}
    for x, y, _ in entry["bonds"]:
        for a, b in ((x, y), (y, x)):
            if element[a] != "H" and element[b] == "H":
                hydrogens[a.upper()] += 1
    return {**dictionary_graph(entry), "hydrogens": {**hydrogens, "NAP": 0}}


def test_fragmented_ligand_topology_is_refused_with_detached_atoms(jq1_oracle):
    from myrmidon.engines.gromacs.ligand import topology_identity

    found = topology_identity((LIGAND / "jq1_fragmented_GMX.itp").read_text(), jq1_oracle)
    fragmented = next(f for f in found if f.id == "LIGAND_TOPOLOGY_FRAGMENTED")
    assert (fragmented.severity, fragmented.details) == ("block", {
        "pieces": [49, 4, 4], "detached": [["CAE", "HAE", "HAEA", "HAEB"],
                                           ["CAF", "HAF", "HAFA", "HAFB"]]})


@pytest.mark.parametrize("patch, refused", [
    ({}, []),
    ({"atoms": {"CLAH": "BR"}}, ["LIGAND_ELEMENT_ALTERED"]),
    ({"bonds": [["CAE", "CAF"]]}, ["LIGAND_BONDS_ALTERED"]),
    ({"hydrogens": {"CAA": 2}}, ["LIGAND_HYDROGENS_ALTERED"]),
])
def test_an_altered_element_heavy_bond_or_hydrogen_is_refused(jq1_oracle, patch, refused):
    from myrmidon.engines.gromacs.ligand import topology_identity

    oracle = {"atoms": {**jq1_oracle["atoms"], **patch.get("atoms", {})},
              "bonds": [*jq1_oracle["bonds"], *patch.get("bonds", [])],
              "hydrogens": {**jq1_oracle["hydrogens"], **patch.get("hydrogens", {})}}
    found = topology_identity((LIGAND / "jq1_intact_GMX.itp").read_text(), oracle)
    assert [f.id for f in found if f.severity == "block"] == refused


def test_a_check_without_an_oracle_is_reported_and_does_not_refuse(ws_ctx):
    made = _collected(ws_ctx)
    assert (made.ok, [f.details["checks"] for f in made.findings
                      if f.id == "LIGAND_GRAPH_NOT_CHECKED"]) == (
                          True, [["elements", "heavy_bonds", "hydrogens"]])
