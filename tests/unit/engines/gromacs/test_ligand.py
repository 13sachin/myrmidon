import json
from pathlib import Path

import pytest

from myrmidon.engines.gromacs.ligand import dictionary_electrons, parametrize_ligand
from myrmidon.execution.tools_ligand import LigandParams
from myrmidon.knowledge.databases import ccd_table, formula_counts

LIGAND = Path(__file__).parents[3] / "fixtures" / "ligand"
CCD = Path(__file__).parents[3] / "fixtures" / "ccd"
#: the dictionary's JZ4, as a selection writes it beside a deposited copy
JZ4 = {"formula": "C9 H12 O", "reference_charge": 0,
       **ccd_table((CCD / "JZ4.cif").read_text())}
#: what Open Babel and acpype 2023.10.27 wrote for the dictionary's JZ4 laid on the deposit
#: and handed over as a bonded mol2 (ligand/README.md)
ACPYPE_WROTE = {"LIG.acpype/LIG_GMX.itp": LIGAND / "jz4_dictionary_GMX.itp",
                "LIG.acpype/LIG_GMX.gro": LIGAND / "jz4_dictionary_GMX.gro",
                "LIG.acpype/LIG_GMX.top": LIGAND / "jz4_dictionary_GMX.top",
                "LIG.acpype/posre_LIG.itp": LIGAND / "posre_jz4_dictionary.itp",
                "LIG.acpype/sqm.out": LIGAND / "jz4_dictionary_sqm.out"}


@pytest.fixture
def ligand(ws_ctx, engine):
    """A selected ligand (JZ4's nine carbons and an oxygen) with its dictionary entry beside
    it, as structure_select writes it, and the quick engine calls answered with what Open
    Babel and acpype answered for its dictionary form: twelve hydrogens at charge 0."""
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_dictionary_obabel.mol2"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_dictionary_acpype.out").read_text(),
                  writes=ACPYPE_WROTE)
    source = ws_ctx.workspace.stage("select") / "ligand.pdb"
    source.write_text((LIGAND / "jz4_deposit.pdb").read_text())
    _dictionary(source, JZ4["formula"])
    return ws_ctx, source


def _dictionary(source: Path, formula: str) -> None:
    source.with_name(source.name + ".myrmidon.json").write_text(
        json.dumps({"ccd": {**JZ4, "formula": formula}}))


def _params(ctx, source, **over) -> LigandParams:
    return LigandParams(**{"structure": ctx.workspace.relpath(source), "net_charge": 0,
                           "hydrogens": "from_dictionary", "atom_types": "gaff2",
                           "charge_method": "bcc", "name": "LIG", **over})


def test_parametrize_ligand_builds_bonded_mol2_and_checks_gate_oracle(ligand, engine):
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source))
    (argv,) = [argv for e, argv, _ in engine.calls if e == "acpype"]
    assert (made.ok, argv[argv.index("-i") + 1], made.n_atoms,
            [f.id for f in made.findings if f.id == "LIGAND_GRAPH_NOT_CHECKED"]) == (
                True, "LIG_h.mol2", 22, [])


@pytest.mark.parametrize("over, refused", [
    ({"hydrogens": "add_by_valence"}, "LIGAND_STATE_UNDERSPECIFIED"),
    ({"hydrogens": "present"}, "LIGAND_STATE_UNDERSPECIFIED"),
    ({"hydrogens": "from_smiles", "smiles": "CCCc1ccccc1[O-]"}, "LIGAND_CHARGE_NOT_THE_STATES"),
    ({"hydrogens": "from_smiles", "smiles": "CCCCc1ccccc1O"}, "LIGAND_ATOMS_NOT_THE_STATES"),
    ({"hydrogens": "add_at_ph", "ph": 10.0}, "LIGAND_PH_STATES_SEVERAL"),
])
def test_parametrize_ligand_refuses_underspecified_pdb_wrong_charge_or_ambiguous_ph(
        ligand, engine, over, refused):
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source, **over))
    assert (made.ok, made.findings[0].id, [e for e, _, _ in engine.calls]) == (
        False, refused, [])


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
    assert finding.details['checks'] == ['elements_supported']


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


#: a basis as a model gives it: why the form, and a source outside the study
BASIS = {"says": "neutral: the reported pKa puts the protonated form below 1 % at pH 7",
         "references": [{"kind": "source", "ref": "a paper, 2001", "claim": "a pKa of 2"}]}


def test_a_result_states_the_prepared_form_and_its_basis(ligand):
    from myrmidon.core.evidence import Basis

    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source, basis=Basis(**BASIS)))
    assert made.result.shown() == {
        "prepared_form": {"molecule": "LIG", "hydrogens": 12, "net_charge": 0,
                          "mode": "from_dictionary"}, "basis": BASIS}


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
    from rdkit import Chem

    finding = formula_finding(source, Chem.MolFromSmiles("CCCc1ccccc1O"), 0)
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


#: JZ4's dictionary form laid on the deposit, and one hydrogen more on its oxygen
_JZ4_ATTACHED = {"C4": 3, "C7": 1, "C8": 1, "C9": 1, "C10": 0, "C11": 1, "C12": 0, "C13": 2,
                 "C14": 2, "OAB": 1}
HEAVY = {name: "O" if name == "OAB" else "C" for name in _JZ4_ATTACHED}
FORMS = {"from_dictionary": {"hydrogens": 12, "charge": 0, "attached": _JZ4_ATTACHED},
         "add_at_ph": {"ph": 7.4, "started_from": "reference_drawing", "unread": [],
                       "states": [{"hydrogens": 13, "charge": 1, "smiles": "CCCc1ccccc1[OH2+]",
                                   "attached": {**_JZ4_ATTACHED, "OAB": 2},
                                   "started_from": "reference_drawing"}]}}


def _states_stated(ctx, source: Path) -> None:
    """The statement a selection records about the ligand file: the dictionary's form, and
    a state with one hydrogen more on its oxygen."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.validation import ModelingChoice
    from myrmidon.knowledge.databases import candidate_states

    ws = ctx.workspace
    found = candidate_states(HEAVY, FORMS)
    ws.ledger.append(ProvenanceEvent(
        tool="structure_select",
        outputs=[ArtifactRef.from_path(source, "structure", root=ws.root)],
        choices_stated=[ModelingChoice(
            id="ligand_state:LIG", kind="ligand_state", subject="LIG",
            about=ws.relpath(source), candidates=found["candidates"])]))


def test_the_state_taken_is_named_beside_the_states_not_taken(ligand):
    from myrmidon.engines.gromacs.ligand import form_taken_finding

    ctx, source = ligand
    _states_stated(ctx, source)
    params = _params(ctx, source).model_copy(update={"state": "C9H12O charge 0"})
    found = form_taken_finding(ctx, source, params)
    assert (found.details["taken"], found.details["not_taken"]) == (
        "C9H12O charge 0", ["C9H13O charge +1, H on OAB"])


def test_a_state_that_is_none_of_those_computed_is_named_as_such(ligand):
    from myrmidon.engines.gromacs.ligand import form_taken_finding

    ctx, source = ligand
    _states_stated(ctx, source)
    found = form_taken_finding(ctx, source, _params(ctx, source, net_charge=1))
    assert (found.details["taken"], found.details["not_taken"]) == (
        None, ["C9H12O charge 0", "C9H13O charge +1, H on OAB"])


@pytest.fixture
def jq1_oracle():
    """Neutral JQ1 as PubChem registers it, laid on the 3MXF deposit with its hydrogens: the
    molecule a topology of it is held to."""
    from rdkit import Chem

    from myrmidon.engines.gromacs.ligand import bonded_graph
    from myrmidon.engines.structure.protonation import state_mol, with_hydrogens

    entry = ccd_table((CCD / "JQ1.cif").read_text())
    neutral = Chem.MolFromSmiles(
        "CC1=C(SC2=C1C(=N[C@H](C3=NN=C(N32)C)CC(=O)OC(C)(C)C)C4=CC=C(C=C4)Cl)C")
    return bonded_graph(with_hydrogens(state_mol(neutral, CCD / "jq1_3mxf_A1.pdb", entry)))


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
