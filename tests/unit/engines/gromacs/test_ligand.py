import json
from pathlib import Path

import pytest

from myrmidon.engines.gromacs.ligand import parametrize_ligand
from myrmidon.knowledge.databases import ccd_table
from myrmidon.tools.structure import LigandParams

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
    """The deposited JZ4 as its neutral phenol, unless ``over`` states otherwise."""
    return LigandParams(**{"structure": ctx.workspace.relpath(source), "net_charge": 0,
                           "smiles": "CCCc1ccccc1O", "atom_types": "gaff2",
                           "charge_method": "bcc", "name": "LIG", **over})


def test_parametrize_ligand_builds_bonded_mol2_and_checks_gate_oracle(ligand, engine):
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source))
    (argv,) = [argv for e, argv, _ in engine.calls if e == "acpype"]
    assert (made.ok, argv[argv.index("-i") + 1], made.n_atoms,
            [f.id for f in made.findings if f.id == "LIGAND_GRAPH_NOT_CHECKED"]) == (
                True, "LIG_h.mol2", 22, [])


@pytest.mark.parametrize("over, refused", [
    ({"smiles": "C1CC(("}, "LIGAND_STATE_UNDERSPECIFIED"),
    ({"smiles": "CCCc1ccccc1[O-]"}, "LIGAND_CHARGE_NOT_THE_STATES"),
    ({"smiles": "CCCCc1ccccc1O"}, "LIGAND_ATOMS_NOT_THE_STATES"),
    ({"ph": 10.0}, "LIGAND_PH_STATES_SEVERAL"),
])
def test_parametrize_ligand_refuses_unreadable_smiles_wrong_charge_or_ambiguous_ph(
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


def test_what_acpype_and_sqm_wrote_is_read_as_a_completed_calculation_and_its_charges(
        ligand):
    """sqm.out's completion marker, and the charges the .itp writes summed over its atoms."""
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert (made.ok, made.sqm_completed, made.net_charge, made.n_atoms, made.restrained_atoms,
            made.charge_method) == (True, True, 0.0, 22, 10, "AM1-BCC (sqm)")


def test_an_incomplete_charge_calculation_is_not_read_as_converged_charges(ligand, engine):
    ctx, source = ligand
    engine.answer('acpype', writes={**ACPYPE_WROTE, 'LIG.acpype/sqm.out': 'SCF failed\n'})
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert 'LIGAND_SQM_INCOMPLETE' in {f.id for f in made.findings}


def test_a_failed_charge_program_without_products_is_refused(ligand, engine):
    ctx, source = ligand
    engine.answer('acpype', returncode=1, stderr='SCF failed to converge')
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert (made.ok, made.error.code) == (False, 'ACPYPE_FAILED')


def test_custom_keywords_do_not_certify_the_default_charge_method(ligand):
    ctx, source = ligand
    keywords = "qm_theory='PM3', maxcyc=500"
    made = parametrize_ligand(ctx, _params(ctx, source, charge_keywords=keywords))
    assert made.ok
    assert made.charge_method == 'BCC (sqm; custom method unverified)'
    finding = next(f for f in made.findings if f.id == 'LIGAND_CHARGE_METHOD_UNVERIFIED')
    assert finding.details == {'charge_method': 'bcc', 'charge_keywords': keywords}


#: a zinc ion as a deposit holds it
ZINC = ("HETATM    1 ZN   ZNC A   1      15.000  15.000  15.000  1.00  0.00          ZN\n"
        "END\n")

# (the file given, what it holds, what the call states beyond the neutral phenol, what stops
# or is said before anything runs): a .pdb takes its state as a SMILES and a bonded file
# states its own; an element GAFF has no type for is refused; a bonded file whose atoms do
# not read says which checks did not run, and its charges booked are priced all the same
PRECHECKED = [
    ("jz4.pdb", (LIGAND / "jz4_deposit.pdb").read_text(), {}, []),
    ("jz4.pdb", (LIGAND / "jz4_deposit.pdb").read_text(), {"smiles": None},
     ["LIGAND_STATE_UNDERSPECIFIED"]),
    ("jz4.mol2", (LIGAND / "jz4_dictionary_obabel.mol2").read_text(), {},
     ["LIGAND_STATE_UNDERSPECIFIED"]),
    ("zinc.pdb", ZINC, {"smiles": "[Zn+2]"}, ["LIGAND_OUTSIDE_GAFF"]),
    ("jz4.mol2", "@<TRIPOS>MOLECULE\nLIG\n", {"smiles": None, "walltime_min": 60},
     ["LIGAND_CHECKS_NOT_RUN", "LIGAND_CHARGES_BOOKED"]),
]


@pytest.mark.parametrize("name,text,over,said", PRECHECKED)
def test_a_ligand_is_checked_before_anything_runs(ligand, name, text, over, said):
    from myrmidon.engines.gromacs.ligand import ligand_findings

    ctx, source = ligand
    given = source.with_name(name)
    given.write_text(text)
    assert [f.id for f in ligand_findings(ctx, _params(ctx, given, **over))] == said


# (minutes booked beyond the session's limit, what is said before anything runs): charges
# the session cannot hold are booked as a job, and the booking is named before it is made
BOOKINGS = [(0, []), (1, ["LIGAND_CHARGES_BOOKED"])]


@pytest.mark.parametrize("beyond,said", BOOKINGS)
def test_charges_booked_beyond_the_session_are_named_before_they_run(ligand, beyond, said):
    from myrmidon.engines.gromacs.ligand import ligand_findings

    ctx, source = ligand
    walltime = ctx.config.session.max_minutes + beyond
    findings = ligand_findings(ctx, _params(ctx, source, walltime_min=walltime))
    assert [f.id for f in findings if f.id == "LIGAND_CHARGES_BOOKED"] == said


# (what the call states beyond the neutral phenol, what Open Babel wrote of its state, what
# refuses it before charging): AM1-BCC pairs every electron, so a radical as a singlet, or a
# spin its electrons cannot have, is refused
UNPAIRED = [
    ({"smiles": "CC[CH]c1ccccc1O"}, "jz4_radical_obabel.mol2", "LIGAND_ODD_ELECTRONS"),
    ({"multiplicity": 2}, "jz4_dictionary_obabel.mol2", "LIGAND_SPIN_ELECTRONS"),
    ({"multiplicity": 77}, "jz4_dictionary_obabel.mol2", "LIGAND_SPIN_ELECTRONS"),
]


@pytest.mark.parametrize("over,converted,refused", UNPAIRED)
def test_an_incompatible_spin_is_refused_before_charging(ligand, engine, over, converted,
                                                        refused):
    ctx, source = ligand
    engine.answer("obabel", writes={"-O": LIGAND / converted})
    made = parametrize_ligand(ctx, _params(ctx, source, **over))
    assert (made.ok, made.findings[0].id, made.findings[0].needs,
            [e for e, _, _ in engine.calls if e == "acpype"]) == (
                False, refused, ["net_charge", "smiles", "multiplicity"], [])


# (the file acpype wrote, one value of it as recorded and as read instead, what refuses the
# parametrisation): charges that do not sum to the net charge stated, coordinates of another
# atom count than the topology, restraints that are not the molecule's heavy atoms
MISWRITTEN = [
    ("LIG.acpype/LIG_GMX.itp", "-0.095100", "-0.195100", "LIGAND_CHARGE_SUM"),
    ("LIG.acpype/LIG_GMX.gro", "\n 22\n", "\n 21\n", "LIGAND_COORDINATES_MISMATCH"),
    ("LIG.acpype/posre_LIG.itp", "     3     1  1000  1000  1000\n", "",
     "LIGAND_RESTRAINTS_MISNUMBERED"),
]


@pytest.mark.parametrize("written,recorded,read,refused", MISWRITTEN)
def test_what_acpype_wrote_is_held_to_the_molecule_asked(ligand, engine, written, recorded,
                                                         read, refused):
    ctx, source = ligand
    text = ACPYPE_WROTE[written].read_text()
    assert recorded in text
    engine.answer("acpype", stdout=(LIGAND / "jz4_dictionary_acpype.out").read_text(),
                  writes={**ACPYPE_WROTE, written: text.replace(recorded, read, 1)})
    made = parametrize_ligand(ctx, _params(ctx, source))
    assert (made.ok, [f.id for f in made.findings if f.severity == "block"]) == (
        False, [refused])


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
                      "restraint_fc": 1000.0, "mode": "smiles", "ph": None,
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
                          "mode": "smiles", "by": "model", "said": ""}, "basis": BASIS}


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
    params = LigandParams(structure="01_input/ligand.pdb", net_charge=0, smiles="CC",
                          atom_types="gaff2", charge_method="bcc")
    findings = ligand_findings(ws_ctx, params)
    assert findings[0].id == "LIGAND_STRUCTURE_UNREAD"
    assert findings[1].details["first_row"] == bad
    assert findings[1].details["file"] == str(source)


# (a structure, the hydrogens it carries as atoms): a deposit's heavy atoms, a bonded file
# that states every hydrogen, so a parametrisation of it adds none
CARRIED = [("jz4_deposit.pdb", 0), ("jz4_dictionary_obabel.mol2", 12)]


@pytest.mark.parametrize("name,carried", CARRIED)
def test_the_hydrogens_a_structure_carries_are_counted_whatever_its_format(name, carried):
    from myrmidon.engines.structure.protonation import hydrogen_count

    assert hydrogen_count(LIGAND / name) == carried


def test_ligand_count_refuses_partial_molecule_with_source(tmp_path):
    from myrmidon.core.tool import Refused
    from myrmidon.engines.structure.protonation import hydrogen_count

    source = tmp_path / "partial.pdb"
    source.write_text("HETATM  bad  C1  LIG A   1       1.000   2.000   3.000")
    with pytest.raises(Refused) as stopped:
        hydrogen_count(source)
    assert stopped.value.findings[0].details["file"] == str(source)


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


def test_acpype_is_asked_for_what_the_call_states_and_its_products_are_handed_on(ligand,
                                                                               engine):
    """The types, charges and net charge stated reach acpype; what it wrote is handed on as
    the molecule's coordinates, molecule, topology and restraints, computed in the session."""
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source))
    (acpype,) = [argv for e, argv, _ in engine.calls if e == "acpype"]
    assert (acpype[1:], made.molecule, made.hydrogens_added, made.restraints_define,
            made.placement, {a.role for a in made.artifacts}) == (
        ["-i", "LIG_h.mol2", "-b", "LIG", "-c", "bcc", "-a", "gaff2", "-n", "0", "-o", "gmx"],
        "LIG", 12, "POSRES_LIG", "session", {"structure", "itp", "topology",
                                             "position_restraints"})


# (what the call states beyond the neutral phenol, who the recorded form says chose it): a
# researcher's state is recorded as theirs; a state protonated at a pH is the model's
STATES = [
    ({}, "model"),
    ({"by": "researcher", "said": "the phenol stays neutral at pH 7"}, "researcher"),
    ({"ph": 7.0}, "model"),
]


@pytest.mark.parametrize("stated,by", STATES)
def test_a_ligand_is_parametrised_in_the_state_it_is_given(ligand, stated, by):
    ctx, source = ligand
    made = parametrize_ligand(ctx, _params(ctx, source, **stated))
    assert (made.ok, made.result.by, made.result.net_charge) == (True, by, 0)


def test_a_collected_charge_job_hands_on_the_molecule_and_its_restraints(ws_ctx):
    assert {a.role for a in _collected(ws_ctx).artifacts} >= {"itp", "position_restraints"}
