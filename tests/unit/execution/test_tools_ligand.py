from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.structure.prepare import pdb_atom_line

FIXTURES = Path(__file__).parents[2] / "fixtures"
LIGAND = FIXTURES / "ligand"
#: what Open Babel and acpype 2023.10.27 wrote for JZ4's dictionary form handed over as a
#: bonded mol2 (ligand/README.md)
ACPYPE_WROTE = {"JZ4.acpype/JZ4_GMX.itp": LIGAND / "jz4_dictionary_GMX.itp",
                "JZ4.acpype/JZ4_GMX.gro": LIGAND / "jz4_dictionary_GMX.gro",
                "JZ4.acpype/JZ4_GMX.top": LIGAND / "jz4_dictionary_GMX.top",
                "JZ4.acpype/posre_JZ4.itp": LIGAND / "posre_jz4_dictionary.itp",
                "JZ4.acpype/sqm.out": LIGAND / "jz4_dictionary_sqm.out"}
#: 2-propylphenol as PubChem registers it, and its phenolate
PHENOL, PHENOLATE = ("CCCC1=CC=CC=C1O", 0), ("CCCC1=CC=CC=C1[O-]", -1)


#: JZ4's dictionary entry, and the same entry drawing the phenolate (its hydroxyl hydrogen
#: gone, the oxygen's charge -1)
JZ4_CIF = (FIXTURES / "ccd" / "JZ4.cif").read_text()
PHENOLATE_CIF = "\n".join(
    ln.replace("JZ4 OAB  OAB  O 0", "JZ4 OAB  OAB  O -1") for ln in JZ4_CIF.splitlines()
    if not ln.startswith(("JZ4 HOAB", "JZ4 OAB HOAB"))) + "\n"


def _dictionary(monkeypatch, record=PHENOL, cif=JZ4_CIF, charge=0):
    """The databases a selection asks, answering for JZ4: the dictionary's entry (its
    summary at ``charge`` and its ``cif``) and PubChem's ``record`` (SMILES, charge; None:
    PubChem registers none)."""
    import httpx

    class Answer:
        def __init__(self, url):
            self.status_code = 404 if "pubchem" in url and record is None else 200
            self.text = cif
            self.data = ({"PropertyTable": {"Properties": [{
                "CID": 69302, "MolecularFormula": "C9H12O", "Charge": record[1],
                "SMILES": record[0], "IUPACName": "2-propylphenol"}]}}
                if "pubchem" in url and record else
                {"chem_comp": {"id": "JZ4", "name": "2-propylphenol",
                               "formula": "C9 H12 O", "pdbx_formal_charge": charge},
                 "rcsb_chem_comp_descriptor": {"SMILES": "CCCc1ccccc1O"}})

        def raise_for_status(self):
            if self.status_code != 200:
                raise httpx.HTTPStatusError("not found", request=httpx.Request("GET", "x"),
                                            response=httpx.Response(self.status_code))

        def json(self):
            return self.data

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer(url))


def _jz4(ctx) -> str:
    """JZ4 of the 3HTB excerpt, as structure_select writes it: heavy atoms only. The engine
    calls the selection made (its valences filled by Open Babel) are forgotten: a test
    asserts the calls of the parametrisation."""
    pdb = ctx.workspace.stage("fetch") / "3htb.pdb"
    pdb.write_text((LIGAND / "3htb_excerpt.pdb").read_text())
    sel = REGISTRY.call("structure_select", ctx, {"structure": ctx.workspace.relpath(pdb),
                                                  "chains": ["A"], "ligand": "JZ4"})
    ctx.process.calls.clear()
    return sel.artifacts[1].path


@pytest.fixture
def parametrising(ws_ctx, engine, monkeypatch):
    """A study holding JZ4 (one state: the dictionary, PubChem and the pH model all give the
    neutral phenol), its quick engine calls answered with what Open Babel and acpype
    answered for it."""
    _dictionary(monkeypatch)
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_dictionary_obabel.mol2"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_dictionary_acpype.out").read_text(),
                  writes=ACPYPE_WROTE)
    return replace(ws_ctx, process=engine)


def _parametrise(ctx, structure, **params):
    """The ligand parametrised in the state the call names; with none named, in the one
    state its selection computed."""
    return REGISTRY.call("ligand_parametrize", ctx, {
        "structure": structure, "atom_types": "gaff2", "charge_method": "bcc", **params})


#: the researcher's words, as a call reports them with a state it names
SAID = {"by": "researcher", "said": "take it as I state it"}
#: a state named by its own parameters, with who decided it
NEUTRAL_GIVEN = {"hydrogens": "from_record", "net_charge": 0, **SAID}


@pytest.mark.parametrize('keyword', ['x="AM1"', 'x=$(id)', 'x=`id`', 'x=1\ny=2', 'x=\\x'])
def test_charge_keywords_cannot_escape_acpypes_quoted_argument(keyword):
    from myrmidon.execution.tools_ligand import LigandParams

    with pytest.raises(ValueError, match='charge_keywords'):
        LigandParams(structure='ligand.pdb', net_charge=0, hydrogens='present',
                     atom_types='gaff2', charge_method='bcc', charge_keywords=keyword)


def test_unread_ligand_checks_are_visible_on_a_preview(parametrising):
    source = parametrising.workspace.stage('input') / 'ligand.mol2'
    source.write_text('@<TRIPOS>MOLECULE\nLIG\n')
    made = _parametrise(parametrising, parametrising.workspace.relpath(source),
                       hydrogens='present', net_charge=0, **SAID, preview=True,
                       walltime_min=1)
    assert any(f.id == 'LIGAND_CHECKS_NOT_RUN' for f in made.findings)


def test_an_element_gaff_has_no_type_for_is_refused_before_anything_runs(parametrising, engine):
    zinc = parametrising.workspace.stage("input") / "zinc.pdb"
    zinc.write_text(pdb_atom_line(1, "ZN", "ZNC", "A", 1, "", (15.0, 15.0, 15.0), "ZN")
                    .replace("ATOM  ", "HETATM") + "\nEND\n")
    refused = _parametrise(parametrising, parametrising.workspace.relpath(zinc),
                           **NEUTRAL_GIVEN)
    assert (refused.error.code, engine.calls) == ("LIGAND_OUTSIDE_GAFF", [])


def test_acpype_is_asked_for_the_types_charges_and_net_charge_stated(parametrising, engine):
    _parametrise(parametrising, _jz4(parametrising))
    (acpype,) = [argv for e, argv, _ in engine.calls if e == "acpype"]
    assert acpype[1:] == ["-i", "JZ4_h.mol2", "-b", "JZ4", "-c", "bcc", "-a", "gaff2", "-n", "0",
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


def test_a_ligand_that_is_the_dictionarys_molecule_is_parametrised(parametrising):
    assert _parametrise(parametrising, _jz4(parametrising)).ok


def test_a_small_ligands_charges_are_computed_in_the_session(parametrising):
    assert _parametrise(parametrising, _jz4(parametrising)).placement == "session"


def test_charges_longer_than_the_session_are_booked_as_a_job(parametrising):
    from myrmidon.execution.jobs import existing_jobstore

    booked = _parametrise(parametrising, _jz4(parametrising), walltime_min=60)
    assert existing_jobstore(parametrising.workspace).get(booked.job_id).meta["kind"] == (
        "ligand_charges")


def _acpype_job_writes_what_it_wrote(spec, outcome):
    """A booked acpype job answered with what acpype wrote for the molecule (ligand/)."""
    import shutil

    if "acpype" not in str(spec.argv[0]):
        return None
    for written, recorded in ACPYPE_WROTE.items():
        (Path(spec.cwd) / written).parent.mkdir(exist_ok=True)
        shutil.copy(recorded, Path(spec.cwd) / written)
    return 0


def test_a_booked_charge_calculation_is_collected_with_the_sessions_checks(parametrising):
    """What the job wrote is read into the molecule's files, as in the session."""
    from myrmidon.execution.simulated import SimulatedBackend

    ctx = replace(parametrising, backend=SimulatedBackend(writers=[
        _acpype_job_writes_what_it_wrote]))
    booked = _parametrise(ctx, _jz4(ctx), walltime_min=60)
    done = REGISTRY.call("job_status", ctx, {"job_id": booked.job_id, "wait_seconds": 20})
    assert {a.role for a in done.artifacts} >= {"itp", "position_restraints"}, done.summary


def test_a_preview_of_a_booked_charge_calculation_names_the_charges_that_cost_nothing(
        parametrising):
    looked = _parametrise(parametrising, _jz4(parametrising), walltime_min=60, preview=True)
    assert "LIGAND_CHARGES_BOOKED" in {f.id for f in looked.findings}


def test_a_refused_booking_leaves_no_job(parametrising):
    """A model's booking with no approved mandate is refused, and nothing is submitted."""
    from myrmidon.execution.jobs import existing_jobstore

    parametrising.person = None
    refused = _parametrise(parametrising, _jz4(parametrising), walltime_min=60)
    assert (refused.ok, existing_jobstore(parametrising.workspace)) == (False, None)


def test_a_call_without_a_basis_is_valid(parametrising):
    made = _parametrise(parametrising, _jz4(parametrising))
    assert (made.ok, made.result.basis) == (True, None)


def test_a_reference_to_an_event_the_study_does_not_hold_is_refused(parametrising):
    refused = _parametrise(parametrising, _jz4(parametrising), basis={
        "says": "as the earlier measurement found",
        "references": [{"kind": "event", "ref": "ev-not-in-this-study",
                        "claim": "a measured state"}]})
    assert refused.error.code == "BASIS_REFERENCE_UNRESOLVED"


#: the keys of the two states of JZ4 where its compound record is the phenolate: the
#: neutral phenol (the dictionary's and the pH model's) and the record's anion
NEUTRAL, ANION = "C9H12O charge 0, H on OAB", "C9H11O charge -1"


@pytest.fixture
def two_states(parametrising, monkeypatch):
    """The study with JZ4 selected where two states are possible: (the context, its file)."""
    _dictionary(monkeypatch, PHENOLATE)
    return parametrising, _jz4(parametrising)


def _event(ctx, obs):
    return ctx.workspace.ledger.get(obs.provenance_id)


def test_a_state_is_taken_by_its_candidate_and_the_harness_fills_the_parameters(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, state=NEUTRAL, **SAID)
    params = _event(ctx, made).params
    assert (made.ok, params["hydrogens"], params["net_charge"]) == (True, "add_at_ph", 0)


DELEGATED = {"by": "protocol", "protocol": "dimorphite_dl", "said": "your call"}


@pytest.mark.parametrize("params, valid", [
    (DELEGATED, True),
    ({"by": "researcher", "said": "the neutral one", "state": "x"}, True),
    ({"by": "protocol", "said": "your call"}, False),
    ({"protocol": "dimorphite_dl", "said": "your call"}, False),
    ({**DELEGATED, "state": "x"}, False),
    ({**DELEGATED, "hydrogens": "add_at_ph", "ph": 7.4, "net_charge": 0}, False),
    ({**DELEGATED, "state": "x", "hydrogens": "add_at_ph", "ph": 7.4, "net_charge": 0}, True),
    ({"by": "researcher", "state": "x"}, False),
    ({"by": "model", "said": "you decide", "state": "x"}, False),
    ({"by": "protocol", "protocol": "dimorphite_dl"}, True),
    ({"by": "researcher", "said": "ok"}, False),
])
def test_ligand_params_enforces_protocol_and_researcher_settlement_schema(params, valid):
    from pydantic import ValidationError

    from myrmidon.execution.tools_ligand import LigandParams

    try:
        LigandParams(structure="ligand.pdb", atom_types="gaff2", charge_method="bcc", **params)
        made = True
    except ValidationError:
        made = False
    assert made is valid


# (the databases' answers, the state the protocol takes, its provenance, the state not
# taken): the record the phenolate and the pH model's the dictionary's phenol; the record
# the phenol, which the pH model also gives, and the dictionary drawing the phenolate
DELEGATIONS = [
    ({"record": PHENOLATE}, NEUTRAL, ["reference_drawing", "method_generated"], ANION),
    ({"record": PHENOL, "cif": PHENOLATE_CIF, "charge": -1}, "C9H12O charge 0",
     ["supplied_state", "method_generated"], "C9H11O charge -1, H off OAB"),
]


@pytest.mark.parametrize("databases, chosen, provenance, other", DELEGATIONS)
def test_by_protocol_settles_the_delegated_state_and_records_provenance(
        parametrising, monkeypatch, databases, chosen, provenance, other):
    _dictionary(monkeypatch, **databases)
    made = _parametrise(parametrising, _jz4(parametrising), **DELEGATED)
    (settled,) = _event(parametrising, made).choices_settled
    (taken,) = [f.details for f in made.findings if f.id == "LIGAND_FORM_TAKEN"]
    assert (made.ok, settled.by, settled.said, settled.chosen, settled.protocol,
            settled.settings["ph"], taken["provenance"], taken["started_from"], taken["ph"],
            taken["not_taken"]) == (
        True, "protocol", "", chosen, "dimorphite_dl", 7.4, provenance, "compound_record",
        7.4, [other])


@pytest.mark.parametrize("unattended", [False, True])
def test_a_protocols_settlement_stands_for_the_next_call_on_the_ligand(parametrising,
                                                                       monkeypatch, unattended):
    """The JQ1 shape: the record's state is the one the protocol gives, realised from the
    record; a later call naming nothing takes the protocol's settlement again."""
    _dictionary(monkeypatch, record=PHENOL, cif=PHENOLATE_CIF, charge=-1)
    structure = _jz4(parametrising)
    _parametrise(parametrising, structure, **DELEGATED)
    again = _parametrise(replace(parametrising, unattended=unattended), structure,
                         charge_method="gas")
    (settled,) = _event(parametrising, again).choices_settled
    assert (again.ok, settled.by, settled.chosen) == (True, "protocol", "C9H12O charge 0")


@pytest.mark.parametrize("databases, named, refused", [
    ({"record": None, "cif": PHENOLATE_CIF, "charge": -1}, {},
     "LIGAND_STATE_NEEDS_RESEARCHER"),
    ({"record": PHENOLATE}, {"state": ANION}, "CHOICE_OPEN"),
    ({"record": PHENOLATE}, {"hydrogens": "from_record", "net_charge": -1}, "CHOICE_OPEN"),
])
def test_unattended_ligand_state_uses_delegated_protocol_or_stops(parametrising, monkeypatch,
                                                                   databases, named, refused):
    _dictionary(monkeypatch, **databases)
    structure = _jz4(parametrising)
    made = _parametrise(replace(parametrising, unattended=True), structure, **named,
                        basis={"says": "the model's own reading"})
    assert (made.ok, made.error.code) == (False, refused)


def test_a_state_outside_the_candidates_is_recorded_as_not_computed(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, hydrogens="add_at_ph", ph=5.0, net_charge=0, **SAID)
    (settled,) = _event(ctx, made).choices_settled
    assert (made.ok, settled.chosen, settled.by) == (True, "custom", "researcher")


def test_one_possible_state_asks_nothing(parametrising):
    made = _parametrise(parametrising, _jz4(parametrising))
    (settled,) = _event(parametrising, made).choices_settled
    assert (made.ok, settled.by, settled.chosen) == (True, "method", "C9H12O charge 0")


def test_a_state_that_is_no_candidates_key_is_refused_and_never_runs_as_given(two_states,
                                                                               engine):
    ctx, structure = two_states
    refused = _parametrise(ctx, structure, state="neutral", **SAID)
    assert (refused.error.code, refused.findings[0].details["states"], engine.calls) == (
        "LIGAND_STATE_UNKNOWN", [ANION, NEUTRAL], [])


def test_a_structure_no_selection_wrote_waits_until_its_state_and_who_decided_it_are_stated(
        parametrising, engine):
    own = parametrising.workspace.stage("input") / "own.pdb"
    own.write_text((LIGAND / "jz4_obabel_h.pdb").read_text())
    waits = _parametrise(parametrising, parametrising.workspace.relpath(own),
                         hydrogens="present", net_charge=0)
    assert (waits.failure, waits.error, waits.findings[0].id, engine.calls) == (
        "waiting_on_researcher", None, "CHOICE_NOT_STATED", [])


def test_an_unattended_call_on_a_file_no_selection_wrote_is_not_the_models_to_settle(
        parametrising, engine):
    own = parametrising.workspace.stage("input") / "own.pdb"
    own.write_text((LIGAND / "jz4_obabel_h.pdb").read_text())
    refused = _parametrise(replace(parametrising, unattended=True),
                           parametrising.workspace.relpath(own), hydrogens="present",
                           net_charge=0, basis={"says": "the model's own reading"})
    assert (refused.error.code, refused.findings[0].needs, engine.calls) == (
        "CHOICE_NOT_STATED", ["hydrogens", "ph", "smiles", "net_charge", "by", "said"], [])


def test_the_candidates_are_read_from_the_statement_and_not_from_the_record_beside_the_file(
        two_states):
    ctx, structure = two_states
    beside = ctx.workspace.resolve(structure)
    beside.with_name(beside.name + ".myrmidon.json").unlink()
    made = _parametrise(ctx, structure, state=NEUTRAL, **SAID)
    # the state is taken from the statement; realising it needs the entry that was beside it
    assert [f.id for f in made.findings if f.severity == "block"] == [
        "LIGAND_STATE_UNDERSPECIFIED"]


def test_a_recorded_parametrisation_can_be_made_again_as_recorded(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, state=NEUTRAL, **SAID)
    assert REGISTRY.call("ligand_parametrize", ctx, dict(_event(ctx, made).params)).ok


def test_a_structure_that_does_not_exist_is_refused_and_asks_the_researcher_nothing(
        parametrising):
    refused = _parametrise(parametrising, "nope.pdb", **NEUTRAL_GIVEN)
    assert (refused.failure, refused.error.code) == ("gate_refused", "INPUT_MISSING_STRUCTURE")


def test_a_state_that_is_no_key_is_refused_whatever_parameters_come_with_it(two_states,
                                                                             engine):
    ctx, structure = two_states
    refused = _parametrise(ctx, structure, state="neutral", hydrogens="add_by_valence",
                           net_charge=0)
    assert (refused.error.code, engine.calls) == ("LIGAND_STATE_UNKNOWN", [])


def test_a_state_given_by_the_ph_model_that_also_gives_it_is_that_state(two_states):
    """The neutral state, which the dictionary and the pH model both give, named by the pH
    model's own parameters."""
    ctx, structure = two_states
    made = _parametrise(ctx, structure, hydrogens="add_at_ph", ph=7.4, net_charge=0, **SAID)
    (settled,) = _event(ctx, made).choices_settled
    assert (made.ok, settled.chosen) == (True, NEUTRAL)


def _near_its_pka(monkeypatch):
    """Dimorphite-DL answering for JZ4 as it answers at pH 10, near a phenol's pKa: the
    phenol and the phenolate."""
    import dimorphite_dl

    real = dimorphite_dl.protonate_smiles
    monkeypatch.setattr(dimorphite_dl, "protonate_smiles",
                        lambda smiles, **kw: real(smiles, ph_min=10.0, ph_max=10.0))


@pytest.mark.parametrize("unattended", [False, True])
def test_an_attended_call_naming_no_state_takes_the_protocols_one_state_without_words(
        two_states, unattended):
    """And an unattended one alike: whether anyone can be asked does not decide the state."""
    ctx, structure = two_states
    made = _parametrise(replace(ctx, unattended=unattended), structure)
    (settled,) = _event(ctx, made).choices_settled
    assert (made.ok, settled.by, settled.protocol, settled.chosen, settled.said) == (
        True, "protocol", "dimorphite_dl", NEUTRAL, "")


def test_an_attended_call_waits_with_the_reason_where_the_protocol_gives_several_states(
        parametrising, monkeypatch, engine):
    _near_its_pka(monkeypatch)
    waits = _parametrise(parametrising, _jz4(parametrising))
    (found,) = waits.findings
    assert (waits.failure, found.id, found.details["reason"], len(found.details["states"]),
            engine.calls) == ("waiting_on_researcher", "CHOICE_OPEN",
                              "LIGAND_STATE_NEEDS_RESEARCHER", 2, [])


def test_an_unattended_call_is_refused_where_the_protocol_gives_several_states(
        parametrising, monkeypatch, engine):
    _near_its_pka(monkeypatch)
    structure = _jz4(parametrising)
    refused = _parametrise(replace(parametrising, unattended=True), structure)
    assert (refused.ok, refused.error.code, engine.calls) == (
        False, "LIGAND_STATE_NEEDS_RESEARCHER", [])


@pytest.mark.parametrize("unattended", [False, True])
def test_a_state_the_researcher_named_is_taken_over_the_protocols(two_states, unattended):
    ctx, structure = two_states
    made = _parametrise(replace(ctx, unattended=unattended), structure, state=ANION, **SAID)
    # the stubbed Open Babel answers with the neutral molecule, so only the settlement and
    # the parameters it fills in are read
    event = _event(ctx, made)
    (settled,) = event.choices_settled
    assert (settled.by, settled.chosen, event.params["net_charge"]) == (
        "researcher", ANION, -1)


def test_a_protocol_settlement_recorded_without_words_validates_again(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure)
    again = REGISTRY.call("ligand_parametrize", ctx, dict(_event(ctx, made).params))
    (settled,) = _event(ctx, again).choices_settled
    assert (again.ok, settled.by, settled.said) == (True, "protocol", "")


def test_a_protocol_call_does_not_override_a_state_the_researcher_named(two_states):
    ctx, structure = two_states
    _parametrise(ctx, structure, state=NEUTRAL, **SAID)
    refused = _parametrise(ctx, structure, **DELEGATED)
    assert (refused.ok, refused.error.code) == (False, "CHOICE_STATE_CONFLICT")


def test_a_protocol_call_after_the_methods_settlement_takes_the_protocols_own_way(
        parametrising):
    structure = _jz4(parametrising)
    _parametrise(parametrising, structure)
    made = _parametrise(parametrising, structure, **DELEGATED)
    event = _event(parametrising, made)
    (settled,) = event.choices_settled
    assert (made.ok, settled.by, event.params["hydrogens"], event.params["ph"]) == (
        True, "protocol", "add_at_ph", 7.4)


def test_a_protocol_call_is_held_to_the_protocols_own_way_of_its_state(two_states):
    """The neutral state, which the dictionary's drawing also gives, named with the
    protocol but realised the dictionary's way."""
    ctx, structure = two_states
    refused = _parametrise(ctx, structure, **DELEGATED, state=NEUTRAL,
                           hydrogens="from_dictionary", net_charge=0)
    assert (refused.ok, refused.error.code) == (False, "CHOICE_STATE_CONFLICT")
