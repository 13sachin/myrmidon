from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.structure.prepare import pdb_atom_line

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
            name, formula, *charge = entries[code]
            self.data = {"chem_comp": {"id": code, "name": name, "formula": formula,
                                       "pdbx_formal_charge": charge[0] if charge else 0},
                         "rcsb_chem_comp_descriptor": {"SMILES": "C"}}

        def raise_for_status(self):
            return None

        def json(self):
            return self.data

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer(url.rsplit("/", 1)[-1]))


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
def parametrising(ws_ctx, engine):
    """A study holding JZ4, its quick engine calls answered with what Open Babel and acpype
    answered for it."""
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_obabel_h.pdb"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_acpype.out").read_text(), writes=ACPYPE_WROTE)
    return replace(ws_ctx, process=engine)


def _parametrise(ctx, structure, **params):
    """The ligand parametrised in the state the call names; with none named, in the one
    state its selection computed."""
    return REGISTRY.call("ligand_parametrize", ctx, {
        "structure": structure, "atom_types": "gaff2", "charge_method": "bcc", **params})


#: the researcher's words, as a call reports them with a state it names
SAID = {"by": "researcher", "said": "take it as I state it"}
#: a state named by its own parameters, with who decided it
NEUTRAL_BY_VALENCE = {"hydrogens": "add_by_valence", "net_charge": 0, **SAID}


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


def test_a_structure_said_to_carry_hydrogens_it_lacks_is_refused_before_anything_runs(
        parametrising, engine):
    refused = _parametrise(parametrising, _jz4(parametrising), hydrogens="present",
                           net_charge=0, **SAID)
    assert (refused.error.code, engine.calls) == ("LIGAND_HYDROGENS_ABSENT", [])


def test_an_element_gaff_has_no_type_for_is_refused_before_anything_runs(parametrising, engine):
    zinc = parametrising.workspace.stage("input") / "zinc.pdb"
    zinc.write_text(pdb_atom_line(1, "ZN", "ZNC", "A", 1, "", (15.0, 15.0, 15.0), "ZN")
                    .replace("ATOM  ", "HETATM") + "\nEND\n")
    refused = _parametrise(parametrising, parametrising.workspace.relpath(zinc),
                           **NEUTRAL_BY_VALENCE)
    assert (refused.error.code, engine.calls) == ("LIGAND_OUTSIDE_GAFF", [])


@pytest.mark.parametrize("hydrogens,flags", [(NEUTRAL_BY_VALENCE, ["-h"]),
                                             ({**NEUTRAL_BY_VALENCE, "hydrogens": "add_at_ph",
                                               "ph": 7.4}, ["-p", "7.4"])])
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


def test_a_ligand_that_is_the_dictionarys_molecule_is_parametrised(parametrising, monkeypatch):
    _dictionary(monkeypatch, CCD)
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


#: the keys of the two states of JZ4 where its dictionary entry is one proton above its
#: filled valences
NEUTRAL, PROTONATED = "C9H12O charge 0", "C9H13O charge +1"


@pytest.fixture
def two_states(parametrising, monkeypatch):
    """The study with JZ4 selected where two states are possible: (the context, its file)."""
    _dictionary(monkeypatch, {"JZ4": ("2-propylphenol, protonated", "C9 H13 O", 1)})
    return parametrising, _jz4(parametrising)


def _event(ctx, obs):
    return ctx.workspace.ledger.get(obs.provenance_id)


def test_a_state_is_taken_by_its_candidate_and_the_harness_fills_the_parameters(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, state=NEUTRAL, **SAID)
    params = _event(ctx, made).params
    assert (made.ok, params["hydrogens"], params["net_charge"]) == (True, "add_by_valence", 0)


def test_a_delegated_state_is_settled_with_its_basis_beside_the_states_not_taken(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, state=NEUTRAL, by="model", said="you decide",
                        basis={"says": "a phenol is neutral in water"})
    (settled,) = _event(ctx, made).choices_settled
    (taken,) = [f for f in made.findings if f.id == "LIGAND_FORM_TAKEN"]
    assert (settled.by, settled.chosen, settled.basis, taken.details["not_taken"]) == (
        "model", NEUTRAL, "a phenol is neutral in water", [PROTONATED])


def test_a_state_outside_the_candidates_is_recorded_as_not_computed(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, hydrogens="add_at_ph", ph=5.0, net_charge=0, **SAID)
    (settled,) = _event(ctx, made).choices_settled
    assert (made.ok, settled.chosen, settled.by) == (True, "custom", "researcher")


def test_one_possible_state_asks_nothing(parametrising):
    made = _parametrise(parametrising, _jz4(parametrising))
    (settled,) = _event(parametrising, made).choices_settled
    assert (made.ok, settled.by, settled.chosen) == (True, "method", NEUTRAL)


def test_a_state_that_is_no_candidates_key_is_refused_and_never_runs_as_given(two_states,
                                                                               engine):
    ctx, structure = two_states
    refused = _parametrise(ctx, structure, state="neutral", **SAID)
    assert (refused.error.code, refused.findings[0].details["states"], engine.calls) == (
        "LIGAND_STATE_UNKNOWN", [PROTONATED, NEUTRAL], [])


def test_a_structure_no_selection_wrote_waits_until_its_state_and_who_decided_it_are_stated(
        parametrising, engine):
    own = parametrising.workspace.stage("input") / "own.pdb"
    own.write_text((LIGAND / "jz4_obabel_h.pdb").read_text())
    waits = _parametrise(parametrising, parametrising.workspace.relpath(own),
                         hydrogens="present", net_charge=0)
    assert (waits.failure, waits.error, waits.findings[0].id, engine.calls) == (
        "waiting_on_researcher", None, "CHOICE_NOT_STATED", [])


def test_the_candidates_are_read_from_the_statement_and_not_from_the_record_beside_the_file(
        two_states):
    ctx, structure = two_states
    beside = ctx.workspace.resolve(structure)
    beside.with_name(beside.name + ".myrmidon.json").unlink()
    assert _parametrise(ctx, structure, state=NEUTRAL, **SAID).ok


def test_a_recorded_parametrisation_can_be_made_again_as_recorded(two_states):
    ctx, structure = two_states
    made = _parametrise(ctx, structure, state=NEUTRAL, **SAID)
    assert REGISTRY.call("ligand_parametrize", ctx, dict(_event(ctx, made).params)).ok


def test_a_structure_that_does_not_exist_is_refused_and_asks_the_researcher_nothing(
        parametrising):
    refused = _parametrise(parametrising, "nope.pdb", **NEUTRAL_BY_VALENCE)
    assert (refused.failure, refused.error.code) == ("gate_refused", "INPUT_MISSING_STRUCTURE")


def test_a_state_that_is_no_key_is_refused_whatever_parameters_come_with_it(two_states,
                                                                             engine):
    ctx, structure = two_states
    refused = _parametrise(ctx, structure, state="neutral", hydrogens="add_by_valence",
                           net_charge=0)
    assert (refused.error.code, engine.calls) == ("LIGAND_STATE_UNKNOWN", [])


def test_a_state_given_by_the_ph_model_that_also_gives_it_is_that_state(two_states):
    """The neutral state, which filling every valence and the pH model both give, named by
    the pH model's own parameters."""
    ctx, structure = two_states
    made = _parametrise(ctx, structure, hydrogens="add_at_ph", ph=7.4, net_charge=0, **SAID)
    (settled,) = _event(ctx, made).choices_settled
    assert (made.ok, settled.chosen) == (True, NEUTRAL)
