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
    return REGISTRY.call("ligand_parametrize", ctx, {
        "structure": structure, "net_charge": 0, "hydrogens": "add_by_valence",
        "atom_types": "gaff2", "charge_method": "bcc", **params})


@pytest.mark.parametrize('keyword', ['x="AM1"', 'x=$(id)', 'x=`id`', 'x=1\ny=2', 'x=\\x'])
def test_charge_keywords_cannot_escape_acpypes_quoted_argument(keyword):
    from myrmidon.tools.ligand import LigandParams

    with pytest.raises(ValueError, match='charge_keywords'):
        LigandParams(structure='ligand.pdb', net_charge=0, hydrogens='present',
                     atom_types='gaff2', charge_method='bcc', charge_keywords=keyword)


def test_unread_ligand_checks_are_visible_on_a_preview(parametrising):
    source = parametrising.workspace.stage('input') / 'ligand.mol2'
    source.write_text('@<TRIPOS>MOLECULE\nLIG\n')
    made = _parametrise(parametrising, parametrising.workspace.relpath(source),
                       hydrogens='present', preview=True, walltime_min=1)
    assert any(f.id == 'LIGAND_CHECKS_NOT_RUN' for f in made.findings)


def test_a_structure_said_to_carry_hydrogens_it_lacks_is_refused_before_anything_runs(
        parametrising, engine):
    refused = _parametrise(parametrising, _jz4(parametrising), hydrogens="present")
    assert (refused.error.code, engine.calls) == ("LIGAND_HYDROGENS_ABSENT", [])


def test_an_element_gaff_has_no_type_for_is_refused_before_anything_runs(parametrising, engine):
    zinc = parametrising.workspace.stage("input") / "zinc.pdb"
    zinc.write_text(pdb_atom_line(1, "ZN", "ZNC", "A", 1, "", (15.0, 15.0, 15.0), "ZN")
                    .replace("ATOM  ", "HETATM") + "\nEND\n")
    refused = _parametrise(parametrising, parametrising.workspace.relpath(zinc))
    assert (refused.error.code, engine.calls) == ("LIGAND_OUTSIDE_GAFF", [])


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
