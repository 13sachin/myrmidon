"""The structure tools: a deposit fetched and selected, a ligand parametrised, a system built."""

from dataclasses import replace
from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY
from myrmidon.engines.structure.prepare import pdb_atom_line
from myrmidon.tools.structure import BuildParams

FIXTURES = Path(__file__).parents[2] / "fixtures"
#: a deposited excerpt of 3HTB: three residues of chain A, nine atoms with a B location, the
#: ligand JZ4, two phosphates, a buffer molecule, three crystal waters
EXCERPT = (FIXTURES / "ligand" / "3htb_excerpt.pdb").read_text()
#: 1HEL's first twenty residues
LYSOZYME = (FIXTURES / "structure" / "1hel_excerpt.pdb").read_text()


def _deposit(ctx, text=EXCERPT, name="3htb.pdb") -> str:
    pdb = ctx.workspace.stage("fetch") / name
    pdb.write_text(text)
    return ctx.workspace.relpath(pdb)


def _select(ctx, structure=None, **params):
    return REGISTRY.call("structure_select", ctx, {"structure": structure or _deposit(ctx),
                                                   **params})


def _atoms(ctx, path) -> list[str]:
    return [ln for ln in ctx.workspace.resolve(path).read_text().splitlines()
            if ln.startswith(("ATOM", "HETATM"))]


# (what is selected, fields of the selection)
SELECTED = [
    ({"chains": ["A"], "ligand": "JZ4"},
     {"protein_atoms": 23, "protein_residues": 3, "ligand_atoms": 10, "ligand_hydrogens": 0,
      "discarded": {"PO4": 2, "BME": 1, "HOH": 3}, "altloc": "A", "altloc_atoms": 9}),
    # kept heteroatoms leave the polymer's chain: pdb2gmx refuses a chain of mixed types
    ({"chains": ["A"], "ligand": None, "keep": ["HOH"]},
     {"protein_atoms": 26, "ligand": None, "kept_hetero": {"HOH": 3},
      "kept_chains": {"HOH": "B"}, "discarded": {"JZ4": 1, "PO4": 2, "BME": 1}}),
    ({"chains": ["A"], "ligand": "JZ4", "altloc": "B"}, {"protein_atoms": 23}),
    ({"chains": ["A"], "ligand": "PO4", "ligand_resid": 166}, {"ligand_atoms": 5}),
]


@pytest.mark.parametrize('split', [False, True])
def test_selection_reports_recorded_gaps_and_splits_only_on_request(ws_ctx, split):
    text = 'REMARK 465     SER A   3\n' + EXCERPT
    sel = _select(ws_ctx, structure=_deposit(ws_ctx, text), chains=['A'],
                  build_missing_atoms=False, split_at_gaps=split)
    assert sel.ok
    gaps = [f for f in sel.findings if f.id == 'STRUCTURE_CHAIN_GAP']
    assert len(gaps) == 1
    assert gaps[0].details['before'] == 'A:ASN2'
    assert gaps[0].details['after'] == 'A:THR21'
    lines = ws_ctx.workspace.resolve(sel.artifacts[0].path).read_text().splitlines()
    assert lines.count('TER') == (2 if split else 1)


def test_gap_splitting_reaches_both_modelling_steps_with_default_atom_building(ws_ctx, monkeypatch):
    observed = []

    def mutate(polymer, mutations, *, end_after=None):
        observed.append(('mutations', end_after))
        return polymer, [], None

    def build(polymer, *, end_after=None):
        observed.append(('missing_atoms', end_after))
        return polymer, {}

    monkeypatch.setattr('myrmidon.engines.structure.prepare.apply_mutations', mutate)
    monkeypatch.setattr('myrmidon.engines.structure.prepare.build_missing_atoms', build)
    sel = _select(ws_ctx, structure=_deposit(ws_ctx, 'REMARK 465     SER A   3\n' + EXCERPT),
                  chains=['A'], split_at_gaps=True, mutations=['A:THR21->ALA'])
    assert sel.ok
    assert observed == [('mutations', {('A', 2, '')}), ('missing_atoms', {('A', 2, '')})]


@pytest.mark.parametrize("params,fields", SELECTED)
def test_a_deposit_splits_into_protein_ligand_and_discard(ws_ctx, params, fields):
    sel = _select(ws_ctx, **params)
    assert {key: getattr(sel, key) for key in fields} == fields


# (what is asked, the finding it is refused on)
REFUSED = [
    ({"chains": ["B"], "ligand": "JZ4"}, "STRUCTURE_CHAIN_NOT_FOUND"),
    ({"chains": ["A"], "ligand": "ATP"}, "STRUCTURE_LIGAND_NOT_FOUND"),
    ({"chains": ["A"], "ligand": "PO4"}, "STRUCTURE_LIGAND_AMBIGUOUS"),
    ({"chains": ["A"], "ligand": "JZ4", "altloc": "C"}, "STRUCTURE_ALTLOC_MISSING"),
]


@pytest.mark.parametrize("params,finding", REFUSED)
def test_a_selection_the_deposit_cannot_make_is_refused(ws_ctx, params, finding):
    sel = _select(ws_ctx, **params)
    assert (sel.ok, finding in {f.id for f in sel.findings}) == (False, True)


def test_the_protein_written_is_its_atoms_at_one_location(ws_ctx):
    sel = _select(ws_ctx, chains=["A"], ligand="JZ4")
    atoms = _atoms(ws_ctx, sel.artifacts[0].path)
    assert (len(atoms), {ln[16] for ln in atoms}) == (sel.protein_atoms, {" "})


def test_kept_heteroatoms_follow_the_polymer_under_a_chain_of_their_own_numbered_from_one(
        ws_ctx):
    sel = _select(ws_ctx, chains=["A"], ligand=None, keep=["HOH"])
    lines = ws_ctx.workspace.resolve(sel.artifacts[0].path).read_text().splitlines()
    hetero = [ln for ln in lines if ln.startswith("HETATM")]
    assert (lines[lines.index(hetero[0]) - 1], {ln[21] for ln in hetero},
            sorted({int(ln[22:26]) for ln in hetero})) == ("TER", {"B"}, [1, 2, 3])


def test_a_selection_states_the_deposits_numbering_and_the_ligands_hydrogens(ws_ctx):
    sel = _select(ws_ctx, chains=["A"], ligand="JZ4")
    assert (sel.residue_map, sel.system_profile["ligand_hydrogens"],
            sel.system_profile["has_residue_offset"]) == (
        {1: "A:MET1", 2: "A:ASN2", 3: "A:THR21"}, 0, True)


def _incomplete(ctx) -> str:
    """The excerpt with THR A 21's OG1 and CG2 gone, as its REMARK 470 says."""
    lines = EXCERPT.splitlines()
    return _deposit(ctx, "\n".join(["REMARK 470     THR A  21    OG1  CG2", *(
        ln for ln in lines if not (ln[17:26] == "THR A  21" and ln[12:16].strip() in
                                   ("OG1", "CG2")))]) + "\n")


def test_a_residue_the_deposit_leaves_incomplete_is_named_from_its_remark(ws_ctx):
    """pdb2gmx refuses a residue without its heavy atoms."""
    sel = _select(ws_ctx, _incomplete(ws_ctx), chains=["A"], ligand="JZ4",
                  build_missing_atoms=False)
    assert (sel.missing_atoms, sel.protein_atoms, "STRUCTURE_ATOMS_MISSING" in {
        f.id for f in sel.findings}) == ({"A:THR21": ["OG1", "CG2"]}, 21, True)


def test_a_residue_the_deposit_leaves_incomplete_is_built_when_asked(ws_ctx):
    pytest.importorskip("pdbfixer")
    sel = _select(ws_ctx, _incomplete(ws_ctx), chains=["A"], ligand="JZ4",
                  build_missing_atoms=True)
    assert ({k: sorted(v) for k, v in sel.built_atoms.items()}, sel.protein_atoms,
            "STRUCTURE_ATOMS_BUILT" in {f.id for f in sel.findings}) == (
        {"A:THR21": ["CG2", "OG1"]}, 23, True)


@pytest.fixture
def fetched(ws_ctx, monkeypatch):
    """The excerpt as the PDB serves it, mmCIF with the chain id AB."""
    import httpx

    class Entry:
        content = (FIXTURES / "structure" / "3htb_excerpt.cif").read_bytes()

        def raise_for_status(self):
            return None

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Entry() if url.endswith("/3htb.cif")
                        else (_ for _ in ()).throw(httpx.ConnectError(url)))
    return REGISTRY.call("fetch_pdb", ws_ctx, {"pdb_id": "3HTB"})


def test_a_fetched_entry_states_its_chains_ligands_and_conditions(fetched):
    assert (fetched.chains, fetched.het_residues, fetched.system_profile["experimental_ph"],
            fetched.system_profile["resolution_a"]) == (["AB"], ["BME", "JZ4", "PO4"], 6.5, 1.81)


def test_a_fetched_component_carries_the_sidecar_a_selected_ligand_does(ws_ctx, monkeypatch):
    import json

    from myrmidon.knowledge.databases import ccd_table

    entry = {**ccd_table((FIXTURES / 'ccd' / 'IBP.cif').read_text()),
             'formula': 'C13 H18 O2', 'reference_charge': 0,
             'source': {'url': 'https://example.test/component.cif', 'sha256': 'abc'}}
    monkeypatch.setattr('myrmidon.engines.structure.prepare.ccd_facts', lambda code: entry)
    fetched = REGISTRY.call('fetch_pdb', ws_ctx, {'component': 'ibp'})
    assert fetched.ok
    path = ws_ctx.workspace.resolve(fetched.artifacts[0].path)
    sidecar = json.loads(path.with_name(path.name + '.myrmidon.json').read_text())
    assert sidecar['ccd'] == entry
    assert sidecar['written_by'] == 'fetch_pdb'
    assert sidecar['state']['deposited']['hydrogens'] == 18
    assert sidecar['hydrogens'] == 18
    assert sidecar['source'] == 'ccd:IBP:ideal'
    assert fetched.result.ligands[0].sha256 == fetched.artifacts[0].sha256
    from myrmidon.engines.gromacs.ligand import dictionary_entry

    assert dictionary_entry(path).value == entry


def test_a_component_with_no_ideal_coordinates_is_refused(ws_ctx, monkeypatch):
    monkeypatch.setattr('myrmidon.engines.structure.prepare.ccd_facts',
                        lambda code: {'formula': 'C H4'})
    fetched = REGISTRY.call('fetch_pdb', ws_ctx, {'component': 'LIG'})
    assert not fetched.ok
    assert [f.id for f in fetched.findings] == ['COMPONENT_COORDINATES_ABSENT']
    assert not fetched.artifacts


def test_an_entry_fetched_as_mmcif_selects_to_the_atoms_its_pdb_file_holds(ws_ctx, fetched):
    """Its chain written one character wide, its deposited label kept."""
    written = []
    for path, chain in ((fetched.artifacts[0].path, "AB"), (_deposit(ws_ctx), "A")):
        sel = _select(ws_ctx, path, chains=[chain], ligand="JZ4", keep=["HOH"])
        written.append([_atoms(ws_ctx, a.path) for a in sel.artifacts])
    assert written[0] == written[1]


def test_a_chain_written_one_character_wide_keeps_its_deposited_label(ws_ctx, fetched):
    sel = _select(ws_ctx, fetched.artifacts[0].path, chains=["AB"], ligand="JZ4")
    assert (sel.residue_map[1], sel.chain_ids) == ("AB:MET1", {"AB": "A"})


def test_a_chain_of_one_character_is_written_as_deposited(ws_ctx):
    sel = _select(ws_ctx, chains=["A"], ligand="JZ4")
    assert (sel.residue_map[1], sel.chain_ids) == ("A:MET1", {})


#: a zinc two angstroms off His15's NE2, as a deposit would hold a coordinated metal
ZINC = "HETATM 1002 ZN    ZN A 201    {:8.3f}{:8.3f}{:8.3f}  1.00 20.00          ZN"


def _with_zinc(ctx) -> str:
    ne2 = next(ln for ln in LYSOZYME.splitlines() if ln[17:26] == "HIS A  15" and " NE2" in ln)
    x, y, z = (float(ne2[i:i + 8]) for i in (30, 38, 46))
    return _deposit(ctx, LYSOZYME.replace("END", ZINC.format(x + 2.1, y, z) + "\nEND"),
                    "1hel.pdb")


# (the residue identities changed, the atoms residue 17 has, whether the selection says it
# mutated a residue): a protonation state is a rename pdb2gmx keeps; another residue a side
# chain built on the backbone
MUTATIONS = [
    ([], {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"}, False),
    (["A:HIS15->HIP"], {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"}, False),
    (["A:LEU17->ALA"], {"N", "CA", "C", "O", "CB"}, True),
]


@pytest.mark.parametrize("mutations,leu17,said", MUTATIONS)
def test_a_residue_is_mutated_or_protonated_by_its_name(ws_ctx, mutations, leu17, said):
    pytest.importorskip("pdbfixer")
    sel = _select(ws_ctx, _with_zinc(ws_ctx), chains=["A"], mutations=mutations)
    atoms = {ln[12:16].strip() for ln in _atoms(ws_ctx, sel.artifacts[0].path)
             if ln.startswith("ATOM") and ln[22:26] == "  17"}
    assert (atoms, len(sel.mutated), sel.system_profile.get("mutated_residues", []),
            "STRUCTURE_RESIDUES_MUTATED" in {f.id for f in sel.findings}) == (
        leu17, len(mutations), sel.mutated, said)


def test_a_mutation_of_a_residue_the_deposit_does_not_have_is_refused(ws_ctx):
    pytest.importorskip("pdbfixer")
    sel = _select(ws_ctx, _with_zinc(ws_ctx), chains=["A"], mutations=["A:LEU16->ALA"])
    assert [f.id for f in sel.findings] == ["STRUCTURE_MUTATION_TARGET_NOT_FOUND"]


#: the dictionary's entries a selection looks up: JZ4 and BME as the CCD states them
CCD = {"JZ4": ("2-propylphenol", "C9 H12 O"), "BME": ("BETA-MERCAPTOETHANOL", "C2 H6 O S")}


def _dictionary(monkeypatch, entries):
    """The dictionary a selection asks: its summary of each code in ``entries``, and JZ4's
    CIF (no other code's)."""
    import httpx

    class Answer:
        def __init__(self, url):
            code = url.rsplit("/", 1)[-1].removesuffix(".cif")
            self.status_code = 200
            if url.endswith(".cif"):
                self.status_code = 200 if code == "JZ4" else 404
                self.text = (FIXTURES / "ccd" / "JZ4.cif").read_text()
            else:
                name, formula, *charge = entries[code]
                self.data = {"chem_comp": {"id": code, "name": name, "formula": formula,
                                           "pdbx_formal_charge": charge[0] if charge else 0},
                             "rcsb_chem_comp_descriptor": {"SMILES": "C"}}

        def raise_for_status(self):
            if self.status_code != 200:
                raise httpx.HTTPStatusError("not found", request=httpx.Request("GET", "x"),
                                            response=httpx.Response(self.status_code))

        def json(self):
            return self.data

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer(url))


def test_two_ligands_are_each_written_from_their_own_copy_with_the_dictionarys_formula(
        ws_ctx, monkeypatch):
    _dictionary(monkeypatch, CCD)
    sel = _select(ws_ctx, chains=["A"], ligands=["JZ4", "BME"])
    assert ([lig["file"] for lig in sel.ligands], [lig["ccd"]["formula"] for lig in sel.ligands],
            len(sel.system_profile["ligands"])) == (
        ["JZ4_A167.pdb", "BME_A168.pdb"], ["C9 H12 O", "C2 H6 O S"], 2)


@pytest.mark.parametrize("jz4,missing", [(CCD["JZ4"], False), (("2-butylphenol", "C10 H14 O"),
                                                                True)])
def test_a_ligand_the_deposit_resolves_in_part_is_said(ws_ctx, monkeypatch, jz4, missing):
    """The dictionary's molecule may have more atoms than the deposit resolves."""
    _dictionary(monkeypatch, {**CCD, "JZ4": jz4})
    sel = _select(ws_ctx, chains=["A"], ligands=["JZ4", "BME"])
    assert ("STRUCTURE_LIGAND_ATOMS_MISSING" in {f.id for f in sel.findings}) is missing


def test_selection_refuses_partial_pdb_with_original_record(ws_ctx):
    atom = next(line for line in EXCERPT.splitlines() if line.startswith("ATOM"))
    bad = atom[:30] + "     bad" + atom[38:]
    source = _deposit(ws_ctx, EXCERPT + "\n" + bad, name="invalid.pdb")
    obs = _select(ws_ctx, structure=source, chains=["A"])
    assert not obs.ok
    assert any(f.details.get("first_row") == bad for f in obs.findings)


def test_selection_records_the_preparation_evidence_for_later_views(ws_ctx):
    selected = _select(ws_ctx, chains=['A'], ligand='JZ4', keep=['HOH'])
    assert selected.ok
    event = ws_ctx.workspace.ledger.get(selected.provenance_id)
    assert event.result is not None
    assert event.result.phase == 'selected'
    assert event.result.chains == ['A']
    assert event.result.kept == {'HOH': 3}
    assert len(event.result.ligands) == 1
    assert event.result.ligands[0].path in {a.path for a in event.outputs}
    assert event.result.ligands[0].label == selected.ligands[0]['label']


FIXTURES = Path(__file__).parents[2] / "fixtures"
LIGAND = FIXTURES / "ligand"
#: what Open Babel and acpype 2023.10.27 wrote for JZ4's dictionary form handed over as a
#: bonded mol2 (ligand/README.md)
ACPYPE_WROTE = {"JZ4.acpype/JZ4_GMX.itp": LIGAND / "jz4_dictionary_GMX.itp",
                "JZ4.acpype/JZ4_GMX.gro": LIGAND / "jz4_dictionary_GMX.gro",
                "JZ4.acpype/JZ4_GMX.top": LIGAND / "jz4_dictionary_GMX.top",
                "JZ4.acpype/posre_JZ4.itp": LIGAND / "posre_jz4_dictionary.itp",
                "JZ4.acpype/sqm.out": LIGAND / "jz4_dictionary_sqm.out"}
#: 2-propylphenol, neutral
PHENOL = "CCCC1=CC=CC=C1O"
#: JZ4's dictionary entry
JZ4_CIF = (FIXTURES / "ccd" / "JZ4.cif").read_text()


def _jz4_dictionary(monkeypatch):
    """The dictionary a selection asks, answering for JZ4 with its entry and its cif."""
    import httpx

    class Answer:
        status_code = 200
        text = JZ4_CIF

        def raise_for_status(self):
            pass

        def json(self):
            return {"chem_comp": {"id": "JZ4", "name": "2-propylphenol",
                                  "formula": "C9 H12 O", "pdbx_formal_charge": 0},
                    "rcsb_chem_comp_descriptor": {"SMILES": "CCCc1ccccc1O"}}

    monkeypatch.setattr(httpx, "get", lambda url, **kw: Answer())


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
    """A study holding JZ4, its quick engine calls answered with what Open Babel and acpype
    answered for its neutral phenol."""
    _jz4_dictionary(monkeypatch)
    engine.answer("obabel", writes={"-O": LIGAND / "jz4_dictionary_obabel.mol2"})
    engine.answer("acpype", stdout=(LIGAND / "jz4_dictionary_acpype.out").read_text(),
                  writes=ACPYPE_WROTE)
    return replace(ws_ctx, process=engine)


def _parametrise(ctx, structure, **params):
    """The ligand parametrised as the neutral phenol, unless the call states otherwise."""
    return REGISTRY.call("ligand_parametrize", ctx, {
        "structure": structure, "atom_types": "gaff2", "charge_method": "bcc",
        "smiles": PHENOL, "net_charge": 0, **params})


@pytest.mark.parametrize('keyword', ['x="AM1"', 'x=$(id)', 'x=`id`', 'x=1\ny=2', 'x=\\x'])
def test_charge_keywords_cannot_escape_acpypes_quoted_argument(keyword):
    from myrmidon.tools.structure import LigandParams

    with pytest.raises(ValueError, match='charge_keywords'):
        LigandParams(structure='ligand.pdb', smiles=PHENOL, net_charge=0,
                     atom_types='gaff2', charge_method='bcc', charge_keywords=keyword)


def test_unread_ligand_checks_are_visible_on_a_preview(parametrising):
    source = parametrising.workspace.stage('input') / 'ligand.mol2'
    source.write_text('@<TRIPOS>MOLECULE\nLIG\n')
    made = _parametrise(parametrising, parametrising.workspace.relpath(source),
                        smiles=None, preview=True, walltime_min=1)
    assert any(f.id == 'LIGAND_CHECKS_NOT_RUN' for f in made.findings)


def test_an_element_gaff_has_no_type_for_is_refused_before_anything_runs(parametrising, engine):
    zinc = parametrising.workspace.stage("input") / "zinc.pdb"
    zinc.write_text(pdb_atom_line(1, "ZN", "ZNC", "A", 1, "", (15.0, 15.0, 15.0), "ZN")
                    .replace("ATOM  ", "HETATM") + "\nEND\n")
    refused = _parametrise(parametrising, parametrising.workspace.relpath(zinc),
                           smiles="[Zn+2]", net_charge=2)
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


# (what the call states beyond the neutral phenol's SMILES and charge, the refusal, who the
# recorded form says chose it; None: it ran): a .pdb takes its state as a SMILES, of the
# charge stated; a researcher's state is in their words
STATES = [
    ({}, None, "model"),
    ({"by": "researcher", "said": "the phenol stays neutral at pH 7"}, None, "researcher"),
    ({"ph": 7.0}, None, "model"),
    ({"smiles": None}, "LIGAND_STATE_UNDERSPECIFIED", None),
    ({"by": "researcher"}, "INVALID_PARAMS", None),
]


@pytest.mark.parametrize("stated,code,by", STATES)
def test_a_ligand_is_parametrised_in_the_state_it_is_given(parametrising, stated, code, by):
    made = _parametrise(parametrising, _jz4(parametrising), **stated)
    form = made.result if made.ok else None
    assert (made.error.code if made.error else None, form.by if form else None,
            form.net_charge if form else None) == (code, by, 0 if form else None)


FIXTURES = Path(__file__).parents[2] / "fixtures"
GMX = FIXTURES / "gromacs"
ACETONE = FIXTURES / "acetone"
#: a force field's ions as its ions.itp names them
IONS = ("[ moleculetype ]\nNA 1\n[ atoms ]\n1 NA 1 NA NA 1 1.0\n"
        "[ moleculetype ]\nCL 1\n[ atoms ]\n1 CL 1 CL CL 1 -1.0\n")


def _answers(engine):
    """What GROMACS answered each step of building one acetone molecule in water (build_* in
    tests/fixtures/gromacs/README.md)."""
    engine.answer("gromacs", "editconf", writes={"-o": GMX / "build_editconf.gro"})
    engine.answer("gromacs", "solvate", stderr=(GMX / "build_solvate.err").read_text(),
                  writes={"-o": GMX / "build_solvate.gro", "-p": GMX / "build_solvate.top"})
    engine.answer("gromacs", "grompp", writes={"-o": "run input genion reads\n",
                                               "-pp": GMX / "build_grompp_pp.top"})
    engine.answer("gromacs", "genion", stdout=(GMX / "build_genion.out").read_text(),
                  stderr=(GMX / "build_genion.err").read_text(),
                  writes={"-o": GMX / "build_genion.gro", "-p": GMX / "build_genion.top"})
    engine.answer("gromacs", "make_ndx", writes={"-o": GMX / "build_make_ndx.ndx"})
    engine.answer("gromacs", "pdb2gmx", stdout=(GMX / "pdb2gmx_3htb.out").read_text(),
                  stderr=(GMX / "pdb2gmx_3htb.err").read_text(),
                  writes={"-o": GMX / "pdb2gmx_3htb.gro", "-p": GMX / "pdb2gmx_3htb.top",
                          "-i": GMX / "pdb2gmx_3htb_posre.itp"})


def _forcefield(tmp_path: Path, ions: bool = True) -> Path:
    """The data directory of amber03's water model and, unless told otherwise, its ions."""
    ff = tmp_path / "top" / "amber03.ff"
    ff.mkdir(parents=True)
    (ff / "spc.itp").write_text((ACETONE / "amber03.ff" / "spc.itp").read_text())
    if ions:
        (ff / "ions.itp").write_text(IONS)
    return ff.parent


def _on(ctx, engine, data_dir):
    gromacs = ctx.engines["gromacs"].model_copy(update={"data_dir": str(data_dir)})
    return replace(ctx, engines={**ctx.engines, "gromacs": gromacs}, process=engine)


@pytest.fixture
def building(ws_ctx, engine, tmp_path):
    """A study holding one acetone molecule and its topology, its quick engine calls answered
    with what GROMACS answered building it in water."""
    stage = ws_ctx.workspace.stage("input")
    for name in ("acetone_alone.gro", "acetone_alone.top", "acetone.itp"):
        (stage / name).write_text((ACETONE / name).read_text())
    _answers(engine)
    return _on(ws_ctx, engine, _forcefield(tmp_path))


#: the acetone molecule in a cubic box 0.85 nm clear of it, in SPC water
SOLVATED = {"structure": "01_input/acetone_alone.gro", "topology": "01_input/acetone_alone.top",
            "water": "spc", "box_type": "cubic", "distance_nm": 0.85}


def _build(ctx, **params):
    return REGISTRY.call("system_build", ctx, {**SOLVATED, **params})


def _salted(ctx, engine, **params):
    """Built with salt: genion's run input compiles, and the system's manifest is refused, as
    the topology brought includes no ions (build_grompp_ions_undefined.err)."""
    engine.then("gromacs", "grompp", returncode=1,
                stderr=(GMX / "build_grompp_ions_undefined.err").read_text())
    return _build(ctx, concentration_mol_l=0.15, **params)


# (what is asked beyond the box and the water, the steps it takes): a neutral system takes no
# ions; a system brought without water is boxed and indexed
STEPS = [
    ({}, ["editconf", "solvate", "index"]),
    ({"solvate": False, "water": None}, ["editconf", "index"]),
]


@pytest.mark.parametrize("params,steps", STEPS)
def test_a_system_is_built_in_the_steps_its_call_asks(building, params, steps):
    built = _build(building, **params)
    assert (built.ok, built.completed_steps) == (True, steps)


def test_salt_asked_of_a_neutral_system_adds_ions_after_the_water(building, engine):
    assert _salted(building, engine).completed_steps == ["editconf", "solvate", "genion",
                                                          "index"]


def test_the_waters_solvate_added_are_read_from_its_output(building):
    assert _build(building).n_solvent == 329


def test_salt_is_asked_of_genion_under_the_force_fields_ion_names_in_the_bulk_water(
        building, engine):
    _salted(building, engine)
    ((genion, stdin),) = [(a, s) for e, a, s in engine.calls if a[1] == "genion"]
    assert ([genion[genion.index(flag) + 1] for flag in ("-pname", "-nname", "-conc")],
            stdin) == (["NA", "CL", "0.15"], "SOL\n")


def test_the_ions_genion_added_are_read_from_its_output(building, engine):
    built = _salted(building, engine)
    assert (built.n_ions_positive, built.n_ions_negative) == (1, 1)


def test_a_failed_step_returns_the_files_of_the_steps_before_it(building, engine):
    engine.answer("gromacs", "genion", returncode=1)
    built = _build(building, concentration_mol_l=0.15)
    assert (built.ok, built.failed_step, built.completed_steps,
            [a.path.rsplit("/", 1)[-1] for a in built.artifacts if a.role == "structure"]) == (
        False, "genion", ["editconf", "solvate"], ["boxed.gro", "solvated.gro"])


def test_salt_under_a_force_field_whose_ions_are_not_here_is_refused(
        ws_ctx, engine, tmp_path):
    for name in ("acetone_alone.gro", "acetone_alone.top", "acetone.itp"):
        (ws_ctx.workspace.stage("input") / name).write_text((ACETONE / name).read_text())
    _answers(engine)
    built = _build(_on(ws_ctx, engine, _forcefield(tmp_path, ions=False)),
                   concentration_mol_l=0.15)
    assert (built.failed_step, "BUILD_IONS_UNRESOLVED" in {f.id for f in built.findings}) == (
        "genion", True)


def test_a_box_closer_to_the_solute_than_a_cutoff_is_said(building):
    """At 0.85 nm the solute may see its periodic image under a 1.0 nm cutoff."""
    assert [f.id for f in _build(building).findings] == ["BOX_CLEARANCE_TIGHT"]


def test_a_box_that_already_holds_its_water_is_not_solvated_again(building, engine):
    stage = building.workspace.stage("input")
    (stage / "solvated.gro").write_text((ACETONE / "acetone_equilibrated.gro").read_text())
    built = _build(building, structure="01_input/solvated.gro", box_type=None, distance_nm=None)
    assert ([f.id for f in built.findings], engine.calls) == (["SOLVATE_ALREADY_SOLVATED"], [])


def test_what_pdb2gmx_decided_of_the_chain_is_stated_with_the_system(building):
    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    built = REGISTRY.call("system_build", building, {
        "structure": "01_input/protein.pdb", "forcefield": "amber99sb-ildn", "water": "tip3p",
        "box_type": "cubic", "distance_nm": 1.0})
    assert built.system_profile["termini"] == ["A:MET1: start", "A:THR21: end"]


@pytest.mark.parametrize('choice', [
    {'termini': {'A': {'start': 'NH3+'}}}, {'disulfides': 'none'}, {'merge_chains': 'all'},
])
def test_preparation_choices_cannot_be_silently_ignored_with_a_supplied_topology(choice):
    with pytest.raises(ValueError, match='existing topology'):
        BuildParams(structure='system.gro', topology='system.top', solvate=False, **choice)


def test_a_step_that_stopped_returns_the_engines_fatal_error(building, engine):
    """pdb2gmx writes its progress on stdout and its fatal error on stderr: the tail handed
    back ends with the error, not with the progress."""
    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    engine.answer("gromacs", "pdb2gmx", returncode=1,
                  stdout=(GMX / "pdb2gmx_hydrogen_not_in_rtp.out").read_text(),
                  stderr=(GMX / "pdb2gmx_hydrogen_not_in_rtp.err").read_text())
    built = REGISTRY.call("system_build", building, {
        "structure": "01_input/protein.pdb", "forcefield": "amber99sb-ildn", "water": "tip3p",
        "box_type": "cubic", "distance_nm": 1.0})
    assert (built.ok, "Atom HB3 in residue ASN 1 was not found" in built.log_tail) == (False, True)


@pytest.fixture
def stopped_pdb2gmx(building, engine):
    """A build whose pdb2gmx step stopped on a hydrogen its residue's entry does not name."""
    from myrmidon.engines.gromacs.build import build_system

    stage = building.workspace.stage("input")
    (stage / "protein.pdb").write_text("protein\n")
    engine.answer("gromacs", "pdb2gmx", returncode=1,
                  stdout=(GMX / "pdb2gmx_hydrogen_not_in_rtp.out").read_text(),
                  stderr=(GMX / "pdb2gmx_hydrogen_not_in_rtp.err").read_text())
    return build_system(building, BuildParams(
        structure="01_input/protein.pdb", forcefield="amber99sb-ildn", water="tip3p",
        box_type="cubic", distance_nm=1.0))


def test_a_pdb2gmx_step_that_stopped_fails_under_its_own_code(stopped_pdb2gmx):
    assert stopped_pdb2gmx.error.code == "GMX_PDB2GMX_FAILED"


def test_a_pdb2gmx_step_that_stopped_names_the_atom_the_engine_names(stopped_pdb2gmx):
    """The message is the engine's own first error, not its exit status."""
    assert stopped_pdb2gmx.error.message.startswith("Atom HB3 in residue ASN 1 was not found")


def test_a_component_without_restraints_takes_those_its_parametrization_recorded(ws_ctx):
    """A component's restraints left unnamed are the ones the call that wrote its molecule's
    bytes recorded with them, filled before the ledger records the call."""
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent

    ws = ws_ctx.workspace
    run = ws.stage("ligand")
    for name, text in (("LIG.gro", "lig\n"), ("LIG_GMX.itp", "[ moleculetype ]\nLIG 3\n"),
                       ("posre_LIG.itp", "[ position_restraints ]\n1 1 1000 1000 1000\n")):
        (run / name).write_text(text)
    ws.ledger.append(ProvenanceEvent(tool="ligand_parametrize", outputs=[
        ArtifactRef.from_path(run / "LIG_GMX.itp", "itp", root=ws.root),
        ArtifactRef.from_path(run / "posre_LIG.itp", "position_restraints", root=ws.root)]))
    params = BuildParams(forcefield="amber99sb-ildn", solvate=False, ligands=[
        {"structure": ws.relpath(run / "LIG.gro"), "itp": ws.relpath(run / "LIG_GMX.itp")}])
    assert params.sized(ws_ctx).ligands[0].restraints == ws.relpath(run / "posre_LIG.itp")


@pytest.fixture
def reboxed(ws_ctx, solvated, engine):
    _answers(engine)
    engine.answer("gromacs", "grompp", writes={
        "-pp": GMX / "grompp_pp_acetone_equilibrated.top", "-o": "run input\n"})
    engine.then("gromacs", "grompp", writes={
        "-pp": GMX / "build_grompp_pp.top", "-o": "run input\n"})
    obs = REGISTRY.call("system_build", ws_ctx, {
        "rebox_from": solvated["structure"], "topology": solvated["topology"],
        "box_type": "cubic", "distance_nm": 1.2, "water": "spc"})
    assert obs.ok, obs.summary
    return ws_ctx, solvated, obs


def test_a_rebuilt_system_records_that_its_solvent_needs_equilibration(reboxed):
    _, _, obs = reboxed
    assert obs.manifest["solvent_replacement"]["equilibrated"] is False


def test_a_rebuilt_system_records_the_source_structure_on_the_ledger(reboxed):
    ctx, source, _ = reboxed
    event = [ev for ev in ctx.workspace.ledger.events() if ev.tool == "system_build"][-1]
    assert source["structure"] in {i.path for i in event.inputs if i.role == "rebox_from"}


def test_reboxing_without_a_recorded_topology_requires_one_explicitly(ws_ctx):
    source = ws_ctx.workspace.stage("input") / "outside.gro"
    source.write_text("outside\n0\n3 3 3\n")
    obs = REGISTRY.call("system_build", ws_ctx, {
        "rebox_from": ws_ctx.workspace.relpath(source), "box_type": "cubic",
        "distance_nm": 1.2, "water": "spc"})
    assert obs.error.code == "REBOX_TOPOLOGY_UNRESOLVED"


def test_reboxing_uses_the_source_runs_parameters_instead_of_the_protocols_system(ws_ctx):
    from myrmidon.core.artifacts import ArtifactRef
    from myrmidon.core.provenance import ProvenanceEvent
    from myrmidon.core.simulation import SimulationSpec, write_protocol

    ws = ws_ctx.workspace
    root = ws.stage("source")
    original, fitted, coordinates = root / "original.top", root / "fitted.top", root / "end.gro"
    original.write_text("system parameters\n")
    fitted.write_text("fitted parameters\n")
    coordinates.write_text("run output coordinates\n")
    write_protocol(ws, SimulationSpec.model_validate({"system": {
        "files": [{"path": ws.relpath(original), "kind": "topology"}]}}))
    sub = ws.ledger.append(ProvenanceEvent(tool="stage_run", inputs=[
        ArtifactRef.from_path(fitted, "extra_files.topology", root=ws.root)]))
    ws.ledger.append(ProvenanceEvent(tool="job_status", knowledge_refs=[f"collects:{sub}"],
        outputs=[ArtifactRef.from_path(coordinates, "structure", root=ws.root)]))
    params = BuildParams(rebox_from=ws.relpath(coordinates), box_type="cubic", distance_nm=1.2,
                         water="spc").sized(ws_ctx)
    assert params.topology == ws.relpath(fitted)


def test_rebuilt_solute_atom_descent_is_recorded_by_the_contract(reboxed):
    from myrmidon.core.artifacts import sha256_file
    from myrmidon.core.lineage import atom_descent

    ctx, source, obs = reboxed
    ws = ctx.workspace
    assert atom_descent(ws, sha256_file(ws.resolve(obs.structure)),
                        sha256_file(ws.resolve(source["structure"]))) == "mapped"


def test_each_reboxed_structure_has_its_own_atom_correspondence(reboxed):
    from myrmidon.core.contracts import AtomMapping

    ctx, _, _ = reboxed
    ws = ctx.workspace
    event = [ev for ev in ws.ledger.events() if ev.tool == "system_build"][-1]
    record = next(i for i in event.inputs if i.role == "atom_mapping")
    mapping = AtomMapping.read(ws.resolve(record.path), record.sha256)
    assert {t.target.sha256: len(t.source_ordinals) for t in mapping.targets} == {
        a.sha256: int(ws.resolve(a.path).read_text().splitlines()[1])
        for a in event.outputs if a.role == "structure"}
