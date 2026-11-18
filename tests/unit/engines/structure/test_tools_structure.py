from pathlib import Path

import pytest

from myrmidon.core.tool import REGISTRY

FIXTURES = Path(__file__).parents[3] / "fixtures"
#: a deposited excerpt of 3HTB: three residues of chain A, nine atoms with a B location, the
#: ligand JZ4, two phosphates, a buffer molecule, three crystal waters
EXCERPT = (FIXTURES / "ligand" / "3htb_excerpt.pdb").read_text()
#: 1HEL's first twenty residues
LYSOZYME = (FIXTURES / "structure" / "1hel_excerpt.pdb").read_text()


@pytest.fixture(autouse=True)
def open_babel(engine):
    """A selection fills each ligand copy's valences with Open Babel: answered with what it
    made of the excerpt's JZ4, twelve hydrogens (ligand/README.md)."""
    engine.answer("obabel", writes={"-O": FIXTURES / "ligand" / "jz4_obabel_h.pdb"})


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

    monkeypatch.setattr('myrmidon.engines.structure.tools_structure.apply_mutations', mutate)
    monkeypatch.setattr('myrmidon.engines.structure.tools_structure.build_missing_atoms', build)
    sel = _select(ws_ctx, structure=_deposit(ws_ctx, 'REMARK 465     SER A   3\n' + EXCERPT),
                  chains=['A'], split_at_gaps=True, mutations=['A:THR21->ALA'])
    assert sel.ok
    assert observed == [('mutations', {('A', 2, '')}), ('missing_atoms', {('A', 2, '')})]


def test_selection_names_a_discarded_internal_hetero_residue(ws_ctx):
    from myrmidon.engines.structure.prepare import PdbAtom

    hetero = PdbAtom(record='HETATM', serial=999, name='CA', altloc='', resname='MSE',
                     chain='A', resseq=3, icode='', element='C')
    sel = _select(ws_ctx, structure=_deposit(ws_ctx, EXCERPT + '\n' + hetero.line + '\n'),
                  chains=['A'], build_missing_atoms=False)
    assert sel.ok
    findings = [f for f in sel.findings if f.id == 'STRUCTURE_CHAIN_RESIDUE_DISCARDED']
    assert any(f.details['residue'] == 'A:MSE3' for f in findings)


def test_selection_reports_a_bond_before_writing_separate_ligand_files(ws_ctx):
    from myrmidon.engines.structure.prepare import parse_pdb_atoms

    atoms, _, _ = parse_pdb_atoms(EXCERPT).value
    protein = next(a for a in atoms if a.record == 'ATOM')
    ligand = next(a for a in atoms if a.resname == 'JZ4')
    text = EXCERPT + f'\nCONECT{protein.serial:5d}{ligand.serial:5d}\n'
    sel = _select(ws_ctx, structure=_deposit(ws_ctx, text), chains=['A'], ligand='JZ4',
                  build_missing_atoms=False)
    assert sel.ok
    bonds = [f for f in sel.findings if f.id == 'STRUCTURE_LIGAND_BONDED']
    assert len(bonds) == 1
    assert bonds[0].details['polymer_atom'].endswith(':' + protein.name)
    assert bonds[0].details['ligand_atom'].endswith(':' + ligand.name)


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

    from myrmidon.engines.reading import Reading
    from myrmidon.knowledge.databases import ccd_table

    entry = {**ccd_table((FIXTURES / 'ccd' / 'IBP.cif').read_text()),
             'formula': 'C13 H18 O2', 'reference_charge': 0,
             'source': {'url': 'https://example.test/component.cif', 'sha256': 'abc'}}
    monkeypatch.setattr('myrmidon.engines.structure.tools_structure.ccd_facts', lambda code: entry)
    # Isolate the writer/sidecar contract from the independent valence calculation.
    from types import SimpleNamespace
    monkeypatch.setattr('myrmidon.engines.structure.tools_structure.adapter_with',
                        lambda *args, **kw:
                        SimpleNamespace(valence_form=lambda *args: Reading(None)))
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
    from myrmidon.engines.gromacs.ligand import dictionary_entry, dictionary_findings

    assert dictionary_entry(path).value == entry
    assert dictionary_findings(path, SimpleNamespace(
        hydrogens='from_dictionary', net_charge=0, structure=str(path))) == []


def test_a_component_with_no_ideal_coordinates_is_refused(ws_ctx, monkeypatch):
    monkeypatch.setattr('myrmidon.engines.structure.tools_structure.ccd_facts',
                        lambda code: {'formula': 'C H4'})
    fetched = REGISTRY.call('fetch_pdb', ws_ctx, {'component': 'LIG'})
    assert not fetched.ok
    assert [f.id for f in fetched.findings] == ['COMPONENT_COORDINATES_ABSENT']
    assert not fetched.artifacts


@pytest.mark.parametrize('params', [{}, {'pdb_id': '1ABC', 'component': 'LIG'}])
def test_fetch_requires_exactly_one_source(params):
    from myrmidon.engines.structure.tools_structure import FetchPdbParams

    with pytest.raises(ValueError, match='exactly one'):
        FetchPdbParams(**params)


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


def test_a_coordinated_metal_is_stated_with_the_atom_it_sits_by(ws_ctx):
    sel = _select(ws_ctx, _with_zinc(ws_ctx), chains=["A"])
    assert sel.system_profile["metal_shells"] == ["A:ZN201: A:HIS15 NE2 2.10"]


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


#: the dictionary's JZ4 one proton above its filled valences
PROTONATED_JZ4 = {"JZ4": ("2-propylphenol, protonated", "C9 H13 O", 1)}
#: a serine of the kept chain whose hydroxyl stands 2.84 A from the excerpt's JZ4 oxygen
SERINE_BY_LIGAND = ("ATOM    999  OG  SER A  99      23.412 -23.536  -1.500  1.00 10.00"
                    "           O  \n")


def _stated(sel):
    """The one choice a selection of one ligand copy states."""
    (choice,) = sel.choices_stated
    return choice


def test_two_ways_of_adding_hydrogens_that_give_one_state_are_one_candidate(ws_ctx):
    """Every valence filled and the pH model give the excerpt's JZ4 twelve hydrogens at 0."""
    (candidate,) = _stated(_select(ws_ctx, chains=["A"], ligand="JZ4")).candidates
    assert len(candidate.obtained_by) == 2


def test_a_ligand_of_one_possible_state_is_stated_with_one_candidate(ws_ctx):
    sel = _select(ws_ctx, chains=["A"], ligand="JZ4")
    choice = _stated(sel)
    assert (choice.about, [c.key for c in choice.candidates]) == (
        sel.artifacts[1].path, ["C9H12O charge 0"])


def test_a_ligand_of_two_possible_states_is_stated_with_both(ws_ctx, monkeypatch):
    _dictionary(monkeypatch, PROTONATED_JZ4)
    choice = _stated(_select(ws_ctx, chains=["A"], ligand="JZ4"))
    assert [c.key for c in choice.candidates] == ["C9H13O charge +1", "C9H12O charge 0"]


#: an amidine's heavy atoms and the hydrogens on each with every valence filled, and the
#: states a proton on either nitrogen gives
AMIDINE = {"C1": "C", "N1": "N", "N2": "N"}
FILLED = {"hydrogens": 4, "charge": 0, "attached": {"C1": 1, "N1": 1, "N2": 2}}


def _states(at_ph: dict, reference: dict | None = None):
    from myrmidon.knowledge.databases import candidate_states

    return candidate_states(AMIDINE, reference, FILLED, at_ph)["candidates"]


def test_a_candidate_is_labelled_by_its_formula_charge_and_protonated_atom():
    cation = {"ph": 7.4, "hydrogens": 5, "charge": 1,
              "attached": {"C1": 1, "N1": 2, "N2": 2}}
    assert [(c.key, c.label) for c in _states(cation)] == [
        ("CH4N2 charge 0", "neutral: CH4N2, net charge 0"),
        ("CH5N2 charge +1, H on N1",
         "one more hydrogen, on nitrogen N1: CH5N2, net charge +1")]


def test_two_states_of_one_formula_and_charge_have_different_keys():
    """A tautomer: the dictionary draws the hydrogens on the other nitrogen."""
    drawn = {"formula": "C H4 N2", "hydrogens": 4, "reference_charge": 0,
             "attached": {"C1": 1, "N1": 2, "N2": 1}}
    unread = {"ph": 7.4, "hydrogens": None, "charge": None}
    assert [c.key for c in _states(unread, drawn)] == [
        "CH4N2 charge 0, H on N1, H off N2", "CH4N2 charge 0"]


def test_a_selection_states_the_deposited_contacts_as_facts(ws_ctx, monkeypatch):
    _dictionary(monkeypatch, PROTONATED_JZ4)
    text = EXCERPT.replace("HETATM 1366", SERINE_BY_LIGAND + "HETATM 1366", 1)
    sel = _select(ws_ctx, structure=_deposit(ws_ctx, text), chains=["A"], ligand="JZ4")
    (facts,) = [f.details for f in sel.findings if f.id == "LIGAND_STATE_FACTS"]
    assert (facts["states"], [(c["ligand_atom"], c["partner"], c["kept"])
                              for c in facts["pocket_contacts"]]) == (
        ["C9H13O charge +1", "C9H12O charge 0"], [("OAB", "A:SER99:OG", True)])


def test_a_selection_whose_two_computed_ways_gave_a_form_states_a_complete_choice(ws_ctx):
    assert _stated(_select(ws_ctx, chains=["A"], ligand="JZ4")).complete


def test_a_selection_with_no_engine_to_place_hydrogens_states_an_incomplete_choice(
        ws_ctx, monkeypatch):
    monkeypatch.setattr("myrmidon.engines.structure.tools_structure.adapter_with",
                        lambda name: None)
    assert not _stated(_select(ws_ctx, chains=["A"], ligand="JZ4")).complete


def test_the_states_of_a_ligand_are_not_written_beside_its_file(ws_ctx):
    import json

    sel = _select(ws_ctx, chains=["A"], ligand="JZ4")
    beside = ws_ctx.workspace.resolve(sel.artifacts[1].path)
    record = json.loads(beside.with_name(beside.name + ".myrmidon.json").read_text())
    assert sorted(record["state"]) == ["deposited", "pocket_contacts"]


def test_ligand_read_findings_reach_the_selection_result():
    from myrmidon.engines.reading import Unread
    from myrmidon.engines.structure.tools_structure import _ligand_findings

    lig = {"label": "A:LIG1", "heavy_atoms": 1, "ccd_heavy_atoms": 1, "hydrogens": 1,
           "state": {"deposited": {"heavy_atoms": 1, "hydrogens": 1}},
           "choice": {"candidates": (), "facts": (), "complete": False},
           "findings": [Unread("valence_form", 1, "row", "unavailable")
                                       .finding("ligand.pdb").model_dump(mode="json")]}
    assert [f.details["section"] for f in _ligand_findings([lig])
            if f.id == "READER_DATA_UNREAD"] == ["valence_form"]


def test_structure_selection_refusal_keeps_unread_metadata(ws_ctx, monkeypatch):
    import gemmi

    from myrmidon.core.tool import REGISTRY

    stage = ws_ctx.workspace.stage("input")
    path = stage / "empty.pdb"
    path.write_text("END\n")

    def unread(*args):
        raise ValueError("invalid header")

    monkeypatch.setattr(gemmi, "read_structure", unread)
    obs = REGISTRY.call("structure_select", ws_ctx,
                        {"structure": "01_input/empty.pdb", "chains": ["A"]})
    assert not obs.ok
    assert any(f.id == "READER_DATA_UNREAD" and f.details["file"] == str(path)
               for f in obs.findings)


def test_successful_selection_keeps_unread_metadata(ws_ctx, monkeypatch):
    import gemmi

    def unread(*args):
        raise ValueError("invalid header")

    monkeypatch.setattr(gemmi, "read_structure", unread)
    obs = _select(ws_ctx, chains=["A"], ligand="JZ4")
    assert obs.ok, obs.summary
    assert any(f.id == "READER_DATA_UNREAD" and f.details["reason"] == "invalid header"
               for f in obs.findings)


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


def test_fetch_retains_structure_preparation_evidence(fetched):
    assert fetched.result is not None
    assert fetched.result.phase == 'fetched'
    assert fetched.result.chains == fetched.chains
    assert fetched.result.n_atoms == fetched.n_atoms
