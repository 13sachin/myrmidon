"""Ligands parametrised by the real Open Babel and acpype, each through the bonded mol2 the
harness writes, and held by the topology gate to the molecule it handed over.

The dictionary entries and deposits are fixtures (tests/fixtures/ccd/README.md); the
compound records are written beside each deposit as a selection writes PubChem's answer, so
no network is asked. Runs in a few minutes on one core: the charges are computed in the
session.
"""

import json
import shutil
from pathlib import Path

import gemmi
import pytest

from myrmidon.config import MyrmidonConfig
from myrmidon.core.tool import REGISTRY, ToolContext
from myrmidon.engines.discovery import discover
from myrmidon.knowledge.databases import ccd_table

CONFIG = MyrmidonConfig.load()
CCD = Path(__file__).parent.parent / "fixtures" / "ccd"

pytestmark = [pytest.mark.acpype, pytest.mark.timeout(1200)]

#: (+)-JQ1, benzoic acid, diclofenac and phosphoenolpyruvate as PubChem registers them
RECORDS = {
    "JQ1": ("CC1=C(SC2=C1C(=N[C@H](C3=NN=C(N32)C)CC(=O)OC(C)(C)C)C4=CC=C(C=C4)Cl)C", 0),
    "BEZ": ("C1=CC=C(C=C1)C(=O)O", 0),
    "DIF": ("C1=CC=C(C(=C1)CC(=O)O)NC2=C(C=CC=C2Cl)Cl", 0),
    "PEP": ("C=C(C(=O)O)OP(=O)(O)O", 0),
}

# (residue code, its deposit, how the state is given, its net charge, the charge method,
# the atoms and bonds acpype writes): neutral JQ1 from its compound record; the dictionary's
# JQ1 cation; benzoate as Dimorphite-DL gives it at pH 7.4; neutral diclofenac, two
# chlorines on an aromatic ring; phosphoenolpyruvate with its three acidic groups ionised
LIGANDS = [
    ("JQ1", "jq1_3mxf_A1.pdb", {"hydrogens": "from_record"}, 0, "bcc", 56, 59),
    ("JQ1", "jq1_3mxf_A1.pdb", {"hydrogens": "from_dictionary"}, 1, "bcc", 57, 60),
    ("BEZ", "bez_model.pdb", {"hydrogens": "add_at_ph", "ph": 7.4}, -1, "bcc", 14, 14),
    ("DIF", "dif_model.pdb", {"hydrogens": "from_record"}, 0, "gas", 30, 31),
    ("PEP", "pep_model.pdb", {"hydrogens": "from_smiles",
                              "smiles": "C=C(C(=O)[O-])OP(=O)([O-])[O-]"}, -3, "bcc", 12, 11),
]


@pytest.fixture
def ligand_ctx(tmp_path):
    import myrmidon.tools as basic

    basic.register_all()
    config = CONFIG.model_copy(update={"studies_root": tmp_path / "workspaces"})
    ctx = ToolContext(config=config, engines=discover(config))
    if not ctx.engines.get("acpype") or not ctx.engines["acpype"].available:
        pytest.skip("acpype is not here")
    REGISTRY.call("study_create", ctx, {"name": "ligands", "description": "integration test"})
    return ctx


@pytest.mark.parametrize("code, deposit, state, net_charge, method, atoms, bonds", LIGANDS)
def test_a_ligand_passes_the_topology_gate_against_the_bonded_file_acpype_read(
        ligand_ctx, code, deposit, state, net_charge, method, atoms, bonds):
    from myrmidon.engines.gromacs.itp import connectivity, itp_rows
    from myrmidon.engines.gromacs.ligand import parametrize_ligand
    from myrmidon.execution.tools_ligand import LigandParams

    ws = ligand_ctx.workspace
    source = ws.stage("select") / f"{code}_A1.pdb"
    shutil.copy(CCD / deposit, source)
    text = (CCD / f"{code}.cif").read_text()
    block = gemmi.cif.read_string(text).sole_block()
    entry = {**ccd_table(text), "formula": block.find_value("_chem_comp.formula").strip('"'),
             "reference_charge": int(block.find_value("_chem_comp.pdbx_formal_charge"))}
    smiles, charge = RECORDS[code]
    source.with_name(source.name + ".myrmidon.json").write_text(json.dumps(
        {"ccd": entry, "compound_record": {"cid": 0, "smiles": smiles, "charge": charge}}))
    made = parametrize_ligand(ligand_ctx, LigandParams(
        structure=ws.relpath(source), net_charge=net_charge, atom_types="gaff2",
        charge_method=method, name=code, walltime_min=1, **state))
    itp = next(a for a in made.artifacts if a.role == "itp") if made.ok else None
    written = ws.resolve(itp.path).read_text() if itp else ""
    pairs, _ = connectivity((s, f) for m, s, f in itp_rows(written) if m is not None)
    assert (made.ok, [f.id for f in made.findings if f.id == "LIGAND_GRAPH_NOT_CHECKED"],
            made.net_charge, made.n_atoms, len(pairs)) == (
                True, [], pytest.approx(net_charge, abs=1e-3), atoms, bonds), made.summary
