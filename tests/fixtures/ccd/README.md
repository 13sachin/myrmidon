# A dictionary entry and a deposited ligand

Ibuprofen as the wwPDB Chemical Component Dictionary states it, and one copy of it as a
deposit resolves it (heavy atoms only), with what Open Babel 3.2.1 made of it.

| file | how it was made |
|---|---|
| `IBP.cif` | `curl -o IBP.cif https://files.rcsb.org/ligands/view/IBP.cif` |
| `ibp_2bxg_A2001.pdb` | the `HETATM` records of residue IBP A2001 of `https://files.rcsb.org/download/2BXG.pdb`, then `END` |
| `ibp_obabel_h.pdb` | `obabel IBP_bonds.sdf -O ibp_obabel_h.pdb -h`, where `IBP_bonds.sdf` is `engines.structure.protonation.bonded_sdf` of the deposited copy and the entry's `knowledge.databases.ccd_table` |
| `ibp_obabel_p7.4.pdb` | `obabel IBP_bonds.sdf -O ibp_obabel_p7.4.pdb -p 7.4`, from the same `IBP_bonds.sdf`: the carboxylate's oxygen written `O1-` in columns 77-80 |

## JQ1 and imidazole

| file | how it was made |
|---|---|
| `JQ1.cif` | `curl -o JQ1.cif https://files.rcsb.org/ligands/view/JQ1.cif` (the dictionary draws JQ1 as a cation, charge +1, a hydrogen on `NAP`) |
| `jq1_3mxf_A1.pdb` | the heavy atoms of JQ1 A1 of `https://files.rcsb.org/download/3MXF.pdb`, as `structure_select` writes the copy |
| `IMD.cif` | `curl -o IMD.cif https://files.rcsb.org/ligands/view/IMD.cif` (imidazolium, charge +1) |
| `imd_model.pdb` | the heavy atoms of `IMD.cif` at its model coordinates (`_chem_comp_atom.model_Cartn_*`), written with `engines.structure.prepare.pdb_atom_line` |
| `JZ4.cif` | `curl -o JZ4.cif https://files.rcsb.org/ligands/view/JZ4.cif` (2-propylphenol, charge 0) |
| `BEZ.cif`, `DIF.cif`, `PEP.cif` | `curl -o <CODE>.cif https://files.rcsb.org/ligands/view/<CODE>.cif` (benzoic acid, diclofenac, phosphoenolpyruvate) |
| `bez_model.pdb`, `dif_model.pdb`, `pep_model.pdb` | the heavy atoms of each entry at its model coordinates, written as `imd_model.pdb` is |
