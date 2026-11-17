# A dictionary entry and a deposited ligand

Ibuprofen as the wwPDB Chemical Component Dictionary states it, and one copy of it as a
deposit resolves it (heavy atoms only), with what Open Babel 3.2.1 made of it.

| file | how it was made |
|---|---|
| `IBP.cif` | `curl -o IBP.cif https://files.rcsb.org/ligands/view/IBP.cif` |
| `ibp_2bxg_A2001.pdb` | the `HETATM` records of residue IBP A2001 of `https://files.rcsb.org/download/2BXG.pdb`, then `END` |
| `ibp_obabel_h.pdb` | `obabel IBP_bonds.sdf -O ibp_obabel_h.pdb -h`, where `IBP_bonds.sdf` is `engines.structure.protonation.bonded_sdf` of the deposited copy and the entry's `knowledge.databases.ccd_table` |
| `ibp_obabel_p7.4.pdb` | `obabel IBP_bonds.sdf -O ibp_obabel_p7.4.pdb -p 7.4`, from the same `IBP_bonds.sdf`: the carboxylate's oxygen written `O1-` in columns 77-80 |
