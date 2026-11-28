# Recorded ligand parametrisation

The JZ4 ligand of the 3HTB excerpt as `structure_select` writes it, given hydrogens and
AM1-BCC charges on a login node: Open Babel 3.2.1 and acpype 2023.10.27 (AmberTools).

| file | command |
|---|---|
| `jz4_obabel_h.pdb` | `obabel JZ4_input.pdb -O JZ4_h.pdb -h` |
| `jz4_gaff2_bcc.itp`, `jz4_GMX.gro`, `jz4_GMX.top`, `posre_jz4.itp`, `jz4_sqm.out` | what `acpype -i JZ4_h.pdb -b JZ4 -c bcc -a gaff2 -n 0 -o gmx` wrote in `JZ4.acpype/` (`JZ4_GMX.itp`, `JZ4_GMX.gro`, `JZ4_GMX.top`, `posre_JZ4.itp`, `sqm.out`) |

## JQ1 of 3MXF: a fragmented and an intact topology

The deposited JQ1 of 3MXF (heavy atoms) parametrised with acpype 2023.10.27 (AmberTools,
`-c bcc -a gaff2`), each from the `JQ1_h.pdb` the harness wrote beside it.

| file | how it was made |
|---|---|
| `jq1_fragmented_GMX.itp` | `acpype -i JQ1_h.pdb -b JQ1 -c bcc -a gaff2 -n 1 -o gmx`, where `JQ1_h.pdb` holds the dictionary's 26 hydrogens fitted onto the deposit and no `CONECT` records: antechamber guessed the bonds from distances and left the two *tert*-butyl methyls `CAE` and `CAF` unbonded (57 atoms, 58 bonds, pieces of 49, 4 and 4 atoms) |
| `jq1_intact_GMX.itp` | `acpype -i JQ1_h.pdb -b JQ1 -c bcc -a gaff2 -n 0 -o gmx`, where `JQ1_h.pdb` holds Open Babel's hydrogens by valence (56 atoms, 59 bonds, one piece) |
| `jq1_cation_obabel.mol2` | `obabel JQ1_h.sdf -O JQ1_h.obabel.mol2` (Open Babel 3.2.1), where `JQ1_h.sdf` is what `engines.structure.protonation.write_bonded` writes for `with_hydrogens(state_mol(ccd_rdkit_mol(JQ1.cif), jq1_3mxf_A1.pdb, entry))`: the dictionary's cation at the deposited coordinates, 57 atoms and 60 bonds |

## JZ4 through a bonded mol2

The JZ4 of the 3HTB excerpt as the dictionary draws it, laid on the deposit and handed to
acpype as a bonded mol2: Open Babel 3.2.1, acpype 2023.10.27 (AmberTools).

| file | how it was made |
|---|---|
| `jz4_deposit.pdb` | the `JZ4` HETATM records of `3htb_excerpt.pdb`, then `END` |
| `jz4_dictionary_obabel.mol2` | `obabel JZ4_h.sdf -O JZ4_h.obabel.mol2`, where `JZ4_h.sdf` is what `engines.structure.protonation.write_bonded` writes for `with_hydrogens(state_mol(ccd_rdkit_mol(JZ4.cif), jz4_deposit.pdb, entry))` (22 atoms) |
| `jz4_radical_obabel.mol2` | `obabel JZ4_h.sdf -O JZ4_h.obabel.mol2`, where `JZ4_h.sdf` is what `write_bonded` writes for `with_hydrogens(state_mol(Chem.MolFromSmiles("CC[CH]c1ccccc1O"), jz4_deposit.pdb, entry))`: the phenol with a radical on its benzylic carbon, 21 atoms |
| `jz4_dictionary_acpype.out` | `acpype -i JZ4_h.mol2 -b JZ4 -c bcc -a gaff2 -n 0 -o gmx` (stdout and stderr), on the `JZ4_h.mol2` that `write_bonded` wrote |
| `jz4_dictionary_GMX.itp`, `jz4_dictionary_GMX.gro`, `jz4_dictionary_GMX.top`, `posre_jz4_dictionary.itp`, `jz4_dictionary_sqm.out` | what `acpype -i JZ4_h.pdb -b JZ4 -c bcc -a gaff2 -n 0 -o gmx` wrote in `JZ4.acpype/` (`JZ4_GMX.itp`, `JZ4_GMX.gro`, `JZ4_GMX.top`, `posre_JZ4.itp`, `sqm.out`) |
