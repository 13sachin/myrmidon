`peptide.pdb` contains ASN and LEU from the existing single-model protein fixture,
with the 35 original atom records permuted to interleave hydrogens and put N third.

`acetone.mol2` and `ethanol.mol2` are explicit, neutral bonded molecules made with
RDKit (SMILES `CC(=O)C` and `CCO`, H addition, seed 73, UFF optimisation, translation
by 10 Å in every direction, then acetone by a further 5 Å along x). Atom names
were assigned before permuting the rows. The bonds retain their original
endpoints. These are inputs for gas-charge parametrisation.

`copies.pdb` contains two copies of acetone's heavy atoms, in C1 C2 O1 C3 order,
with explicit CONECT records. Serial numbers are 41–44 and 81–84; the second copy
is translated by (6, 6, 6) Å. `pose.pdb` contains the translated heavy atoms in
C3 O1 C2 C1 order, serials 81–84. Coordinates are rounded to PDB precision. Both
PDBs include the first ASN residue of the existing protein fixture, appended as
residue 35 for chain selection.

The tests construct small GRO and topology replays from these inputs. Expected
rows are fixed by the input files and the specified operations. Queries use
one-based rows or topology molecule/copy/atom names (`SOL#1 OW`, `NA#1 NA`,
`LIG#1 C1`); protein names include the chain and residue. Placement requests the
position or parameter origin separately with `origin`.

The simulated hydrogen-addition conversion copies the passed bonded SDF rows.
The peptide topology is for row accounting only, with placeholder bonds.
