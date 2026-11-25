# Topologies with an insertion code in the residue column

Three residues of trypsin, `ALA 183`, `GLY 184A`, `TYR 184` (chain A of
`https://files.rcsb.org/download/3PTB.pdb`, the `ATOM` records of residues 183 to 184 with
altloc blank or `A`), as GROMACS 2021.6 writes them. `pdb2gmx` keeps the insertion code in
the `[ atoms ]` residue column (`184A`); MiMiCPy 0.3.0 reads that column with `int()`.

| file | how it was made |
|---|---|
| `processed_Protein_chain_A.itp` | the three residues, then a copy of them as chain B shifted 30 Å along x: `gmx pdb2gmx -f two_chains.pdb -o processed.gro -p processed.top -i posre.itp -ff amber99sb-ildn -water tip3p -ignh`; chain A's molecule file |
| `two_chains.top` | the same system: `gmx editconf -f processed.gro -o boxed.gro -d 1.0`, then `gmx grompp -f pp.mdp -c boxed.gro -p processed.top -pp two_chains.top -maxwarn 99` with `pp.mdp` holding `integrator = steep` and `nsteps = 0` |
| `waters.top` | the three residues and the first two `HOH` of the deposit, through the same three commands |

The header comment `pdb2gmx` writes (user, host, date, executable and working directory,
command line) is removed from each file; nothing else is changed.
