# Interactive topology preparation

Recorded from GROMACS 2021.6, double precision MPI build, on a login node. No
simulation was run. The command exited 0 and wrote 638 atoms and a topology.

```sh
gmx_mpi_d pdb2gmx -f two_chains.pdb -o processed.gro -p processed.top -i posre.itp -ff charmm27 -water tip3p -ignh -ter -ss -merge interactive
```

`session.txt` is the full combined terminal output, including echoed answers.
Only the terminal recorder's start/end wrappers, CR line endings, installation
prefix (`/opt/gromacs`) and working directory (`/work`) were normalized.
`answers.txt` holds answers in order: merge the chains, accept the disulfide,
NH3+/COO- on the first chain, NH2/COOH on the second.

`two_chains.pdb` is a synthetic parser input, not a study structure: two copies
of `../../structure/1hel_excerpt.pdb`. The second copy has chain B and is rotated
180 degrees around the z axis through the first SG, then translated 2.05 A in x;
the two SG atoms are 2.05 A apart. Atom serials are sequential. This exercises
inter-chain disulfide selection, chain merging, and two different sets of termini.
The repeated residue numbers deliberately require chain identity to be retained.

`processed.gro`, `processed.top`, and `posre.itp` are the generated files.
User/host names in their generated headers were also made neutral.
