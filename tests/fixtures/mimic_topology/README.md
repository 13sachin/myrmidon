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

## The MiMiC view's preprocessing (`tests/unit/engines/mimic/test_view.py`)

The protein of `tests/fixtures/awkward_system/1kli_excerpt.pdb` (its `HETATM` records left
out): chain L residues 140 to 144 and chain H residues 182 to 195, with `GLY 184A` and
`SER 188A`. GROMACS 2021.6 (double precision), in an empty directory:

```bash
grep -v '^HETATM' 1kli_excerpt.pdb > protein.pdb
gmx pdb2gmx -f protein.pdb -o processed.gro -p topol.top -i posre.itp -ff amber99sb-ildn -water tip3p -ignh
gmx editconf -f processed.gro -o boxed.gro -d 1.0
printf 'integrator = steep\nnsteps = 0\n' > pp.mdp
gmx grompp -f pp.mdp -c boxed.gro -p topol.top -pp topol.pp.top -o pp.tpr -maxwarn 99
# topol.top with one include added after the chain topologies, for a file grompp cannot find
sed 's|#include "topol_Protein_chain_H.itp"|&\n#include "topol_Protein_chain_X.itp"|' topol.top > missing_include.top
gmx grompp -f pp.mdp -c boxed.gro -p missing_include.top -pp missing.pp.top -o missing.tpr -maxwarn 99 2> missing_include.err   # exit 1
```

| file | from | sha256 |
|---|---|---|
| `awkward.top` | `topol.top` | `900670bbae661390…` |
| `topol_Protein_chain_L.itp`, `topol_Protein_chain_H.itp` | `pdb2gmx` | `5e2c379d7cf1185d…`, `821a226cd25558fd…` |
| `posre_Protein_chain_L.itp`, `posre_Protein_chain_H.itp` | `pdb2gmx` | `55f43a9d7da512bb…`, `6a9e38abc862de88…` |
| `awkward.gro` | `boxed.gro`, 303 atoms | `ce06ea9a026faf4c…` |
| `awkward.pp.top` | `topol.pp.top`: `184A` and `188A` kept in the residue column | `dad90c09874c2308…` |
| `missing_include.top` | the `sed` line | `ad05e8be5fcfc0cc…` |
| `missing_include.err` | grompp's stderr from its first `NOTE` on, exit code 1 | `d74e9cfaf0ba7b57…` |

The header comment `pdb2gmx` writes (user, host, date, executable and working directory,
command line) is removed from each file and from each place `-pp` copied it; grompp's
stderr is kept from its first `NOTE` (the banner above it names the executable and the
working directory). Nothing else is changed.
