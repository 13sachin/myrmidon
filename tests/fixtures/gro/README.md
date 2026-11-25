# GROMACS coordinate files

| file | how it was made |
|---|---|
| `brd4_cut.gro` | rows 1–11 (the first residue) and 2178–2183 (two waters) of a solvated BRD4–ligand complex's `production.gro` as GROMACS 2021.6 `mdrun` wrote it (velocities, nine-field dodecahedron box), with the count line set to 17: `awk 'NR>=3 && NR<=13' production.gro; sed -n '2180,2185p' production.gro`, then the source's title, count and box lines around them. sha256 `0d0a888da87b14a63ab2c26b67b53247bc475e443d21db4f0576cb27c7af6335` |
