# Structure curation

A deposit becomes the macromolecule, one file per ligand copy, and what is discarded, through
`structure_select`. Every state below is the researcher's; the harness reads it and never
infers chemistry from geometry. Name in the report what was built, kept or changed.

## What `structure_select` takes

| Concern | Field | Rule |
|---|---|---|
| Chains | `chains` | the polymer chains kept, as the deposit names them |
| Ligand copies | `ligand` (+ `ligand_chain`, `ligand_resid`) or `ligands` | one copy, or every copy of each name in the kept chains (a cofactor and a substrate, one cofactor per chain) |
| Metals, crystal waters | `keep` | residue names kept after TER as chains of their own; every other HETATM residue is discarded and counted |
| Alternate locations | `altloc` | the one kept where atoms have more than one |
| Missing residues | `split_at_gaps` | a chain end at each gap the deposit's missing-residue records support; nothing is modelled into the gap and no cap is added |
| Missing side-chain atoms | `build_missing_atoms` | built from the residue's template, each listed; pdb2gmx refuses a residue without them |
| Protonation | `mutations` | a rename, `A:HIS64->HIE`, `A:ASP25->ASH`, which pdb2gmx then keeps |
| Mutation | `mutations` | `A:LEU99->ALA`: the side chain is built |

## What it returns, and what to read

- each ligand copy's file with the chemical dictionary's and PubChem's facts of it;
- the histidines, the metals and what binds them, the crystallisation pH;
- the counts of what was discarded.

## Decisions it surfaces

```text
a histidine near a metal or in the active site  ──► its tautomer is the researcher's
an aspartate or glutamate whose state matters   ──► the researcher's, at the study's pH
a gap in a chain the question involves          ──► split, or a model built outside, the researcher's
a structural metal                              ──► `keep`, then a parametrised centre is not
                                                    `ligand_parametrize`'s (it refuses one)
crystal waters in a pocket                      ──► `keep` names them, or they are discarded
```

After `system_build`, read what pdb2gmx decided by itself (tautomers, disulfides, termini)
against what the researcher stated.
