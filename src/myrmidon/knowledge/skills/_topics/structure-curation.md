---
name: structure-curation
metadata:
  myrmidon-kind: method
  myrmidon-question: "What do I keep or change in a deposited structure?"
  myrmidon-uses: ""
---
# Structure curation

A deposit becomes the macromolecule, one file per ligand copy, and what is discarded, through
`structure_select` (its fields are in its schema). Every state below is the researcher's; the
harness reads it and never infers chemistry from geometry. Name in the report what was built, kept or changed.

## Read what it returns

- each ligand copy's file with the chemical dictionary's and PubChem's facts of it;
- the histidines, the metals and what binds them, the crystallisation pH;
- `histidine_contacts` (what lies nearest each ND1 and NE2), `carboxylate_pairs`
  (aspartate and glutamate oxygens close to each other) and `bridging_waters` (each
  crystal water between a ligand or metal and the polymer, by its label): deposited
  distances, stated to the researcher as they are and never read as a state;
- the counts of what was discarded.

## Decisions it surfaces

### Researcher choices for the deposit

- chains
- a residue's protonation; every mutation

```text
a histidine near a metal or in the active site  ──► its tautomer is the researcher's, a
                                                    rename in `mutations`
an aspartate or glutamate whose state matters   ──► the researcher's, at the specified pH
a gap in a chain the question involves          ──► `split_at_gaps`, or a model built outside:
                                                    the researcher's; nothing is modelled in
a structural metal                              ──► `keep`; a parametrised centre is not
                                                    `ligand_parametrize`'s (it refuses one)
crystal waters in a pocket                      ──► `keep` takes each by its label
                                                    (`"A:HOH416"`) or all by name (`"HOH"`);
                                                    the rest are discarded
a residue missing side-chain atoms              ──► pdb2gmx refuses it: `build_missing_atoms`
                                                    lists each one built
```

Before a rename in `mutations` (a tautomer, a protonated carboxylate, a cysteine state, a
terminus), query the target force field's exact residue building-block names with
`catalog_lookup` (`kind="forcefield"`) rather than guessing residue codes.

After `system_build`, read what pdb2gmx decided by itself (tautomers, disulfides, termini)
against what the researcher stated.
