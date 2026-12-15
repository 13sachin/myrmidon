---
name: ligand-parametrization
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I choose the ligand state and parametrize it?"
  myrmidon-uses: ""
---
# Ligand parametrization

`ligand_parametrize` runs once per organic species in the state it is given; its fields and
charge controls are in its schema. A metal centre or a heme is refused: its parameters come
from outside.

## The chemical state

### Researcher choices for the ligand

- ligand copies, each ligand's state, charge and charge method

```text
lookup (CCD, PubChem)          ──► the compound's graph, formula and reference charge
protonation and tautomer at    ──► from the literature or the researcher; ambiguous (a pKa
  the study's pH                   near the pH, a tautomer the pocket may pick) → ask them
ligand_parametrize             ──► smiles (with a .pdb) or a bonded .sdf/.mol2, net_charge,
                                   by/said where the researcher named it, basis
```

- The dictionary's drawing is one form of the compound, not its state in this system.
- Contacts, neutrality or geometry never decide a protonation; a distance is no evidence.
- `ph` asks Dimorphite-DL to protonate the SMILES given; several states at that pH are the
  researcher's to choose among.
- A bonded file of the molecule is one the researcher supplies, never one built to pass a
  refusal.
- `basis` records what the state rests on (events, files, cited sources).

## Charges

```text
an open shell                          ──► the multiplicity is the researcher's
custom sqm keywords (`charge_keywords`) ──► they replace the default string: state every
                                            setting the calculation needs
```

## Before the build

- Each species' net charge and hydrogens go into the report with whose decision it was.
- The .itp, structure and restraints of each species are `system_build`'s `ligands` entries.
- A ligand that will be quantum in QM/MM keeps the same state there: its topology charges sum
  to the QM charge `protocol_write` reads for its region.
