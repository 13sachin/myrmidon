# Ligand parametrization

`ligand_parametrize` runs once per organic species; its fields and charge controls are in its
schema, and how a waiting state is put to the researcher is the guidance's. A metal centre or
a heme is refused: its parameters come from outside.

## The chemical state

- The net charge and hydrogen count of the state taken are the harness's reading of that
  state; contacts, neutrality or geometry never rank one state over another.
- A state outside those computed is the researcher's, stated with its net charge and where
  its hydrogens come from (a SMILES with `from_smiles`).
- A bonded file of the molecule (`present`) is one the researcher supplies, never one built to
  pass a refusal.
- `basis` records what the state rests on (events, files, cited sources); it settles nothing.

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
  to the QM charge `mandate_write` proposes.
