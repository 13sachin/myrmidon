# Ligand parametrization

`ligand_parametrize` runs once per organic species (acpype: GAFF2/GAFF atom types, AM1-BCC or
Gasteiger charges) and writes coordinates, the .itp, a topology and heavy-atom restraints. A
metal centre or a heme is refused: its parameters come from outside.

## The chemical state

```text
no state given
  ├─ one state computed, or Dimorphite-DL's        ──► taken, recorded with by='protocol'
  └─ none, several, or no compound record          ──► the call waits: put its question to
                                                       the researcher as worded, every state
researcher named a state (goal or answer)          ──► state=<key>, by='researcher', said=<words>
a state outside those computed                     ──► net_charge and hydrogens
                                                       (from_record, from_smiles with smiles,
                                                       from_dictionary, add_at_ph with ph)
```

- A deposited copy is one of `structure_select`'s ligand files (heavy atoms); a bonded .sdf or
  .mol2 states its own bonds and charges.
- The net charge and hydrogen count of the state taken are the harness's reading of that
  state; contacts, neutrality or geometry never rank one state over another.
- `basis` records what the state rests on (events, files, cited sources); it settles nothing.

## Force field and charge controls

| Field | Use |
|---|---|
| `atom_types` | the atom-type family |
| `charge_method` | `bcc` (AM1-BCC from an AM1 calculation) or `gas` (Gasteiger) |
| `multiplicity` | the spin multiplicity passed to the charge calculation; an open shell is the researcher's |
| `charge_keywords` | sqm keywords passed through `-k`; they replace the default string, so state every setting the calculation needs |
| `name` | the molecule and residue name in the topology |
| `restraint_fc` | the force constant of the heavy-atom restraints |

## Before the build

- Each species' net charge and hydrogens go into the report with whose decision it was.
- The .itp, structure and restraints of each species are `system_build`'s `ligands` entries.
- A ligand that will be quantum in QM/MM keeps the same state there: its topology charges sum
  to the QM charge `mandate_write` proposes.
