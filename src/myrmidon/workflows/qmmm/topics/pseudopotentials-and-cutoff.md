---
name: pseudopotentials-and-cutoff
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I choose pseudopotentials and a plane-wave cutoff?"
  myrmidon-uses: "covalent-qmmm-boundary"
---
# Pseudopotentials and cutoff

The QM Hamiltonian of a coupled stage (`hamiltonian.qm`) names a functional, one file per
element, each element's LMAX and the plane-wave cutoff. Nothing is guessed from a family
name; a preset such as `blyp_mt` names its elements' files (H, C, N, O).

## Read the files first

Inspect candidate files with `catalog_lookup` (`kind="pseudopotential"`), which reads the
installed potential library directly and returns each file's element, valence `ZV`,
`xc_code` and matching functionals, format (`numeric` or `goedecker`) and angular-momentum
channels; no `[sandbox] read` entry is needed. `file_read` remains an optional fallback for a
custom potential file placed inside the study directory.

| Header | Holds |
|---|---|
| `&ATOM` | Z, the valence ZV, the XC code the file was generated with, its TYPE: norm-conserving numeric (Troullier-Martins) or Goedecker |
| numeric `&POTENTIAL` row | `r`, then one column per channel, S first |

`protocol_write` reads every chosen file and refuses what CPMD would not run, naming the
file's channels and XC.

## Rules

| Field | Rule |
|---|---|
| `pseudopotential_species` | each element's file |
| XC | the files' XC is the `functional`'s: BLYP potentials with BLYP. A deliberate mismatch (a benchmark) is the researcher's: a mandate lock targeting the code the refusal names, keys `functional` and each file with its sha256 |
| `pseudopotential_lmax` | S for hydrogen; P for first- and second-row main-group atoms and for a magnesium file with 2s2p semicore states (ZV=10); D for a 3d transition metal such as zinc |
| channels | a numeric file cannot run past its columns; a Goedecker file's header fixes its own LMAX |
| `pseudopotential_boundaries` | a cap's file at a cut bond: `skill_lookup(topic="covalent-qmmm-boundary")` |

## When a convergence check is owed

```text
a potential is semicore (ZV above its outer shell, as magnesium at ZV=10),
Goedecker, or of a transition metal
   or the cutoff or the padding is not the preset's
  ──► before dynamics: one `single_point_calculation` stage per candidate
      `hamiltonian.qm.cutoff_ry`, and one per `qm_region.padding_nm`
      (`scan` runs over frames only)
  ──► compare their energies and forces before the dynamics' values are set
```

- The QM cell's vacuum is read from the partition (`min_vacuum_bohr`, `qm_cell_bohr`), never
  estimated.
- A value a method card sources holds for the systems it was `validated_on`; for another
  class it is a proposal with that limit stated.
