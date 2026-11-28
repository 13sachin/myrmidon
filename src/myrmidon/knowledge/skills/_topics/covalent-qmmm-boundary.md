# Covalent QM/MM boundary

A QM region that cuts a covalent bond needs an established boundary treatment. Selecting a
side chain alone supplies neither boundary pseudopotentials nor a physical charge; whether a
cut is acceptable, and its treatment, are the researcher's.

## Supported: a C–C cut

| Piece | Rule |
|---|---|
| declaration | every core-to-outside bond is declared in `qm_region.boundaries`, by original core and cap atoms with `{of, residue, name}` |
| cap | the classical-side carbon, added once by `add-bound`; the harness places no link atom |
| cap potential | a monovalent carbon cap (valence one, such as `C_CAP_BLYP_KOMIN`) in `pseudopotential_boundaries` |
| core carbons | keep their valence-four file |
| connectivity | the source topology's bonds are verified, not read off geometry |

## Charge

- Charge and multiplicity are stated explicitly.
- Preparation reports the MM charge remaining in each affected residue. It neither
  redistributes that charge nor rounds it into the QM charge: what to do with the remainder is
  the researcher's, stated in the mandate.

## Expert regions

A cut through a residue, or any region the stage's `qm_region.components` cannot express, is
the `qm_region` tool first, with the researcher's `selections` (`add`, `add-bound`, `delete`;
`resid` reads the topology's residue column). `stage_prepare` then reads that partition.
Review its command resolutions and numbering findings.

## Stop

```text
a boundary the selection cuts, not declared      ──► say what it cuts; the decision goes back
prepqm refuses a selection                       ──► report the commands it names; never
                                                     shrink the region to get past it
a cut other than C–C                             ──► no supported treatment here: say so
```
