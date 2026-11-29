# Force-matching calibration craft

Each `force_matching_fit` call writes one immutable revision. Change one knob per revision,
read what moved, and chain from the revision that earned it (`parent_fit`).

## Electrostatics first

- Equivalence by atom name merges only true chemical symmetry; an atom type merges
  chemically different atoms (`FM_EQUIVALENCE_SPREAD` names the classes).
- Pocket polarisation versus transferability: charges fitted in a pocket are the pocket's.
  A non-covalent ligand that also visits bulk needs a dataset from both, or a stated scope.
- The D-RESP weights trade the potential against the restraint: sweep them with `grid` and
  take the corner of the trade-off, not the lowest potential error alone.
- Total and boundary charges are conserved; `FM_CHARGE_CONSERVATION_FAILED` refuses a
  revision that moves them.

## Bonded terms on fitted charges

| Choice | When |
|---|---|
| force constants only | equilibrium geometry already right; first pass after charges |
| equilibrium values too | the classical geometry is systematically off (bond-length alternation along a conjugated chain) |
| split a shared atom type | one type spans bonds the reference shows to differ |
| exclude X–H terms | the classical runs constrain those bonds |
| exclude a dihedral | its basin is unsampled |

Keep impropers and ring planarity: `FM_IMPROPERS_ALTERED`, `FM_NEGATIVE_FORCE_CONSTANT` and
`FM_GEOMETRY_OUT_OF_RANGE` mark a revision to discard, not to tune around. Raise
`regularization_alpha` when held-out error grows while training error falls.

## Is the revision real

```text
force_closure_error above the method's bound  ──► the written topology does not reproduce
                                                  the fit: discard it, never run on it
held_out relative_force_rmse ≫ training       ──► overfit or unsampled: more frames, fewer
                                                  free parameters
```

## Reading the residual anatomy

| Largest residual in | Next knob |
|---|---|
| `target_heavy`, one atom type | that type's bonded terms, or split it |
| `target_hydrogen` | X–H stretch and bend constants |
| `boundary_buffer` | the cut, not the parameters: move it outward |
| `pinned_solvent`, `pinned_spectators` | nothing to fit there: a floor the model cannot reach |
| one coordinated or crowded centre | short-range repulsion (`stage: lj`) |

Draw the revision's `vectors` with `viz_command` to see where the residual points.
