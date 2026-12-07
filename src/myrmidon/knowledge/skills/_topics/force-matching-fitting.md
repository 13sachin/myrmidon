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

## Select, freeze, score once

```text
revisions compared on `selection` ──► the one kept ──► force_matching_evaluate freeze_only
  (its topology and every study-local include staged as a bundle and hashed; `final` sealed)
  ──► review and approval ──► force_matching_evaluate (that bundle scored once beside the
  parent on the sealed `final` groups)
```

- The final groups never open before the pre-spend review and the approval.
- Freeze one candidate. `FM_CANDIDATE_ALREADY_FROZEN` refuses freezing or scoring any other
  on final groups read from the references of the dataset a candidate was frozen on: the
  bundle the proposal pinned is the one the approval holds and the one scored.

- The final groups open once. `FM_FINAL_SPLIT_EXPOSED` refuses any other candidate on
  them, or on final groups read from any of their reference files whatever frames they
  hold: a better revision found later is a calibration of its own, on references no
  candidate has seen. `FM_SEALED_SPLIT_ALTERED` and `FM_TOPOLOGY_BUNDLE_BROKEN`
  are fixed at the source, never worked around.
- Read the evaluation by its endpoint and the worst group regression; a stage listed in
  `unassessed` is reported as such.
- Paired replicas: the bundle's topology a system file, fitted arms `parameters_from` it,
  parent and fitted arms from the same reserved starts alike; each non-regression observable
  stated over every arm.
- Figures: `plot_calibration("parameter_shifts")`, `plot_calibration("final_force_residuals")`,
  and the non-regression deliverable drawn (`plot_deliverable`) for `ensemble_retention`.
- The report's `force_matching` recommendation is the scorecard's: `recommend_candidate`,
  `retain_parent` (the candidate kept `experimental`), or `insufficient_evidence`. The prose
  interprets it, with the force-error reduction and any ensemble regression side by side.
