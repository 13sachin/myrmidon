---
name: force-matching-fitting
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I fit, check and select a force-matching revision?"
  myrmidon-uses: ""
---
# Force-matching calibration craft

Each `force_matching_fit` call writes one immutable revision. Change one knob per revision,
read what moved, and chain from the revision that earned it (`parent_fit`).

## Electrostatics first

- Inspect `equivalence_spread_e` for the range of parent charges in each group sharing
  a written charge. Check the chemical environments of its atoms. Equal fitted charges
  alone do not establish symmetry.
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

Impropers and ring planarity: `FM_IMPROPERS_ALTERED` (rows the written topology lost),
`FM_NEGATIVE_FORCE_CONSTANT` (a term with no restoring force) and `FM_GEOMETRY_OUT_OF_RANGE`
(an equilibrium angle outside the interval an angle is defined on) each name a term of the
written topology. Read that term in the revision's itp beside its parent's before chaining
from the revision. The revision's summary states the largest equilibrium bond-length shift
as a fraction of the parent's and the largest equilibrium angle shift in degrees, each with
its atoms. `largest_shifts` lists the parameters that moved most by absolute difference
whatever their unit, so force constants fill it before a bond length does. No bound is set
on a shift: whether a moved bond length is the reference's geometry or a compensation for
another term is read from the residuals by role. A larger `regularization_alpha` holds bonded terms nearer the
parent's.

## What a revision's checks say

```text
force_closure_error above the method's bound  ──► the engine's forces on the written topology
                                                  are not the fitted model's: the revision's
                                                  errors describe the model, a run on the
                                                  topology samples something else
held_out relative_force_rmse ≫ training       ──► more free parameters than the training
                                                  frames determine, or held-out frames in a
                                                  basin they did not sample
```

Read together to tell the last two apart: the range of the fitted coordinates (the dihedral,
the contact distance) over the held-out frames against the training frames, and the gap of
a revision with fewer free terms or a larger `regularization_alpha`. Held-out frames outside
the training range point to sampling; a gap that closes with fewer terms points to the
parameter count.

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

- The final groups never open before the proposal's review and the approval.
- Freeze one candidate. `FM_CANDIDATE_ALREADY_FROZEN` refuses freezing or scoring any other
  on final groups read from the references of the dataset a candidate was frozen on: the
  bundle the proposal pinned is the one the approval holds and the one scored.

- The final groups open once. `FM_FINAL_SPLIT_EXPOSED` refuses any other candidate on
  them, or on final groups read from any of their reference files whatever frames they
  hold: a better revision found later is a calibration of its own, on references no
  candidate has seen. `FM_SEALED_SPLIT_ALTERED` and `FM_TOPOLOGY_BUNDLE_BROKEN`
  are fixed at the source, never worked around.
- Read the evaluation by its endpoint and by the largest rise of a group's force error
  (`worst_group`, `worst_regression`: candidate minus parent); a stage listed in
  `unassessed` is reported as such.
- Paired replicas: the bundle's topology a system file, fitted arms `parameters_from` it,
  parent and fitted arms from the same reserved starts alike; each non-regression observable
  stated over every arm.
- Figures: `plot_calibration("parameter_shifts")`, `plot_calibration("final_force_residuals")`,
  and the non-regression deliverable drawn (`plot_deliverable`) for `ensemble_retention`.

## Reading the criteria table and deciding

The report's `force_matching` record holds a `criteria` table. Each row is a measurement
beside the bound it is read against; no row and no field says what follows from it.

| Field | What it states |
|---|---|
| `value`, `unit`, `formula`, `inputs` | the measured number, how it is computed and from which recorded numbers |
| `uncertainty`, `uncertainty_of` | its uncertainty and what that is of (the standard error across paired starts), or why none is estimated |
| `bound`, `bound_kind` | the number it is read against, and whether that is a least or a greatest value |
| `bound_source` | who set the bound: the criteria set or the researcher's override, a limit of the fitting method with its source, or `not declared` |
| `inequality`, `holds` | the comparison applied to the measured value and its arithmetic result, absent where no comparison can be made |
| `value_minus_bound` | the value minus the bound, nothing more; whether a positive number lies inside or outside the bound depends on `bound_kind` (inside for `at least`, outside for `at most`) |
| `missing` | why a value cannot be given (no frozen candidate scored, no paired run measured, no start holding both arms) |

Rows: the endpoint's reduction on the selection groups and on the sealed final groups together and individually, with frame counts; each
bonded revision's force closure; each Lennard-Jones revision's condition number; each
non-regression quantity's mean paired change in its bound's direction; and, where the
reference holds a coordination shell fixed, the share of its coordinators the fitted arm
keeps minus the parent's.

A paired change is taken in the direction its bound names, as its `formula` says: under a
bound on a loss a decrease is a positive value, under a bound on a gain an increase is, and
under `either` the value is the magnitude. The ensemble validation table above it keeps the
plain fitted − parent mean (`mean_change`, also in the row's `inputs`), so the two can carry
opposite signs for the same measurement.

What to read together before deciding:

- A difference beside its uncertainty. The smaller the difference is against the standard
  error, the less the row tells the two sides of the bound apart; with one paired start
  there is no standard error, and the row says so.
- The selection reduction beside the final one. The design declares the required
  improvement on the selection groups; the final row shows the same number beside the
  sealed groups' reduction, and its `bound_source` says so. The revision was chosen on the
  selection groups, so only the final groups are evidence the choice did not see.
- The force-error reduction beside every paired change. A lower force error and a moved
  ensemble observable can both be true; which matters is answered by the question the
  researcher asked.
- A row with `bound_source` `not declared` (a condition number, a retention difference) has
  no approved criterion: say what the number means physically for this system (which
  combination of parameters the singular values leave weakly determined, which coordinator
  left) instead of comparing it with a number of your own.
- What is not in the table: `bundle_changed`, `unassessed` stages, `unpaired` starts,
  `prior_access`, and a split of one trajectory's blocks each limit what any row supports.

Then record the recommendation as your decision, before `study_report` is written so the
report holds it: `decision_record` with category `method`
and subject `calibrated force field`, the choice in words (which topology later classical
runs of this system should use, or that the evidence does not settle it), and a basis that
cites the evaluation and the measurements and names each row the choice rests on and each
row that speaks against it. The report shows that decision under the table, and shows it
as pending while none is recorded. The referee reads the same table and checks whether the
reasons follow from its numbers.
