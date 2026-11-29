# Force-matching reference dataset

A fit can only recover what the reference forces excite. Design the ensemble for the
parameters, then let `force_matching_dataset` hold it to its checks before any fit.

## Match the excitation to the parameters

| Fitted | The reference must sample |
|---|---|
| charges | the polarising environment the classical runs will see: the pocket for a bound ligand, bulk for a solvated one |
| bonds and angles | thermal stretching and bending around the equilibrium the classical model is to hold |
| dihedrals | every basin the classical runs visit, or the torsion stays the parent's |
| Lennard-Jones repulsion | close contacts; thermal basins alone fix only the repulsive wall |

Reference forces come from coupled stages whose `stage_prepare` overrides set
`&CPMD/FORCE_MATCHING` at the frame pace with `nstxout` on the same steps
(`FM_PACE_MISMATCH` refuses otherwise), or from single points over frames of an equilibrated
run. Converge each wavefunction tighter than dynamics needs; `FM_SCF_CRITERION_LOOSE` says
when the residual floor contains SCF noise.

## Hygiene the dataset enforces

```text
FM_FRAME_ALIGNMENT_MISMATCH  a reference and its trajectory are not the same frames
FM_QM_CELL_WRAPPED           a QM atom near the cell wall: density spilled, forces wrong
FM_SCF_UNCONVERGED           a frame's wavefunction did not converge
FM_FORCE_SIGN_INVERTED       the reference stores the gradient
FM_HIRSHFELD_ZERO            no Hirshfeld charges: restrain charges toward the parent's
FM_QM_BONDS_CONSTRAINED      a constrained QM bond leaves no stretching force to fit
```

Never pool around a refusal: rerun or recut the source.

## Training and held-out blocks

Frames are split into contiguous blocks per source: the trailing block is held out, or a
whole independent run with `held_out: true`. Burn-in and stride come before the split. A
held-out error far above the training error is overfitting or an unsampled basin, not
precision.

## Scoping the target

The dataset reads each QM atom's role: `target_heavy`, `target_hydrogen`, `boundary_buffer`
near a covalent cut, `pinned_solvent` and `pinned_spectators` for QM molecules that keep the
parent's parameters. Name the fitted molecules in `target` when the region holds more than
one. Where other copies of a fitted molecule share its moleculetype (a ligand in each monomer,
an ion among bulk ions), the dataset gives the QM copy a moleculetype of its own, held to the
parent's forces, so spectator copies keep their parameters.

## Flexible molecules with several rotamers

| Reference | Do |
|---|---|
| one basin of a single dynamics run | fit bonds and angles; keep unvisited torsions at the parent's (`exclude_dihedrals`) |
| several basins needed | pool seeds or scans that visit each, as sources of one dataset, weighted where a window is displaced |
| classical runs reach a basin the reference never saw | harvest frames there, compute new references, and refit before trusting the arm |
