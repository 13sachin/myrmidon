---
name: force-matching-dataset
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I design and check a reference dataset for force matching?"
  myrmidon-uses: ""
---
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
run. Read `max_scf_criterion_au`, the largest wavefunction convergence criterion
in the source logs, beside the residual force error. The criterion describes the
calculation's stopping rule. A tighter single point on the same frame can show how
much the SCF tolerance contributes to that error.

The dataset states `min_vacuum_bohr`: the least distance of a QM atom from the QM cell's
wall over the pooled frames (negative where an atom lies outside the cell the inputs
state). The dataset's summary states it beside the two sourced values a QM input is checked
against before a run: the vacuum under which a coupled run crashed in the short-range
potential (`QM_CELL_NO_VACUUM`, a recorded engine failure) and the vacuum the CPMD manual
gives for the isolated cell's Poisson solver (`QM_CELL_TIGHT`). The reference has already
run when a dataset is assembled, so the dataset reports the distance and refuses nothing.
Read it also beside the padding the cell was built with
(`catalog_lookup(kind="method", query="qm_isolated_cell")`): the isolated cell's density
must decay inside the cell, and how the forces of the atoms nearest the wall respond to
more padding is what a padding scan of single points measures.

## Hygiene the dataset enforces

```text
FM_FRAME_ALIGNMENT_MISMATCH  a reference and its trajectory are not the same frames
FM_SCF_UNCONVERGED           a frame's wavefunction did not converge
FM_FORCE_SIGN_INVERTED       the reference stores the gradient
FM_HIRSHFELD_ZERO            no Hirshfeld charges: restrain charges toward the parent's
FM_QM_BONDS_CONSTRAINED      a constrained QM bond leaves no stretching force to fit
```

Never pool around a refusal: rerun or recut the source.

## Training and held-out blocks

Frames are split into contiguous blocks per source: the trailing block is held out, or a
whole independent run with `held_out: true`. Burn-in and stride come before the split. A
held-out error far above the training error has two readings: more free parameters than
the training frames determine, or held-out frames in a basin the training frames did not
sample. The coordinates that tell basins apart (a dihedral, a contact distance), compared
between the two blocks, say which.

## Grouped split of a guided calibration

Give the calibration its own study. The researcher sets the endpoint reduction and
paired bounds in `force-matching@1` through `criteria.overrides`. The protocol holds
the resolved set. State the targets, endpoint, fit stages and split in `workflow.design`
with `workflow.kind: force_matching`. Each source names its group and each group has
one role. Report any revision made after seeing data and which data informed it.
A changed design or criteria set requires fresh approval.

| Role | Holds | Seen by |
|---|---|---|
| `training` | the frames fitted | every revision |
| `selection` | the frames candidates are compared on | every revision, never fitted |
| `final` | sealed apart (`final_sealed.h5`, `.trr`) | one frozen candidate, once |

| Refusal or record | Means | Do |
|---|---|---|
| `FM_SPLIT_OVERLAP` | one content, conformer or overlapping block in two roles | regroup by conformer, or separate the blocks |
| `FM_SPLIT_INCOMPLETE` | a role with no usable frame | add a source to it; never relabel an open `held_out` as `final` |
| `FM_REFERENCE_FORCES_ABSENT` | positions without reference forces | the priced single points in its details are what the proposal asks for |
| `independence: single_trajectory_blocks` | one trajectory split into blocks | the applicability reaches that sampled environment alone |

Before the proposal is reviewed, the study shows: one bonding and coordination topology
over the reference, reference forces for every source (or their price), a conformer per
role, the design's endpoint and bounds, and a ceiling that pays for the paired replicas.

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
