---
name: force-matching
description: >-
  Calibrate a classical topology against QM/MM reference forces and validate it on ensembles:
  design and check a reference dataset, isolate the fitted molecule, fit charges, then bonded
  terms, then short-range repulsion only when residuals ask for it, read each revision's
  force closure and held-out error, and compare parent and fitted classical replicas with the
  reference ensemble. Use for any non-reactive molecule, residue, cofactor, metal centre or
  ion, across a covalent boundary or in a membrane or polyanion. Not for running the
  reference (qmmm-simulation), the classical box (classical-md), or analysis alone
  (trajectory-analysis).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-kind: task
  myrmidon-uses: "force-matching-dataset force-matching-fitting study-review covalent-qmmm-boundary coordination-and-open-shell membranes-and-polyanions"
  myrmidon-question: "Make the classical model of this molecule reproduce its QM/MM forces, and show it holds on dynamics."
  myrmidon-tools: "study_open catalog_lookup protocol_write mandate_write stage_prepare stage_run job_status stage_inspect force_matching_dataset force_matching_fit force_matching_evaluate observable_measure script_run viz_command decision_record study_report"
  myrmidon-protocols: "qmmm_solvated_solute qmmm_ligand_in_protein qmmm_covalent_region"
  myrmidon-stages: "cpmd.molecular_dynamics cpmd.single_point_calculation gromacs.single_point_calculation gromacs.molecular_dynamics"
---

## Scope

- In: a system whose QM region keeps one bonding topology over the reference, and a
  question about how well a classical model reproduces it. Out: a fitted topology, its
  revision chain and an ensemble comparison against the parent force field.
- Not for bond breaking or changing coordination: a single topology cannot describe it.
- The reference runs are `qmmm-simulation`'s; the validation replicas `classical-md`'s.

## Decisions

| Whose | What | Where it goes |
|---|---|---|
| researcher | the molecules fitted; what the classical model must reproduce | the dataset's `target`; the deliverables |
| researcher | the reference: dynamics, single points, scans, and their cost | the protocol and mandate |
| researcher | acceptance: which held-out error and which ensemble observables decide | the deliverables, before fitting |
| researcher | targets, applicability, endpoint, fitted stages and grouped split | `workflow.kind: force_matching` and `workflow.design` |
| researcher | required improvement and paired bounds, held-out fraction for ungrouped data and contact radius for repulsion | `force-matching@1` with the researcher's overrides, shown at approval |
| defaults | weights, regularization and mechanical limits | `catalog_lookup kind=method` (`mimic_force_matching`) |
| yours | the next knob each revision tries, and why | `decision_record`, citing the revision |
| yours | a guided calibration's recommendation on the frozen candidate, with its reasons | `decision_record` category `method`, subject `calibrated force field`, citing the evaluation and the measurements |

## Workflow

1. Check applicability: the region's bonding and coordination must not change over the
   reference; `coordination_number` on a preliminary run says so.
2. Design the reference to excite what is fitted
   (`skill_lookup(topic="force-matching-dataset")`); run it under the mandate.
3. In the calibration study, call `force_matching_dataset` with each source's `study` and
   reference stage. Read every refusal and finding, the
   `training` and `held_out` blocks, the roles, and the parent's `force_rmse`,
   `relative_force_rmse`, `esp_relative_error` and `field_relative_error`: the baseline every
   revision beats or not.
4. `force_matching_fit stage=charges`; read the potential and field errors and the
   parent charge ranges in `equivalence_spread_e`.
5. `force_matching_fit stage=bonded parent_fit=<the kept charge revision>`; read
   `force_closure_error`, then training against held-out error by role and atom type
   (`skill_lookup(topic="force-matching-fitting")`).
6. Only when residuals concentrate on a coordinated or crowded centre that bonded terms
   cannot reach: `stage=lj` on its atoms, then read the identifiability.
7. One knob per revision; record each choice with `decision_record`. Stop fitting when
   held-out error stops falling.
8. Validate: classical replicas from identical starting snapshots on the parent topology and
   on the kept revision (`parameters_from` naming its topology, added as a system file);
   measure the same observables over them and the reference; `study_report` states the
   comparison.

A guided calibration (`workflow.kind: force_matching`) replaces steps 7–8:

1. Revisions are compared on the `selection` groups; keep one.
2. `force_matching_evaluate freeze_only=true` freezes it as a portable bundle, the `final`
   groups sealed.
3. After the proposal's review and the researcher's approval, that bundle is scored once
   beside the parent on the sealed `final` groups
   (`skill_lookup(topic="force-matching-fitting")`).
4. The sealed evaluation is collected, the paired replicas run and their native observables
   are measured without a call of yours. A resumed study reads the recorded evaluation of
   that frozen bundle. What remains is yours: the scripted measurements still outstanding,
   the three calibration figures, the recommendation on the candidate recorded as your
   decision, and the scoped report. The referee reads the same `force_matching` record
   (its measurements, its `criteria` table and your decision) and checks your reasons
   against those numbers.

As a workflow: setup states the design, then, where the references hold forces, assembles,
fits and freezes in the session, booking nothing and opening no final group; the proposal
pins the parent and the bundle and prices the evaluation and the paired replicas, all run
after approval. Where they hold none, the proposal prices the single points the dataset's
refusal names; the dataset, fits, freeze and evaluation follow approval, and the approval
holds the bundle so frozen while its revision chain starts from the pinned parent under the
approved design and its files keep the bytes frozen. Each review is
`skill_lookup(topic="study-review")`'s.

What each reading means:

- a dataset refusal names what in the reference files stopped the assembly: the repair is
  in the reference;
- `force_closure_error` exceeds the method's bound: the engine's forces on the written
  topology are not the fitted model's, so the revision's errors do not describe a run on it;
- the held-out error rises while training falls: more free parameters than the training
  frames determine, or held-out frames in a basin they did not sample; the fitted
  coordinates' range in the two blocks, and a revision with fewer free terms, tell which;
- a residual floor stays in pinned or boundary roles: report it as the model's limit;
- the final groups are opened: no further candidate is scored on them.

## Topics on demand

| When | Read |
|---|---|
| designing or scoping the reference ensemble, several rotamers | `skill_lookup(topic="force-matching-dataset")` |
| choosing knobs, equivalences, reading residual anatomy | `skill_lookup(topic="force-matching-fitting")` |
| the QM region cuts a covalent bond | `skill_lookup(topic="covalent-qmmm-boundary")` |
| a metal, prosthetic centre or open-shell region | `skill_lookup(topic="coordination-and-open-shell")` |
| a membrane, polyanion or QM solvent | `skill_lookup(topic="membranes-and-polyanions")` |
| what the proposal and the report of a guided calibration are reviewed for | `skill_lookup(topic="study-review")` |

## Reporting

- The dataset: sources, blocks, findings, and the parent's errors.
- The revision chain: each revision's stage, parent, closure, training and held-out errors,
  the parameters it moved, and which was kept and why.
- The ensemble comparison: per observable, `mean_deviation`, `fluctuation_ratio` and
  `retention_difference` (coordination retention or hydrogen-bond occupancy) for parent and
  fitted arms, the stages pooled stated; a claim of improvement states the held-out error
  and the ensemble comparison it rests on, and where the two disagree.
- A guided calibration: the selection evidence, the sealed final evaluation and the
  ensemble validation apart, as `report.json` `force_matching` holds them, with its
  `criteria` table. The record states measurements beside bounds and concludes nothing:
  the recommendation is your recorded decision, which the report shows as `decision` (or
  as pending while none is recorded). How to read the table:
  `skill_lookup(topic="force-matching-fitting")`. A one-trajectory split's scope is that
  environment alone.
