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
  myrmidon-uses: "force-matching-dataset force-matching-fitting booking-compute force-matching-study covalent-qmmm-boundary coordination-and-open-shell membranes-and-polyanions"
  myrmidon-study: force-matching-study
  myrmidon-question: "Make the classical model of this molecule reproduce its QM/MM forces, and show it holds on dynamics."
  myrmidon-tools: "study_open catalog_lookup protocol_write skill_lookup stage_prepare stage_run job_status stage_inspect force_matching_dataset force_matching_fit force_matching_evaluate observable_measure script_run viz_command decision_record study_report"
  myrmidon-protocols: "qmmm_solvated_solute qmmm_ligand_in_protein qmmm_covalent_region"
  myrmidon-stages: "cpmd.molecular_dynamics cpmd.single_point_calculation gromacs.single_point_calculation gromacs.molecular_dynamics"
---

## Scope

- In: a system whose QM region keeps one bonding topology over the reference, and a
  question about how well a classical model reproduces it. Out: a fitted topology, its
  revision chain and an ensemble comparison against the parent force field.
- Not for bond breaking or changing coordination: a single topology cannot describe it.
- The reference runs are `qmmm-simulation`'s; the validation replicas `classical-md`'s.

## Workflow

1. Check applicability: the region's bonding and coordination must not change over the
   reference; `coordination_number` on a preliminary run says so.
2. For the reference design, see `skill_lookup(topic="force-matching-dataset")`.
   For approval to run it, read `skill_lookup(topic="booking-compute")`.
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

### Grouped split

```text
revisions compared on `selection` ──► the one kept ──► force_matching_evaluate freeze_only
  (its topology and every study-local include staged as a bundle and hashed; `final` sealed)
  ──► review and approval ──► force_matching_evaluate (that bundle scored once beside the
  parent on the sealed `final` groups)
```

For the timing of `freeze_only=true`, review and approval, see
`skill_lookup(topic="force-matching-study")`.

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

## Decisions

| Whose | What | Where it goes |
|---|---|---|
| researcher | the molecules fitted; what the classical model must reproduce | the dataset's `target`; the deliverables |
| researcher | acceptance: which held-out error and which ensemble observables decide | the deliverables, before fitting |
| defaults | weights, regularization and mechanical limits | `catalog_lookup kind=method` (`mimic_force_matching`) |
| yours | the next knob each revision tries, and why | `decision_record`, citing the revision |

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

## Reporting

- The dataset: sources, blocks, findings, and the parent's errors.
- The revision chain: each revision's stage, parent, closure, training and held-out errors,
  the parameters it moved, and which was kept and why.
- The ensemble comparison: per observable, `mean_deviation`, `fluctuation_ratio` and
  `retention_difference` (coordination retention or hydrogen-bond occupancy) for parent and
  fitted arms, the stages pooled stated; a claim of improvement states the held-out error
  and the ensemble comparison it rests on, and where the two disagree.
