---
name: force-matching
description: >-
  Force-match a force field to QM/MM: reference frames, a probe single point then the batch,
  the merged reference dataset, a charge or bonded fit, and validation of every candidate
  and of the starting force field on the same held-out frames. Enter at the reference or at
  the fit. Use for QM/MM reference forces, single points over a trajectory, fitting or
  refitting charges or bonded terms, or asking which force field agrees best with a QM/MM
  reference. Not for the classical box (classical-md) or a QM/MM dynamics study
  (qmmm-simulation).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Make reference forces for these frames, fit this molecule's parameters, and tell me which candidate agrees best."
  myrmidon-tools: "study_open catalog_lookup protocol_preview knowledge_search protocol_write mandate_write mandate_show snapshot_select stage_prepare stage_run job_status stage_inspect dataset_collect observable_measure file_write file_check study_report"
  myrmidon-protocols: "fm_reference_singlepoint"
  myrmidon-stages: "cpmd.single_point_calculation gromacs.mimic gromacs.single_point_calculation gromacs.energy_minimization"
---

## Scope

- In: a QM/MM system (`qmmm-simulation` establishes it). Out: a registered reference dataset,
  cited later by its hash; fitted parameters and a verdict, including that none is usable.
- The reference follows `fm_reference_singlepoint`; no protocol publishes the fit, so the
  mandate states its stages as the study's own.
- No fitting engine here: `catalog_lookup kind=tool` names the missing one; say so and stop.

## Decisions

| Whose | What | Where it goes |
|---|---|---|
| researcher | frames as a count or stride; the QM selection and method; what happens to a failed frame; the ceiling | mandate `locks` on the fields they fix; the ceiling |
| researcher | which parameters the fit moves, `fit_mode` (`charges`, `bonded`, `both`), the strategy | locked as `<fit>.fit_mode` |
| researcher | the candidates and what "better" means, as one constraint listing every value (a sweep is one mandate); whether a fitted term is defensible chemistry | mandate `locks`; `decision_record` with their words |
| defaults | reference: the QM charge read from the topology, the partition's `derived_multiplicity`; fit: the QM charge the reference stage states, the template's restraint weights with their rationale | on the ledger; yours by `decision_record` |
| yours | frames spread over the trajectory; the probe; the held-out frames; the starting topology as an arm | recorded |

## Workflow

Reference:

1. `protocol_write protocol=fm_reference_singlepoint`: structure, topology and the trajectory;
   the reference stage's `scan` holds the chosen frame indices, its `qm_region` the quantum
   components. It prices every frame from the coupled steps measured here; then
   `mandate_write`.
2. `stage_prepare stage=<reference>` once; review its `partition`. Each frame is partitioned
   on its own coordinates inside the job.
3. The probe: `stage_run frames=[<first>]`, then `stage_inspect`: `wavefunction_converged`,
   `gemax_last` against `gemax_criterion`, `scf_iterations` against `scf_max_iterations`,
   `energy_total`.
4. The rest: `stage_run` with no `frames`, one job, its walltime from the probe's pace.
5. `dataset_collect stage=<reference>`: read `index_aligned`, `dropped`, and `monitor_stats`
   per `monitor_pairs` pair.

Fit and validation:

```text
protocol_write system: the starting topology first, a brought topology as a further file
               fit:   `force_matching` stage, `qm_region` (QM charge), `fit_mode`
               arms:  `single_point_calculation`, `regime: mm`, `starts_from: <fit>`,
                      `parameters_from`
                      <fit> | a brought topology's path | unset for the starting topology
               geometry, when asked: `energy_minimization`, `regime: mm`, `scan` of frames
               observables: `force_rmse` over each arm; the mandate's locks and ceiling
  ──► stage_prepare stage=<fit>: every frame unless `overrides` narrows `stride`;
      say which weights you accept; a topology edit is file_write then file_check
  ──► stage_run stage=<fit> (preview=true when the price is in doubt)
      ──► job_status collects the fitted topologies and `candidate.top`
  ──► snapshot_select output=trajectory: the held-out frames, once
  ──► per arm: stage_prepare stage=<arm> · stage_run inputs={trajectory} ·
      observable_measure deliverable=<force_rmse> on the same frames
  ──► geometry: stage_run the energy_minimization stage · observable_measure
      property=pair_distance
      against the reference trajectory
```

Stop when:

- the probe did not converge: submit nothing more;
- no log, or nothing `stage_inspect` reads: report `cpmd_error` and the scheduler's word from
  `job_status`; do not guess;
- frames dropped or misaligned: report them before anything is fitted;
- the fit refuses its input: fix the input, never lower the requirement;
- a candidate outside the approved list: a revision.

## Topics on demand

| When | Read |
|---|---|
| choosing frames, their spacing, displaced structures | `skill_lookup(topic="snapshot-sampling")` |
| the reference Hamiltonian's files and cutoff | `skill_lookup(topic="pseudopotentials-and-cutoff")` |
| a region cutting a covalent bond | `skill_lookup(topic="covalent-qmmm-boundary")` |

## Reporting

- Reference: frames asked for against collected, each excluded frame with its reason, the
  probe's convergence.
- Fit: every arm, the starting topology included, on one metric and the same frames; the
  parameter findings with the rows they name; the candidate you would use and why, in scores
  and in parameters, or that none is usable. Good scores with implausible parameters: say so.
  A candidate built from columns of different fits is not one; a force error alone does not
  validate populations.
