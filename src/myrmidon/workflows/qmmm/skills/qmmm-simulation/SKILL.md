---
name: qmmm-simulation
description: >-
  Turn a QM/MM question into a study and check it before any coupled core-hour: the quantum
  region and its boundary, the functional and pseudopotentials, charge, multiplicity and
  vacuum from the partition, then wavefunction optimisation, an NVE check, heating, coupled
  equilibration and production, or another QM stage. Use for a solvated solute, a ligand or reaction
  intermediate in a protein, a prepared covalent region, a metal or open-shell centre, a
  polyanion or QM solvent, frames sampled for coupled runs, or to ask whether a QM/MM input
  is right. Not for the classical box (classical-md), analysis of runs held
  (trajectory-analysis), a failed run (troubleshooting).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-kind: task
  myrmidon-uses: "active-site-qmmm annealing-and-nve-check qm-region-thermalisation qmmm-region-preparation pseudopotentials-and-cutoff covalent-qmmm-boundary snapshot-sampling ligand-parametrization coordination-and-open-shell membranes-and-polyanions pocket-and-process-metrics how-the-harness-works"
  myrmidon-study: active-site-qmmm
  myrmidon-question: "Study this system with QM/MM — and is the input right before I spend the allocation?"
  myrmidon-tools: "study_open catalog_lookup protocol_preview knowledge_search file_read system_build qm_region protocol_write mandate_write mandate_show stage_prepare stage_run job_status job_cancel stage_inspect snapshot_select observable_measure study_report"
  myrmidon-protocols: "qmmm_solvated_solute qmmm_ligand_in_protein qmmm_covalent_region"
  myrmidon-stages: "cpmd.molecular_dynamics cpmd.single_point_calculation gromacs.mimic"
---

## Scope

- In: an equilibrated classical system, or a classical + coupled protocol under one
  mandate (`classical-md` builds it). Out: coupled stages run and measured, or a preflight
  that spends nothing.
- `catalog_lookup kind=protocol` gives protocol templates by system class: starting points to
  adapt, not rules. The study may instead compose a custom protocol directly with
  `protocol_write`.
- `qm_region` not among your tools: `catalog_lookup kind=tool` names its engine; say so, stop.

## Decisions

| Whose | What | Where it goes |
|---|---|---|
| researcher | which atoms are quantum | the stage's `qm_region.components`: manifest ids, protocol `selections`, inline `{of, residues, atoms}` |
| researcher | a cut covalent bond and its treatment; charge and multiplicity they state | `qm_region.boundaries`; a lock on `qm_region.charge`, `.multiplicity` |
| researcher | the QM method when named; the ceiling | `hamiltonian.qm`, a lock; the ceiling |
| defaults | the topology's summed charge; the partition's `derived_multiplicity`; the protocol's `hamiltonian`; padding (`qm_region.padding_nm`, else the method's) | on the ledger; yours by `decision_record` |
| yours | the order the protocol states | recorded |

Evidence: `catalog_lookup` (`kind=method`, `kind=protocol`) and `protocol_preview` (value
sources, `validated_on`); unknown stays unknown; a tutorial sequence establishes no
convergence elsewhere.

## Workflow

0. A request that gives a structure, a focal site (residues, a ligand, a metal, a cofactor)
   and a process question: load
   `skill_lookup(topic="active-site-qmmm")` now, before any system call, and follow it
   from the deposit to the report.
1. State what the region is to explain and which observable tests it;
   `skill_lookup skill=trajectory-analysis` names the outputs the stages must write.
2. Entry, by what the study holds:
   - an equilibrated system in a cell the coupled engine cannot take: `system_build` with
     `rebox_from`, a rectangular box, the new solvent equilibrated classically; step 4
     before `mandate_write`.
   - one mandate for classical and coupled stages: a `cubic` box (`classical-md`), the region
     checked on it (`qm_region`), the whole protocol, one approval; the classical stages,
     then step 4 before any coupled stage.
3. `protocol_write`: the Hamiltonian (`hamiltonian.qm`, `hamiltonian.coupling`); the coupled
   stages with `regime: qmmm`, `starts_from` when one branches, a `qm_region` each; a cutoff
   or padding check as one `single_point_calculation` stage per value (`scan` runs over
   frames only); named atom `pairs` for a particular distance. Review sources, limits, the estimate; then
   `mandate_write`.
4. Preflight, nothing spent: `stage_prepare stage=<first coupled>` partitions the region and
   compiles both halves' inputs. Read its `partition`:

   | Field | Against |
   |---|---|
   | `qm_atoms` | the researcher's count |
   | `declared_charge`, `electrons`, `derived_multiplicity` | the stated state |
   | `guessed_elements` | the topology's types |
   | `min_vacuum_bohr`, `qm_cell_bohr` | the padding chosen |

   Then its findings, and `file_read` of `cpmd.inp`.
5. Approved: `stage_run stage=<first coupled> through=<the NVE stage>`; `stage_inspect` reads
   completion and wavefunction convergence.
6. MiMiC+CPMD has no coupled geometry optimizer: `anneal` is simulated annealing, dynamics
   whose ionic velocities are scaled by `annealing_factor` every step, and the NVE stage
   that starts from it checks, before heating, that the settings conserve energy and that
   the QM region holds no strained contact. That check is where the approved walk pauses
   for you: once it is collected you are asked to decide, up to three times at one check;
   the fourth time the study waits for the researcher. A check whose anneal was continued
   after it ran is run again by the walk before you are asked. Read `stage_inspect` on the anneal
   and on the check: `final_temperature_k`, wavefunction convergence,
   `eclassic_drift_ha_per_atom_ps` with `eclassic_fluctuation_ha`,
   `qm_temperature_first_k`/`_middle_k`/`_last_k` and `qm_late_temperature_drift_k_per_ps`
   against `temperature_first_k`/`_middle_k`/`_last_k`; `eclassic_drift_ha_per_qm_atom_ps`
   is a diagnostic only. What the numbers mean, and the drift bands, are in
   `skill_lookup(topic="annealing-and-nve-check")`.

   | What the measurements show | Action |
   |---|---|
   | the anneal ended cold, every step converged, the drift is in the acceptable band, the QM region tracks the whole system; the whole-system temperature levels off or rises slowly | proceed: `decision_record category=protocol subject=<check>` with the measurements as basis; `heat` follows |
   | the anneal was still cooling at its last step | continue it: `stage_run stage=<anneal> continue_run=true extend_ps=<ps>`; the walk runs the check again from where it ends and asks about that run |
   | the anneal stalled warm, or a small system's check keeps rising with the energy conserved | re-anneal nearer 1: `protocol_write` an anneal from the check with `annealing_factor` nearer 1, an NVE check from it, and `heat` from that check; then `decision_record subject=<check>` stating the re-anneal |
   | the drift is above the marginal band, or steps reach the iteration limit | fix the setup: change the check's input with `protocol_write` (orbital convergence, time step), then `stage_run stage=<check>`; annealing does not cure a drift |
   | the QM region climbs to several times the whole system | fix the setup: the boundary, the charges near the QM density, the charge and multiplicity; then re-anneal as above |
   | a large system rises again after a second anneal, with the drift and the QM region fine | proceed, as in the first row: a longer anneal cannot minimise it |
   | a fix would change the QM region or the model chemistry, two rounds of fixes failed, or it would pass the ceiling | leave it to the researcher: end your turn without acting and state why; the study waits for the researcher |

   Each action is priced against the ceiling and may change an unlocked stage's length or
   factor; a stage the researcher locked stays as locked.

7. A global temperature ramp warms the classical bath but leaves the small QM subsystem
   cold; `equilibrate_qmmm` (`NOSE IONS LOCAL`) couples a dedicated thermostat chain to the
   QM atoms. Walk `stage_run stage=<heat> through=<equilibrate_qmmm>` so the walk stops
   before `production`. Read the QM region's tail facts `stage_inspect` states for
   `equilibrate_qmmm` (`t_qm_tail_mean`, `t_qm_equipartition_sd`, `t_qm_tail_se`,
   `t_qm_tail_drift`, `t_mm_tail_mean`) and judge them with
   `skill_lookup(topic="qm-region-thermalisation")`, which names the actions: proceed, extend
   `equilibrate_qmmm` (`stage_run` with `continue_run=true`, or an unlocked length updated with
   `protocol_write` under the existing approval), change the thermostat, or leave it to the
   researcher. A locked length requires a mandate revision.

Stop when:

- the partition leaves charge or multiplicity open: ask; the answer goes into `qm_region`, a
  lock in their words;
- boundary or electronic-state evidence is missing: state what is unresolved;
- prepqm refuses a selection: report the commands it names; never shrink the region;
- a run failed or did not converge: `troubleshooting` before spending again;
- no measurement takes the property: state the gap.

## Topics on demand

| When | Read |
|---|---|
| checking the prepared QM geometry or investigating a live coupled job | `skill_lookup(topic="qmmm-region-preparation")` |
| choosing the functional, files, LMAX, cutoff, padding | `skill_lookup(topic="pseudopotentials-and-cutoff")` |
| the region cuts a covalent bond, or needs `add-bound` | `skill_lookup(topic="covalent-qmmm-boundary")` |
| frames, restarts or a time from a coupled run | `skill_lookup(topic="snapshot-sampling")` |
| a ligand whose state must match its classical topology | `skill_lookup(topic="ligand-parametrization")` |
| a metal, prosthetic centre or open-shell region | `skill_lookup(topic="coordination-and-open-shell")` |
| a membrane, polyanion or QM solvent | `skill_lookup(topic="membranes-and-polyanions")` |
| what the region must hold for the pocket's chemistry, and the coordinate that follows it | `skill_lookup(topic="pocket-and-process-metrics")` |
| what the anneal and the NVE check measure, and how to read them | `skill_lookup(topic="annealing-and-nve-check")` |
| whether the QM region reached its target after heating | `skill_lookup(topic="qm-region-thermalisation")` |
| how a study, its ledger, findings and report fit together, and who acts when | `skill_lookup(topic="how-the-harness-works")` |

## Reporting

- The selection as given and the atoms parsed; charge and multiplicity and who decided each;
  vacuum; pseudopotentials; sources and validation limits; what was not checked.
- Numerical completion apart from convergence; the estimate and spend; the anneal's end
  temperature, the NVE check's drift and fluctuation, and the annealing cycles run. A
  classical-versus-coupled comparison follows `trajectory-analysis`.
