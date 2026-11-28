---
name: qmmm-simulation
description: >-
  Turn a QM/MM question into a study and check it before any coupled core-hour: the quantum
  region and its boundary, the functional and pseudopotentials, charge, multiplicity and
  vacuum from the partition, then wavefunction optimisation, an NVE check, heating and
  coupled production, or another QM stage. Use for a solvated solute, a ligand in a protein
  or a prepared covalent region, or to ask whether a QM/MM input is right. Not for the
  classical box (classical-md), reference forces or a fit (force-matching), analysis of runs
  held (trajectory-analysis), a failed run (troubleshooting).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Study this system with QM/MM — and is the input right before I spend the allocation?"
  myrmidon-tools: "study_open catalog_lookup protocol_preview knowledge_search file_read system_build qm_region protocol_write mandate_write mandate_show stage_prepare stage_run job_status stage_inspect snapshot_select observable_measure study_report"
  myrmidon-protocols: "qmmm_solvated_solute qmmm_ligand_in_protein qmmm_covalent_region"
  myrmidon-stages: "cpmd.energy_minimization cpmd.molecular_dynamics cpmd.single_point_calculation gromacs.mimic"
---

## Scope

- In: an equilibrated classical system (else `classical-md` first). Out: coupled stages run
  and measured, or a preflight that spends nothing.
- Start from `catalog_lookup kind=protocol` by system class and adapt it to the question.
- `qm_region` not among your tools: `catalog_lookup kind=tool` names the engine it needs; say so
  and stop.

## Decisions

| Whose | What | Where it goes |
|---|---|---|
| researcher | which atoms are quantum | the stage's `qm_region.components`: manifest ids, protocol `selections`, inline `{of, residues, atoms}` |
| researcher | a cut covalent bond and its treatment; charge and multiplicity they state | `qm_region.boundaries`; a lock on `qm_region.charge`, `.multiplicity` |
| researcher | the QM method when named; the ceiling | `hamiltonian.qm`, a lock; the ceiling |
| defaults | the charge read from the topology (its atoms' charges summed); the partition's `derived_multiplicity`; the protocol's `hamiltonian`; padding (`qm_region.padding_nm`, else the method's) | on the ledger; yours by `decision_record` |
| yours | the order the protocol states | recorded |

Evidence comes from `catalog_lookup` (`kind=method`, `kind=protocol`) and `protocol_preview`:
supported elements, available pseudopotentials, value sources, `validated_on`. Unknown stays
unknown; a short tutorial sequence does not establish convergence for another system.

## Workflow

1. State what the quantum region is to explain and which observable tests the question;
   `skill_lookup skill=trajectory-analysis` names the outputs the stages must write.
2. Read the manifest. A cell the coupled engine cannot take: `system_build` with `rebox_from`
   and a rectangular box; the new solvent is equilibrated classically before any coupled stage.
3. `protocol_write`: the Hamiltonian (`hamiltonian.qm`, `hamiltonian.coupling`); the coupled
   stages with `regime: qmmm`, `starts_from` when one branches, a `qm_region` each; a scan as a
   stage with `scan`; named atom `pairs` for a particular distance. Review stage sources,
   validation limits, the estimate; then `mandate_write`.
4. Preflight, nothing spent: `stage_prepare stage=<first coupled>` partitions the region
   (prepqm by atom id, the method's pseudopotentials) and compiles the run input and its MM
   half. Read its `partition`:

   | Field | Against |
   |---|---|
   | `qm_atoms` | the count the researcher described |
   | `declared_charge`, `electrons`, `derived_multiplicity` | the stated state |
   | `guessed_elements` | the topology's types |
   | `min_vacuum_bohr`, `qm_cell_bohr` | the padding chosen |

   Then its findings, and `file_read` of the input in full.
5. Approved: `stage_run stage=<first> through=<the NVE stage>`. Preparation keeps an expert
   partition, derives the stage index and finds coordinates and restarts from the stages
   before. `stage_inspect` reads completion and wavefunction convergence.
6. The NVE drift against its fluctuation, and then the heating measurements, decide whether
   the next stage is supported: the walk does not judge them, so walk on from the next stage
   only after you have. `observable_measure` measures the deliverables; they are the promise,
   not a ceiling on further analysis. An unlocked length or cutoff is `protocol_write`
   under the approval; a locked one is a revision.

Stop when:

- the partition leaves charge or multiplicity open: ask; the answer goes into the stage's
  `qm_region` and a lock in their words;
- boundary or electronic-state evidence is missing: state what is unresolved;
- prepqm refuses a selection: report the commands it names; never shrink the region;
- a run failed or did not converge: `troubleshooting` before spending again;
- no measurement takes the requested property: state the gap.

## Topics on demand

| When | Read |
|---|---|
| choosing the functional, files, LMAX, cutoff, padding | `skill_lookup(topic="pseudopotentials-and-cutoff")` |
| the region cuts a covalent bond, or needs `add-bound` | `skill_lookup(topic="covalent-qmmm-boundary")` |
| frames, restarts or a time from a coupled run | `skill_lookup(topic="snapshot-sampling")` |
| a ligand whose state must match its classical topology | `skill_lookup(topic="ligand-parametrization")` |

## Reporting

- The selection as given and the atoms parsed; charge and multiplicity and who decided each;
  vacuum; pseudopotentials; sources and validation limits; what was not checked.
- Numerical completion apart from sampling or scientific convergence; limitations beside the
  estimate and the spend. A classical-versus-coupled comparison follows `trajectory-analysis`.
