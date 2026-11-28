---
name: qmmm-study
description: >-
  Turn a QM/MM question into a study: choose the quantum region and observables, prepare
  the classical system, price a sourced sequence, run coupled dynamics after approval,
  and report what the measurements support. Use for a solvated solute, a ligand in a
  protein, or an explicitly prepared covalent region. Parameter fitting belongs to
  fm-reference and fm-fit-and-validate.
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Study this system with QM/MM and report the observables."
  myrmidon-tools: "study_open catalog_lookup protocol_preview mandate_write mandate_show knowledge_search system_build qm_region stage_prepare stage_run stage_inspect observable_measure job_status study_report"
  myrmidon-protocols: "qmmm_solvated_solute qmmm_ligand_in_protein qmmm_covalent_region"
  myrmidon-stages: "cpmd.minimize cpmd.dynamics gromacs.mimic"
---

## Scope

A physical question and a prepared classical system become a QM/MM study with measured
observables. Start with `setup-and-equilibrate` when the classical system is missing;
use `qmmm-preflight` to review the partition. Select a protocol by system class and adapt
it to the question. A covalent region needs an established boundary treatment; selecting
a side chain alone does not supply its boundary pseudopotentials or physical charge.

## The researcher decides

Record their question, requested observables, stated region and method, and compute
ceiling in the mandate. Propose unstated choices with their sources. Read the method
evidence from `catalog_lookup kind=inputset` and `protocol_preview`: supported elements, available
pseudopotentials, value sources and the systems on which values were validated. Unknown
evidence stays unknown; a short tutorial sequence does not establish convergence for a
different system.

### Choosing the functional, potentials, LMAX and cutoff

- Read the candidate files in the engine's `PP_LIBRARY_PATH` (`file_read` reads it when the
  person lists it under `[sandbox] read`): `&ATOM` gives Z, the valence ZV, the XC code the
  file was generated with and its TYPE, norm-conserving numeric (Troullier-Martins) or
  Goedecker; a numeric `&POTENTIAL` row holds `r` and one column per channel, S first.
  `mandate_write` reads every chosen file and refuses what CPMD would not run, naming the
  file's channels and XC.
- Name each element's file in `hamiltonian.qm.pseudopotential_species`; a preset such as
  `blyp_mt` names H, C, N and O. Nothing is guessed from a family name.
- The files' XC is the `functional`'s: BLYP potentials with BLYP. A deliberate mismatch, a
  benchmark say, is the researcher's: in `decisions_yours`, target the code the refusal
  names, keys `functional` and each file with its sha256.
- LMAX per element in `pseudopotential_lmax`: S for hydrogen; P for first- and second-row
  main-group atoms and for a magnesium potential with 2s2p semicore states; D for a 3d
  transition metal such as zinc. A numeric file cannot run past its columns; a Goedecker
  file's header fixes its own LMAX.
- A C–C cut: the classical-side carbon is the cap (`qm_region.boundaries`, added once by
  `add-bound`) with a monovalent carbon cap potential in `pseudopotential_boundaries`
  (valence one, such as `C_CAP_BLYP_KOMIN`); the core carbons keep their valence-four file.
- A single-point scan of `hamiltonian.qm.cutoff_ry`, and of `qm_region.padding_nm`, is owed
  before dynamics when a potential is semicore (valence above its outer shell, as magnesium
  with ten), Goedecker or of a transition metal, or when the cutoff or padding is not the
  preset's: a stage with `scan`, its points compared before the dynamics' values are set.

## Drive

1. `study_open`; `catalog_lookup kind=protocol` for the system class. State what the selected quantum
   region is intended to explain and what observable will test the question;
   `skill_lookup skill=analyse-qmmm-trajectory` says which measurements and which
   trajectory or electronic outputs that question needs, so the stages write them.
2. Inspect the system's manifest. When its cell is incompatible with the coupled engine,
   use `system_build` with `rebox_from` and a rectangular box. The replacement solvent
   requires classical equilibration before any coupled stage.
3. In each coupled mandate stage, name the region in its `qm_region.components` field:
   components, named selections, or inline definitions with `of`, deposited `residues`
   and an `atoms` filter. `stage_prepare` resolves this field and partitions the region
   using the Hamiltonian's method. For an expert selection that these fields cannot
   express, use the separate `qm_region` tool as described in `qmmm-preflight`; inspect
   its command resolutions and numbering findings. Resolve boundary treatment and
   electronic-state uncertainty explicitly.
4. `mandate_write` names the Hamiltonian, stages, region, deliverables and ceiling.
   Use named atom pairs for a particular interatomic distance. Review the stage sources,
   validation limits and estimate against the ceiling. Approval is the researcher's:
   `/approve` in Hermes, the dialog in Pi, or `myrmidon approve` at a terminal. Explain
   what will run and end the turn.
5. After approval, `stage_prepare` and `stage_run` carry out each stage. For a
   component-defined region needing partitioning, preparation generates the partition
   and pseudopotential table from the stage's method. It preserves expert partitions,
   derives the stage index, and resolves coordinates or restart inputs from the system
   and preceding stages. Review the returned partition and findings. Use `job_status`
   and `stage_inspect` to inspect completion, wavefunction convergence and run findings.
6. Use the NVE diagnostic and heating measurements to judge whether proceeding is
   supported. `observable_measure` measures the mandate's deliverables: the promised
   measurements, not a ceiling on further supported analysis. For the collected production
   data and the comparison of the classical and coupled descriptions, follow
   `analyse-qmmm-trajectory`. Changed stage lengths or methods require a revised mandate
   and approval.

## Stop

- Missing boundary or electronic-state evidence: state what is unresolved.
- A refused method or engine requirement: address the named precondition.
- A failed or unconverged run: diagnose it before spending again.
- After submission: report the job and booked core-hours, then stop.
- No measurement of the requested property: state the gap; do not invent a result.

## Report

`study_report` records the region, Hamiltonian, sources and validation limits, completed
stages and measured observables. A comparison names the stages compared, their windows,
the definition of each measurement and the sampling limits; values from both kinds of
stage are not by themselves a valid comparison. Interpret the reported numbers in terms of the original
question. Distinguish numerical completion from sampling or scientific convergence and
state unresolved limitations alongside the estimate and actual spend.
