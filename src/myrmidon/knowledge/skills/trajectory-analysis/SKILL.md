---
name: trajectory-analysis
description: >-
  Measure classical or QM/MM runs the study already holds and compare them: equilibration
  and effective sample size, pose and pocket RMSD, contacts and hydrogen bonds, radial
  distributions, metal coordination, bilayer and polyanion properties, electronic series, a
  classical against a coupled description, independent frames. Also use to choose which
  measurements and outputs a question needs before its stages run. Not for running new
  stages (classical-md, qmmm-simulation) or a failed run (troubleshooting).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-kind: task
  myrmidon-uses: "booking-compute coordination-and-open-shell snapshot-sampling membranes-and-polyanions pocket-and-process-metrics active-site-qmmm study-review how-the-harness-works"
  myrmidon-study: how-the-harness-works
  myrmidon-question: "Compare the ligand's geometry in the classical and the QM/MM runs."
  myrmidon-tools: "study_open stage_inspect observable_measure file_read script_run catalog_lookup skill_lookup protocol_write decision_record study_report"
  myrmidon-protocols: "qmmm_ligand_in_protein qmmm_solvated_solute protein_ligand_complex_in_water"
---

## Scope

- In: runs the study holds. Out: measurements and the comparisons those runs support.
- A new or longer run, or a property the runs did not write, is not analysis: for it,
  read `skill_lookup(topic="booking-compute")`.

## Workflow

1. `stage_inspect stage=<name> detail="full"` on each stage compared: runs, segments,
   frames, time covered, analysis topology, engine findings; use its recorded time axis.
2. `observable_measure deliverable=<name>` for what the protocol names. A further look uses
   its fields (`stage`, `property`, `target`, `reference_subsystem`, `atoms`, `align_to`,
   `reference_state`, `pairs`, `angles`, `dihedrals`, `selection`, `window`, `statistics`,
   cutoffs); its description lists the properties, `catalog_lookup kind=observable` what
   each engine states.
3. Name atoms by component, selection or named atom (`"protein A:219 O"`), never a serial
   copied by hand; keep unit, fit and reference identical on both sides. `file_read`
   reads a series whole.
4. Beyond the offered properties: `script_run` with `code`, `import myrmidon_study as study`,
   `s = study.open()`, then `s.universe(stage)`, `s.select`, `s.energy`, `s.qm_series`,
   `s.coverage`, `s.stage_settings`, and `s.record_measurement` for each number with the run
   it rests on. It writes its own analysis files, never a study record or engine file.

| Question | Procedure |
|---|---|
| equilibration | each series' `progress`, block by block; several quantities together |
| ligand pose, local geometry | the same reference and fit on both sides; a pocket question fits on the pocket, not the whole backbone; named contacts, `bond_angle` and `dihedral` as series, not a minimum distance alone; `circular_concentration` says how settled a dihedral is |
| hydrogen bonds | `hydrogen_bonds` on a structure with bonds (the run's .tpr), each bond's occupancy in its table; a distance is a contact, not a bond |
| solvation, metal sites | `skill_lookup(topic="coordination-and-open-shell")` |
| electronic response | which electronic output the run wrote, for which region; a charged region's dipole depends on its coordinate reference; geometry measures neither charge transfer nor bond order |
| a reaction, boundary, barrier, spectrum or affinity | a method of its own; a fixed classical topology tracks atom identity, not QM bonds |

Stop when:

- no offered property or script takes the measurement: state the gap, report no value;
- a stage the comparison needs has no run or frames: say which; a classical trajectory never
  stands in for a missing coupled one.

## Decisions

| Whose | What |
|---|---|
| researcher | the question; which atoms and frames answer it; the fit and reference of every geometric measurement; which classical stage is the baseline; what a difference means |
| yours | the procedure in [Workflow](#workflow) that fits, adapted; the discard window, fit and atom subset, and every departure from the procedure, in `decision_record` (category `analysis`) |

## Topics on demand

| When | Read |
|---|---|
| frame spacing, independent samples, a coupled run's clock | `skill_lookup(topic="snapshot-sampling")` |
| a metal, prosthetic centre or open-shell region | `skill_lookup(topic="coordination-and-open-shell")` |
| a membrane, polyanion or QM solvent | `skill_lookup(topic="membranes-and-polyanions")` |
| a proton transfer, attack geometry, metal polyhedron, cofactor or ring pucker, a free-energy surface of two coordinates | `skill_lookup(topic="pocket-and-process-metrics")` |
| an active-site study's comparison across arms and starts, its figures and its claims | `skill_lookup(topic="active-site-qmmm")` |
| reviewing a study independently, before spend or before its report stands | `skill_lookup(topic="study-review")` |
| how a study records runs and findings | `skill_lookup(topic="how-the-harness-works")` |

## Reporting

- The baseline is an unrestrained classical production stage where one exists; against
  equilibration or a restrained stage it is continuity across stages, and called so.
- Per comparison: stages, windows, restraints, ensembles, chemical states; each definition
  (atoms, fit, reference, unit) identical on both sides; the series or distribution, not
  only a mean. Unequal windows are each reported whole.
- A fluctuation (SD) is not the uncertainty of a mean: an effective sample count estimates
  that for one coordinate over one window (Grossfield et al., Living Journal of
  Computational Molecular Science); four blocks are a diagnostic, not replicates.
- A difference over a short run is an observation: say what sampling would test it. Heating
  and annealing are not production; energies of different definitions score neither model;
  QM and MM temperatures are separate evidence; a value the runs lack is reported missing.
