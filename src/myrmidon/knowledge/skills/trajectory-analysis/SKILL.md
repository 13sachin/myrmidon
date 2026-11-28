---
name: trajectory-analysis
description: >-
  Measure classical or QM/MM runs the study already holds and compare them: equilibration
  and effective sample size, pose and pocket RMSD, contacts and hydrogen bonds, radial
  distributions, electronic series, a classical against a coupled description. Also use to
  choose which measurements and outputs a question needs before its stages run. Not for
  running new stages (classical-md, qmmm-simulation), fitting (force-matching) or a failed
  run (troubleshooting).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Compare the ligand's geometry in the classical and the QM/MM runs."
  myrmidon-tools: "study_open mandate_show stage_inspect observable_measure file_read script_run catalog_lookup skill_lookup mandate_write decision_record study_report"
  myrmidon-protocols: "qmmm_ligand_in_protein qmmm_solvated_solute protein_ligand_complex_in_water"
---

## Scope

- In: runs the study holds. Out: measurements and the comparisons those runs support.
- A new run, a longer one or a property the runs did not write is a mandate revision, not
  analysis.

## Decisions

| Whose | What |
|---|---|
| researcher | the question; which atoms and frames answer it; the fit and reference of every geometric measurement; which classical stage is the baseline; what a difference means |
| yours | the procedure below that fits, adapted; the discard window, fit and atom subset, and every departure from the procedure, in `decision_record` (category `analysis`) |

## Workflow

1. `stage_inspect stage=<name> detail="full"` on each stage compared: its runs, segments,
   frames, time covered, analysis topology and engine findings. Its recorded time axis is
   the one to use.
2. `observable_measure deliverable=<name>` for what the mandate promised. A further look uses
   its fields (`stage`, `property`, `target`, `reference_subsystem`, `atoms`, `align_to`,
   `reference_state`, `pairs`, `selection`, `window`, `statistics`); the property list is the
   tool's description, and `catalog_lookup kind=observable` says what each engine states.
3. Name atoms through the study's components, selections and named `pairs`; keep the unit,
   the fit and the reference structure explicit and identical on both sides. `file_read`
   reads a saved series in full.
4. Beyond the offered properties: `script_run` with `code`, `import myrmidon_study as study`,
   `s = study.open()`, then `s.universe(stage)`, `s.select`, `s.energy`, `s.qm_series`,
   `s.coverage`, `s.stage_settings`, and `s.record_measurement` for each number with the run
   it rests on. It writes analysis files of its own, never a study record or engine file.

| Question | Procedure |
|---|---|
| equilibration | each series' `progress`, block by block; several quantities together |
| ligand pose, local geometry | the same reference and fit on both sides; a pocket question fits on the pocket, not the whole backbone; named contacts and internal bonds as series, not only a minimum distance |
| hydrogen bonds | a distance is a contact, not a bond: donor, hydrogen, acceptor and an angular criterion, by a recorded script with an established library (MDAnalysis HydrogenBondAnalysis) |
| solvation | a site-resolved `rdf` or a recorded solvent analysis, its normalisation and shell stated; a peak height is not a coordination number |
| electronic response | first which electronic output the run wrote, for which region; a charged region's dipole depends on its stated coordinate reference; geometry measures neither charge transfer nor bond order |
| forces or a fit | `force-matching`: the same held-out frames on both sides |
| a reaction, boundary, barrier, spectrum or affinity | a method of its own; a fixed classical topology tracks atom identity, not whether QM bonds held |

Stop when:

- no offered property or recorded script takes the measurement: state the gap, report no value;
- a stage the comparison needs has no run or frames: say which; a classical trajectory never
  stands in for a missing coupled one.

## Topics on demand

| When | Read |
|---|---|
| frame spacing, independent samples, a coupled run's clock | `skill_lookup(topic="snapshot-sampling")` |

## Reporting

- The baseline is an unrestrained classical production stage where one exists; against
  equilibration or a restrained stage the comparison is continuity across stages, and is
  called so.
- Per comparison: stages, windows, restraints, ensembles, chemical states; each definition
  (atoms, fit, reference, unit) identical on both sides; the series or distribution, not
  only a mean. Unequal windows are each reported whole.
- A fluctuation (SD) is not the uncertainty of a mean: an effective sample count estimates
  that for one coordinate over one window (Grossfield et al., Living Journal of
  Computational Molecular Science); four blocks are a diagnostic, not replicates.
- A difference over a short run is an observation: say what sampling would test it. Heating
  and annealing are not production; energies of different definitions score neither model;
  QM and MM temperatures are separate evidence; a value the runs lack is reported missing.
