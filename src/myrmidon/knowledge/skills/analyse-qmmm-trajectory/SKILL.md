---
name: analyse-qmmm-trajectory
description: >-
  Analyse an existing QM/MM trajectory, compare it with a classical one, or choose which
  measurements and outputs a QM/MM question needs before its stages run. Preparation is
  qmmm-study, input review qmmm-preflight, a failed run diagnose-a-failed-run, and
  parameter fitting fm-reference and fm-fit-and-validate.
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Compare the ligand's geometry in the classical and the QM/MM runs."
  myrmidon-tools: "study_open stage_inspect observable_measure file_read script_run tool_lookup protocol_lookup skill_lookup mandate_show"
  myrmidon-protocols: "qmmm_ligand_in_protein qmmm_solvated_solute"
---

## Scope

The measurements a QM/MM question needs, taken on runs the study already holds, and the
comparison between a classical and a coupled description that those runs support. New
simulations, longer runs and new property calculations are stages of a mandate, not
analysis; preparing them is `qmmm-study`.

## The researcher decides

The question, which atoms and frames answer it, the fit and reference of every geometric
measurement, which classical stage is the baseline, and what a difference means. Offered
procedures below are starting points with their sources; adapt them to the question and
record where you departed from one.

## Drive

1. `study_open`, then `stage_inspect` with `stage=<name>` and `detail="full"` on each stage
   you compare: its run, segments, frames and time covered, its analysis topology and the
   findings of its engine. The recorded time axis is the one to use.
2. `observable_measure` with `deliverable=<name>` measures what the mandate promised. For
   a further look, its fields are `stage`, `property`, `target`, `reference_subsystem`,
   `atoms`, `align_to`, `reference_state`, `pairs`, `selection`, `window` and
   `statistics`; `tool_lookup` and the tool's own schema hold the rest. The properties
   offered are the tool's description; a property it does not list is not there.
3. Name atoms through the study's subsystems, its selections and named atom `pairs`; keep
   the unit, the fit (`align_to`) and the reference structure explicit on both sides.
   `file_read` reads a measurement's saved series in full when its summary does not answer.
4. An analysis beyond the offered properties runs through `script_run` with `code`:
   `import myrmidon_study as study`, `s = study.open()`, then `s.universe(stage)`,
   `s.select`, `s.energy`, `s.qm_series`, `s.coverage`, `s.stage_settings`, and
   `s.record_measurement` for each number with the run it rests on. It writes analysis
   files of its own, never a study record or an engine file. A topology, frame or atom
   identity the harness refuses is the harness's gap to report, not a file to rebuild.
5. A new run or a property the runs did not write is a revision of the mandate:
   `mandate_write` with `revise=true` and the reason, approved by the researcher with
   `/approve` in Hermes, the dialog in Pi, or `myrmidon approve` at a terminal.

Offered procedures, by question:

- Ligand pose and local geometry: the same reference structure and the same fit on both
  sides; a pocket question fits on the pocket, not on the whole backbone; named contact
  pairs and internal bonds, each as a series, not only a minimum distance.
- Hydrogen bonds: a distance is a contact, not a bond. Occupancy needs donor, hydrogen and
  acceptor named and an angular criterion, measured by a recorded script with an
  established library (MDAnalysis HydrogenBondAnalysis); no offered property computes it.
- Solvation: a site-resolved `rdf` or a recorded solvent analysis; state its normalisation
  and the shell definition. A peak's height is not a coordination number, and a short run
  does not establish the solvent's structure.
- Electronic response: first find which electronic output the run wrote and which region it
  describes. The dipole of a charged region depends on its coordinate reference, which is
  fixed and stated. Geometry does not measure charge transfer or bond order.
- Force reference or a fit: `fm-reference` and `fm-fit-and-validate`, the same held-out
  frames on both sides; a force error alone does not validate populations.
- A reacting region, a boundary, a barrier, a spectrum or an affinity: a fixed classical
  topology is bookkeeping of atom identity, not evidence that QM bonds held; these need a
  method of their own, which a short generic trajectory does not supply.

## Stop

- The question needs a measurement no offered property or recorded script can take: state
  the gap; do not report a value for it.
- A stage the comparison needs has no run, or its frames are missing: say which, and stop
  that comparison; a classical trajectory never stands in for a missing coupled one.
- A measurement refused for the harness's reason: report its code and cause.

## Report

The baseline is an unrestrained classical production stage where the study has one; set
against equilibration or a restrained stage, the comparison is continuity across stages,
and the report says so. For each comparison: the stages and their windows, restraints,
ensembles and chemical states; the definition of each measurement (atoms, fit, reference,
unit) the same on both sides, a requested pocket fit or named contact never replaced by a
global fit or a minimum distance; its series or distribution, not only a mean. Windows of
unequal length are each reported whole, not cut to match.

Keep a fluctuation (SD) apart from the uncertainty of a mean: an effective sample count
estimates it for one coordinate over one window (Grossfield et al., Living Journal of
Computational Molecular Science, on uncertainty and sampling quality), and four blocks are
a diagnostic, not independent replicates. A difference that persists over a short run is an
observation; say what further sampling would test it. Heating and annealing are not
production; energies of different definitions are not a score of either model; the QM and
the MM temperature are each their own evidence. A value the runs do not hold is reported
missing, not estimated.
