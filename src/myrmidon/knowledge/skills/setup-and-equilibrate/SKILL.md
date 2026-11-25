---
name: setup-and-equilibrate
description: >-
  Take a structure to a boxed, solvated, neutralised, minimised and equilibrated system with
  GROMACS, and report the numbers the engine measured. Use when the user asks to set up,
  prepare, solvate, neutralise, minimise, equilibrate, run or extend classical MD on a
  protein, a protein–ligand complex, nucleic acid, lipid or small molecule. Not for a QM region or MiMiC
  (qmmm-preflight), reference forces (fm-reference), a fit (fm-fit-and-validate), auditing
  an input without running it (audit-run-parameters), a run that failed
  (diagnose-a-failed-run).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Set up this system in water and equilibrate it — and what will it cost?"
  myrmidon-tools: "study_open study_create protocol_lookup protocol_preview lookup mandate_write mandate_show inputset_lookup knowledge_search tool_lookup journal_write fetch_pdb structure_select ligand_parametrize system_build stage_inspect observable_measure job_status study_report stage_prepare stage_run"
  myrmidon-protocols: "mimic_qmmm_solvated_solute protein_ligand_complex_in_water"
  myrmidon-stages: "gromacs.minimize gromacs.dynamics"
---

## Scope

A structure in, an equilibrated system and its measured properties out, for a protein, a
complex, a nucleic acid, a bilayer or a small molecule: the moves are the same, the values
come from the mandate's stages, compiled with their templates and the force field's
method. `protocol_lookup` names a published sequence whose `system_class` fits
(`protein_ligand_complex_in_water` for a deposited complex,
`mimic_qmmm_solvated_solute` for the classical half of a solute headed for QM/MM). Not here:
the QM region (`qmmm-preflight`), reference forces (`fm-reference`), a fit
(`fm-fit-and-validate`).

## The researcher decides

Into `decisions_yours`, with their words in `said` and in `locks` the stage fields the
words fix:

- the length of a stage, in the language of time (`production.duration_ps`);
- the temperature and pressure (`*.temperature_k`, `npt.pressure_bar`);
- what is held during equilibration, by component or group and its atoms (`nvt.restraints`,
  `npt.restraints`; heavy atoms unless they say all or backbone);
- the force field and the water model when no topology answers them, a box the question
  states, salt beyond neutrality, and the ceiling — words with no lock: the system files,
  the ceiling and the approval hold them;
- for a complex: the chains, the ligand copies, each one's protonation and net charge, its
  atom types and charge method;
- a residue's protonation state where it matters (a histidine's tautomer, an active-site
  aspartate protonated at the study's pH) and every mutation: both are residue names in
  `structure_select`'s `mutations`, with their words in `said`;
- the criterion for "equilibrated", when they ask for a verdict;
- how each number they asked for is measured, when the question leaves it open: its atoms
  (heavy atoms or all, alike on every side), what an RMSD is superposed on and from which
  frame. Ask, or propose it in the deliverable.

Into `decisions_proposed`, with the source: what a published protocol or the literature
supports and the conversation left open. Ask only when no source supports a value. Yours,
free and recorded: the stages the locks leave open, the box, the solvent and ions, file
names, sampling intervals the deliverables need, ranks.

## Drive

A system is built in a few calls, each taking the files the one before returned:

- `structure_select` on the deposit (`fetch_pdb`'s mmCIF, or a .pdb): the chains kept, the
  ligand copies (`ligand` for one, `ligands` for every copy of each name: a cofactor and a
  substrate, one cofactor per chain), the ions and pocket waters to `keep`, the
  `mutations` the researcher stated. It returns one file per ligand copy with the
  dictionary's and PubChem's facts of it, the histidines, metals and what binds them,
  and the crystallisation pH: name in the report what it built or changed.
- `ligand_parametrize` once per organic species, without a state (Dimorphite-DL's is taken
  or the call waits with the question) or with the researcher's `state`, `by='researcher'`,
  `said`: coordinates, .itp, heavy-atom restraints; a metal centre or a heme is refused.
- `system_build`: the polymer's structure, `ligands` (each `structure`, `itp`,
  `restraints`), the force field, the water model, the box type and clearance, salt beyond
  neutrality. It runs pdb2gmx, places the components, boxes, solvates, neutralises and
  writes the index, and returns the system's structure, topology and index, the net charge,
  its manifest (each component's id, kind, atoms and charge, the groups, the restraint
  coverage its topology gives) and what pdb2gmx decided by itself (tautomers, disulfides,
  termini).

By system class:

- an apo protein or nucleic acid: `structure_select` → `system_build`;
- a complex, a holo enzyme with its cofactor and metal (the metal in `keep`): +
  `ligand_parametrize` per species before `system_build`;
- a small molecule in water or in vacuum: `ligand_parametrize` → `system_build` with no
  structure, the molecule as the one ligand (`solvate: false` and no water in vacuum);
- a system built outside (a bilayer): `system_build` with its structure and topology,
  `solvate: false`.

A topology the user brings is used as it is. For a solute that will carry a QM region, a
cell whose clearance exceeds the run's cutoffs. When `system_build` fails at a step it
returns every completed step's files and the failing log: read the log, then call
`system_build` again with what the log says changed, from the last good structure and its
topology (`solvate: false` once it holds its water). Supply an existing index among the
system files to keep its groups; `stage_prepare` adds the QM group for a coupled stage.

Read the findings each build call returns before the next one. `protocol_lookup` names a
published sequence whose stages are a starting point. Then `mandate_write`: the system files
with their kinds (structure, topology, index); any part of the system its manifest has no id
for, as a named selection (`selections`: residues of a component, atoms within a distance of
another); the stages in physical terms, in order (a minimisation, the
restrained equilibration, the production, each with its ensemble, temperature, pressure,
length and restraints); the decisions with their locks; the deliverables as observables
(`rmsd` of the ligand superposed on the protein backbone, `min_distance` from the ligand to
the protein, `over` the production stage, with the `statistics` asked for); the ceiling. It
compiles and prices every stage. The approval is the researcher's: `/approve` in Hermes, the
dialog in Pi, or `myrmidon approve` at a terminal. Say the stages and their core-hours and end the
turn.

Under the approved mandate, per stage: `stage_prepare` with `stage=<name>` writes its `.mdp` and
compiles its run input, from the structure the stage it starts from left; `stage_run` books it,
its ranks and walltime sized by the harness. Extending a finished run is `stage_run` with
`continue_run: true`, never a fresh run. Then `stage_inspect` with `stage=<name>` (the step,
thermostat and barostat it ran with, its warnings, its files and energy terms), and
`observable_measure` with `deliverable=<name>` for each deliverable, with `stage=<name>` and a
property such as `temperature`, `density` or `pressure` for each equilibration stage, unasked.
Equilibration is read from each series' `progress` block by block, several together.

## Stop

- `mandate_write` returns `needs_input`: ask its questions.
- `mandate_write` returns `ready`: say the stages and their core-hours; the turn ends at approval.
- A submission: say the job id and the core-hours booked, then stop.
- A submission the gate did not make: say what it named; a different system or a bigger
  ceiling is `mandate_write` with `revise=true` and the reason.
- A refusal from `system_build` or `stage_prepare` that no file of the study answers: the
  system is not what the sequence assumed; say what the engine said. A code beginning
  `HARNESS_` is Myrmidon's to fix: report it with its cause, never rewrite the system.
- Another segment past the ceiling, or "equilibrated" with no criterion stated: theirs.

## Report

`study_report` after `mandate_show`, its `results` narrative saying in physical terms what
the deliverables' numbers mean, with a verdict only against the researcher's criterion;
every decision and whose it was, and what stays open; `stages` and `methods` readings when
you have them. The harness writes each deliverable as its measurement read it, the stage
checks and the record; tell the researcher those numbers. A reading to add or change is
`study_report` again with that section's `narrative`, never an edit of the file.
