---
name: classical-md
description: >-
  Take a structure or prepared coordinates to a solvated, neutralised, minimised and
  equilibrated system with GROMACS, run or extend classical production MD, and report what
  the engine measured. Use to curate a deposit (chains, gaps, mutations, protonation, metals,
  waters), parametrize a known, novel or docked ligand, several poses or cofactor copies, and
  set up, equilibrate, run or extend MD of a protein, a protein–ligand complex, a
  metalloprotein, a nucleic acid, a bilayer or a small molecule, or refine a model against a
  cryo-EM map; or to pick frames to start other runs from. Not for a QM region
  (qmmm-simulation), analysis of runs already held (trajectory-analysis), an input audit or
  a failed run (troubleshooting).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-kind: task
  myrmidon-uses: "booking-compute structure-curation ligand-parametrization snapshot-sampling coordination-and-open-shell membranes-and-polyanions cryo-em-density-guided-md cryo-em-ligand-placement how-the-harness-works"
  myrmidon-study: how-the-harness-works
  myrmidon-question: "Set up this system in water and equilibrate it — and what will it cost?"
  myrmidon-tools: "study_open study_create catalog_lookup protocol_preview lookup fetch_pdb structure_select ligand_parametrize system_build protocol_write skill_lookup stage_prepare stage_run job_status stage_inspect observable_measure decision_record study_report"
  myrmidon-protocols: "protein_ligand_complex_in_water qmmm_solvated_solute"
  myrmidon-stages: "gromacs.energy_minimization gromacs.molecular_dynamics"
---

## Scope

- In: a deposit (`fetch_pdb`, a .pdb) or a system built outside. Out: an equilibrated system,
  a production run and measured properties.
- Start from the protocol templates `catalog_lookup kind=protocol` gives by `system_class`:
  `protein_ligand_complex_in_water`
  for a deposited complex, `qmmm_solvated_solute`'s classical stages for a solute headed
  for QM/MM.

## Workflow

Each build call takes the previous one's files and findings.

| System | Calls |
|---|---|
| apo protein or nucleic acid | `structure_select` ──► `system_build` |
| complex; holo enzyme with cofactor and metal (metal in `keep`) | `structure_select` ──► `ligand_parametrize` per organic species ──► `system_build` |
| small molecule in water or vacuum | `ligand_parametrize` ──► `system_build` with no structure, the molecule as the one ligand (`solvate: false`, in vacuum no water) |
| built outside (a bilayer) | `system_build` with its structure and topology, `solvate: false` |

- `system_build` runs pdb2gmx, places components, boxes, solvates, neutralises and writes
  the index; it returns its files, net charge, the manifest (component ids, kinds, atoms,
  charges, groups, restraint coverage) and what pdb2gmx decided itself.
- A topology brought in is used as is; a system index keeps its groups.
- A solute that will carry a QM region: clearance beyond the cutoffs, and
  `box_type: cubic` when coupled stages follow, avoiding `rebox_from` re-solvation.
- A failed `system_build` returns each completed step's files and the failing
  log; call again with the change its log names, from the last good files (`solvate: false`
  once it holds its water).

```text
protocol_write system files with kinds · parts with no manifest id as `selections`
               · stages in order: minimisation, restrained equilibration, production
                 (ensemble, temperature, pressure, length, restraints)
               · observables (`rmsd` of the ligand on the backbone, `over` production)
```

For approval to book compute, read `skill_lookup(topic="booking-compute")`.

```text
  ──► approved ──► stage_run stage=<first> through=<last>
  ──► per stage: stage_inspect (step, thermostat, barostat, warnings, files, energy terms)
                 observable_measure deliverable=<name>
                 observable_measure stage=<equilibration> property=temperature|density|pressure,
                   unasked; equilibration is read from each series' `progress`, block by block
  ──► extend a finished run: stage_run continue_run=true, not a fresh one
```

Steepest-descent minimisation removes steric clashes before thermalisation and often stops with `MINIMISATION_NOT_CONVERGED` above a tight force tolerance; read `final_max_force_kj_mol_nm` on `stage_inspect` to tell normal flat-basin stalling from an unresolved steric clash.

Stop when:

- a refusal no study file answers: the system is not what the sequence assumed; say what
  the engine said;
- another segment would pass the ceiling, or "equilibrated" has no criterion: the
  researcher's.

## Decisions

| Whose | What | Where it goes |
|---|---|---|
| researcher | a stage's length; temperature; pressure | `production.duration_ps`, `*.temperature_k`, `npt.pressure_bar` |
| researcher | what equilibration holds, by component or group and atoms (heavy unless they say all or backbone) | `nvt.restraints`, `npt.restraints` |
| researcher | force field and water a topology does not state; a stated box; salt beyond neutrality | words with no lock |
| researcher | the criterion for "equilibrated" when a verdict is asked | `decision_record` with their words |
| researcher | how each number is measured when left open: atoms (alike on every side), superposition and reference frame | ask, or state it in the observable |
| yours | what the conversation left open, from a protocol or the literature | `decision_record` with the source |
| yours | stages the locks leave open, box, solvent, ions, file names, sampling, ranks | recorded |

For choices about the deposit and ligand, read `skill_lookup(topic="structure-curation")`
and `skill_lookup(topic="ligand-parametrization")`.

## Topics on demand

| When | Read |
|---|---|
| a deposit: chains, gaps, altlocs, metals, waters, protonation, mutations | `skill_lookup(topic="structure-curation")` |
| a ligand or cofactor | `skill_lookup(topic="ligand-parametrization")` |
| frames to start other runs from | `skill_lookup(topic="snapshot-sampling")` |
| a metal, prosthetic centre or open-shell region | `skill_lookup(topic="coordination-and-open-shell")` |
| a membrane or polyanion | `skill_lookup(topic="membranes-and-polyanions")` |
| a cryo-EM map: aligning it, density-guided refinement | `skill_lookup(topic="cryo-em-density-guided-md")` |
| candidate ligand placements to compare against a cryo-EM map | `skill_lookup(topic="cryo-em-ligand-placement")` |
| how a study, its ledger, findings and report fit together, and who acts when | `skill_lookup(topic="how-the-harness-works")` |

## Reporting

- `results`: what the deliverables' numbers mean physically; a verdict only against the
  researcher's criterion.
- What `structure_select` and pdb2gmx built or changed; each decision, whose; what stays open.
