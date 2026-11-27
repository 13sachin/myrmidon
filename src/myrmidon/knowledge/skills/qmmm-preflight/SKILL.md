---
name: qmmm-preflight
description: >-
  Check a prepared QM/MM system before any MiMiC core-hour is spent: the QM region and its
  boundary, the total charge and the multiplicity, the vacuum around the QM cell, the
  pseudopotentials, and the review surface qm_region returns. Use when the user asks
  whether a QM/MM input is right, wants a QM region picked or reviewed, asks what MiMiC
  needs before it will run, or is about to launch a coupled run. Do not use to build and
  equilibrate the classical box first (setup-and-equilibrate), to make reference forces for
  a fit (fm-reference), to fit a force field (fm-fit-and-validate), or to explain a run
  that failed (diagnose-a-failed-run).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-question: "Is my QM/MM input right before I spend the allocation?"
  myrmidon-tools: "study_open protocol_lookup protocol_preview mandate_write mandate_show inputset_lookup knowledge_search tool_lookup qm_region stage_prepare stage_run stage_inspect observable_measure job_status study_report"
  myrmidon-protocols: "mimic_qmmm_solvated_solute"
  myrmidon-stages: "cpmd.minimize cpmd.dynamics cpmd.single_point gromacs.mimic"
---

## Scope

Everything between an equilibrated classical box and the first coupled run: the QM region
and the coupled stages of `mimic_qmmm_solvated_solute`. Not here: building the
box (`setup-and-equilibrate`), reference forces (`fm-reference`), the fit
(`fm-fit-and-validate`), a failed run (`diagnose-a-failed-run`). When `qm_region` is
not among your tools, `tool_lookup` names the engine it needs: say so and stop.

## The researcher decides

Into `decisions_yours`, quoted:

- which atoms are quantum: the stage's `qm_region.components` — the manifest's component
  and group ids, or a selection the mandate defines (`selections`: residues of a component,
  atoms within a distance of another) — or for a region they cannot express, `qm_region`'s
  own `selections`, naming this system's own residues and atoms;
- whether a selection that cuts a covalent bond is acceptable, and its boundary treatment
  (`qm_region.boundaries` names original core/cap atoms with `{of, residue, name}`;
  each cap is added once by `add-bound`, and the harness places no link atom). State physical
  charge and multiplicity explicitly. Supported C–C cuts require every core-to-outside bond
  to be declared, ordinary core and monovalent carbon cap potentials, and verified source
  connectivity. Preparation reports MM charge remaining in each affected residue; it does
  not redistribute that charge or round it into the QM charge;
- the QM method when the question names one, and the ceiling.

Into `decisions_proposed`, with the source: the charge `mandate_write` read from the
topology and the multiplicity the partition derived (`derived_multiplicity`, why in its
sidecar), the QM method the protocol's `hamiltonian` names, the padding around the QM atoms
(the stage's `qm_region.padding_nm`, else the method's). Yours, recorded: the order the
protocol states.

## Drive

The preflight runs in the session and spends nothing:

1. `mandate_write` names the structure and topology as the system; the Hamiltonian
   (`hamiltonian.qm`: a functional, each element's file in `pseudopotential_species`, its LMAX
   in `pseudopotential_lmax`, a cap's file in `pseudopotential_boundaries`, as `qmmm-study`
   says: files of the functional's XC, read from the library first; S for hydrogen, P for
   main-group and 2s2p-semicore atoms, D for 3d metals, within the file's columns; a
   monovalent carbon cap at a C–C cut; a cutoff and padding scan owed for a semicore,
   Goedecker or transition-metal potential; `hamiltonian.coupling`); the
   coupled stages in physical terms, each with `regime: qmmm`, its `starts_from` when it
   branches, and its `qm_region`: the components that are quantum, the multiplicity when the
   researcher states one, `padding_nm` when not the method's; a cutoff scan as a stage with a
   `scan`; the decisions, locking the lengths the researcher stated; the deliverables; the
   ceiling. A charge left unstated is the sum of those atoms' topology charges, proposed
   with the manifest as its source. It compiles and prices each stage, a first coupled stage from the machine's
   reference step.
2. `stage_prepare` with `stage=<the first coupled stage>` partitions the region from the
   atoms those components resolved to (prepqm by atom id, the method's pseudopotentials) and compiles the complete run input and
   its MM half. Review its `partition`: `qm_atoms` (count against what the researcher
   described), `declared_charge`, `derived_multiplicity`, `electrons`, `guessed_elements`,
   `min_vacuum_bohr` and `qm_cell_bohr`; read its findings and `file_read` the input in full.
   A region the components and selections cannot express (`add-bound`, a cut through a residue) is
   `qm_region` with the researcher's `selections` first; `stage_prepare` then reads that.
   The approval is the researcher's: `/approve` in Hermes, the dialog in Pi, or
   `myrmidon approve` at a terminal.

Per stage, under the approved mandate: `stage_prepare`, then `stage_run`; each finds what the
stage it starts from left in the ledger. `observable_measure` with `deliverable=<name>` measures
each deliverable; `snapshot_select` picks stored frames by `frames` or `time_ps` (the selected
segment's physical clock), with `run` and `segment` for historical sources. Its state record
says what is preserved; coordinate snapshots contain no electronic checkpoint.

For coupled sources, GEOMETRY and GRO contain coordinates and velocities from the same full
native frame. Its recorded submitted input and TPR establish atom order and the fixed
orthorhombic cell; a sampled MM trajectory is not required. Raw source calls name
`engine="cpmd"`, `qm_trajectory` and `inputs={"cpmd_input": "...", "tpr": "..."}`.
Supply `clock_file` for physical time and `energies` for temperature selection. Index selection
can retain an unavailable time. Fresh and reset-accumulator starts use the local native
step counter; preserved accumulators without proven clock history cannot support time
selection. Unsupported cell dynamics, incomplete native rows or missing mapping evidence
refuse extraction. A snapshot is ionic state, not an electronic restart or a claim that a
later stage uses the same Hamiltonian.

## Stop

- The partition leaves the charge or the multiplicity open: ask; the answer goes into
  `decisions_yours`, and the stage's `qm_region` states it.
- A selection prepqm refuses: report the commands it names; never shrink the region.
- A partition refused with a code beginning `HARNESS_`: Myrmidon could not give prepqm the
  system in the form it reads; report it with its cause, never renumber or rewrite the
  topology yourself.
- A boundary the selection cuts: say what it cuts and hand the decision back.
- `mandate_write` returns `needs_input` (ask); its `ready`: say the stages and their core-hours and
  end the turn.
- After a submission, or one the gate did not make: say what it said and stop.

## Report

`study_report` after `mandate_show`, its `results` narrative in physical terms: the
selection as given and the atom count parsed, the charge and multiplicity with who decided
each, the vacuum, the pseudopotentials, what was not checked, and what the first coupled run
would book; `stages` and `methods` readings when you have them. The harness writes each
deliverable as its measurement read it, the stage checks and the record; tell the
researcher those numbers.
