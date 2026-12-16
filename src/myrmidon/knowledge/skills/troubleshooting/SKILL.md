---
name: troubleshooting
description: >-
  Audit a run-parameter file without running it (a GROMACS .mdp or a CPMD input: findings,
  what the engine assumes for each key left unset, where each value came from, documented
  alternatives, pseudopotentials and cutoff), or say why a run died, stopped early, hung,
  drifted or produced impossible numbers, or why a structure or system build was refused, and
  what changes before it is resubmitted or continued. Use for "is this input right?", "what
  does this option do?", "which thermostat?", "why did my job fail?". Not for building and
  running a system (classical-md) or a QM/MM preflight (qmmm-simulation).
license: Apache-2.0
compatibility: myrmidon MCP server
metadata:
  myrmidon-kind: task
  myrmidon-uses: "qmmm-region-preparation pseudopotentials-and-cutoff structure-curation"
  myrmidon-question: "Is this input right — and my run stopped: what went wrong, and what do I change?"
  myrmidon-tools: "study_open study_create file_check file_read knowledge_search catalog_lookup job_status job_cancel stage_inspect observable_measure stage_run decision_record protocol_write mandate_write mandate_show"
---

## Scope

- An input file in, an explained audit out: nothing runs, nothing is spent, a fix is a
  separate request.
- A run that ended badly in, a named cause and the change it calls for out. The tools return
  the evidence and its findings; the reading is yours.

## Decisions

| Whose | What |
|---|---|
| researcher | which alternative to use; any change to a file; whether a template's or input set's applicability fits their system |
| researcher | whether to resubmit, and the budget; a change to the chemistry or method the cause points at; whether a run cut short counts |
| yours | the template or set compared against; the passages cited; the cause with the line that shows it; a resource change sized from the log and the scheduler; a method change with its citation; the diagnosis, or a cause ruled out, in `decision_record` |

## Workflow

Audit:

1. `study_open` (or `study_create`; the file is readable from a new study), then `file_check`:
   findings, `provenance` (a stage's template, an input set, a hand edit, unknown) and `keys`.
2. Each key left unset: `knowledge_search` for the option; quote what the engine assumes,
   cited for the installed version.
3. A choice: `knowledge_search` for the decision and each alternative it names.
4. A template or input set that fits: `catalog_lookup kind=inputset` with its id; a key that
   differs is reported, not changed.

Running watches and stopped attempts

- Read the watch's trigger, scheduler state and unavailable reasons. Use
  `stage_inspect(job_id=..., detail="recent")` for the attempt's provisional log history.
  Use the available properties from `job_status` with `observable_measure(job_id=...,
  property=...)` for a numerical series or geometry. For a distance, name the atom pair.
  See [QM region preparation](../_topics/qmmm-region-preparation.md) for what to compare.
- If more evidence is needed, record the wait reason and the observation ID before resuming
  the wait.
- After a watch wakes you, `job_cancel` requests a stop. Any other reply is recorded as the
  reason the job keeps running, with the provisional observations you read for it.
- If a stop is authorized, use `job_cancel(job_id=J)` and inspect its result.
- A stop request remains pending until `job_status` confirms the cancellation. A refusal
  includes the current state and a way to reconcile it. Poll or wait with `job_status` for
  scheduler confirmation and terminal collection. Keep refusals, pending requests and
  confirmed stops distinct.
- Read `watch_events` in the study's `report.json` for the saved trigger, decision,
  cancellation and charge. Look up the event ID from the watch. The estimate can remain
  pending after collection.
- Use the incident evidence reference in the lead summary or report to retrieve the record.
- For a stopped attempt assigned to an operator, use the submission and collection IDs in
  the incident. Open `terminal.log.path` with `file_read` for the full evidence and use
  `stage_inspect(log=...)` to read that exact log. Follow the preparation output paths to
  the recorded input sidecars. Use the earlier-stage and same-stage attempt paths for
  comparison. If a path is missing or changed, cite its recorded identity and state which
  observation is unavailable.
- Give the operator the exact attempt and confirmed outcome, terminal evidence, preparation
  reference, unresolved facts and remaining approved spend.
- Diagnose the stopped attempt from its trigger, terminal evidence and preparation. If the
  attempt needs new preparation, report the change and the authorization it requires.
  Preserve the submitted inputs and wait for an authorized assignment. Any re-preparation
  follows collection and requires an authorized assignment.

Failed run:

| Step | Call | Read |
|---|---|---|
| find it | `study_open` with no path; an untracked run is read from its directory inside a study | `file_read` lists what it left |
| a tracked job | `job_status` with its id | `state`, `exit_code`, `diagnosis`, `log_tail` |
| CPMD or MiMiC | `stage_inspect` on its `cpmd.out` | `log_tail`, `cpmd_error`, `finished_normally`, `md_steps_completed` against `md_steps_requested`; a wavefunction optimisation's `wavefunction_converged`, `scf_iterations` against `scf_max_iterations` |
| NVE without ion temperature control | `stage_inspect` | `eclassic_drift_ha_per_ps` against `eclassic_fluctuation_ha`; how much is too much is the researcher's |
| name the cause | `file_check` the input it lives in; `knowledge_search` its keyword | the line that shows it |
| cut by the time limit | `stage_run` on its stage, `continue_run: true`, when asked | from what that run left |

```text
cause in the method   ──► an input changes
cause in the machine  ──► the resources change
cause in the harness  ──► report it; never repair the system's files
```

Stop when:

- the audit is written; a choice is laid out with its alternatives and asked, none applied;
- an option the installed documentation does not describe, or a file `file_check` cannot
  classify: say so;
- the lines do not settle the cause: quote them and name what would (a longer tail with
  `file_read`, the scheduler's accounting, an identical rerun); do not guess;
- no log at all: the run never computed; `job_status` shows the scheduler's side.

## Topics on demand

| When | Read |
|---|---|
| checking a live coupled job against its prepared QM region | `skill_lookup(topic="qmmm-region-preparation")` |
| a CPMD input's pseudopotentials, LMAX or cutoff | `skill_lookup(topic="pseudopotentials-and-cutoff")` |
| a structure pdb2gmx or the build refused | `skill_lookup(topic="structure-curation")` |

## Reporting

- Audit: a table of each finding with its key, the value or "unset", what the engine
  assumes and the citation; for a choice the alternatives and the question; which values
  came from an input set and which from a hand edit.
- Diagnosis: the cause with its line, the input and key it lives in, the change with its
  citation, and under a mandate what `mandate_show` says remains of the ceiling; then what
  the researcher decides, what was not checked, and plainly when the cause is unknown.
