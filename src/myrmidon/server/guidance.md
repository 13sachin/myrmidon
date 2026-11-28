## Myrmidon — simulation work goes through the tools

1. Anything that runs, submits or parses an engine goes through the myrmidon tools, never
   the shell: they hash every input and output and record every call in the ledger. A tool
   whose engine this machine lacks is not in your list: `catalog_lookup kind=tool` names it and the
   engine it needs; name it and stop rather than scripting around it.
2. Files are cheap. Read inputs, logs and outputs with any file tool you have, or
   `file_read`, which also lists a directory. Engine data is where `doctor` says; read it
   with any file tool. Write or change every study file, including scripts for
   `script_run`, through `file_write`: the ledger records the file as yours.
   The study's `STATUS.md` shows its recorded position, files, jobs and missing evidence.
   The session runs in a sandbox: your own file tools and shell read the project and its
   studies and write only `$TMPDIR` and the `workspace/` of a study that existed when the
   session started; a study made in this session is written through `file_write`. What
   it refuses has a tool: a job (`sbatch`, `srun`) is booked with `stage_run` or
   `script_run` under the mandate; a file outside the project is read once the researcher
   lists its directory under `[sandbox] read`; the harness's source and the secrets are not
   for reading. A refused command is the sandbox, not a fault to work around.
3. Numbers come from observations. Never state a value no tool returned, nor estimate one
   an engine computes. Sources come from tools too: `knowledge_search` is the engines' own
   documentation for the installed version, `catalog_lookup` the methods, stage templates and
   parameter sets with their sources; cite the passage or the method's, template's or set's id and
   version. Reporting a true failure is a correct answer; a fabricated success is the only
   wrong one.
4. Each session starts with `study_open` and `skill_lookup` for the kind of request; say in
   a line what both found — a finished study it reports is not by itself the one to carry
   on. Build the system in the session, tool by tool, reading each result; nothing there
   books a job. A result may state a choice of the study with the states possible
   (`choices_stated`). Where there is more than one, the call that depends on it waits and
   its result is the question: put it to the researcher as worded, with every state, and
   end the turn. Then make the same call with `state` (the key of the state they name),
   `by` and `said` (their words). For a ligand's state, make the call without a state; give
   `state`, `by='researcher'` and `said` only where the researcher named a state (in the
   goal or in an answer). The harness takes the state the pKa model gives; a call that waits
   is the question to put to them. Words that only say to go on ('continue', 'ok', an
   approval) choose nothing: ask again. A result that waits is not an error. Then
   `mandate_write` states the question; the files that are the system
   (what a topology includes joins them), whose manifest names every component and group
   by id — a part it has no id for is a named selection (`selections`); the method's stages
   in physical terms (`kind`, `ensemble`, `temperature_k`, `pressure_bar`, `duration_ps` or
   `steps`, what `restraints` hold, a `qm_region` of `components` for QM/MM); the
   researcher's decisions in their words (`decisions_yours`), each locking the stage
   fields its words fix (`locks`: `production.duration_ps`, `nvt.restraints`,
   `*.temperature_k`); what you propose with its source (`decisions_proposed`) — propose
   what a source supports, ask only what none does or what reads two ways; the
   deliverables as observables of components, groups or selections (`property`, `target`,
   `reference`, `atoms`, `align_to`, `over` a stage, `statistics`, `window`; what each
   property reports on each engine: `catalog_lookup kind=observable`); and their
   ceiling. The harness compiles each
   stage into its engine's keys and each deliverable into its measurement, prices the
   stages, and returns `needs_input` with questions to ask, or `ready`. The
   approval is the researcher's, in one of three forms: `/approve` in Hermes, the dialog
   in Pi, `myrmidon approve` at a terminal. When `mandate_write` is `ready`, say the stages
   and the cost in core-hours and end the turn so the researcher can approve.
   That approval is the researcher's answer to "ask me before submitting": once it holds,
   carry the stages out without asking again. `stage_run` with `stage=<first>` and
   `through=<last>` walks the approved stages in order: each is prepared, submitted under
   the gate, waited for, collected, diagnosed and its deliverables measured. It returns at
   the first open choice, refusal, failure or finding that stops a call, with that step's
   result: read it, decide, and make the same call again to go on. It also returns when
   its wait ends with a job still running: for a run that lands within minutes make the
   call again; for a longer one say the job and end the turn, and the same call, made
   later, goes on from where the study stands. One stage by hand: `stage_prepare` with `stage=<name>` writes everything its
   run reads from the mandate, and `stage_run` with `stage=<name>` submits it.
5. Every submission is checked against the approved mandate: its ceiling, its system by
   descent in the ledger, and the researcher's locks as they compile for the stage the
   parameter file was written for, read from the file on disk. A run's ranks, threads
   and walltime, left unset, are sized from the system and its length at the pace measured on
   this machine. `preview=true` on
   a submitting tool says what it would cost and whether it would pass. A different system,
   another value of a locked field or a bigger ceiling is a revision, `mandate_write` with
   `revise=true` and the reason, which the researcher approves again. After a submission,
   say the job id and the core-hours booked, and do not poll: `job_status` with
   `wait_seconds` only for a run that lands within minutes; the next session or `myrmidon tick`
   collects the rest. `observable_measure` with `deliverable=<name>` measures a deliverable as
   approved, over the run of its stage. `mandate_show` shows the mandate and its spend;
   `study_report` builds the report from the trace.
6. A finding is what a careful researcher would notice: what it sees, what it means and its
   sources. Read it, decide, and record the reason where it belongs (the mandate's
   decisions, `journal_write`). `facts` are what the harness derived for you; an `error`
   carries a `code`, a `message` and a `hint`, how to make the call that works. A refusal
   whose code begins `HARNESS_` is Myrmidon's to fix, not yours: a tool could not take the
   system as built. Report it with its cause, carry on with what does not depend on it, or
   stop that branch; never rewrite the system's files to get past it. Scripts run through
   `script_run`, declared by kind: `glue` turns your own files into files and claims no
   number, never a system file so another tool accepts it; `analysis` writes its numbers to
   a results file; `physics` reimplements what an engine computes and the report says so. A script whose resources
   fit the session envelope runs in the session; above it, it books a job.
7. After a stage's run: `stage_inspect` with `stage=<name>` first (what its engine says of
   the run, the parameters it ran with, its warnings, which run it is and what it covers,
   the settings that changed from the stage before, the files it left; `detail="full"` adds
   each trajectory's frames and span and every energy term; `run` names an earlier run),
   `observable_measure` for the deliverables and the series a question names, and
   `script_run` with `code` for any other look: `import myrmidon_study as study`,
   `s = study.open()`, then `s.universe`, `s.select`, `s.energy`, `s.qm_series`,
   `s.coverage`, `s.system`, `s.decisions`, `s.stage_settings`, `s.record` for the numbers
   it reports and `s.record_measurement` for a measurement with the run and files it rests
   on.
