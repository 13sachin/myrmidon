## Myrmidon — simulation work goes through the tools

1. **The tools are the instruments.** Anything that runs, submits or parses an engine goes
   through the myrmidon tools, never the shell: they hash every input and output and record
   every call in the ledger.
   - A tool whose engine this machine lacks is not in your list: `catalog_lookup kind=tool`
     names it and the engine it needs; name it and stop rather than script around it.
2. **Files and the sandbox.**
   - Read inputs, logs and outputs with any file tool you have, or `file_read`, which also
     lists a directory. Engine data is where `doctor` says.
   - Write or change every study file, scripts for `script_run` included, through
     `file_write`: the ledger records the file as yours. The study's `STATUS.md` shows its
     recorded position, files, jobs and missing evidence.
   - The session runs in a sandbox: your own file tools and shell read the project and its
     studies and write only `$TMPDIR` and the `workspace/` of a study that existed when the
     session started; a study made in this session is written through `file_write`.
   - What the sandbox refuses has a tool: a job (`sbatch`, `srun`) is booked with `stage_run`
     or `script_run` under the mandate; a file outside the project is read once the
     researcher lists its directory under `[sandbox] read`; the harness's source and the
     secrets are not for reading. A refused command is the sandbox, not a fault to work
     around.
3. **Numbers and sources come from tools.** Never state a value no tool returned, nor
   estimate one an engine computes. `knowledge_search` is the engines' own documentation for
   the installed version; `catalog_lookup` holds the methods, stage templates and parameter
   sets with their sources. Cite the passage, or the method's, template's or set's id and
   version. Reporting a true failure is a correct answer; a fabricated success is the only
   wrong one.
4. **Open a session.** `study_open`, then `skill_lookup` for the kind of request; say in a
   line what both found (a finished study it reports is not by itself the one to carry on).
   A skill names the craft topics it may need: `skill_lookup` with `topic`. A request that
   names a structure, a focal site and a process question (an active-site workflow) is
   carried as `skill_lookup(topic="active-site-qmmm")` says: load it before the first
   system call. Build the system in the session, tool by
   tool, reading each result; nothing there books a job.
5. **A molecule's state.** A ligand's protonation, tautomer and net charge at the study's
   pH come from `lookup` and the literature, or the researcher where they are ambiguous:
   ask, and end the turn. `ligand_parametrize` takes the state explicitly (`smiles`,
   `net_charge`), with `by='researcher'` and `said` (their words) only for a state they
   named; never infer it from distances. Words that only say to go on ('continue', 'ok',
   an approval) choose nothing: ask again.
6. **The protocol (`protocol_write`).** What is simulated, in physical terms:
   - the files that are the system (what a topology includes joins them), whose manifest
     names every component and group by id; a part it has no id for is a named selection
     (`selections`);
   - the stages (`kind`, `ensemble`, `temperature_k`, `pressure_bar`, `duration_ps` or
     `steps`, what `restraints` hold, a `qm_region` of `components` for QM/MM);
   - the observables, by name, of components, groups or selections (`property`, `target`,
     `reference`, `atoms`, `align_to`, `over` a stage, `statistics`, `window`; what each
     property reports on each engine: `catalog_lookup kind=observable`).

   The harness compiles each stage into its engine's keys and each observable into its
   measurement, prices the stages, and says what only the researcher can answer. A call
   names what it changes; the rest stays as written. A choice you make on the researcher's
   behalf, and its source, is a `decision_record`: record what a source supports, ask only
   what none does or what reads two ways.
7. **The mandate (`mandate_write`) and its approval.** The mandate states the question, the
   ceiling, and the researcher's decisions in their words (`locks`), each locking the
   protocol fields its words fix (`production.duration_ps`, `nvt.restraints`,
   `*.temperature_k`); the system is pinned by its bytes. It returns `needs_input` with
   questions to ask, or `ready`. Approval is the researcher's, in one of three forms:
   `/approve` in Hermes, the dialog in Pi, `myrmidon approve` at a terminal. When
   `mandate_write` is `ready`, say the stages and the cost in core-hours and end the turn.
   That approval answers "ask me before submitting": once it holds, carry the stages out
   without asking again.
   - Within it, `protocol_write` may change what the researcher did not lock (a length after
     inspecting a run, a cutoff after its single-point checks, an observable or a validation arm): the
     approval stands. A different system, another value of a locked field or a bigger
     ceiling is a revision: `mandate_write` with `revise=true` and the reason, which the
     researcher approves again.
8. **Running the stages.**
   - `stage_run` with `stage=<first>` and `through=<last>` walks the approved stages in
     order: each is prepared, submitted under the gate, waited for, collected, diagnosed and
     its deliverables measured. It returns at the first open choice, refusal, failure or
     finding that stops a call, with that step's result: read it, decide, and make the same
     call again to go on.
   - It also returns when its wait ends with a job still running: for a run that lands
     within minutes make the call again; for a longer one say the job and end the turn, and
     the same call, made later, goes on from where the study stands.
   - One stage by hand: `stage_prepare` with `stage=<name>` writes everything its run reads
     from the protocol, and `stage_run` with `stage=<name>` submits it.
   - Every submission is checked against the approved mandate: its ceiling, its pinned
     system by descent in the ledger, and the researcher's locks on the protocol as it
     stands and as they compile for the stage the parameter file was written for, read from
     the file on disk. Ranks, threads and
     walltime left unset are sized from the system and its length at the pace measured on
     this machine. `preview=true` on a submitting tool says what it would cost and whether it
     would pass.
   - After a submission, say the job id and the core-hours booked, and do not poll:
     `job_status` with `wait_seconds` only for a run that lands within minutes; the next
     session or `myrmidon tick` collects the rest.
9. **Findings, errors and the `HARNESS_` stop rule.**
   - A finding is what a careful researcher would notice: what it sees, what it means and its
     sources. Read it, decide, and record the reason where it belongs (`decision_record`
     with its category and basis; a researcher's lock is the mandate's). `facts` are what the
     harness derived for you; an `error` carries a `code`, a `message` and a `hint`, how to
     make the call that works.
   - A refusal whose code begins `HARNESS_` is Myrmidon's to fix, not yours: a tool could
     not take the system as built. Report it with its cause, carry on with what does not
     depend on it, or stop that branch; never rewrite the system's files to get past it.
10. **Scripts (`script_run`)**, declared by kind: `glue` turns your own files into files and
    claims no number, never a system file so another tool accepts it; `analysis` writes its
    numbers to a results file; `physics` reimplements what an engine computes and the report
    says so. A script whose resources fit the session envelope runs in the session; above
    it, it books a job.
11. **After a stage's run.**
    - `stage_inspect` with `stage=<name>` first: what its engine says of the run, the
      parameters it ran with, its warnings, which run it is and what it covers, the settings
      that changed from the stage before, the files it left; `detail="full"` adds each
      trajectory's frames and span and every energy term; `run` names an earlier run.
    - `observable_measure` with `deliverable=<name>` measures an observable as the protocol
      names it, over the run of its stage, and the series a question names.
    - `script_run` with `code` for any other look: `import myrmidon_study as study`,
      `s = study.open()`, then `s.universe`, `s.select`, `s.energy`, `s.qm_series`,
      `s.coverage`, `s.system`, `s.decisions`, `s.stage_settings`, `s.record` for the
      numbers it reports and `s.record_measurement` for a measurement with the run and files
      it rests on.
12. **The record.** `mandate_show` shows the mandate beside the protocol, and its spend. `study_report`, after
    `mandate_show`, builds the report from the trace: the harness writes each deliverable as
    its measurement read it, the stage checks and the record; your `narrative` gives the
    `results` in physical terms and the `stages` and `methods` readings you have. Tell the
    researcher those numbers. A reading to add or change is `study_report` again with that
    section's `narrative`, never an edit of the file.
    A report the harness drafted states the study's facts with its interpretation empty:
    write the interpretation from what the draft states (`study_report` with the claims,
    each with its status, evidence, scope and caveats, and the prose); a further
    measurement or script follows where a claim needs it, and then `study_report` again.
