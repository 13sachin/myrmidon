# File formats

What myrmidon leaves on disk, for anyone who reads it without importing myrmidon: a study's
manifest and ledger, and a session's transcript. Every file is UTF-8; every `.jsonl` file
has one JSON object per line, appended and never rewritten.

**Versions.** A study states its format in its manifest (`format`, **2**); it covers the
manifest, the ledger and the study's layout. A transcript states its format in the `trace`
event that opens every session in it (`format`, **1**). Adding an optional field keeps a
version, so a reader ignores keys it does not know; removing or renaming an event or a field,
or changing what one means, moves it. There is one current format of each: myrmidon refuses
a study of another format rather than migrating it.

`tests/unit/test_formats.py` holds this page to the code: every event kind written is
described here and nothing else is, every ledger field is listed, every field a session
writes is named under its event, and the version numbers are the ones above.

## Study (workspace format 2)

A study is a directory:

| Path | What it is |
|---|---|
| `myrmidon.workspace.json` | the manifest (below) |
| `myrmidon.ledger.jsonl` | the provenance ledger (below) |
| `NN_name/` | stages, numbered in the order they were made (`01_input`, `02_em`, ...) |
| `NN_name/NN_deffnm/` | one coupled run each: `stage_run` allocates a numbered directory under its stage per submission and never reuses one, since CPMD's output names are fixed |
| `protocol.yaml` | what the study simulates, written by `protocol_write` (below) |
| `mandate.yaml` | the study's mandate, written by `mandate_write` (below) |
| `STATUS.md` | derived view of the recorded study position, accounting, engine environment, files, jobs, deliverables and unread source evidence; replaced atomically after calls and observed job changes, never read as authority; generation time is separate from each job's observation time |
| `observations/observation-<delivery id>.json` | immutable unabridged model-visible observation retained for findings/errors or before transport shortening; contains extras absent from the ledger, excludes private fields, and has a SHA-256 in the result's `detail` reference; `omitted_fields: []` means the inline result is complete; a delivery ID is not a ledger event ID |
| `observations/delivery-<client>-<id>.json` | immutable capture at a client request hook: `boundary`, UTC `captured_at`, and `request_messages`; Hermes also records `session_id` and `api_request_id`; request headers and credential configuration are excluded; this identifies the inspected hook boundary, not remote model receipt |
| `observations/retained-pi-<id>.json` | immutable index of historical/unresolved observation references, with a SHA-256 in Pi's bounded context notice; Pi's native session metadata records additions and supersessions so compaction and reload retain the references; this is transport history, not a scientific issue tracker |
| `<file>.myrmidon.json` | beside an engine input `inputset_apply` rendered: where each of its values came from (below) |
| `<topology>.system.json` | beside a system's topology (in `system/` for one outside the study): the system's manifest, read by its engine (below); a discovery cache, produced again whenever its inputs change |
| `system/<digest>.system.json` | a manifest a mandate pins, kept by its payload digest and never overwritten (below) |
| `system/<sha256>.selection.json` | the atoms a reference of a mandate resolved to, kept by the SHA-256 of its bytes and never overwritten (below) |
| `<run input>.myrmidon.json` | beside a stage's compiled run input: how the topology the engine preprocessed for it stands to the system's manifest (below) |
| `report.md` | the study's report, written by `study_report` from the trace, and the mandate where the study has one: the harness's sections, the model's prose after each, and any section of the model's own after them |
| `report.json` | the report's data beside it, written with every `report.md`: `question`, `mandate_digest`, `revision`, `approval_event`, `core_h_booked`, `core_h_ceiling`, `synthetic` (some run of the study was simulated), `deliverables` (name -> `{property, stage, parameters_from, measured, synthetic, event, file, quantities}`, with the `observable_digest` and `frames` its measurement states, and for one measured on atoms `of` — each side's reference -> the SHA-256 of its selection file — and the `manifest` digest they were resolved in), `stages` (each protocol stage's `{stage, kind, target, reached, checks, jobs, core_h_booked, synthetic}`), `decisions` (every decision the ledger records, each a `study_decision` with its `event`; a prepared molecular form as a `modeling` one), `refused_or_failed_calls` (how many since the first approval), `deviations` (those not made good, each `{kind, ...}`: `unapproved` with its `revision`; `never_ran` with `stage`, `locked_by`; `failed_job` with `stage`, `job`, `state`, `exit_code`; `refused` or `failed_call` with `tool`, `stage`, `event`, `finding`; `revision` with `approver`, `event`), and `values` (every value the report states, with its event and file). A study with no mandate states `question`, an empty `mandate_digest`, `decisions`, `figures`, `steps` (the event ids of its calls), `synthetic` and `values` |
| `inbox.jsonl` | parked questions and notices, and the answers to them (below) |
| `NN_name/.receipt-*/` | a job's node receipt (below) |
| `.myrmidon/` | the harness's own state, not study artifacts: the job store, run scratch, `transcripts/` of `myrmidon run` sessions started in the study, `wakes/` (every wake's transcript and its index), `recovery.json` (the continuation under the mandate, below) and `mandates/` (every mandate revision written) |

The manifest is one JSON object. Fields: `format`, `name`, `description`, `created`, `origin`.

The job store's optional `meta` fields `observed_at` and `last_refresh_attempt_at` are UTC
ISO-8601 times. `refresh_status` is `observed`, `failed` or `not_refreshed`; an older record
without this field is displayed as `legacy_unknown`. A failed refresh retains the last
successful state and observation time, with `refresh_error` describing the failed attempt.
A successful poll clears that error. Rendering a view never updates an observation time.

- `format`: 2.
- `created`: ISO 8601, UTC, to the second.
- `origin`: the project directory that made the study; absent when none did.

## Protocol: `protocol.yaml`

Written by `protocol_write` only (`file_write` refuses it); its fields are
`core/simulation.py`'s `SimulationSpec`: `protocol` (the published sequence followed, as
`<id>@v<N>`), `system` (`description`, `files`: each `path`, `kind` — an artifact kind of the
contracts, with a topology's local `#include` `.itp` files added automatically —, `sha256`
when written and `source` (`<study>/<path>`) for a file another study of the project wrote;
`selections`: name → a definition, `{of, residues, numbering, within}` — `of` a component,
group or selection; `residues` as the `structure` numbers them (`57`, `50-60`) or as the
`deposit` labels them (`A:HIS57`); `within` `{of, distance_nm, coordinates, frame, periodic,
include: atoms | residues}`, measured once on that file; `manifest`: the pinned manifest,
`{path, sha256, digest}`; `resolved`: every reference the protocol makes — each stage's
restraint targets and QM components, each observable's sides, each named selection — →
`{path, sha256, atoms, charge}`, the selection file it resolved to), `hamiltonian` (`mm`
method id read from the topology's force field, plus optional `qm` and `coupling`), `stages`
(each with `name`, `kind` — `energy_minimization`, `molecular_dynamics`,
`single_point_calculation` or `task` —, `regime`, `starts_from` (the stage
whose collected run it continues: by default the one before it, an earlier one when stages
branch, itself to extend a finished run), `ensemble`, `temperature_k`, `pressure_bar`,
`duration_ps`, `steps`, `restraints` (each `{target, atoms: all | heavy | backbone,
k_kj_mol_nm2}`, a target written alone holding its heavy atoms), `sampling_ps` (unset on a
molecular_dynamics stage whose trajectory or energy file an observable reads, its length in
the method's `default_frames_per_deliverable_stage` intervals, in whole steps; an interval
longer than the multiple its engine needs is a whole multiple of it; never coarser than the
stage's own default), and optional `qm_region` (`components`, `charge`, `multiplicity`,
`padding_nm`, `boundaries`), `seed`, `scan`, `converge` and `parameters_from` (the
parameter set the stage runs on: the path of a system file of kind `topology`; unset, the
system's), compiled on
the fly by `execution/stage.py`), and `observables` (name → `property` — compiled by
`analysis/resolve.py` into the measuring call —, `target`, `reference`, `atoms`, `align_to`,
`reference_state` (`stage_start`, `stage_end` of a stage, or a `structure` file), `over`
naming the stage whose run is measured, `statistics`, `window`, `pairs`; or `tool` and
`params` for a number a tool of its own measures). A QM charge `protocol_write` read from
the region's atoms is recorded on the ledger as a `default` decision, and read again from
the system the next time the protocol is written unless the researcher locks one.

## Mandate: `mandate.yaml`

Written by `mandate_write` only (`file_write` refuses it); its fields are `core/mandate.py`'s
`Mandate`, the researcher's bounds on the protocol: `schema` (4), `question` (verbatim),
`system_pins` (each `{path, sha256}`: the protocol's system files and each file a stage's
seed supplies), `locks` (each `said`, the researcher's words, and `locks`, a mapping of
`<stage>.<field>` or `*.<field>` paths — or a `target` and `keys` — to a scalar, a list of
allowed values or `{min, max}`), `ceiling_core_h`, `recovery` (`reruns`, `model_fixes`,
`deadline_h`), `status` (`ready` or `needs_input`), `questions` (at most three, while
`needs_input`), `revision`, `reason` (why a revision was written) and `digest`.

The digest is the sha256 of the file's other fields (as sorted JSON) followed by each pinned
file's path and current sha256, in the order listed: a mandate edited, or a pinned file whose
bytes changed or that is gone, has another digest. The protocol is not in it: a protocol
written again within the locks and the pinned system leaves the approval standing, and the
submission gate holds every job to the locks on the protocol as it stands. An approval is a
ledger event with `tool` `mandate_approve`, written by the researcher's act (`myrmidon
approve`, a client's dialog, Hermes's `/approve`), with `params` `digest`, `approver`, `via`,
`origin`, `revision` and `ceiling_core_h`, the mandate file and the pinned files as `inputs`,
and `mandate` set to the digest. A mandate holds while its digest, computed now, is one an
approval names. Every revision written is kept as
`.myrmidon/mandates/r<revision>-<first 12 digest characters>.yaml`.

## Ledger

`myrmidon.ledger.jsonl`, one event per line, appended by the registry for every tool call made
with the study open — except an unchanged look at something already running (a job poll that
saw nothing new), which is not worth a line. A refused call is an event too.

| Field | What it holds |
|---|---|
| `event_id` | `ev-` and 12 hex digits; what an observation's `provenance_id` names |
| `timestamp` | ISO 8601, UTC |
| `tool` | the tool's name |
| `params` | the call's parameters as validated, defaults filled in |
| `command` | the argv of the binary that ran, or null |
| `engine_versions` | engine name → version string, as discovered for the session |
| `myrmidon_version` | the harness version that wrote the event |
| `inputs` | artifacts the call read (below) |
| `outputs` | artifacts the call wrote (below) |
| `warnings_acknowledged` | warn-severity finding ids the call ran under, accepted by the person making the call |
| `ok` | whether the tool reports success; a refused call is false |
| `findings` | structured findings, retaining severity, source paths, unread rows and comparison details; empty for older events |
| `error` | optional structured failure: `code`, `message`, and `hint`, preserved from the tool result; absent in older events |
| `duration_s` | seconds the tool ran; 0 for a refusal |
| `exit_code` | the binary's exit code, or null |
| `log_tail` | what the tool kept of the binary's last lines, or null; tools keep them on failure. A call that failed in the session has no job record, so this is where its words are |
| `kind` | `call` (it did something), `observe` (a look at something that exists: counted apart from the work), `gate_refused` (the validation gate refused it; nothing ran), `waiting` (in an older study: it met an open choice of the study it did not settle, and nothing ran) |
| `knowledge_refs` | ids of the findings the call surfaced: gate warnings, advisories, an input set's pitfalls; for a file `inputset_apply` rendered, the set it came from as `inputset:<id>@v<N>#<sha256 of its YAML>`; and for a job's collection, the submitting call as `collects:<event_id>`, so a run's files lead back to what the submission read |
| `params_schema` | a short hash of the tool's parameter schema, so a reader can tell a tool that has since changed what it takes |
| `mandate` | the digest of the approved mandate (`mandate.yaml`) a call of a tool that books resources was made under, of the mandate a `mandate_approve` event approves, and of the mandate holding when a measurement was made; empty otherwise |
| `measured` | what a measuring call read (`observable_measure`): `deliverable` (or `""`), `stage`, `property`, `file` (what it was read from), `quantities`, each `{name, unit, statistics}` with the statistics its extractor computed (`mean`, `sd`, `min`, `max`, `final`, or a single `value`), `observable_digest` (the SHA-256 of the Observable measured) and, where known, `frames`; the report states a deliverable from it; `{}` for any other call |
| `result` | what the call found, as the typed result its observation carried, read back by the `result_type` it states: a `measurement` holds the `observable`, its `observable_digest`, the `deliverable`, `quantities`, `file`, `selections` (side -> SHA-256 of its atoms) with their `manifest`, `inputs`, `frames` and the extractor's own `data`; a `study_decision` (`decision_record`) its `category` (`modeling`, `method`, `protocol`, `analysis`, `diagnosis`), `subject`, `choice`, `by` (`researcher`, `model`, `default`), `said` and `basis`; a `prepared_form` the `molecule`, its `hydrogens`, `net_charge`, `mode`, `ph`, `by`, `said` and `basis`; `null` for a call that states none |
| `layouts` | how each atom-bearing output's atoms stand to an input's, as the tool declared for these parameters: `{output, sha256, relation}` with `relation` `new` (atoms of its own), `preserves` (the same atoms in order as `source`, with `source_sha256`) or `mapped` (translated through `mapping`, with `mapping_sha256`); an output no declaration covers has no recorded correspondence |
| `synthetic` | the call read or wrote a file a simulated run wrote (its `.myrmidon.json` sidecar says `synthetic: true`), or a file a synthetic call wrote: its numbers are invented, whatever it computed from them (`--mock`) |

An artifact is an object with fields `path` (relative to the study when it is inside it,
else absolute), `role` (`structure`, `topology`, `mdp`, `tpr`, `trajectory`, `log`, ...),
`sha256` and `size_bytes`. An `atom_mapping` output may also record `check_seconds`,
the elapsed time to read, hash and validate the completed map when recording the event.
Each mapped layout may include the same `check_seconds` value. When a map
covers several outputs, the event checks it once and shares that measurement.

A mapped layout names a hashed `*.atoms.json` file. Its `source` and any range's
`parent.source` are artifacts. A source may carry `source_event` for a recorded producer
or `supplied: true` for a starting structure checked against its supplied topology
or the input rows of a conversion or parametrisation. A `preserves` layout can also mark its input
`supplied: true` when boxing precedes the first pairing with a topology. A supplied
origin identifies the file by SHA-256 and counts atom rows from 1. Its path and
digest must match an input of the operation or a mandate pin. The same check
applies to files in the study and in the project directory. The caller must
have read access, and the file must still match the recorded digest. A missing
producer alone does not establish a supplied origin.

For PDB input, `gmx_pdb2gmx` and `system_build` check the converter's reorder
index against the original atom rows, the written coordinates and the topology.
The map uses the original PDB row numbers, including retained hydrogens. A
supplied PDB answer also reports the model, atom label and serial. With
`-ignh`, the index counts only retained atoms. The map records discarded input
hydrogens as inclusive row spans in `omitted` and rebuilt hydrogens as output
ordinals in `added`, even when the coordinates coincide. A row outside the
index with no evidence of creation stays unmapped. A missing or contradictory
index leaves the conversion without a map. If preprocessing stops before
reading the system layout, the converter's own topology can still verify the
unmodified coordinate output. Its separate layout supports queries through
assembly while the system manifest remains unresolved.

A single-molecule map can record `molecule` and `atom_names` in target order.
For example, `LIG#1 C1` addresses one atom in a selected copy, a bonded molecule,
or its exported structure or ITP. Each separately selected file starts at copy 1.
The optional `bonded_structure` artifact is the MOL2 written by parametrisation.
It and its map stay out of default product listings. Its map traces copied rows
and identifies hydrogens created before charge calculation. A booked collection
uses the submission's event and MOL2 digest, so those hydrogens still originate
at submission. The working copy and intermediate SDF can appear on the ledger
as `conversion_intermediate` outputs. They stay out of default product listings
and retain their writer when read again. An independently supplied bonded file
starts at its own rows.

The GRO and ITP share a map when the topology indices, atom labels, elements
and bonds verify their common export order. Each position is checked against
the bonded input in Å, allowing half an intermediate 0.001 Å unit plus half
a written GRO unit. With no copied positions, a complete graph comparison
retains all possible source rows in `candidates`. An unfinished search, missing
evidence or conflicting rows leave the correspondence unknown.

For a placed molecule, ask `study_ledger(what="atom_origin", event=…, output=…,
atom="LIG#1 C1", origin="position")` for the coordinate or use `origin="parameter"`
for the row of the molecule definition. The answer names the requested `origin`
(position by default) and the `other_origin` available to ask for. They follow
the same maps independently. A target's optional `parameters` replaces its
coordinate mapping with ranges into the parameter sources. An empty list means
the operation supplied no parameter correspondence. Without the field the
ordinary correspondence applies.

Assembly preserves the row order of each included ITP, including for newly
placed hydrogens whose positions are `created`. A reconstructed pose records
the input rows read by name or by the graph matcher. For nonunique matches,
`candidates` lists all supported rows. The optional `copied` table records
the row actually used, reported as `copied_row` in the evidence. It does not
resolve ambiguity or fill a gap if the input graph or search is incomplete.

A rigid fit has a position map only when the ordered heavy atoms retain their
unique names, serials and elements through fitting. The writer applies that
transform to all candidate rows in their original order. A fit alone supplies
no parameters. Each fitted candidate and each rigid decoy has its own map
labelled by output name. The assessment records each move and fitted transform.
Its fitted file's path and hash identify the target of an in-order range from
the original candidate, including its hydrogens. Neither a missing map nor a
changed fitted file invalidates a sibling's range.

**An approval** is an event with `tool` `mandate_approve` (above, under the mandate).

## A system's manifest

`<topology>.system.json` is one JSON object, written whole by the engine that reads the
system (GROMACS: from what `grompp -pp` preprocessed under the context), reused while every
file it lists hashes the same under the same context and producer, else written again:

| Field | What it holds |
|---|---|
| `schema_version` | 1 |
| `producer` | `extractor` (the reader's version) and the engine's version |
| `status` | `resolved`, or `unresolved` with `findings` saying why (the engine's own words when it stopped) |
| `context` | `defines` and `include_paths` the engine was given; empty is a stated default |
| `files` | every input a fact was derived from, `{role, path, sha256}`: the topology, each file it includes (inactive branches too), the structure, the index and the deposit's residue map when read; `sha256` null for one named and not found |
| `closure_verified` | whether the files listed are the ones the engine read: only then is the manifest reused |
| `n_atoms` | the atoms the topology lays out |
| `templates` | molecule -> its atoms `{name, resname, resnr, charge}` in order |
| `components` | `{id, molecule, kind, index, copies, start, atoms_per_copy, charge, residues}` in layout order; `id` is `<molecule>#<n>`, or `<molecule>#<n>-<m>` for a population of `copies` identical copies, each still `<molecule>#<k>`; ordinals are 1-based; `charge` per copy, null when unresolved; `residues` `{offset, resname, number, label}` with `label` the deposit's (`A:HIS57`) when the deposit corresponds |
| `atom_mappings` | optional hashed map references, each with `role`, `path` and `sha256` |
| `groups` | name -> component ids |
| `correspondence` | `structure` and `deposit`, each `{status: verified \| unresolved \| absent, finding}` |
| `capabilities` | `<engine>:<name>` -> `{context, status, coverage, value, finding}`: a restraint switch's `coverage` as `{molecule, atoms, parameters, components}` read from the engine's preprocessing of exactly that context |
| `digest` | SHA-256 of the canonical payload (sorted keys, no whitespace) without `digest` itself |

A component's optional `chain` is the chain identifier in its topology molecule name.
For `study_ledger(what="atom_origin")`, `protein A:10 CA` uses deposit labels when
verified. In their absence it can refer to structure residue 10 of the unique protein
whose topology names chain A. Use the molecule and one-based copy for repeated atoms,
for example `LIG#1 C1`, `SOL#2 OW` or `CL#1 CL`. An `unknown` answer gives a `reason`
and the evidence up to the gap.

A manifest a mandate pins is copied to `system/<digest>.system.json`; each reference it
resolves is kept as `system/<sha256>.selection.json`, one JSON object with sorted keys and no
whitespace, whose SHA-256 is its identity:

| Field | What it holds |
|---|---|
| `manifest` | the digest of the manifest it was resolved in |
| `reference` | the name it was resolved for; empty for a definition alone |
| `definition` | the selection's definition, when it is one |
| `spans` | its atoms as 1-based inclusive ordinal spans `[first, last]` |
| `derivation` | how: the component, group, alias, residues or distance each step took |
| `coordinates` | for a distance, `{path, sha256, frame}` of the file it was measured on |
| `charge` | the sum of its atoms' topology charges; null when one is unresolved |

A consumer reads these, never the definition again: a measurement selects the spans in
MDAnalysis's 0-based `index`, a QM partition adds them by prepqm's 1-based `id`, a stage's
restraints hold exactly them under the atom filter.

Beside a stage's compiled run input, `<run input>.myrmidon.json` says how the topology the
engine preprocessed for it (`<run input stem>.pp.top`) stands to the manifest: `manifest`
(its digest), `layout` (`verified` when the molecules and atom names are the manifest's,
ordinal by ordinal, else `differs`), `parameters` (`same` or `differ`: a fitted topology's
charges), `restrained_atoms`, `restraints` (`exact` or `differ` against what the stage's
restraints ask; absent when a define of the caller's own replaced them), `preprocessed` and
`written_by`. A run input whose layout differs, or whose restraints hold other atoms than
asked, is refused.

The ledger does not hold what a tool returned; the transcript does (`tool_result.obs`).

## The node receipt: `.receipt-<8 hex>/`

A job whose node reads files gets a receipt directory beside its run, named in the job's
spec (`receipt`; `receipt_inputs`, the files the tool names, else those the submitting call
consumed), and their hashes at submission in the job store (`meta.input_hashes`: absolute
path → sha256; `meta.after`: the jobs it waits on). On the node the job script writes
`input_hashes.before` (a `sha256sum` listing of those files, after any dependency it waits
on has ended) before the engine starts, and `execution.json` once it ends: `job` (the
scheduler's id, or the local handle), `started`, `finished` (ISO 8601, UTC) and
`exit_code`. Collection compares `before` with the submission's hashes; a file that differs
— other than into what a job it waited on wrote, by that job's collection in the ledger —
refuses the job's result (`RECEIPT_INPUT_CHANGED`), and the collecting observation carries
the `execution` record. A job refused so is never rerun identically by a tick.

## Rendered engine inputs

Beside every file `inputset_apply` writes (an `.mdp`, a CPMD input) lies a JSON object of the
same name plus `.myrmidon.json`, which `file_check` diffs the file against:

| Field | What it holds |
|---|---|
| `inputset`, `protocol_version` | the stage template rendered (or, outside a mandate's stages, the input set) and its version |
| `stage` | the mandate stage the file was rendered for; null for an input set rendered outside them |
| `method` | the methods it was compiled with, `<id>@v<N>`; null for a set rendered alone |
| `renders` | the file kind: `mdp`, `cpmd_inp` |
| `values` | key → the value written |
| `origin` | key → `template:<id>@v<N>`, `stage:<name>.<field>` (the stage's physical terms), `method:<id>@v<N>`, `inputset:<id>@v<N>` (an input set), `system:<rule>` (read from the system's files), or `user` |
| `owner` | key → whose decision it is, read from its origin: `purpose` (a template's or purpose set's value), `method`, `system`, `researcher` (a mandate stage's terms, an override) |
| `overridden` | key → `{owner, by, why}`: a set that decided another owner's key, and its reason |
| `read` | key → `{rule, files, sha256}`: the study's files a fact was read from, and their hash |
| `engine_defaults` | the key catalog (`gromacs-2021.6`) whose default every key not written takes |
| `overrides` | key → `{inputset, user}`: a stated value the caller changed |
| `invariants` | each rule checked at render: `id`, `status`, `message`, `detail` |
| `sources` | the sets' sources: `kind`, `text`, `locator`, `sha256`, `evidence` |
| `written_by` | `inputset_apply` |

## The continuation's files

`myrmidon tick` carries a study on under its approved mandate one pass at a time and leaves
everything it knows in the study (`orchestration/continuation.py`, `orchestration/spool.py`):
an append-only JSONL inbox beside the ledger, and its working record under `.myrmidon/`; the
study's decisions are results on the ledger (`study_decision`).

### Inbox: `inbox.jsonl`

A question or notice: `entry_id` (`in-`…), `ts`, `kind` (`question` or `notice`),
`subject`, `question`, `evidence` (lines), `options` (each `id` and `text`), `cites`. An answer is a line with `answers` (the question's id),
`option` (the option's id) and `by` (a user name), and the same `subject`. A question with
no answer line is open, and the study waits on it.

### The continuation's record: `.myrmidon/recovery.json` and `.myrmidon/wakes/index.jsonl`

`recovery.json` is one JSON object, replaced atomically and written before each
action it records. Facts about the study persist across mandates: `handled` (the failed
`job_status` collections dealt with, whoever collected them), `pending` (those of them a
wake has yet to be told of), `collected` (the jobs a tick
collected: only their failures are rerun; one the agent collected is the agent's to fix),
`chain` (the ledger event of each rerun → the submission it repeats) and `shown` (the
collecting ledger events a wake has been told of). The rest belongs to the approved mandate
named by `digest` and starts afresh with a newly approved one: `reruns` (a chain's first submission → the identical reruns made of
it, at most the mandate's `recovery.reruns`), `fixes` (the wakes that carried a failure,
against `recovery.model_fixes`), `granted` (wakes the researcher's `continue` answers
added), `woke` (the agent has been woken under this mandate), `notified` (with no wake model,
the researcher was told the study waits on a session), `parked` (the inbox questions asked
under it), `read` (the answers to them carried out) and `stopped` (the researcher answered
`stop`). A failure from before the study's first mandate was approved is not acted on. A
question offers `continue`, `stop` and `revise` (the deadline's, `stop` and `revise`). Only a
plain failure of a job that waits on nothing is rerun; a cancelled job is left as it is.

Each wake appends two lines to `wakes/index.jsonl`, both with `ts`, `fix` (it carries a
failure) and `prompt_sha256`: `event: "started"` before the agent runs, and `event: "ended"`
with `stop` (how its turn ended), `answer` (its last reply) and `transcript` (the native
loop's transcript in `wakes/`) with its `sha256`.

## Transcript (format 1)

A run's transcript is `<id>.jsonl`. `myrmidon run` writes it into the study it starts in
(`.myrmidon/transcripts/`), or under `<studies_root>/.sessions/runs/` with no study open.

Every event has `ts` (ISO 8601, UTC, to the second) and `kind`; the fields below are the
rest. A run opens with `trace`, then `system`. Each question is `user`, then the work,
then `episode_end`. A loop started from a saved history appends to the same file, opening
again with `trace` and then `resumed`.

### The model's requests

Every request to the model is recorded verbatim. `model_calls()` in
`myrmidon.server.agent.transcript` rebuilds each one — the full message list, the tools, the
settings — by concatenating `append`s and resolving schema hashes, and refuses a trace that
does not add up.

#### `trace`

Fields: `format`, `resumed`, `model`, `endpoint`, `adapter`, `versions`.

What served this session: the transcript format, whether this is a resume, the model as the
endpoint names it, the endpoint's name (null: the provider's own server), the adapter making
the calls (`PydanticCompletion` for a real model), and `versions` (`myrmidon`,
`pydantic-ai-slim`).

#### `tool_schemas`

Fields: `sha256`, `schemas`.

A set of tool definitions offered to the model, written the first time the session offers
it; `model_call.tools` names it by `sha256` (of the set as sorted-key JSON). Each schema is
`{"type": "function", "function": {"name", "description", "parameters"}}`, the parameters a
JSON Schema.

#### `model_call`

Fields: `call`, `turn`, `model`, `model_s`, `append`, `tools`, `settings`, `stubbed`, `response`, `error`.

One request. `call` counts every request in the session, `turn` the model replies of the
current question, the failed one included. `append` holds the messages added to the history
since the previous request, in OpenAI chat form (`role` `system`, `user`, `assistant` with
optional `tool_calls`, or `tool` with `tool_call_id`) — every text the model was given is in
some request's `append`. `tools` is a `tool_schemas` hash. `settings` holds the sampling
parameters and, on a session's first turn, `tool_choice: "required"`; never the endpoint's
address or key. `model_s` is the request's wall time. `stubbed`, when present, counts the
tool results sent as their outcome and summary line alone: those from before the current step
of ten model calls (the whole is in the earlier request's `append`).

Exactly one of `response` and `error`. `response` has `content` (text, or null),
`tool_calls` (`id`, `name`, `arguments` as a JSON string), `reasoning` (what a reasoning
model wrote first, or null; recorded, never sent back), `finish_reason` (`stop`,
`tool_calls`, `length`), `provider_finish_reason` (the server's own word) and `usage`
(`prompt_tokens`, `completion_tokens`, or null). `error` is the failure's text with any key
replaced by `[api_key]`. A request cut short by Ctrl-C leaves no `model_call`; what it
carried is in the next one.
A request that timed out or met a server error (5xx, 429, a lost connection) is made again
up to twice: each failed attempt is a `model_call` with `error` and the same `turn`, a retry's
`append` is empty, and only the last failure ends the question with `error`.

#### `resumed`

Fields: `n_messages`, `sha256`, `append`, `replace`.

A loop started from a saved history. Exactly one of `append` (the part of the restored
history the trace does not hold yet) and `replace` (the whole history, when it is not the
one the trace implies). `sha256` is of the restored history (sorted-key JSON);
`model_calls()` checks it.

### The work

#### `system`

Fields: `content`.

The system prompt the session started with.

#### `user`

Fields: `content`.

A question, as typed.

#### `tools`

Fields: `n_tools`, `schema_chars`.

How many tools the session shows the model and their size as JSON, once per session.

#### `turn`

Fields: `turn`, `prompt_tokens`, `completion_tokens`, `model_s`, `history_chars`, `tool_calls`, `finish_reason`, `opening`, `closing`, `tools_s`.

One model reply: its tokens (null when the adapter reports none), the request's wall time,
the size of the history sent, how many tool calls it made, and the finish reason. `opening`
is true on the session's forced first turn; `closing` is true on the last turn the question
allows, which offers no tool and tells the model so (the note is a `user` message in that
request's `append`); `tools_s` is the time its tool calls took.

#### `usage`

Fields: `prompt_tokens`, `completion_tokens`.

The question's token totals so far, after each reply.

#### `tool_call`

Fields: `tool`, `args`, `turn`, `error`.

A tool call the model made. `error` is `bad-args` (the arguments were not JSON; no `args`),
`unknown-tool` (no such tool) or `phase-scope` (a tool another phase of a workflow's lead
offers, named with those phases); either way the call did not reach the registry, and the
model was told why.

#### `tool_result`

Fields: `tool`, `ok`, `provenance_id`, `obs`, `turn`, `wall_s`, `elapsed_s`, `result_chars`, `truncated`, `failure`, `tags`.

What the registry returned. `obs` is the whole observation, numbers and findings included —
the model was shown a view of it, capped at 8000 characters (`result_chars` before the cap,
`truncated` if it bit; the exact text is in the next `model_call.append`). `provenance_id`
is the ledger event, or null with no study open. `failure` is why the registry did not run
the tool (`invalid_params`, `no_workspace`, `gate_refused`, `raised`), null when it ran.
`tags` are the tool's. `wall_s` is the call's
time, `elapsed_s` the time since the question.

#### `assistant`

Fields: `content`.

The answer: a reply with no tool calls.

#### `truncated`

Fields: `content`.

The reply hit the output-token limit; what came back is not an answer.

#### `error`

Fields: `error`.

The model request failed (the same text as `model_call.error`); the question ends.

#### `interrupted`

Fields: `n_turns`.

The researcher pressed Ctrl-C; the question is dropped, the session kept.

#### `episode_end`

Fields: `stop_reason`, `n_turns`.

How the question ended: `COMPLETED`, `MAX_TURNS`, `TOKEN_BUDGET`, `WALL_CLOCK`,
`MODEL_ERROR`, `TRUNCATED` or `INTERRUPTED`.

### Workflow journal

The workflow appends checkpoints to the study's `transcripts/lead.jsonl` alongside
the lead conversation. Existing `phase`, `session`, review, revision, decision and
allowance records keep their meanings. Older transcripts resume in place.

| Additional event | When written | Contents |
| --- | --- | --- |
| `role_assignment` | Before the role runs | Unique `assignment_id`, role, phase, checkpoint, round, model route, limits, billed allowance, job, watch event, recovery submission, stage, attachment digests, review digest, mandate digest, disposable `runtime_dir` and the ledger position for a review |
| `assignment_tool` | On every scoped refusal and on successful calls for runners with recorded client information | `assignment_id`, tool `name`, `ok`, `provenance_id` when present, `result_sha256` over the serialized observation before the line ending and, on refusal, `refusal` |
| `relay_reservation` | Before forwarding an inference | `assignment_id`, one-based `call` and reserved `usage` |
| `relay_settlement` | When that attempt ends | Same identifiers, HTTP `status` (0 if unavailable), `measured`, reported `cached_tokens` (null if unknown) and charged `usage` |
| `role_result` | After reconciling usage and before changing phase | Matching `assignment_id`, role, provenance references and a `result` with outcome, reason, final text, usage, transcript reference and any error or wait details |
| `approval_wait` | When a reviewed proposal still needs approval | Separate `review_digest` and `mandate_digest` |

The optional `assignment_tool.refusal` object records the error's `code`, `message`,
`hint` and `argument_names`. Validation errors give the validator's field paths
(including missing fields) and messages without input previews. When no field
path is available, `argument_names` lists the supplied top-level keys. A call
rejected before the ledger has no provenance ID.

For each offered tool, the first invalid call or explicit schema lookup in an
assignment returns the full `tool_schema`. Later invalid calls keep their own
diagnostics and a reminder in `error.hint`. Each explicit
`catalog_lookup(kind="schema", query="<tool name>")` returns the schema again.

For Pi, `role_assignment` and `role_result` also carry a `runner` object with
`name`, exact `version` and named `endpoint`. The assignment ID in
`result.transcript_ref` selects its records here. Each Pi `relay_reservation`
gives the call number, model, `messages_sha256` and `tools_sha256` over the
JSON values sent by the relay. The journal keeps the final answer and charges.
The disposable Pi conversation is removed.

A review digest identifies the evidence shown to the critic. Approval still comes
from a person's record for the mandate. A completed role result alone establishes
neither approval nor a successful booking. For both native and supervised roles,
the assignment ID references the relay records in the journal. Native
`model_call` events with an `assignment_id` describe metered attempts. Neither
these events nor their `role_result` totals incur a second charge. Older
transcripts without reservations retain their original accounting.

The native adapter reserves the serialized prompt and tool declarations by
byte count, including image bytes, plus the requested output cap. A new native
lead episode still schedules its closing account from measured growth and
billing. Interrupted work must fit the remaining local allowances on restart.

All conductors lock the study's `transcripts/lead.jsonl` from reading the
balance through flushing the reservation to disk, even when the conversation
is recorded elsewhere. The lower of the configured study ceiling and the
allowance issued against `spent_before` applies. A cancellation or deadline before dispatch leaves that
reservation charged. Each attempt counts once, including retries.
A successful response must finish with a stop or tool call and a stream must
also deliver `[DONE]`. Both token
counts must be positive integers and agree with any reported total. Valid
usage replaces the reservation even when it exceeds the amount held.
An outstanding or unmeasured attempt retains the full input bound and output cap
with no cache credit. The per-call `usage` counts `model_calls`, `prompt_tokens`,
`completion_tokens`, `cached_tokens` (part of the prompt) and `new_tokens`
(incremental prompt plus completion). The study and billed totals count the
whole prompt plus completion. Only unused local allowances and the original
deadline carry into a restart of interrupted work.

### Supervised assignment

The host launches a single command with a fresh working directory and two
connected sockets. Standard input contains one JSON object with the descriptor
numbers `tools` and `relay` and a disposable bearer `token`. The tool socket
sends the opening `messages`, `model`, `tools`, `first_tools` and `result_limits`
as one JSON line. Each subsequent request line contains `name` and `arguments`
and receives one observation line. The relay socket speaks HTTP/1.1 with
`POST /assigned/chat/completions`. The host must supply a safe prompt bound for
the route and the provider must enforce its completion cap.

Standard output holds a single JSON result with `outcome`, `reason` and
`final_text`. The host checks a completed answer against the relay and supplies
the usage and transcript reference itself. Cancellation is polled every 50 ms.
The supervisor allows one second to reap the process tree, close both sockets
and the provider connection, and stop the relay. It removes the working
directory and policy file even on failure. If the supervisor itself is killed,
the kernel closes its sockets and the reaper stops the client and descendants.
Recovery removes the unfinished assignment's `runtime_dir` including the work
directory and policy file before another runner starts.
The tool session separately waits up to two seconds for an admitted action.
If it remains unsettled, the workflow stops and blocks automatic replay.
