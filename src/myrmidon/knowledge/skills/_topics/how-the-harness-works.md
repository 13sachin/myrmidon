---
name: how-the-harness-works
metadata:
  myrmidon-kind: study
  myrmidon-question: "What does a study record and who acts when?"
  myrmidon-uses: "annealing-and-nve-check classical-md study-review"
---
# How the harness works

The orientation every lead session is given, in depth: what each object is, where it lives
in a study, which tool reads it, and who acts when.

## The objects

- **spec**: the researcher's description of the study (system, states, stages and their
  lengths, observables, comparisons, ceiling). The harness builds the protocol and the mandate
  from it and pins the revision it built from (`spec/`). A change of what it decides is built
  again; a change of prose alone is not.
- **protocol** (`protocol.yaml`): what is simulated, in physical terms: the system's files and
  selections, the Hamiltonian, the stage graph, the named observables. `protocol_write` changes
  what the researcher did not lock; the mandate's approval stands while it does.
- **mandate** (`mandate.yaml`): the question, `ceiling_core_h`, the researcher's `locks` and the
  `recovery` bounds. Only the researcher approves it, outside any session. A different system,
  another value of a locked field or a larger ceiling is a revision they approve again.
- **stage**: a protocol node of one `kind` (minimisation, dynamics, single point or a task
  defined by a supplied deck). `starts_from` names the stage that supplies the coordinates.
  `parameters_from` names a topology file in the system.
- **run, segment**: a submission of a stage and its collection. A continuation of a stage that
  ended short or on a finding adds a segment to the same run; a measurement joins the segments.
- **ledger** (`myrmidon.ledger.jsonl`): every call, its inputs and outputs by SHA-256, typed
  results, findings, decisions. Append-only; the reports, `STATUS.md` and every read tool below
  are views of it.
- **deliverable**: a protocol observable the report owes. `observable_measure` measures it over
  its stage's run; the harness computes the statistics with their window and uncertainty.
- **finding**: what the harness noticed about a stage (`warn`, `block`, or one that holds a
  claim). It is open until a later call acknowledges it, the researcher decides on it, or the
  stage is run again. A finding that stops the walk is the researcher's.
- **decision point**: an NVE stage that starts from an annealing is the check before heating.
  Once it is collected the walk waits for the lead's `decision_record` on it, recorded after
  its latest run (`skill_lookup(topic="annealing-and-nve-check")`).
- **report**: `report.md` with `report.json`. The harness writes every number, check and figure
  link; you add `claims` (status, evidence, scope, caveats) and `narrative` prose. A report
  is `current` only while no run, measurement or figure came after it.

## Classical MD approval

For the lock fields, read Decisions in `skill_lookup(skill="classical-md")`.

```text
mandate_write  question · their words as `locks` · ceiling
```

## Who acts when (a workflow with a lead)

```text
spec ──► harness builds protocol + mandate ──► critic reviews the proposal
     ──► researcher approves (outside any session)
     ──► harness walks every stage: prepare, submit, collect, inspect, measure
            ├── an NVE check of an annealing collected ──► you read its measurements and
            │     decide once: decision_record on the check goes on to heating; a continued
            │     anneal, or a new anneal and check, is run and asked about in turn. You are
            │     asked at most three times at one check; the fourth, or a turn that ends
            │     without acting, waits for the researcher
            ├── a finding that stops the walk ──► the researcher
            └── all collected ──► harness drafts the report ──► you write the interpretation
     ──► a referee reviews the report; one revision may be asked of you
```

Each request to you opens with a situation block from the recorded state: what is collected,
measured, open, the spend and what this request is for. Trust it over your own tally.

## Reading the record

- `study_status`: the board (stages, deliverables with units and windows, spend, report status).
- `study_ledger`: findings (open or resolved, with stage and message), the review's points and
  the researcher's acceptance with the reason, runs per stage (state, simulated or real,
  core-hours), decisions. Filter with `stage`, `status`, `limit`.
- `stage_inspect stage=<name>`: one run's log as facts, the settings it ran with, warnings.
- `mandate_show`: the mandate, whether its approval holds, spend against the ceiling.
- `script_run` with `import myrmidon_study as study`: the study's series and records for
  anything these do not answer. A script that parses the ledger file by hand reads a second,
  unchecked copy of what `study_ledger` states.

## Simulated data

A study may run on a simulated backend that writes files shaped like an engine's. Its numbers
test the harness. Runs and deliverables from it are marked synthetic in the record; a report
over them states that no chemistry is concluded.

## Limits of a session

A session has a token and a turn budget. One that spends it stops with its work recorded, and a
new session goes on from the study's record. After three in a row the study waits for the
researcher. A workflow run again with `--resume` carries the same study on from where it
stopped: collected stages are not run again.

## Guidance

`skill_lookup` with no argument lists the skills and the topics. `skill` or `topic` takes either
kind. Long texts are returned in parts: the result says where the next part starts (`offset`).
`skill_lookup(topic="study-review")` is what the critic and the referee review against: read it
before you write the report. Skill and topic files are served only through `skill_lookup`.
