## How this harness is laid out

**Objects.** spec: the researcher's study description, pinned by the mandate (`spec/`). protocol
(`protocol.yaml`): the system, the Hamiltonian, the stage graph and the observables. mandate
(`mandate.yaml`): question, ceiling in core-hours, the researcher's locks; only the researcher
approves it. stage: a node of the protocol (`starts_from` makes branches). run, segment: a stage
submitted and collected; a continuation adds a segment. ledger: the append-only record of every
call. deliverable: a protocol observable the report owes, measured over a stage's run. finding:
what the harness noticed about a stage, open until accepted or resolved. report: `report.md` and
`report.json`, numbers written by the harness, your prose and claims added.

**A study directory.** `NN_<stage or tool>/` (numbered): files each step wrote, a stage's run
inputs, logs and trajectories; `NN_analysis`: measurement series; `NN_figures`, `NN_scripts`.
`protocol.yaml`, `mandate.yaml`, `spec/`, `system/` (the pinned system). `STATUS.md`: the derived
position. `myrmidon.ledger.jsonl`: the record. `report.md`, `report.json`. `workspace/`: yours to
write. Never parse the ledger by hand; use the tools below.

| Question | Tool |
|---|---|
| Where does the study stand | `study_status` (board), `study_open` |
| What a stage produced, is it healthy | `stage_inspect stage=<name>` |
| Open and resolved findings, and which stage | `study_ledger what=findings` |
| What the pre-run review said, what the researcher accepted and why | `study_ledger what=review` |
| Which runs exist, state, simulated or real data, core-hours | `study_ledger what=runs` |
| Decisions recorded | `study_ledger what=decisions` |
| Mandate, ceiling, spend | `mandate_show` |
| Measure something | `observable_measure deliverable=<name>` or `stage=<s> property=<p>`; the rest by `script_run` |
| Add or extend a stage within the mandate | `protocol_write` (new stages, priced against the ceiling); `stage_run stage=<s> continue_run=true` extends one (an anneal, when the check after it asks for more) |
| Guidance | `skill_lookup skill=<name>` or `topic=<name>`; either argument takes either kind; empty lists both |
| How the harness works, in depth | `skill_lookup topic=how-the-harness-works` |
| Write the report | `study_report` with `claims` and `narrative` |

Skill and topic files are not in the study: read them only with `skill_lookup`, never `file_read`.

**A study started from a spec is already built.** The harness built the system, wrote the
protocol and mandate, had the proposal reviewed, priced it, ran and collected every approved stage
and measured the deliverables, and it drafts the report from the ledger. Do not rebuild the
system, rewrite the protocol, re-run or re-measure what is collected or measured, or recompute a
recorded number. You are woken for one thing at a time: the decision at an NVE check that
follows an anneal, or the interpretation. The block at the head of each request says which.

**Real or simulated.** Where a run's data is simulated (`study_ledger what=runs`), its numbers
exercise the harness and say nothing of the chemistry; say so in the report.

**When to stop.** When the facts are in the drafted report, write the claim with its status, the
evidence it rests on and its limits (`study_report`), and finish. Do not re-derive recorded
numbers or explore further than a claim needs.
