# Study review

An independent review of a study at one of its two points of no return: before anything is
booked, and before the report stands. The reviewer judges what the study records, never
what anyone says about it, and changes nothing.

## How to read

- `study_open` for where the study stands; `mandate_show` for the question, the ceiling and
  the researcher's locks; `file_read` on the protocol, the system's files and the report;
  `stage_inspect` on a stage that ran.
- The design the study answers its question by is the protocol's `active_site`: one state
  (`single_state`), or a signed effect between two arms (`chemical_state_comparison`,
  `classical_baseline_comparison`). Both reviews judge the study against that design; a
  guided study that states none is an issue at either.
- A figure is audited by its evidence file (`<figure>.myrmidon.json`, beside it): the
  measurements, run, frames, sources and plotted axes it names.
- A figure is seen only where its image is attached to the review. `file_read` returns
  text: reading an image file through it inspects no pixel. Where no image is attached,
  judge the figures by their evidence files alone and state in the verdict that visual
  inspection was unavailable; never describe what a figure shows.
- Which atoms a selection or the QM region holds: the resolved selection the protocol
  names (`system/<digest>.selection.json`) and the system's manifest
  (`system/<digest>.system.json`). Never by paging through a coordinate file.
- Read each file once, in order: where `file_read` says a file is truncated, its header
  gives the `offset` of the next page; never read at a guessed offset. Give the verdict as
  soon as every row of the table has been looked at: an open doubt is an issue to state,
  not a reason to keep reading.
- An issue names the file, stage, atom or claim it is about, and what would resolve it.
  One that takes an input or a choice only the researcher can give is theirs; one the
  study's own record can correct is a revision.

## Before spend

Would the design, as planned and priced, answer the question asked?

| Look at | Blocks when |
|---|---|
| design | none is stated; it answers a different question than the one asked (a comparison where one state is asked about, one state where an effect is asked for); a pathway, barrier or activation free energy is asked for and the plan substitutes a narrower objective the researcher has not agreed to |
| bindings | a production stage or an arm of a matched start binds no declared deliverable, or the bound deliverable is measured on another stage, quantity or atoms than the primary observable |
| production | a single state pays for a reference production its question does not need; a force-field question has no classical production; classical conditioning is counted as an arm |
| chemical states | a protonation, tautomer, charge, spin or redox state rests on no recorded evidence or decision |
| reacting atoms | a role of the design names an atom the built system does not bear out |
| QM region | its boundary cuts the chemistry in question, or its charge is not the sum of the stated states |
| arms | they differ in more than the stated factor, or do not start from matched configurations |
| starts | one counted as an independent conformer was not separately prepared |
| expectation | a comparison whose hypothesis has a direction states no `expected_sign` |
| output | written too sparsely for the declared observable's fastest coordinate |
| ceiling | it leaves a mandatory stage of the design unpaid, or the proposal exceeds it |

## After analysis

Does each claim state no more than the evidence of the design supports?

| Look at | Blocks when |
|---|---|
| the design | the design, its primary bindings, or a comparison's observable, arms, contrast or expected sign differ from the one approved before the runs |
| thermalisation | a production started on a QM subsystem the conditioning did not bring to temperature, and the claim does not carry that finding |
| evidence of a claim | a claim names no evidence; a claim about one state rests on another arm's measurement; a claim of an effect rests on single-arm measurements instead of the declared contrast |
| the stated numbers | the interpretation contradicts the sign, size or window of the quantitative sentence the report states for the claim, or the measured sign contradicts `expected_sign` and the claim does not say so |
| windows | the arms of a contrast are read over windows that are not comparable, and the claim treats their difference as an effect |
| follow-ups | a matched start was added that names no allowed follow-up or has no recorded decision behind it, or more than one was |
| the count | an attempted start or a failed run is left out of what a claim rests on |
| generality | a general claim rests on one start, on starts that are not independent, or on starts that disagree in sign; a single state's observation is stated beyond its sampled window |
| uncertainty | a number is stated without it and without saying it is unavailable, or a spread is offered as the uncertainty of a mean |
| figures | the design's three are not all there; one has no evidence file, or its evidence names a run, source or measurement the study does not hold, or axes that are not the measurement's quantity against its own axis |
| explanations | the evidence does not exclude a competing explanation the claim does not name |
| scope | a claim reaches past the states, conformers and window sampled; an occupancy from unbiased sampling is read as a free energy, a barrier or a rate |
