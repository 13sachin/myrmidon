# Study review

An independent review of a study at one of its two points of no return: before anything is
booked, and before the report stands. The reviewer judges what the study records, never
what anyone says about it, and changes nothing.

## How to read

- `study_open` for where the study stands; `mandate_show` for the question, the ceiling and
  the researcher's locks; `file_read` on the protocol, the system's files and the report;
  `stage_inspect` on a stage that ran.
- A figure is audited by its evidence file (`<figure>.myrmidon.json`, beside it): the
  measurements, run, frames and sources it names. The image itself is not read.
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

Would the planned compute answer the question asked?

| Look at | Blocks when |
|---|---|
| chemical states | a protonation, tautomer, charge, spin or redox state rests on no recorded evidence or decision |
| reacting atoms | a role of the comparison names an atom the built system does not bear out |
| QM region | its boundary cuts the chemistry in question, or its charge is not the sum of the stated states |
| arms | they differ in more than the stated factor, or do not start from matched configurations |
| starts | one counted as an independent conformer was not separately prepared |
| output | written too sparsely for the declared observable's fastest coordinate |
| ceiling | it leaves a mandatory stage, or a follow-up the comparison allows, unpaid |

## After analysis

Does each claim state no more than the evidence?

| Look at | Blocks when |
|---|---|
| the comparison | its observable, arms or contrast differ from the one stated before the runs |
| follow-ups | a matched start was added that names no allowed follow-up or has no recorded decision behind it, or more than one was |
| the count | an attempted start or a failed run is left out of what a claim rests on |
| generality | a general claim rests on one start, on starts that are not independent, or on starts that disagree in sign |
| uncertainty | a number is stated without it, or a spread is offered as the uncertainty of a mean |
| figures | one has no evidence file, or its evidence names a run or source the study does not hold |
| explanations | the evidence does not exclude a competing explanation the claim does not name |
| scope | a claim reaches past the states, conformers and window sampled |
