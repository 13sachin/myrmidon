---
name: booking-compute
metadata:
  myrmidon-kind: booking
  myrmidon-question: "How do I get approval to book compute?"
  myrmidon-uses: ""
---
# Booking compute

## Approval

For a single simulation task, write a single-stage protocol with `protocol_write`.
A job the model submits needs a current study mandate approved by the researcher or
an applicable project allowance.

- A study mandate limits spend and holds the run to the pinned system and the
  researcher's locks.
- The researcher sets a project allowance with `myrmidon allowance` at a terminal
  outside the agent. The allowance sets a project ceiling and a limit per job. It
  applies outside guided workflows to listed studies in the project that have no
  mandate file and no prior mandate approval. The remaining allowance accounts for
  billed and reserved compute across those studies. Changing the allowance carries
  past spend forward.

## Refusals

- `MANDATE_ABSENT` means the call lacks a current approval that applies to it. Read
  the reason in the refusal. For a study mandate, write the protocol and mandate as
  needed with `protocol_write` and `mandate_write`, then ask the researcher to approve
  the current mandate. For an eligible booking, ask the researcher to set a project
  allowance if that is the intended approval.
- `ALLOWANCE_MAX_JOB` means the estimated cost exceeds the allowance's limit per job.
  Request a booking within that limit or ask the researcher to change the allowance.
- `ALLOWANCE_CEILING` means the estimated cost exceeds what remains of the project
  allowance. Request a booking within the remaining amount or ask the researcher to
  change the allowance.

## In-session work

Reading files and measuring existing trajectories run in the session without booking.
Calls such as `script_run` and `ligand_parametrize` run there without booking when
their requested cores and time fit the session and they need neither a GPU nor a
scheduler dependency. A call that requires mandate approval in the session still
needs that approval. A protocol stage run with `stage_run` whose cores and walltime
fit the session envelope also runs in the session without booking; it leaves a job
record, and its core-hours are charged to the study mandate or project allowance
that holds, if one does.
