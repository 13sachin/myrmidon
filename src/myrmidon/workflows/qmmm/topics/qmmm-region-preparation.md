---
name: qmmm-region-preparation
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I check the prepared QM/MM geometry and investigate a running attempt?"
  myrmidon-uses: ""
---
# QM/MM preparation and live evidence

## Read the prepared geometry

Read `stage_prepare` → `partition.periodic` or the partition sidecar beside the
recorded QM input. Compare `qm_extent_given_nm` with `qm_extent_nm` along each
axis and `box_nm` for the MM box. If `unwrapped` is true, use the recorded
`structure` for the prepared image. Compare the QM extent and cell in bohr
(`qm_extent_bohr`, `qm_cell_bohr`) and read `min_vacuum_bohr` from the
partition observation. For the isolated-cell Poisson solver and the scope of
its padding guidance, look up `catalog_lookup(kind="method", query="qm_isolated_cell")`
and read [pseudopotentials and cutoff](pseudopotentials-and-cutoff.md).

Check whether an extent followed an MM box edge before imaging and how it
changed afterward. `longest_internal_bond` gives the distance in nm in the
prepared image and the endpoints' topology names and one-based system serials.
An internal bond has both ends in the QM region. A disconnected region may have
short internal bonds in each fragment while a large interfragment separation
still determines its extent. Inspect those fragments in the same prepared
image. The record distinguishes unavailable connectivity from a region with no
internal bond. Use [covalent QM/MM boundary](covalent-qmmm-boundary.md) for bonds
that cross the QM/MM boundary.

## Investigate a running attempt

Use the job ID in each call. Check the tools' argument schemas and the available
quantities for that job before choosing a property, window or selector. These
reads are available independently of a watch trigger.

| Call | Evidence |
|---|---|
| `job_status(job_id=J, wait_seconds=0)` | Scheduler state, age of the evidence, progress and available quantities. |
| `stage_inspect(job_id=J, detail="recent")` | Read the samples in step order, the current inner iteration block, warnings, the most recent complete frame and the preparation reference. |
| `observable_measure(job_id=J, property="qm_temperature")` | Provisional temperature values with step, time, units and coverage. |
| `observable_measure(job_id=J, property="pair_distance", pairs={"C1-C2": [1, 2]}, window={"last_ps": 1.0})` | Example of a named distance over the last available window. Replace the example serials with atoms resolved in the job's manifest. |

Use `window.last_ps` to count back from the last available sample for the
property. Use `window.from_ps` to start at a time in ps on the attempt's clock.
When coverage is truncated, pass the source's `older_before_byte` as
`before_byte` to page older complete records. For frames in `stage_inspect`,
pass the frame cursor as `frame_before_byte`. Use the same job ID for each page.
Use one-based system serials or a manifest selector accepted by the schema.
For a named distance, check the resolved atoms, frame span and units, then
compare the same pair on the prepared structure. Account for periodic images and
use consistent units. Inspect the complete frame for intrafragment bonds and
interfragment separation. Read a numerical trend over complete steps with its
time span and the available reference or target. SCF resets, T(QM) changes and a
slow start are clues to investigate alongside geometry, iteration counts and
the age of the sample. Ask for the target if it is unknown. If the frame is
pending, record which evidence is missing and check again when a complete frame
is available.

## Wait, confirm or hand off

If more evidence is needed, record the wait reason and the observation ID
before resuming the wait. If a stop is authorized, use `job_cancel(job_id=J)`
and inspect its result. Poll or wait with `job_status` for scheduler
confirmation and terminal collection. Keep refusals, pending requests and
confirmed stops distinct. Use the incident evidence reference in the lead
summary or report to retrieve the record. Give the operator the exact attempt and confirmed outcome, terminal evidence,
preparation reference, unresolved facts and remaining approved spend. Any re-preparation follows collection and requires an authorized
assignment.
