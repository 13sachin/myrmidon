---
name: force-matching-study
metadata:
  myrmidon-kind: study
  myrmidon-question: "How do I prepare a force-matching study for approval and report the decision?"
  myrmidon-uses: "force-matching-dataset force-matching study-review force-matching-fitting"
---
# Force-matching study

## Design and approval

Give the calibration its own study. The researcher sets the endpoint reduction and
paired bounds in `force-matching@1` through `criteria.overrides`. The protocol holds
the resolved set. State the targets, endpoint, fit stages and split in `workflow.design`
with `workflow.kind: force_matching`. Report any revision made after seeing data and which
data informed it. A changed design or criteria set requires fresh approval.

| Whose | What | Where it goes in the study |
|---|---|---|
| researcher | the reference: dynamics, single points, scans, and their cost | the protocol and mandate |
| researcher | targets, applicability, endpoint, fitted stages and grouped split | `workflow.kind: force_matching` and `workflow.design` |
| researcher | required improvement and paired bounds, held-out fraction for ungrouped data and contact radius for repulsion | `force-matching@1` with the researcher's overrides, shown at approval |
| yours | a guided calibration's recommendation on the frozen candidate, with its reasons | `decision_record` category `method`, subject `calibrated force field`, citing the evaluation and the measurements |

Design the reference to excite what is fitted
(`skill_lookup(topic="force-matching-dataset")`); run it under the mandate.

Before the proposal is reviewed, the study shows: one bonding and coordination topology
over the reference, reference forces for every source (or their price), a conformer per
role, the design's endpoint and bounds, and a ceiling that pays for the paired replicas.

As a workflow: setup states the design, then, where the references hold forces, assembles,
fits and freezes in the session, booking nothing and opening no final group; the proposal
pins the parent and the bundle and prices the evaluation and the paired replicas, all run
after approval. Where they hold none, the proposal prices the single points the dataset's
refusal names; the dataset, fits, freeze and evaluation follow approval, and the approval
holds the bundle so frozen while its revision chain starts from the pinned parent under the
approved design and its files keep the bytes frozen. Each review is
`skill_lookup(topic="study-review")`'s.

## Select, freeze, score once

A guided calibration (`workflow.kind: force_matching`) replaces steps 7–8:

- See Grouped split in Workflow in `skill_lookup(skill="force-matching")`.
- The final groups never open before the proposal's review and the approval.
- Freeze one candidate. `force_matching_evaluate freeze_only=true` freezes it as a portable
  bundle, the `final` groups sealed. `FM_CANDIDATE_ALREADY_FROZEN` refuses freezing or scoring any other
  on final groups read from the references of the dataset a candidate was frozen on: the
  bundle the proposal pinned is the one the approval holds and the one scored.

After the proposal's review and the researcher's approval, that bundle is scored once
beside the parent on the sealed `final` groups
(`skill_lookup(topic="force-matching-fitting")`).

## Review and report

The sealed evaluation is collected, the paired replicas run and their native observables
are measured without a call of yours. A resumed study reads the recorded evaluation of
that frozen bundle. What remains is yours: the scripted measurements still outstanding,
the three calibration figures, the recommendation on the candidate recorded as your
decision, and the scoped report. The referee reads the same `force_matching` record
(its measurements, its `criteria` table and your decision) and checks your reasons
against those numbers.

- Figures: `plot_calibration("parameter_shifts")`, `plot_calibration("final_force_residuals")`,
  and the non-regression deliverable drawn (`plot_deliverable`) for `ensemble_retention`.
- A guided calibration: the selection evidence, the sealed final evaluation and the
  ensemble validation apart, as `report.json` `force_matching` holds them, with its
  `criteria` table. The record states measurements beside bounds and concludes nothing:
  the recommendation is your recorded decision, which the report shows as `decision` (or
  as pending while none is recorded). How to read the table:
  `skill_lookup(topic="force-matching-fitting")`. A one-trajectory split's scope is that
  environment alone.

Then record the recommendation as your decision, before `study_report` is written so the
report holds it: `decision_record` with category `method`
and subject `calibrated force field`, the choice in words (which topology later classical
runs of this system should use, or that the evidence does not settle it), and a basis that
cites the evaluation and the measurements and names each row the choice rests on and each
row that speaks against it. The report shows that decision under the table, and shows it
as pending while none is recorded. The referee reads the same table and checks whether the
reasons follow from its numbers.

| Review | Read |
|---|---|
| what the proposal and the report of a guided calibration are reviewed for | `skill_lookup(topic="study-review")` |
