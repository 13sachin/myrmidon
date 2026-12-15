---
name: study-review
metadata:
  myrmidon-kind: study
  myrmidon-question: "How do I review a study before spend and after analysis?"
  myrmidon-uses: "qm-region-thermalisation"
---
# Study review

An independent review of a study at one of its two points of no return: before anything is
booked, and before the report stands. The reviewer judges what the study records, never
what anyone says about it, and changes nothing.

## How to read

- The request carries the section of this topic the review goes by and, before spend, the
  proposal as the approval shows it: the question, the ceiling, the researcher's locks, the
  protocol, and under each comparison its planned design (the starts by how independent
  each is, the length each arm is set to sample, the sign and smallest effect declared or
  that none is). `mandate_show` adds each stage's compiled input and price.
- `study_open` for where the study stands; `file_read` on the system's files and the
  report; `stage_inspect` on a stage that ran.
- The design the study answers its question by is recorded in the protocol's
  `workflow.design`. For `workflow.kind: force_matching`, check the targets,
  applicability, endpoint, fitted stages, non-regression bounds
  and grouped split. For a screen of ligand poses against a cryo-EM map, check its
  `cryoem_pose`: candidates with their refinement and release stages, maps, mask and
  tolerances. Both reviews judge the study against that design; a guided study that
  states none is an issue at either. The rows marked *calibration* apply to a calibration,
  those marked *pose screen* to a pose screen.
- A calibration's record: each `force_matching_dataset`, `force_matching_fit` and
  `force_matching_evaluate` result in `study_open`'s ledger view, in order; after analysis,
  `report.json` `force_matching` (selection evidence, sealed final evaluation, paired
  ensemble validation, the `criteria` table of measurements beside their bounds, and the
  lead's recorded `decision` on the candidate). A pose screen's: `report.json`
  `cryoem_pose` (the outcome, its set, its reasons and every candidate's score, releases
  and what it lacks).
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

## Judging evidence against the criteria

The report states each claim's measurements beside the approved criteria that govern its
evidence kind and stage (`report.json` `claim_results[*].criteria` and `.measured`, the
Answer's "approved criteria" and "measured" lines; the full set in Methods). Nothing in the
report says whether a measurement meets a criterion: that reading is the lead's in the claim
and the referee's in the review, against the criteria the researcher approved, never
against a number of one's own.

Each claim's `controls` (the Answer's "upstream" line) follows the lineage of each
contrasted arm, or of the observed state, from its own production stage back along the
stages it continues from: the criteria of each stage followed, and the nearest earlier stage
of the same regime that holds a temperature, with its run and what an inspection of that run
measured over the window a criterion asks, or the reason nothing is stated. Where the walk
reaches a change of regime it names the runs it followed and the stage it stopped at. An
arm is never read through another arm's conditioning.

- Effective samples: the frames over the statistical inefficiency (N_eff = n / g). The
  standard error of a mean is SD / sqrt(N_eff), and that error is itself uncertain by
  roughly 1 / sqrt(2 N_eff) of its size, so at small N_eff two runs of one state can give
  standard errors that differ by a large fraction. Compare N_eff with
  `min_effective_samples`.
- Independent starts: only starts prepared as separate conformers sample the variation
  between conformers; velocity seeds from one configuration sample its thermal noise. With
  k independent starts the confidence interval of their mean is t·s/sqrt(k), t being
  Student's quantile for k − 1 degrees of freedom; for the same spread it is about 3.6
  times wider at k = 2 than at k = 3. Compare `independent_starts` with
  `min_independent_starts`; a claim of the spread across the starts alone states
  `reading: start_spread`.
- Sign agreement: `consistent_direction` states whether every completed start's contrast
  has one strict sign. Under `start_sign_agreement: required` a direction stated across
  starts rests on it; under `reported` the per-start contrasts are weighed. A contrast near
  zero against its arms' standard errors can change sign through noise alone, so a
  disagreement there carries less information than one between contrasts each well beyond
  their errors.
- Windows: `window_ratio` is each start's shorter sampled window over the longer. Compare
  `1 − ratio` with `window_match_fraction`, and the windows themselves with the
  observable's correlation time: a window short against it samples a different stretch of
  the process, whatever the ratio.
- Where a measurement differs from its criterion, the claim names the criterion, the
  measured value and the difference, and the lead weighs the measurements against the
  criteria in choosing the status; where no approved
  criterion governs it, the claim states the measurement and how it was read. A request
  for revision names the criterion and the measured value, never a threshold the criteria
  do not hold.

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
| *calibration* applicability | a target changes bonding or coordination over the reference, or the applicability claims chemistry the reference never sampled |
| *calibration* reference forces | a source holds positions without reference forces and the proposal neither prices the single points the refusal names nor drops it |
| *calibration* groups | a conformer or a trajectory block sits in two roles; `final` is empty; a single trajectory's blocks (`single_trajectory_blocks`) carry no caveat on transferability |
| *calibration* endpoint and bounds | the endpoint, its required improvement or a non-regression bound was stated after the first dataset; an observable the question depends on has no bound |
| *calibration* final groups | they were opened for a candidate other than the one selected on the selection groups, before it was frozen, or before this review |
| *pose screen* candidates | a supplied pose has no refinement or no release; the candidates differ in more than the pose (ligand parameters, system, conditions); a release keeps density forces or restraints |
| *pose screen* maps | half-maps are refined and scored on the same file; the reserved map is used before every candidate has run; a full map's score is presented as independent |
| *pose screen* tolerances | the score or displacement tolerance has no basis in resolution, calibration or independent variability |
| *calibration* paired arms | parent and fitted arms do not start from the same reserved snapshots under one ensemble, temperature and length; the fitted arm runs on another file than the frozen bundle's topology; fewer than two starts where a bound is to be judged; the ceiling leaves them unpaid |

## After analysis

Does each claim state no more than the evidence of the design supports?

| Look at | Blocks when |
|---|---|
| the design | the design, its primary bindings, or a comparison's observable, arms, contrast or expected sign differ from the one approved before the runs |
| thermalisation | a claim over a coupled production does not state how the QM region's tail facts on the constant-temperature stage before it compare with the target, or reads them otherwise than `skill_lookup(topic="qm-region-thermalisation")` teaches; where the approved criteria state a tolerance for the QM temperature, the claim does not say whether it was met |
| evidence of a claim | a claim names no evidence; a claim about one state rests on another arm's measurement; a claim of an effect rests on single-arm measurements instead of the declared contrast |
| the stated numbers | the interpretation contradicts the sign, size or window of the quantitative sentence the report states for the claim, or the measured sign contradicts `expected_sign` and the claim does not say so |
| windows | the arms' `window_ratio` misses the approved `window_match_fraction`, or the windows are short against the observable's correlation time, and the claim treats the difference as a matched effect without saying so |
| follow-ups | a matched start was added that names no allowed follow-up or has no recorded decision behind it, or more than one was |
| the count | an attempted start or a failed run is left out of what a claim rests on |
| generality | a general claim rests on fewer independent starts than the approved `min_independent_starts`, or on starts whose signs disagree where `start_sign_agreement` requires agreement, unless it states `reading: start_spread` and claims only the spread across the starts as the report says they were made; a mean a claim rests on has fewer effective samples than `min_effective_samples` and the claim does not say so; a single state's observation is stated beyond its sampled window |
| uncertainty | a number is stated without it and without saying it is unavailable, or a spread is offered as the uncertainty of a mean |
| figures | the design's three are not all there; one has no evidence file, or its evidence names a run, source or measurement the study does not hold, or axes that are not the measurement's quantity against its own axis |
| explanations | the evidence does not exclude a competing explanation the claim does not name |
| scope | a claim reaches past the states, conformers and window sampled; an occupancy from unbiased sampling is read as a free energy, a barrier or a rate |
| *pose screen* comparison | the prose favours a placement on scores of another map than it says, or on in-sample scores as if held out; leaves a candidate, a failed one too, out of what it rests on; calls a placement held by the density forces without naming the alternatives; states more than the stated criterion's arithmetic and the release agreement support; or reads an open comparison as a failure rather than the result |
| *pose screen* figures | `pose_map_support`, `released_persistence` or `pose_overlay` is missing, leaves a candidate out, or was not shown (`visual_inspection` other than `inspected`) |
| *calibration* figures | `parameter_shifts`, `final_force_residuals` or `ensemble_retention` is missing, or was not shown (`visual_inspection` other than `inspected`) |
| *calibration* bundle | `bundle_changed` names a file, or a fitted arm ran on a topology outside the bundle frozen |
| *calibration* sealed evaluation | more than one candidate was scored on the final groups, or a revision was fitted after they were opened and offered as the candidate |
| *calibration* transferability | a split of one trajectory's blocks is stated to hold across conformers or environments |
| *calibration* recommendation | no decision on the candidate is recorded (`decision`), or the prose recommends otherwise than it; a reason given is not a row of the `criteria` table or a recorded measurement, or misstates the row's value, uncertainty, bound or the bound's source; a row that speaks against the recommendation (a value on the other side of its bound, within its uncertainty of the bound, or `missing`) is not addressed; a number with no declared bound is held to a threshold nobody approved; a force-error reduction is reported without the paired ensemble changes beside it |
