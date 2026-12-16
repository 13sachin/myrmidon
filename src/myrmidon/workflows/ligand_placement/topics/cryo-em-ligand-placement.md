---
name: cryo-em-ligand-placement
metadata:
  myrmidon-kind: study
  myrmidon-question: "How do I compare ligand placements in a cryo-EM study?"
  myrmidon-uses: "cryo-em-density-guided-md"
---
# Cryo-EM ligand placement

A comparison of two or more supplied placements of one ligand in a receptor against a
cryo-EM map, stated as a study spec of kind `ligand_placement` (`myrmidon spec new
ligand_placement`). Each candidate gets the same preparation, the same fixed-length
refinement on the work half-map and the same density-off releases. The workflow scores
the reserved half-map once every candidate has a terminal status. Files and scripts can
read it only after the release scores are recorded. A fit is a hypothesis. Map
agreement after refinement against the same map is no evidence for a placement.
Alignment and the density-guided keys: `skill_lookup(topic="cryo-em-density-guided-md")`.

For a blinded study, set `design.blinded` to `true` before setup. Supply the receptor,
candidate coordinates and maps locally, with the ligand’s SMILES or its ITP file. External
lookup stays disabled when the study resumes. Use a confined session without independent
web or shell access and keep the reference structure and identification key outside its
readable directories.

## Propose the regime at assessment

The build assesses on the work map alone: both maps registered (the reserved one by its
hash, never read), a site mask from the candidates' union (never from a deposited model),
symmetry-distinct rigid decoys (flips, rotations, translations, duplicates clustered by
symmetry-aware RMSD), and every candidate and decoy placed by one ChimeraX `fitmap` procedure
and scored on the mask (`assessment.json`). From it, propose `design.regime`; the researcher
approves it with the mandate, which waits for it. The assessment runs before anything is parametrised or
solvated; under R3 or R4 the build stops there, and the approval pins the assessment record.

| Regime | The map shows | It can support | Study |
|---|---|---|---|
| R1 resolved ligand | an envelope with features | site, orientation, most torsions | refine and release |
| R2 ambiguous ligand | site and rough extent; an oblong or pseudo-symmetric blob | site and extent; orientation only where decoys separate | refine and release; the measurements may leave the orientation open |
| R3 blob only | something is here | site occupancy, maybe ligand size | stops at assessment: site consistent, placement unassigned |
| R4 apo map, known ligand | the receptor state | the receptor conformation | stops at assessment: not a cryo-EM claim about the ligand |

Local resolution at the site, not the global value, places a site, and the boundaries
between regimes are rules of thumb the researcher calibrates, never thresholds. Read the
decoys: where flipped or rotated decoys score with the candidates on the work map, the map
is unlikely to decide orientation whatever the ranking.

## What is frozen at approval

Candidates, map roles, the mask padding, the decoys, `refinement.length_ns` and
`refinement.force_constant` (left empty in the template: set it only from a verified engine
input; the mandate waits for it), `releases.count` and length, the scored window
(`evaluation.frames`), the calculated maps' resolution (`evaluation.resolution_a`), the
researcher's criterion (`evaluation.criterion`, or none) and the retry allowance.
Refinement and releases are NVT, so every frame stays in the map's frame and is scored
without refitting the box; pressure is equilibrated before refinement. The overlay's
`figures.contour` blocks only the overlay figure.

## Reading the measurements

The workflow computes the scores itself; no script of the lead's feeds a finding. Once
every candidate has a terminal status (completed, failed, or missing behind a failed stage),
the walk runs `ligand_placement_scores` for each release's latest collected run: its scored
window (`evaluation.frames`, from the end), each frame moved into the maps' frame by its
refinement's shift vector and scored with `myrmidon_study.poses.local_map_correlation` over
the site mask (every candidate's supplied atoms, `site.mask_padding_nm`), first on the work
map, then on the reserved map. That step is the one that opens the reserved map.

Three resolutions are reported, each labelled. The **model-density blur**
(`evaluation.resolution_a`, frozen at approval) is the one every calculated map is computed
at: the template's rule `nyquist` (twice the work map's largest voxel spacing) or a number in
Å. The Nyquist value is usually finer than the resolution the map actually reaches, and the
blur changes how much of the masked calculated density the receptor and the ligand each
contribute, so state which was used when comparing correlations with another study. The
**experimental resolution** (`maps.experimental_resolution_a`) and the **local resolution at
the site** (`site.local_resolution_a`) are yours to supply, from the deposition and a
local-resolution tool of your choice: estimating local resolution needs both half-maps, so
the study does not compute it before the reserved map opens. Neither changes the blur or the
regime; to compute the maps at the local value, state it as `evaluation.resolution_a`. The
assessment records the blur and its basis in `assessment.json` with a hash of the site mask's
atoms, and each score record carries both with its scored window; a record computed
otherwise counts as unscored, as does one whose file changed after the ledger recorded it.

Beside each release's scores the workflow measures, over the same frames: the ligand's share
of the masked calculated density and the receptor's correlation alone on the mask, the
ligand's RMSD relative to its pocket (`site.alignment_atoms` superposed) and its displacement
in the maps' frame, both against the end of the parent refinement, and each named pair of
`measure` with its distance and, with a cutoff, the frames at or below it per valid frame.
After every candidate settles it also compares the refined candidates with one another and
with their supplied coordinates, and scores the assessment's rigid placements, decoys
included, on the reserved map: a null that cost no simulation.

Anything a script measures afterwards (contacts, ligand RMSD, interaction energy, half-map
local agreement, its own map scores) is exploratory: the report lists it and no finding
cites it.

## The record and how to read it

`report.json` states the measurements under `ligand_placement`, from the ledger. Python
chooses no candidate; the interpretation is yours, and the referee checks it against the
same record.

- **Site support:** each candidate's mean score over its scored windows with its frame
  count, on the reserved map where it was opened after every candidate settled
  (`held_out`), else on the work map (`in_sample`, the map the candidates were refined
  against).
- **Orientation comparison** (`orientation_discrimination`): `status` is `complete`,
  `incomplete` (each failed, missing, held, unverified or unscored release, unavailable
  frame and seal problem listed) or `not_attempted`. `by_map` gives, for the work map and
  the reserved map separately, each candidate's releases (run, status, parent refinement,
  seed, scored frames, valid and total counts, mean, minimum, maximum and range), its
  pooled frame mean and range, its release means and their range, and every pair of
  candidates once, in name order, with the signed difference of pooled means and both
  ranges. Where the researcher stated `evaluation.criterion`, `requested_calculation`
  shows its formula, operands and whether the inequality holds for each held-out pair.
- **Release persistence:** every release of every candidate with its status (`released` is
  verified density-off from its run input) and its scored-window statistics.
- **What the approval rested on** (`approved`): the three resolutions, the assessment's
  record and event, every rigid placement (supplied, fitted, its fit displacement, work-map
  score and ligand share, and its reserved-map score once recorded), the receptor alone on
  the mask, and each candidate's scored receptor atoms with any the build added or dropped.
- **Release measurements** (`release_measurements`): one row per release with its ligand
  share and receptor-alone score per map, pocket-relative RMSD and map-frame displacement,
  named pair distances with their coverage and every unavailable reason; and the refined
  candidates' drift and pairwise RMSD. A pair distance alone establishes neither a hydrogen
  bond nor an energetic contribution.
- Under R3 or R4 nothing is refined: site support is the assessment's rigid work-map
  scores, stated as limited site evidence, and the other two findings are `not_attempted`.

The range criterion compares a difference of means with the spread of single frames. A
range grows with the number of frames scored and is set by the two most extreme frames: a
single transient frame can widen it, and one frame has a range of zero that describes only
that sample. Read it as one heuristic among the measurements, not as the answer. Before
stating what the evidence says about the site, the orientation and the persistence of each
placement, look at:

- whether the release means of each candidate agree with one another, and whether the
  ordering of candidates is the same in every release;
- that all releases of a candidate start from one refinement, so they are not independent
  of its starting structure;
- whether the work map and the reserved map order the candidates alike;
- how the candidates compare with their rigid decoys on the work map, and on the reserved
  map, where a release's score sits relative to the rigid placements of the same mask;
- how much of the masked calculated density is the receptor's rather than the ligand's,
  which dilutes any difference between placements;
- what is missing: a failed release, unscored frames, or measurements the study did not make.

A score that falls once the density forces are off can mean the forces held the ligand,
but also that the receptor relaxed, that the ligand moved within a broad density, or that
the scored window samples a different part of the trajectory; name the alternatives you
cannot exclude.

## Choosing coordinates and reading a missing input

The supplied coordinates start each candidate's build; the rigid fit to the work map is
recorded beside them, and its displacement says how far the map moved each placement before
any simulation. A large displacement means the refinement starts from a placement the map
does not hold as given. Where a row says `unavailable`, its reason names what is missing: no
alignment atoms stated, a pocket whose atoms fall on a line in a frame, a refinement that
left no structure, a frame without map support. Supply the input the reason names, or state
the gap with the interpretation.

Example (a made-up system): candidate P separates from Q on the reserved map in every
release, while P's one named polar pair is within its cutoff in few of its frames and its
pocket-relative RMSD grows over the window. Report both facts: the map score and the lost
contact. A map score is read over the whole mask, so it can favour a placement that keeps
the ligand's bulk in density while a specific contact breaks. Whether the binding mode is
biochemically plausible is the lead's statement and the referee's check.

## Conflicts

Where the measurements disagree (a separation on the reserved map whose releases disagree,
contacts that contradict the map, work and reserved maps ordering the candidates
differently), report each measurement and the conflict and say what would resolve it.
Never drop a candidate to produce a single answer. "Density insufficient" is a result.

## Limitation: a receptor-shaped pocket

The receptor was built around one placement: its side chains, waters and refinement favour
a ligand of that shape and orientation. A candidate placed into a pocket shaped by another
can score lower for that reason alone. State this with any interpretation, and say which
candidate the receptor came from.

## Figures

Three, saved with evidence naming every candidate under `candidates`, a failed one too; the
values they draw are the ones `report.json` states, each with its record's path:
`pose_map_support` (each candidate's
scored-window scores per map, the rigid placements in a panel apart, the map among its
sources), `released_persistence` (pocket-relative RMSD and map-frame displacement against
time by release, named pair distances alongside, every release stage under `stages`) and
`pose_overlay` (the refined placements over the work map at the approved contour). Caption
the map figures with the model-density blur and the experimental and local resolutions, and
draw an unavailable panel with its reason.
