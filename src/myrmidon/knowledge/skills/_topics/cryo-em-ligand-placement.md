# Cryo-EM ligand placement

A comparison of two or more supplied placements of one ligand in a receptor against a
cryo-EM map, stated as a study spec of kind `ligand_placement` (`myrmidon spec new
ligand_placement`). Each candidate gets the same preparation, the same fixed-length
refinement on the work half-map and the same density-off releases; the reserved half-map is
opened once, after every candidate has a terminal status. A fit is a hypothesis: map
agreement after refinement against the same map is no evidence for a placement.
Alignment and the density-guided keys: `skill_lookup(topic="cryo-em-density-guided-md")`.

## Propose the regime at assessment

The build assesses on the work map alone: both maps registered (the reserved one by its
hash, never read), a site mask from the candidates' union (never from a deposited model),
symmetry-distinct rigid decoys (flips, rotations, translations, duplicates clustered by
symmetry-aware RMSD), and every candidate and decoy placed by one ChimeraX `fitmap` procedure
and scored on the mask (`assessment.json`). From it, propose `design.regime`; the researcher
approves it with the mandate, which waits for it.

| Regime | The map shows | It can support | Study |
|---|---|---|---|
| R1 resolved ligand | an envelope with features | site, orientation, most torsions | refine and release |
| R2 ambiguous ligand | site and rough extent; an oblong or pseudo-symmetric blob | site and extent; orientation only where decoys separate | refine and release; often an indistinguishable set |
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
(`evaluation.frames`), the named rule (`evaluation.discrimination`) and the retry
allowance. Refinement and releases are NVT, so every frame stays in the map's frame and is
scored without refitting the box; pressure is equilibrated before refinement. The overlay's
`figures.contour` blocks only the overlay figure.

## Reading the measurements

After every candidate has a terminal status (completed, failed, or missing behind a failed
stage), the study context hands the script the reserved map. One script scores every frame
of every release on both maps over the same mask, in the map's frame
(`myrmidon_study.poses.map_frame`, `local_map_correlation`), and records each release's
scores once per map:

```python
study.record_measurement("pose_frame_scores",
                         {f"frame_{n}": score for n, score in enumerate(per_frame)},
                         stage=release, sources=[reserved_map])
```

Anything else it measures (contacts, ligand RMSD, interaction energy, half-map local
agreement) is exploratory: the report lists it and no finding cites it.

## The three findings and what each permits

`report.json` states them under `ligand_placement`, from the ledger:

- **Site support:** each candidate's mean score over its scored windows, with the map's path
  and hash. Without a reserved map, or with one cited before every candidate settled, the
  scores are `in_sample`: they support the site, never one placement over another.
- **Orientation discrimination:** by `within_candidate_spread` (a candidate's spread is the
  range of its scores over the scored frames of all its releases; a difference of means
  counts only where it exceeds both spreads). `preferred` permits stating that placement
  as the one the reserved map supports; `indistinguishable` permits only the set;
  `incomplete` (a release failed, missing, unverified or unscored, each listed) permits no
  preference, however the scores lean.
- **Release persistence:** every release of every candidate with its status (`released` is
  verified density-off from its run input) and its scored-window mean. A placement whose
  scores fall once the density is off was held by the forces.

## Conflicts

Where the findings disagree (a preferred placement whose releases fall away, contacts that
contradict the map), report each measurement and the conflict; the interpretation may be
more cautious than the rule, never bolder. Never drop a candidate to produce a winner.
"Density insufficient" is a result.

## Limitation: a receptor-shaped pocket

The receptor was built around one placement: its side chains, waters and refinement favour
a ligand of that shape and orientation. A candidate placed into a pocket shaped by another
can score lower for that reason alone. State this with any preference, and say which
candidate the receptor came from.

## Figures

Three, saved with evidence naming every candidate under `candidates`, a failed one too:
`pose_map_support` (each candidate's scored-window scores, the map among its sources),
`released_persistence` (per-frame scores over every release, every release stage under
`stages`) and `pose_overlay` (the refined placements over the work map at the approved
contour).
