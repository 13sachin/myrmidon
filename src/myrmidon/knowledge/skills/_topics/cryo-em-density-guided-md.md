# Cryo-EM density-guided MD

Density-guided forces pull a group of atoms toward a reference density map. They fit a
model into the map; they do not show that it holds without the map. Align, fit, then test
with the density off.

## Align the map and the system before any long run

The map is in the input coordinates' frame, and boxing moves the atoms. Where
`editconf` applied a pure rigid translation, `system_build` publishes it:

| Field | Is | Value |
|---|---|---|
| `box_translation_nm` | the translation applied to the solute atoms, Δr, boxed minus input coordinates | +Δr |
| `map_shift_vector_nm` | the value to set as `density-guided-simulation-shift-vector` | −Δr |
| `density_shift_nm` of `viz_open` | the translation applied to the density volume for display | +Δr, `box_translation_nm` |

- GROMACS adds the shift vector to the atom coordinates before it evaluates the
  density-guided forces: −Δr maps the boxed atoms back into the map's frame, the same as
  the density shifted by +Δr.
- Set the key to `map_shift_vector_nm` as published; never re-derive it or flip its sign.
  With none published (a rotation, a system boxed outside) the alignment is the
  researcher's to state.
- Verify before a long run: `viz_open` the boxed structure with the map at
  `density_shift_nm`, the model inside its density; then a short density-guided stage whose
  `density_fitting` energy falls. A model leaving its pose while it does not fall is a
  misaligned map.

## The stage's keys

| Key | Choose |
|---|---|
| `density-guided-simulation-group` | the atoms the map resolves; no solvent or ions |
| `density-guided-simulation-nst` | unset, the forces are evaluated every step, each evaluation gathered across the MPI ranks, which dominates a many-rank CPU run. 1–2 steps for a short alignment check only; 10–20 steps for production refinement, so the gathering does not dominate the runtime (Blau et al., doi:10.1038/s41592-020-0844-7; https://manual.gromacs.org/2021.6/user-guide/mdp-options.html#mdp-density-guided-simulation-nst). The forces are scaled by the interval: a long one with a large force constant is unstable. `stage_run` sizes the walltime from this key. |
| `density-guided-simulation-adaptive-force-scaling` | on when no force constant is known: the constant adapts to keep the similarity rising, so `density_fitting` is not comparable between runs. Off when energies are compared. |
| similarity measure, spreading width, force constant | by the map's resolution: the researcher's, or sourced (`decision_record`) |

## A fit is not a binding mode

Density forces can hold a ligand or a loop in a pose the force field would leave. After
every refinement run unrestrained NPT with the density off, from the fitted structure, and
measure over it:

- `rmsd` of the ligand's heavy atoms after superposing the pocket: a plateau, not a drift;
- `hydrogen_bonds` between the ligand and the pocket: the contacts of the fit persist;
- `interaction_energy` between the ligand and its surroundings: it needs `energygrps` on
  the stage, or a rerun with them; short-range only, never a binding free energy.

Drift in one short release is an observation, not a verdict: report the displacement,
the window and the conditions it was seen under. Call a pose density-forced only with
independent corroboration: it drifts or loses its contacts in repeated releases, and its
support in a map it was not refined against is lower. Without that, the evidence is
insufficient to assign it.

## Screening candidate poses

Map fit, ligand geometry and pocket contacts measure different properties; record each, so
the source of a disagreement stays visible (Lawson et al., doi:10.1038/s41592-024-02321-7).
State the screen as the protocol's `cryoem_pose` before any candidate is refined: every
candidate's density-guided refinement and its density-off releases, the ligand and pocket
selections, the maps, the mask radius, the resolution and the two tolerances. It stands
once a candidate's stage is submitted.

- **Maps.** With two independent half-maps, refine on the work map and score on the
  reserved one; the script is handed the reserved map only once every candidate's stages
  have run, and a score read before then counts as an in-sample fit. With the full map
  alone, every score is an in-sample fit, which can make a set but never select one pose.
- **Measurements.** One script scores every candidate on one grid over one mask with
  `myrmidon_study.poses.local_map_correlation`, in the map's frame (`poses.map_frame` with
  `map_shift_vector_nm`), and measures each release with `poses.ligand_rmsd` after fitting
  the pocket. It records `pose_map_score` (statistic `correlation`, over the refinement
  stage, the map among its sources) and `pose_displacement` (statistic `rmsd_a`, over the
  release stage). A score `unavailable` stays unavailable; never substitute another.
- **Figures.** Three, each saved with evidence naming every candidate under
  `candidates`, a failed one too: `pose_map_support` (scores beside released contacts, the
  map among its sources), `released_persistence` (displacement over time, every release
  stage under `stages`), `pose_overlay` (the poses over the map in its frame).
- **Outcome.** `report.json` `cryoem_pose` states it from the recorded evidence:
  `preferred` (held-out support beyond the tolerance and persistence repeated over
  releases), `indistinguishable` (the persisting poses within the tolerance of the best
  score: report them as one set), or `insufficient_evidence` (a candidate lacks its score,
  a verified release or its displacement; a pose within the tolerance drifted in a single
  release; none within it persists; or the scores are in-sample or the release single). Both of the latter are results: report the measurements of every
  candidate and what is missing, and never drop a candidate to produce a winner.
