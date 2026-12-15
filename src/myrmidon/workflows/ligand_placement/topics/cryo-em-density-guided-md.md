---
name: cryo-em-density-guided-md
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I refine a model against a cryo-EM map and test the fit?"
  myrmidon-uses: "cryo-em-ligand-placement"
---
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
| `density-guided-simulation-nst` | unset, the forces are evaluated every step, each evaluation gathered across the MPI ranks, which dominates a many-rank CPU run. Choose the longest interval at which the fit stays stable and the gathering does not dominate the step time; a short alignment check evaluates every step or nearly so. Blau et al. used 10–20 steps for production refinement; the right value depends on the rank count, the system size and the force constant (Blau et al., doi:10.1038/s41592-020-0844-7; https://manual.gromacs.org/2021.6/user-guide/mdp-options.html#mdp-density-guided-simulation-nst). The forces are scaled by the interval: a long one with a large force constant is unstable. `stage_run` sizes the walltime from this key. |
| `density-guided-simulation-adaptive-force-scaling` | on when no force constant is known: the constant adapts to keep the similarity rising, so `density_fitting` is not comparable between runs. Off when energies are compared. |
| similarity measure, spreading width, force constant | by the map's resolution: the researcher's, or sourced (`decision_record`) |

## A fit is not a binding mode

Density forces can hold a ligand or a loop in a pose the force field would leave. After a
refinement, release it with the density off, from the fitted structure, and measure over it
(`rmsd` after superposing the pocket, `hydrogen_bonds`, `interaction_energy` with
`energygrps`). Drift in one short release is an observation, not a verdict.

Comparing supplied ligand placements against a map, with a reserved half-map and the
findings that permit a preference: `skill_lookup(topic="cryo-em-ligand-placement")`.
