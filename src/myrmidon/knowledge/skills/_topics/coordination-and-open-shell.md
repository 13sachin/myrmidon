# Coordination centres and open-shell regions

Metal ions, prosthetic groups and radicals break the assumptions of a point-charge force
field and of a closed-shell QM region. Read this whenever such a centre is in the system.

## Classical dynamics

- A point-charge ion can expel bridging waters or collapse its inner sphere within an
  equilibration. Hold the coordination geometry with positional or distance restraints during
  equilibration, release them in stages, and verify the shell before production or a QM/MM
  handoff.
- Measure `coordination_number` with its reference group, and read `unique_coordinators`:
  the same few throughout is a locked shell, many in turn an exchanging one.
- A prosthetic centre (heme, cluster) needs parameters for its own oxidation and spin state;
  `skill_lookup(topic="ligand-parametrization")` for the classical topology.

## QM/MM setup

| Region | Do |
|---|---|
| open-shell or radical | state the multiplicity; the stage is spin-polarised |
| transition metal | state charge and multiplicity explicitly; check pseudopotentials cover the metal with semicore states where the method says |
| any open shell | verify the converged spin populations sit on the expected atoms |

`skill_lookup(topic="pseudopotentials-and-cutoff")` for the metal's potential and cutoff.

## Force matching and analysis

- A fit assumes one bonding topology: confirm the shell does not exchange over the reference
  (`coordination_number`, `unique_coordinators`) before fitting.
- Point-charge ions often need their short-range repulsion refitted: the target atoms' types
  are cloned (`stage: lj`), so bulk copies keep theirs.
- Thermal data fix the repulsive wall and leave dispersion flat: `FM_LJ_UNDERIDENTIFIED`
  asks for a held convention (`hold: epsilon` or `c6`) or displaced windows.
- A residual that remains with a large `pair_force_balance` is polarisation or many-body
  physics, not a pairwise error: report it as the model's floor.
- Compare fitted and parent arms by coordination retention: the `retention_difference`
  from the reference ensemble.
