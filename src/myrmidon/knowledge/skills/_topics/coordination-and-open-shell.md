---
name: coordination-and-open-shell
metadata:
  myrmidon-kind: method
  myrmidon-question: "How do I model a coordination centre or an open-shell region?"
  myrmidon-uses: "ligand-parametrization pseudopotentials-and-cutoff"
---
# Coordination centres and open-shell regions

Metal ions, prosthetic groups and radicals break the assumptions of a point-charge force
field and of a closed-shell QM region. Read this whenever such a centre is in the system.

## Classical dynamics

- A point-charge ion can expel bridging waters or collapse its inner sphere within an
  equilibration. Hold the coordination geometry with positional or distance restraints during
  equilibration, release them in stages, and verify the shell before production or a QM/MM
  handoff.
- A prosthetic centre (heme, cluster) needs parameters for its own oxidation and spin state;
  `skill_lookup(topic="ligand-parametrization")` for the classical topology.

## Solvation and metal sites

- Measure `coordination_number` with its reference group, and read `unique_coordinators`:
  the same few throughout is a locked shell, many in turn an exchanging one.

| Observable | Cutoff and interpretation |
|---|---|
| `coordination_number` | its cutoff at the first minimum of the site's `rdf`; a peak height is no coordination number |

## QM/MM setup

| Region | Do |
|---|---|
| open-shell or radical | state the multiplicity 2S + 1; closed shell is S = 0, anything else runs spin-polarised (`&CPMD/LSD`) |
| transition metal | state charge and multiplicity explicitly; check pseudopotentials cover the metal with semicore states where the method says |
| any open shell | verify the converged spin sits where the chemistry puts it, as below |

- `stage_inspect` states `total_spin_density`, N_α − N_β, and `total_abs_spin_density`,
  ∫|ρ_α − ρ_β| dr. The first is 2S of the multiplicity stated, or the run is not the state
  asked for. The second equal to the first is one sign of spin throughout; the second well
  above the first is spin of both signs: spin contamination, or a broken-symmetry state
  with antiferromagnetically coupled centres (Noodleman, doi:10.1063/1.440939). Which of
  the two is the researcher's to say, from where the spin sits.
- Where it sits: a `&CPMD/PROPERTIES` run with `&PROP/POPULATION ANALYSIS MULLIKEN` on the
  converged `RESTART`; `stage_inspect` reads `population_analysis`, each atom's charge and
  spin. Spin on the metal and its ligands as expected confirms the state; spin on a
  distant residue or on solvent is a wrong state or a region too small
  (https://gitlab.com/mimic-project/cpmd/-/tree/72922c3/doc/manual/manual.tex#cpmd-lsd).
- A broken-symmetry energy is not the energy of a pure spin state: report it as
  broken-symmetry.

`skill_lookup(topic="pseudopotentials-and-cutoff")` for the metal's potential and cutoff.

## Force matching and analysis

- A fit assumes one bonding topology: confirm the shell does not exchange over the reference
  (`coordination_number`, `unique_coordinators`) before fitting.
- Point-charge ions often need their short-range repulsion refitted: the target atoms' types
  are cloned (`stage: lj`), so bulk copies keep theirs.
- Thermal data often determine the repulsive wall and leave dispersion weakly determined:
  the revision's `identifiability` states the singular values and condition number of the
  fitted parameters' Jacobian and its `weak_direction`. A held convention (`hold: epsilon`
  or `c6`) removes the weak combination from the fit; displaced windows add data along it.
- A residual that remains with a large `pair_force_balance` is polarisation or many-body
  physics, not a pairwise error: report it as the model's floor.
- Compare fitted and parent arms by coordination retention: the `retention_difference`
  from the reference ensemble.
