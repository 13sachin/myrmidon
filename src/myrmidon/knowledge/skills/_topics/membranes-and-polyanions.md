---
name: membranes-and-polyanions
metadata:
  myrmidon-kind: method
  myrmidon-question: "What changes for a membrane, a polyanion or diffusible QM solvent?"
  myrmidon-uses: "pseudopotentials-and-cutoff"
---
# Membranes, polyanions and diffusible QM solvent

Lipid bilayers, nucleic acids and highly charged QM regions each need setup and checks a
globular protein in water does not. Read the part that matches the system.

## Classical dynamics and analysis

| System | Setup | Equilibrated when |
|---|---|---|
| lipid bilayer | no solvation over the membrane (`solvate: false` when it is built in); semi-isotropic pressure coupling, the plane apart from the normal; solute–membrane and solvent thermostat groups apart; restraints on lipids and protein released in stages | area per lipid and thickness plateau |
| nucleic acid, polyanion | counterions to neutralise, then the salt the question states; counterion atmosphere equilibrated before production | ion distribution and terminal base pairs settled; terminal fraying reported, not hidden |

## QM/MM

- A highly charged QM region (phosphates, nucleotides, oxyanions) is sensitive to the
  isolated cell: check the vacuum padding with a padding scan
  (`skill_lookup(topic="pseudopotentials-and-cutoff")`).
- Solvent inside the QM region diffuses: monitor exchange of QM waters with MM ones, and
  keep a region that loses its waters from being reported as converged.

## Force matching

- QM waters stay pinned: they keep the bulk water model's parameters
  (`skip_solvent_optimization`), so the fitted molecule does not absorb solvent
  polarisation and the water stays transferable to bulk.
- A charged fitted group's charges are conserved to its integer total; residuals in
  `pinned_solvent` are a floor, not a target.
- Compare arms by hydrogen-bond occupancy (`retention_difference`) to the reference
  ensemble for groups whose solvation is the question.
