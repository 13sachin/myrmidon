---
name: pocket-and-process-metrics
metadata:
  myrmidon-kind: method
  myrmidon-question: "What do I measure in a binding pocket or active site?"
  myrmidon-uses: "covalent-qmmm-boundary coordination-and-open-shell"
---
# Pocket and process metrics

What to measure in a binding pocket or an active site, on which atoms, and what the number
says. A motif names the chemistry at work, and with it what the QM region must hold and the
coordinate that follows the process. Read the motifs the pocket has; most have several.

## Motifs compose

| Motif | QM region holds | Follow it with |
|---|---|---|
| bound ligand: pose, polarisation, directional contacts | the whole ligand and the side chains whose polarisation is the question | pocket-fitted `rmsd`, `rmsf`; dipole or bond alternation; contact distance against angle |
| hydrogen bond, proton relay, tautomer | donor group, acceptor group and every bridging water of the relay | the proton-sharing coordinate against the donor–acceptor distance |
| pre-organisation for attack | nucleophile, electrophile, and the groups that take or give the charge that develops | attack distance against attack angle; pyramidalisation of the centre attacked |
| metal site | the metal, its whole first shell (each side chain to a saturated carbon), its bound waters | polyhedron indices; the QM/MM solvent margin |
| redox or electrophilic cofactor | the whole conjugated ring system; tails beyond a saturated carbon stay MM | donor–acceptor distance; ring fold; alignment of the bond that breaks |
| saccharide ring | the ring with the substituents of its reactive centre, and the catalytic acid and base | ring puckering coordinates |

- A pocket is the union of its motifs, in one region and one study: a divalent metal, a
  nicotinamide cofactor, a substrate and an acid–base dyad together are the first five
  rows at once. Measure each motif's coordinate on the same frames, and read them
  together: a proton that moves when the attack geometry forms is one event, not two.
- A region that cuts a motif cannot show it: a relay ending at an MM water transfers no
  proton, a first shell with an MM ligand has a point charge where a bond is.
  `skill_lookup(topic="covalent-qmmm-boundary")` for where the cut goes.
- A motif's coordinate is a geometric observation. It measures no barrier, rate or
  affinity; those need a method of their own.

## Calling the metrics

- Every deliverable the protocol declares, in one call once the productions are collected:
  `observable_measure` with `deliverables=["*"]`, or a list of names. Each is recorded as
  a measurement of its own; a repeat measures only what holds no current result.
- A quantity `observable_measure` does not offer: `script_run` with
  `myrmidon_study.metrics`, each number through `record_measurement` under its declared
  name, with its stage. `metrics.paired_contrasts` gives the per-start contrasts, and no
  across-start interval the starts do not support.

`observable_measure` takes `rmsd`, `rmsf`, `contacts`, `rdf`, `hydrogen_bonds`,
`coordination_number`, `pair_distance`, `bond_angle`, `dihedral` and `dipole_moment`: use it
wherever it offers the quantity. The coordinates below it does not offer are in
`myrmidon_study.metrics`, called inside `script_run`:

```python
import myrmidon_study as study
from myrmidon_study import metrics

s = study.open()
u = s.universe("production")
acid = s.select(u, residue="A:ASP102", atoms="all")
path = [acid.select_atoms(f"name {n}") for n in ("OD1", "CG", "OD2")]
time_ps, asymmetry = metrics.bond_length_alternation(u, path)
s.record_measurement("carboxylate_asymmetry", {"mean": asymmetry.mean()},
                     unit="Å", stage="production")
```

- Atoms come from `s.select` (a subsystem or a deposited residue), then a name within it:
  never a serial copied by hand.
- Order matters wherever a path, a ring or a wing is given. `select_atoms` returns atoms
  in topology order whatever the order of the names: pass a list of one-atom groups in
  the order of the path, as above.
- Every function that takes the universe iterates its whole trajectory, applies the
  minimum image, and returns the time of each frame first; lengths are in Å and angles in
  degrees. Slice the returned arrays by time for a window.
- The polyhedron indices and `nac_fraction` take arrays, not a universe: build them per
  frame from `MDAnalysis.lib.distances`, the box given.
- The universe of a coupled stage carries the classical topology. Its bonds are the force
  field's: a proton that transferred is still bonded to its first donor there. Metrics
  that take named atoms do not read bonds; anything that does (`hydrogen_bonds`, a
  selection by bonded neighbour) describes the starting state.
- `free_energy_2d` is a Boltzmann inversion of an unbiased equilibrium histogram, at the
  stage's temperature (`s.stage_settings`). Empty bins are undefined, not high; a surface
  from a restrained, heated or biased stage is not a free energy. With a polar angle on the
  second axis set `y_is_polar_angle_deg=True`: equal angle bins hold unequal solid angle,
  and without the correction a linear arrangement looks disfavoured for geometric reasons.
- Each number goes to `s.record_measurement` with its stage; the thresholds a fraction
  rests on are part of its definition (`decision_record`, category `analysis`).

### Plotting the measured deliverables

Plot from the measured deliverables by name, never from an array picked by position:
`s.deliverables()` lists each with its data file, axis, quantities and units;
`s.deliverable_series(name, quantity)` reads one time series; `s.plot_deliverable(name)`
draws and saves its standard trace with its evidence. A custom plot is saved with
`save_figure(fig, name, evidence={...})`, naming its measurements, run, frames and sources.
A figure saved any other way is reported `SCRIPT_FIGURE_UNPROVENANCED` and counts toward
nothing.

- An angle between two directions is binned by its cosine (`y_is_polar_angle_deg`); empty
  bins are masked, not coloured.

## Bound-ligand pose, polarisation and sigma-hole contacts

- Pose: `rmsd` of the ligand's heavy atoms with `align_to` the pocket's residues, not the
  whole backbone; `rmsf` per ligand atom tells a settled core from a mobile substituent.
  The same fit and reference on the classical and the coupled side.
- Polarisation of a charged ligand or region: bond lengths and bond-length alternation
  along the path that carries the charge, not the dipole, which depends on its origin.
- Polarisation of a neutral region (`charge == 0`): the shift of `dipole_moment` between the
  classical charges and the QM series, or between the region in the pocket and in water.
  The dipole of a charged region depends on the origin it is taken about, so its shift
  between two frames or two runs measures where the region sits. For a charged ligand use
  an origin-free reporter: `metrics.bond_length_alternation` along the conjugated path
  that carries the charge, or atomic charges from a `&PROP/CHARGES` properties run.
- Bond alternation is the mean of the odd bonds minus the mean of the even bonds along
  the path given: it moves toward zero as charge delocalises, and changes sign when the
  other resonance form dominates. Compare the same path in the pocket and in solution.
- A halogen or chalcogen contact (C–X···Y, Y a lone pair or a π system) is directional:
  the distance below the sum of the van der Waals radii and the C–X···Y angle in the
  linear regime, 160°–180° (Cavallo et al., doi:10.1021/acs.chemrev.5b00484). Histogram
  the pair with
  `metrics.free_energy_2d(r_xy, theta_cxy, temperature_k, y_is_polar_angle_deg=True)`;
  a minimum that is short and linear is a σ-hole contact, one that is short and bent is
  packing.
- A point-charge force field puts a negative charge on the halogen and no positive cap:
  the classical run repels the contact the coupled run forms. A contact that appears only
  in the coupled stage is that difference, and both X and Y belong in the QM region.

## Hydrogen-bond regimes, proton relays and tautomer asymmetry

`hydrogen_bonds` counts donor–hydrogen···acceptor geometries with the donor–hydrogen pairs
of the topology. It gives occupancy of an ordinary bond; it cannot say where a shared
proton is, and after a transfer it still reports the bond the transfer broke.

- A hydrogen bond or proton relay: the sampled occupancy in the donor–acceptor distance and
  the proton-sharing coordinate (`metrics.occupancy_2d`; `metrics.proton_sharing_summary`
  for side fractions and recrossings). A short unbiased run gives an occupancy: never a
  free-energy surface, never a barrier.

`metrics.proton_transfer_coordinates(u, donor, proton, acceptor)` returns the
donor–acceptor distance R_DA and δ = d(D–H) − d(H···A): negative with the proton on the
donor, zero when shared equally, positive on the acceptor. Read the pair (R_DA, δ), as a
scatter or as `metrics.free_energy_2d(r_da, delta, temperature_k)`:

| Regime | R_DA | δ | Is |
|---|---|---|---|
| ordinary (OHB) | > 2.65 Å | \|δ\| > 0.40 Å | proton on one partner, one well |
| short ionic (SIHB) | ≈ 2.50–2.65 Å | \|δ\| > 0.25 Å | a localised ion pair: short, and the proton still on one side |
| low-barrier (LBHB) | ≈ 2.45–2.60 Å | \|δ\| ≤ 0.25 Å | two wells with a barrier near the zero-point level; δ visits both signs |
| single-well (SSHB) | < 2.45 Å | δ ≈ 0 Å | one central well |

Cleland and Kreevoy, doi:10.1126/science.8016649; Perrin, doi:10.1021/ar900272y;
Nadal-Ferret et al., doi:10.1021/ja500763w.

- The distance ranges of SIHB and LBHB overlap: δ and its distribution decide, not R_DA.
  One peak of δ away from zero is an ion pair however short the bond; two peaks, or one
  broad peak across zero, is a shared proton.
- A GGA functional underestimates proton-transfer barriers and so over-delocalises a short
  hydrogen bond; classical nuclei leave out the zero-point motion that delocalises it. The
  two errors do not cancel by rule. Report a low-barrier assignment as that of the
  functional and of classical nuclei, and state the matched pK_a the regime requires as
  not measured.
- A relay is one coordinate per link, on the same frames: δ of each donor–proton–acceptor
  triple along the chain. Links that change sign together are concerted; one after another
  with a lifetime between them, stepwise. Name the proton of each link from the starting
  state, and check after a transfer that a link's proton has not rotated to another
  acceptor.
- Where no proton is tracked (a classical run, a deposited structure), the heavy atoms
  report the state: `metrics.bond_length_alternation(u, [o1, c, o2])` on a carboxylate is
  near zero for the symmetric anion and takes the sign of the protonated oxygen for the
  acid; `[nd1, ce1, ne2]` on an imidazole tells the tautomers and the cation apart the same
  way (Fisher et al., doi:10.1021/bi201888z). The asymmetry is small: compare its
  distribution with that of the same group in a known state, not a single frame.
- `metrics.continuous_coordination(u, centers, partners, r0_a)` counts the protons at an
  oxygen or nitrogen smoothly, with no topology and no name for the proton: the count of
  each end of a relay against time shows a net transfer when protons exchange with water.
  `r0_a` lies between the covalent and the hydrogen-bonded distance of the pair; it is an
  analysis decision, and the count is comparable only at one value of it.

## Pre-organisation, near-attack conformations and pyramidalisation

A near-attack conformation is a ground-state geometry from which the bond can form: the
attacking atom within contact of the centre, along the direction the new bond takes.

| Attack | Distance | Angle |
|---|---|---|
| nucleophile on a carbonyl carbon | d(Nu···C) ≲ 3.2 Å | Nu···C=O on the Bürgi–Dunitz trajectory, ≈ 100°–115° |
| in-line displacement at phosphorus or a saturated carbon | within contact of the centre | Nu···centre–leaving group, 155°–180° |

Bürgi et al., doi:10.1016/S0040-4020(01)90007-9; Bruice, doi:10.1021/ar010062+.

- `pair_distance` and `bond_angle` give the two series; `metrics.nac_fraction(d, theta,
  distance_max_a=..., angle_range_deg=(lo, hi))` the fraction of frames inside both, with
  the counts it rests on. The fraction moves with the thresholds: record them, and compare
  enzyme against solution, or wild type against a variant, at identical thresholds.
- Read the whole distribution before the fraction:
  `metrics.free_energy_2d(d, theta, temperature_k, y_is_polar_angle_deg=True)`. The
  correction matters most for the in-line case: the solid angle vanishes at 180°, so a raw
  angle histogram is empty there even where the linear approach is the minimum.
- A populated near-attack basin is pre-organisation, not reactivity: the fraction is no
  rate and no barrier. A basin absent in the classical run and present in the coupled one
  is a statement about the force field's description of the contact.
- Pyramidalisation shows the centre responding to the approach.
  `metrics.improper_pyramidalization(u, center, a1, a2, a3)` is 0° for a planar centre and
  ±60° for a tetrahedral one; the sign names the face, so keep the order of the three
  substituents fixed across runs. `metrics.plane_displacement(u, apex, plane_atoms)` gives
  the same distortion as the distance of the centre from the plane of its three
  substituents; with `away_from` the nucleophile, negative is toward it. A carbonyl carbon
  moving toward the nucleophile as the distance shortens is the start of the addition; an
  amide nitrogen leaving its plane has lost resonance with its carbonyl (Winkler and
  Dunitz, doi:10.1016/0022-2836(71)90324-X).

## Metal-site geometry and QM/MM solvent-shell margin

The whole first coordination shell is QM: an MM ligand is a point charge at bonding
distance, with no charge transfer and no trans influence. Protein ligands enter to a
saturated carbon; bound waters enter whole.
`skill_lookup(topic="coordination-and-open-shell")` for restraints, spin state and the
classical shell.

- Waters exchange. `metrics.qmmm_solvent_margin(u, center, qm_solvent, mm_solvent)`, with
  the water oxygens of each side, returns the farthest QM water, the nearest MM water and
  their difference Δr: the shell is intact while Δr > 0 Å in every frame. Where it turns
  negative an MM point-charge water sits inside the QM first shell, and every frame from
  there on describes a different Hamiltonian than the one stated: cut the window there and
  report it, never average across.
- A metal's coordinating atoms: the shell count is per residue; name a donor atom only
  from a measured metal–atom distance to it.
- Count the ligands first (`coordination_number`, `unique_coordinators`); an index is
  defined for one coordination number, and a site that changes it mid-run is two
  populations. Then, per frame, every ligand–metal–ligand angle:

| Ligands | Call | Angles | Reads |
|---|---|---|---|
| four | `metrics.tau4(angles_deg)` → (τ4, τ4′) | six | both 1 tetrahedral, both 0 square planar; τ4′ separates a seesaw from intermediate distortions that give the same τ4 (Yang et al., doi:10.1039/B617136B; Okuniewski et al., doi:10.1039/C5DT00543D) |
| five | `metrics.tau5(angles_deg)` | ten | τ5 = (β − α) / 60°, the two largest angles: 1 trigonal bipyramid, 0 square pyramid (Addison et al., doi:10.1039/DT9840001349) |
| six | `metrics.octahedral_distortion(angles_deg, bonds_a)` | fifteen, and the six bond lengths | the variance σ²_oct of the twelve cis angles about 90°, zero for the ideal octahedron; the axial elongation Δd_JT, the two longest bonds against the other four (Robinson et al., doi:10.1126/science.172.3983.567) |

- An index near neither limit, held throughout, is a distorted site; one that visits both
  limits is a fluxional one. Give the series or the distribution, not the mean.
- A Jahn–Teller elongation whose axis moves between ligand pairs averages to nothing in
  the mean bond lengths: Δd_JT per frame keeps it.
- Heme: `metrics.plane_displacement(u, fe, pyrrole_nitrogens, away_from=proximal_atom)` is
  the doming of the iron out of the plane of its four nitrogens, positive toward the
  distal side. It follows spin and ligation, the five-coordinate high-spin iron toward the
  proximal ligand and the six-coordinate low-spin iron in the plane (Scheidt and Reed,
  doi:10.1021/cr00046a002): a displacement that disagrees with the multiplicity stated is
  a reason to check the spin state before reading anything else.

## Cofactor stereoelectronics and ring puckering

| Cofactor | Measure | Reads |
|---|---|---|
| nicotinamide (hydride transfer) | `pair_distance` of the donor and acceptor carbons; `metrics.ring_fold_angle` of the dihydropyridine ring about its N1···C4 axis | transfer-ready with the donor–acceptor distance ≲ 3.4 Å and C4 puckered into a boat toward the acceptor; the distance samples such values rarely, so give its distribution (Hammes-Schiffer, doi:10.1021/ar040199a) |
| flavin | `metrics.ring_fold_angle` about the N5···N10 axis | the butterfly bend: 180° planar, lower as the ring folds; the bend tracks the redox state and the pocket's strain on it (Kao et al., doi:10.1021/ja801930e) |
| pyridoxal phosphate | `dihedral` of the bond that breaks at Cα against the plane of the imine and pyridine ring | ψ ≈ 90° puts that bond parallel to the π system, and selects which of the three bonds at Cα breaks (Dunathan, doi:10.1073/pnas.55.4.712) |
| pyranose | `metrics.cremer_pople_ring6(u, [o5, c1, c2, c3, c4, c5])` → amplitude, θ, φ | θ ≈ 0° the ⁴C₁ chair, θ ≈ 180° the ¹C₄ chair, θ ≈ 90° the boats and skew-boats, which φ tells apart (Cremer and Pople, doi:10.1021/ja00839a011) |

- `ring_fold_angle` takes two wings that both start with the two hinge atoms in the same
  order, `[hinge_a, hinge_b, wing...]`, then the atoms of that wing: for the nicotinamide
  ring `[n1, c4, c2, c3]` and `[n1, c4, c5, c6]`. The same wings on every run compared.
- The fold angle is unsigned: which face the ring folds toward is
  `metrics.plane_displacement` of the hinge atom from the ring's other atoms, `away_from`
  the partner.
- Cremer–Pople coordinates follow the ring numbering given: the chair labels above hold
  for the order O5, C1 … C5 only. θ is a polar angle: a puckering surface is
  `metrics.free_energy_2d(phi, theta, temperature_k, y_is_polar_angle_deg=True)`, θ on
  the second axis. φ means nothing near the poles, and neither angle means anything where
  the amplitude is near zero.
- A fixed point-charge topology holds a cofactor in the redox and protonation state it was
  parametrised for: a bend or pucker from a classical run is that state's, and only the
  coupled run can show it respond to the pocket.
