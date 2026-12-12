# Annealing and the NVE check before heating

## What this procedure is for

The starting structure comes from a classical equilibration at the target temperature.
Switching the QM region from force field to DFT changes its forces at once, so a contact that
was comfortable under the force field (a hydrogen bond, a close counter-ion, the atoms beside
a cut bond) can be strained under QM. MiMiC has no coupled geometry optimiser, so the
structure is relaxed by simulated annealing: CPMD's `ANNEALING IONS` multiplies the ionic
velocities by `annealing_factor` at every step, removing a fraction 1 - factor² of the
kinetic energy per step. The MiMiC tutorial expects the anneal "to reach a low temperature,
about 1-2K" (https://mimic-project.org/en/latest/tutorials/acetone_tutorial.html; the coupled
workflow: https://manual.gromacs.org/current/reference-manual/special/mimic-qmmm.html and
doi:10.1021/acs.jctc.9b00093).

The NVE check answers a different question: do the engine settings (time step, wavefunction
convergence, coupling) conserve energy, and is there a local hot spot? The tutorial reads the
ionic temperature (`TEMPP`) and the physical energy (`ECLASSIC`): stable, the structure is a
reasonable minimum; rising, it anneals again. That reading holds for a small solute in a
small water box and does not carry over unchanged to a solvated protein. Neither step finds a
true minimum of the whole system: both exist so that heating starts from a structure with no
strained QM/MM contact and from settings that conserve energy.

## What to read

`stage_inspect` on the anneal and on the check states these facts (the report's stage
headline states the same):

| Fact | What it tells you |
|---|---|
| `final_temperature_k` of the anneal | whether velocity scaling removed the kinetic energy |
| `wavefunction_converged`, the SCF iterations per step | a Born-Oppenheimer step that stops at its iteration limit gives wrong forces and a drift |
| `eclassic_drift_ha_per_atom_ps` | the slope of `ECLASSIC` over the check, divided by `system_atoms`; read with `eclassic_fluctuation_ha` and `md_time_ps`. Where `eclassic_drift_per_atom_unread` stands instead, no GEOMETRY gave the atom count: divide `eclassic_drift_ha_per_ps` by the system's atom count from `stage_inspect` (its system manifest) |
| `qm_temperature_first_k`, `_middle_k`, `_last_k`, `qm_late_temperature_drift_k_per_ps` | strain at the QM/MM interface shows here first |
| `temperature_first_k`, `_middle_k`, `_last_k` (and `mm_temperature_*`) | overall relaxation: in MiMiC `TEMPP` covers every atom CPMD integrates, the whole system |
| `eclassic_drift_ha_per_qm_atom_ps` | a diagnostic only: no source states a criterion per QM atom |

### Why the whole-system temperature keeps rising

A system exactly at a harmonic minimum with kinetic temperature T₀ shares that energy between
kinetic and potential terms, so its temperature falls to about T₀/2. A rise means the
structure sits above its nearest minimum and the excess potential energy turns into heat. A
short quench cannot minimise tens of thousands of atoms: velocity scaling damps the fast bond
and angle vibrations, but water reorientation, side chains and collective modes have hardly
moved. Once scaling stops they slide downhill and `TEMPP` climbs, to some tens of K over a few
ps. A small solute in water has little such excess and levels off quickly, which is what the
tutorial describes. For heating, the size of the excess is what matters: in a solvated
protein of about 40k atoms a rise from 1 K to 14 K is about 2.5 Ha of kinetic energy
(1.5 N k_B ΔT), while heating to 300 K adds about 60 Ha under the thermostat's control. A
still-rising whole-system temperature after an anneal is therefore not by itself a reason to
anneal a large system again. Three things are: a rise that keeps speeding up, a QM-region
temperature well above the whole system's, or a conserved energy that is not conserved.

### Reading the QM-region temperature

For N atoms the instantaneous temperature fluctuates by about √(2/3N), roughly 20 % for 18
atoms: judge it by its trend and against the whole-system temperature, not by single values.
It should track the whole system within a small factor; one that climbs to several times the
whole-system value and keeps rising marks a strained contact.

### Reading the drift (judgement, from published scales)

The drift is normalised by all atoms, because the published scales are stated that way:

- GROMACS's default energy-error tolerance is "0.005 kJ/mol/ps per particle"
  (1.9×10⁻⁶ Ha/atom/ps), and "in practice the energy drift is usually an order of magnitude
  smaller" (https://manual.gromacs.org/current/reference-manual/algorithms/molecular-dynamics.html).
- QM/MM NVE benchmarks with GENESIS report PBE/MM drifts of 3.7×10⁻⁹ to 6.5×10⁻⁸ Ha/atom/ps,
  each over all atoms (https://pmc.ncbi.nlm.nih.gov/articles/PMC12020374/).
- CP2K asks that drift be "small relative to the kinetic energy or target temperature"
  (https://manual.cp2k.org/trunk/methods/sampling/molecular_dynamics.html).

From these, as judgement and not a source's criterion: at most 1×10⁻⁶ Ha/atom/ps is
acceptable (about 0.2 K/ps of equivalent heating); 1×10⁻⁶ to 1×10⁻⁵ is marginal, so heating
under a thermostat may proceed but the settings are tightened before a long or NVE-sensitive
production; above 1×10⁻⁵, fix the setup before heating. Two cross-checks: the equivalent
heating rate, (2/3k_B) × the drift per atom, is a small fraction of a kelvin per ps; and the
change in `ECLASSIC` is at most a few per cent of the kinetic energy gained over the check. A
short check resolves a drift poorly: where the change over the fit is below about three times
`eclassic_fluctuation_ha`, the drift is not resolved and its slope is an upper bound.

### Worked example

A solvated protein of 41854 atoms with an 18-atom QM region, 10 a.u. steps: the anneal reaches
1.2 K after an extension. A 1000-step check takes `TEMPP` from 1.2 K through 9.4 K to 13.8 K,
still rising; the QM region goes from 0.6 K through 9.0 K to 12.1 K, tracking it. The
conserved energy drifts 1.0×10⁻² Ha/ps, 2.4×10⁻⁷ Ha/atom/ps (about 0.05 K/ps of equivalent
heating), while about 2.5 Ha moves from potential to kinetic energy. The drift is inside the
acceptable band, below the GROMACS tolerance and above the GENESIS range; the QM region shows
no hot spot. Decision: proceed to heat.

## Sources and confidence

Sourced: the purpose of annealing, the expected low temperature and the NVE reading of
`TEMPP` and `ECLASSIC` (the MiMiC tutorial, which states both 0.95 and 0.99 as its factor);
the coupled workflow (https://manual.gromacs.org/current/reference-manual/special/mimic-qmmm.html,
doi:10.1021/acs.jctc.9b00093); the GROMACS tolerance, the GENESIS drifts and the CP2K wording
(quoted above). From the CPMD manual, not re-checked: the `ANNEALING IONS` semantics and
`ECLASSIC` as the conserved energy of BO-MD. Judgement: the three drift bands and both
cross-checks, the three-fluctuation rule for a resolved drift, the QM region's "several
times", the argument about the temperature rise, and that a longer anneal is pointless for a
large system. No source gives a QM/MM-specific pass or fail drift, and none normalises drift
per QM atom.
