# Recorded GROMACS output

Each file is what GROMACS 2021.6 (double precision, MPI build) printed or wrote, kept as the
answer a unit test's `ctx.process` stub returns or a parser reads. Recorded on a login node;
paths are relative to the run directory.

| file | command |
|---|---|
| `dump_s_acetone.out` | `gmx dump -s act.tpr` (stdout); `act.tpr` is one acetone molecule of `../acetone/` in a 3 nm box, `integrator = md`, `nsteps = 500`, `dt = 0.002` |
| `energy_potential.xvg` | `gmx energy -f md.edr -o energy.xvg`, terms `Potential` (an acetone QM/MM run's energy file, 1002 frames) |
| `genrestr_repeated_name.out`, `.err` | `gmx genrestr -f acetate_water.gro -o oac_name.itp -fc 1000 1000 1000`, group `OAC`: the default groups name OAC twice |
| `make_ndx_defaults_acetate_water.ndx` | `gmx make_ndx -f acetate_water.gro -o defaults.ndx`, stdin `q` |
| `genrestr_oac.itp`, `genrestr_na.itp` | `gmx genrestr -f acetate_water.gro -o posre.itp -fc 1000 1000 1000`, group 2 (OAC), group 3 (NA) |
| `genrestr_non_water.itp` | the same, group 6 (non-Water: the anion and its ion) |
| `genrestr_absent_group.out`, `.err` | the same, group `LIG`, which the structure does not hold |
| `build_*` | one acetone molecule (`../acetone/acetone_alone.gro`, `.top`) built in water, the commands `system_build` sends: `editconf -c -d 0.85 -bt cubic` (`build_editconf.gro`); `solvate -cs spc216.gro -p` on a copy of the topology (`build_solvate.gro`, `.top`, `.err`); `grompp` on the `gromacs.genion` template's mdp, then `genion -pname NA -nname CL -neutral -conc 0.15`, group SOL (`build_genion.gro`, `.top`, `.out`, `.err`); `make_ndx` with `q` (`build_make_ndx.ndx`) |
| `pdb2gmx_3htb.*` | `pdb2gmx -f protein.pdb -o processed.gro -p processed.top -i posre.itp -ff amber99sb-ildn -water tip3p` on chain A of the 3HTB excerpt as `structure_select` writes it (`.gro`, `.top`, `_posre.itp`, stdout `.out`, stderr `.err`) |
| `build_grompp_pp.top`, `build_grompp_ions_undefined.err` | `grompp -pp` on the solvated acetone (the preprocessed topology), and on the salted one, whose brought topology includes no ions.itp: stderr, "No such moleculetype NA" |
| `make_ndx_renamed_water.ndx`, `.out` | `make_ndx -f acetate_water.gro -o renamed.ndx`, stdin `name 1 water`, `q`: group 1 (Other) renamed to a name the Water group has (stdout) |
| `make_ndx_renamed_solute.ndx`, `.out` | the same, stdin `name 1 Solute`, `q`: a name no other group has |
| `grompp_pp_acetone_equilibrated.top` | `grompp -pp` (`integrator = steep`, `nsteps = 0`, `-maxwarn 99`) on `../acetone/acetone_equilibrated.gro` and `.top` with `../acetone/amber03.ff` (GROMACS 2021.6) |
| `grompp_pp_two_acetones.top`, `grompp_pp_two_acetones_posres.top` | `grompp -pp` (`integrator = steep`, `nsteps = 0`, `-maxwarn 99`) on `../acetone/two_acetones.gro` and `.top`, without and with `define = -DPOSRES_ACT` |

`mdrun_settle_crash.log`, `mdrun_settle_crash.err`: `srun -n 4 gmx_mpi_d mdrun -s crash.tpr -deffnm crash -ntomp 1` (GROMACS 2021.6, one node of a batch partition) on acetone in water (`../acetone/acetone_equilibrated.*`) compiled with `dt = 0.012`, `constraints = h-bonds`, `gen-vel = yes` at 300 K: SETTLE fails at step 0 and a PME rank stops on particles moved out of their cell. The log and stderr as written; paths and host made neutral.

`trjconv_unreadable_tpr.err`: `echo 0 | gmx_mpi_d trjconv -s run.tpr -f conf.gro -o out.pdb -conect` (GROMACS 2021.6, login node) where `run.tpr` is a line of text, not a run input: it stops reading the header, exit 1; stdout empty. Paths made neutral.

`trjconv_conect_acetone_alone.pdb`: `echo 0 | gmx_mpi_d trjconv -s run.tpr -f acetone_alone.gro -o bonded.pdb -conect` (GROMACS 2021.6), `run.tpr` compiled by `grompp` (`integrator = steep`, `nsteps = 0`) from `../acetone/acetone_alone.gro` and `.top`.

`grompp_pp_complex_<switches>.top`: the `-pp` of the compile `stage_prepare` runs (`gmx_mpi_d grompp -f <stage>.mdp -c conf.gro -r conf.gro -p <topology> -pp <stage>.pp.top`, GROMACS 2021.6) on the protein and ligand in vacuum of `tests/conftest.py` (`COMPLEX_TOP`, `COMPLEX_GRO`, with `../acetone/amber03.ff`), for the restraint switches its mdp turns on: `none`; `posres`; `posres_lig`; `posres_posres_lig`; `generated_backbone` (`-DMYRMIDON_POSRES` on the backbone rows the harness generates, in the topology it derives); `posres_lig_generated_backbone_k400` (those rows at 400 kJ/mol/nm², and `-DPOSRES_LIG`).

`grompp_pp_halide_complex_<switches>.top`: the same `-pp`, recorded the same way (an mdp of `integrator = md`, `nsteps = 0`, `cutoff-scheme = Verlet` and the switches as `define`), on the complex with a halogenated ligand of `tests/conftest.py` (`HALIDE_COMPLEX_TOP`, `HALIDE_COMPLEX_GRO`): `none`; `posres_posres_lig`.

`grompp_pp_acetone_anion.top`: the same `grompp -pp` as `grompp_pp_acetone_equilibrated.top`, with the charge of the first atom of `../acetone/acetone.itp` lowered by 1 (the acetone anion a revision reads).

`energy_spaced_term.err`, `energy_total.xvg`: `gmx_mpi_d energy -f md.edr` (GROMACS 2021.6) on the energy file of a short classical acetone run, stdin `Total Energy` (stderr; nothing selected, exit 1) and `Total-Energy` (the .xvg it wrote). Paths, user and host made neutral.

`pdb2gmx_hydrogen_not_in_rtp.out`, `.err`: `gmx_mpi_d pdb2gmx -f protein.pdb -o p.gro -p p.top -i posre.itp -ff amber99sb-ildn -water tip3p` (GROMACS 2021.6, login node) on chain A of 1L2Y model 1 with its hydrogens: it stops on `HB3` of the N-terminal ASN, not in the `NASN` entry (exit 1). Paths made neutral.

`dump_cp_md.out`: `gmx_mpi_d dump -cp md.cpt` (GROMACS 2021.6) on the checkpoint of a short classical acetone run, trimmed to its header and its energy history and output files (the per-atom state arrays left out). Program path and host made neutral.

`grompp_nstenergy_150.err`, `grompp_nstenergy_37.err`: `gmx_mpi_d grompp -f m<N>.mdp -c acetone_equilibrated.gro -p acetone_equilibrated.top` (GROMACS 2021.6, login node, `../acetone/`) with `integrator = md`, `nsteps = 25000`, `dt = 0.002`, `tcoupl = V-rescale` on `System` at 300 K (`tau-t = 0.1`), `cutoff-scheme = Verlet`, `coulombtype = PME`, and `nstxout-compressed`, `nstenergy`, `nstlog` all `N`; the lines grompp printed about `nstenergy`. At 150, above the default `nstcalcenergy` (100) and no multiple of it, a warning that stops grompp; at 37, below it, a note that `nstcalcenergy` follows `nstenergy`.

`energy_npt_menu.err`: `gmx_mpi_d energy -f md.edr -o energy.xvg` (GROMACS 2021.6, login node) on the energy file of a short NPT equilibration of a solvated protein-ligand complex, stdin `0` (nothing selected): the stderr with the file's term menu, which names `Volume`, `Density` and the box beside the energies. Paths made neutral.

`mdrun_npt_input_parameters.log`: the banner and the `Input Parameters:` dump through `grpopts` of the log `gmx_mpi_d mdrun -s npt.tpr -deffnm npt -ntomp 4` wrote (GROMACS 2021.6, one node of a batch partition) for an NPT equilibration of a solvated protein-ligand complex: `dt = 0.002`, `tcoupl = V-rescale` on two groups at 300 K, `pcoupl = C-rescale` at 1 bar. The rest of the log left out.

`mdrun_pressure_scaling.log`: the warnings GROMACS 2021.6 writes into the log at a pressure-coupling step that scales the box by more than 1%, as their format strings in `src/gromacs/mdlib/coupling.cpp` write them: two of Parrinello-Rahman's (`"\nStep %s  Warning: Pressure scaling more than 1%%. ..."`) and one of Berendsen's and C-rescale's (`"\nStep %s  Warning: pressure scaling more than 1%%, mu: %g %g %g\n"`), between step headers. No recorded run here raised them: replace the file with a recorded log when one does.

`mdrun_em_zero_steps.log`: `gmx_mpi_d mdrun -s em.tpr -deffnm em -ntomp 4` (GROMACS 2021.6, one
node of a batch partition) on a solvated protein–ligand complex whose minimisation stage was
compiled with `nsteps = 0` (`integrator = steep`, `emtol = 1000`): it takes no step, does not
converge, and finishes normally. `mdrun_em_not_converged.log`: the same command on a solvated
mini-protein compiled with `nsteps = 200`: it stops at its step limit after 201 steps short of
`Fmax < 1000`. Both logs as written; paths, host and start times made neutral.

`dump_s_solvated.out`: recorded `gmx dump -s source.tpr` (GROMACS 2021.6, double), a coupled acetone/water source with 1528 atoms. The source pathname is replaced; output is retained through the initial box, excluding unrelated coordinate/velocity arrays. Numeric atom types and molecule blocks are unmodified.
