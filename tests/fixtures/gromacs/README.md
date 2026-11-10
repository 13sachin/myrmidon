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
| `grompp_pp_two_acetones.top`, `grompp_pp_two_acetones_posres.top` | `grompp -pp` (`integrator = steep`, `nsteps = 0`, `-maxwarn 99`) on `../acetone/two_acetones.gro` and `.top`, without and with `define = -DPOSRES_ACT` |
