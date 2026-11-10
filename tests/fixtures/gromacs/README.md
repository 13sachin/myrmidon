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
