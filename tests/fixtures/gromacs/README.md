# Recorded GROMACS output

Each file is what GROMACS 2021.6 (double precision, MPI build) printed or wrote, kept as the
answer a unit test's `ctx.process` stub returns or a parser reads. Recorded on a login node;
paths are relative to the run directory.

| file | command |
|---|---|
| `dump_s_acetone.out` | `gmx dump -s act.tpr` (stdout); `act.tpr` is one acetone molecule of `../acetone/` in a 3 nm box, `integrator = md`, `nsteps = 500`, `dt = 0.002` |
