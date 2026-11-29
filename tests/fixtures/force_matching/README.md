# A force-matching reference dataset as real engines wrote it

Acetone (residue `ACT`, the QM region, 10 atoms) in 506 SPC waters, 1528 atoms: three
coupled single points (CPMD 4.3 through MiMiC with GROMACS 2021.6 `gmx_mpi_d`, one frame
each, `&CPMD FORCE_MATCHING` at pace 1), compiled and run by Myrmidon; the topology, its
GAFF types and the force-field files are `tests/fixtures/acetone/`'s.

| file | what wrote it |
|---|---|
| `FMTRAJECTORY.json` | the three single points' `FMTRAJECTORY.json`, concatenated in frame order (byte for byte: each run wrote one configuration) |
| `reference.trr` | the three single points' GROMACS frames, in the same order |
| `reference.inp` | the CPMD input of the single points; its `&MIMIC PATHS` directory written `/run` |
| `reference.mdp` | the GROMACS half's parameter file (`integrator = mimic`) |
| `sele.dat`, `index.ndx` | the QM selection and its index group, as `prepqm` read and wrote them |
| `acetone_equilibrated.{top,gro}`, `acetone.itp`, `amber03.ff/` | the system |
| `json2h5.out`, `reference.h5` | `mimicpy json2h5 -i FMTRAJECTORY.json -o reference.h5` (MiMiCPy 0.3.0): what it printed and wrote |
| `fmcheck_aligned.out` | `mimicpy fmcheck -top acetone_equilibrated.top -coords acetone_equilibrated.gro -sele sele.dat -fmdata reference.h5 -trr reference.trr` |
| `fmcheck_shifted.out` | the same with the trajectory's frames reordered 1, 2, 0: a reference and a trajectory that are not index-aligned |
| `parent_rerun.trr` | `gmx_mpi_d mdrun -rerun reference.trr` of the parent topology under the classical rerun the harness compiles from `reference.mdp` |
| `structure_rerun.trr` | the same rerun of `acetone_equilibrated.gro`, one frame |
| `frame0_rerun.trr` | the same rerun of `reference.trr`'s first frame alone: the forces of another configuration |

The Hirshfeld charges of every QM atom are zero in this dataset (the runs did not compute
them), and its single points converged their wavefunctions to CPMD's default 1e-5.
