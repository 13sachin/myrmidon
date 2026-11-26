# A coupled QM/MM stage as the harness compiled and ran it

Benzamidinium (residue `BEN`, the QM region) in water, 1954 atoms: the production stage of a
study run on real engines (GROMACS 2021.6 `gmx_mpi_d` with `integrator = mimic`, CPMD through
MiMiC), its files written by Myrmidon at commit `da1dd241b5b6ba0861b138e712dddcf4b8f86d24`.
Each file is copied byte for byte from the stage's directory.

| file | what wrote it | sha256 |
|---|---|---|
| `production.tpr` | `gmx grompp` of the stage, the run input of the coupled run | `a96593d41608e0b7d4316c79b88345e28caf7c656cf30aff9a233050f85a2736` |
| `production.pp.top` | the same `gmx grompp -pp`: the topology as it read it | `72e7e9ac8e8d6b42beda9cfd857a9f15107b8b05f2a10ccbb880a86cb77b8085` |
| `01_production/production.trr` | `gmx mdrun` of the run's first segment: 3 frames | `3dddffe52ecfda4ac2745a0893b858c52b3f679a3388c1ac1e1054cf4bf8696e` |

Read by MDAnalysis, the two topologies hold the same atoms in the same order, and differ in
what the coupled run input leaves out of the QM region:

| | `production.tpr` | `production.pp.top` (`topology_format="ITP"`) |
|---|---|---|
| `BEN` charge sum | 0.0 | +1.0 |
| `BEN` bonds / angles / dihedrals | 18 / 0 / 0 | 18 / 27 / 36 |
| bonds of the system | 1308 | 1308 |

The run input's record beside it (`production.tpr.myrmidon.json`, written by `stage_prepare`)
is not copied: it names the machine's absolute path of the structure the stage was compiled
on. A test writes the record's `preprocessed` entry with the harness's own sidecar writer.

## `coupled_excerpt/`: the first 82 steps of a coupled production of a protein-ligand complex

The production stage of a coupled run of trypsin with benzamidinium (18 QM atoms, 36 932 in
all; GROMACS 2021.6 `gmx_mpi_d` with `integrator = mimic`, CPMD 4.3 through MiMiC):
`TIMESTEP 10` a.u., `MAXSTEP 4134`, `TRAJECTORY SAMPLE 41`, `nstxout = 41`. The MiMiC
integrator stamps each GROMACS frame and energy row with its step number as its time, and
CPMD prints each step's `SUBSYSTEM TEMPERATURES` block before that step's line, the last
step included. Cut from the run's directory with:

```bash
sed -n '10,38p;45,1973p' cpmd.out > excerpt/cpmd.out        # the header without the build,
                                                            # MPI, input-path, host and
                                                            # directory lines; steps 1 to 82
sed -n '63315,$p' cpmd.out >> excerpt/cpmd.out              # the run's closing lines
head -82 ENERGIES > excerpt/ENERGIES
head -82 DIPOLE > excerpt/DIPOLE
echo QMatoms | gmx trjconv -f qm_production.trr -n index.ndx -o excerpt/qm_production.trr -e 82
echo 0 | gmx eneconv -f qm_production.edr -o excerpt/qm_production.edr -e 82
gmx energy -f excerpt/qm_production.edr -o menu.xvg <<< 0 2> energy_menu.err      # exit 1
printf 'Potential\n\n' | gmx energy -f excerpt/qm_production.edr -o potential.xvg
```

The closing lines (from `RESTART INFORMATION WRITTEN` to the timing table) are the whole
run's: their averages are over its 4134 steps, not the 82 kept, and the log reads as a run
that finished after step 82. The trajectory keeps the QM atoms only (frames at steps 0, 41
and 82). `energy_menu.err` keeps gmx energy's menu, from `Opened` to the line of dashes
before its error; `potential.xvg` drops the comment header naming the executable and the
working directory. Nothing else is changed.

| file | sha256 |
|---|---|
| `cpmd.out` | `cd8fe3d24de251fe…` |
| `ENERGIES` | `859ba830bb0a7922…` |
| `DIPOLE` | `e988d3c8d2d6c8a7…` |
| `qm_production.trr` | `bdb5b778e6395c7f…` |
| `qm_production.edr` | `45609f2c77529e90…` |
| `energy_menu.err` | `e23238d761e95374…` |
| `potential.xvg` | `8ea5157211dcd795…` |

The reader before this excerpt gave each subsystem-temperature block to the step before it,
left the last step without one, and so returned no T(QM) or T(MM) series from this log.

`01_production/cpmd.out` is a link to `coupled_excerpt/cpmd.out`: a coupled run's frames are
timed on the clock CPMD's log beside them states, and the recorded trajectory's own run left
none here. Its 10 a.u. time step times the frames at steps 0, 100 and 200.
